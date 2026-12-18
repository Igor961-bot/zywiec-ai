"""Blok 5 — Chunkowanie adaptacyjne do gęstości informacji (IDI).

Zasady (z projektu):
  * granice chunków wynikają ze STRUKTURY (nagłówki, listy, tabele), nie z licznika znaków;
  * rozmiar zależy od gęstości sekcji: treść gęsta (instrukcja) → drobne chunki, rzadka → większe;
  * listy kroków i ostrzeżenia nie są dzielone w środku; „UWAGA…" zostaje z dalszym tekstem;
  * twardy limit wynika z modelu embeddingów (512 tokenów), a kontekst dokłada się przy odpowiedzi (small-to-big);
  * ID chunku jest deterministyczne (hash dokumentu, ścieżki, treści, wersji loadera) → idempotentny upsert;
  * każdy chunk niesie breadcrumb (prefiks kontekstowy) i fasety dokumentu."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

from ..config import LOADER_VERSION, settings
from ..models import HEADING, LIST, TABLE, Chunk, DocProfile, Element, TableData
from ..text_utils import content_hash, count_words, density_score, est_tokens, split_sentences
from .archetype import ARCHETYPES
from .tabular import table_card, table_markdown

_ADMONITION = re.compile(r"^\s*(UWAGA|OSTRZE[ŻZ]ENIE|NIEBEZPIECZE[ŃN]STWO|WA[ŻZ]NE|PAMI[ĘE]TAJ)\b", re.I)
TINY_SECTION_WORDS = 40


@dataclass
class _Unit:
    text: str
    page: int | None
    atomic: bool = False
    lines: bool = False  # lista: dzielimy na granicach pozycji, nie zdań


@dataclass
class _Section:
    idx: int
    path: list[str]
    items: list[_Unit | Element] = field(default_factory=list)  # w kolejności dokumentu; Element = tabela


def _sections(elements: list[Element]) -> list[_Section]:
    secs: list[_Section] = [_Section(0, [])]
    stack: list[tuple[int, str]] = []
    for e in elements:
        if e.kind == HEADING:
            lvl = e.level if e.level >= 0 else 1
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, e.text))
            secs.append(_Section(len(secs), [t for _, t in stack]))
        elif e.kind == TABLE:
            secs[-1].items.append(e)
        elif e.text.strip():
            secs[-1].items.append(_Unit(e.text.strip(), e.page, atomic=e.kind == LIST or bool(_ADMONITION.match(e.text)),
                                        lines=e.kind == LIST))
    return secs


def _units(items: list[_Unit | Element]) -> list[_Unit]:
    return [i for i in items if isinstance(i, _Unit)]


def _glue_admonitions(units: list[_Unit]) -> list[_Unit]:
    out: list[_Unit] = []
    i = 0
    while i < len(units):
        u = units[i]
        if _ADMONITION.match(u.text) and i + 1 < len(units):
            nxt = units[i + 1]
            out.append(_Unit(u.text + "\n" + nxt.text, u.page, atomic=True))
            i += 2
        else:
            out.append(u)
            i += 1
    return out


def _group_words(parts: list[str], max_w: int, sep: str, soft: int = 0) -> list[str]:
    """Skleja części w grupy: twardy limit `max_w`, miękki cel `soft` (gęstość decyduje o drobności podziału)."""
    out, cur, w = [], [], 0
    for p in parts:
        pw = count_words(p)
        if cur and (w + pw > max_w or (soft and w >= soft)):
            out.append(sep.join(cur))
            cur, w = [], 0
        cur.append(p)
        w += pw
    if cur:
        out.append(sep.join(cur))
    return out


def _split_unit(u: _Unit, max_w: int, target: int) -> list[_Unit]:
    if count_words(u.text) <= max_w:
        return [u]
    if u.lines:  # lista: dziel na granicach pozycji
        parts = _group_words([ln for ln in u.text.split("\n") if ln.strip()], max_w, "\n", target)
    else:
        sents: list[str] = []
        for s in split_sentences(u.text):
            if count_words(s) > max_w:  # pojedyncze, ogromne zdanie: tnij po słowach
                words = s.split()
                sents += [" ".join(words[i : i + max_w]) for i in range(0, len(words), max_w)]
            else:
                sents.append(s)
        parts = _group_words(sents, max_w, " ", target)
    return [_Unit(p, u.page, u.atomic, u.lines) for p in parts]


def _tail(text: str, n_words: int) -> str:
    if n_words <= 0:
        return ""
    sents = split_sentences(text)
    tail: list[str] = []
    w = 0
    for s in reversed(sents):
        sw = count_words(s)
        if w + sw > n_words and tail:
            break
        tail.insert(0, s)
        w += sw
        if w >= n_words:
            break
    return " ".join(tail) if w <= n_words * 2 else ""


def _pack(units: list[_Unit], target: int, max_w: int, overlap_ratio: float, min_w: int) -> list[tuple[str, int | None]]:
    pieces: list[_Unit] = []
    for u in _glue_admonitions(units):
        pieces += _split_unit(u, max_w, target)
    out: list[tuple[str, int | None]] = []
    cur: list[str] = []
    cur_w = 0
    page: int | None = None
    fresh = 0  # słowa dodane po overlapie

    def flush() -> None:
        nonlocal cur, cur_w, page, fresh
        if cur and fresh:
            out.append(("\n\n".join(cur).strip(), page))
        cur, cur_w, page, fresh = [], 0, None, 0

    for p in pieces:
        w = count_words(p.text)
        # mikro-chunku (np. samego nagłówka) nie zostawiamy: dopuszczamy niewielkie przekroczenie limitu
        allowance = 25 if fresh < 0.25 * min_w else 0
        if cur and fresh and (cur_w + w > max_w + allowance or cur_w >= target):
            prev_text = "\n\n".join(cur)
            prev_w = cur_w
            flush()
            tail = _tail(prev_text, int(prev_w * overlap_ratio))
            if tail:
                cur, cur_w = [tail], count_words(tail)
        if page is None:
            page = p.page
        cur.append(p.text)
        cur_w += w
        fresh += w
    flush()
    # za krótki ogon dołącz do poprzedniego, jeśli się mieści
    if len(out) > 1 and count_words(out[-1][0]) < 0.4 * min_w and count_words(out[-2][0]) + count_words(out[-1][0]) <= max_w:
        last = out.pop()
        out[-1] = (out[-1][0] + "\n\n" + last[0], out[-1][1])
    return out


def _chunk_id(doc_id: str, doc_sha: str, breadcrumb: str, text: str, dup: int) -> str:
    h = hashlib.sha1(f"{doc_sha}|{LOADER_VERSION}|{breadcrumb}|{content_hash(text)}|{dup}".encode()).hexdigest()
    return f"{doc_id}_{h[:12]}"


def effective_limits() -> tuple[int, int]:
    """(min, max) słów w chunku, z twardym limitem wynikającym z okna embeddera."""
    cap = max(40, int((settings.embed_max_tokens - 90) / settings.tokens_per_word))
    max_w = min(settings.chunk_max_words, cap)
    return min(settings.chunk_min_words, max_w), max_w


def build_chunks(elements: list[Element], profile: DocProfile, doc_id: str, doc_sha: str) -> list[Chunk]:
    arche = ARCHETYPES.get(profile.archetype, ARCHETYPES["inny"])
    bias = 0.12 if arche["dense"] else -0.08
    min_w, max_w = effective_limits()
    secs = _sections(elements)
    facets = {"archetype": profile.archetype, "topics": list(profile.topics)}
    chunks: list[Chunk] = []
    seen: Counter[str] = Counter()
    table_no = 0
    carry: _Unit | None = None  # drobna sekcja czekająca na dołączenie do następnej

    def emit(kind: str, text: str, breadcrumb: str, page: int | None, sec_idx: int, density: float, strategy: str,
             extra_facets: dict | None = None) -> None:
        key = f"{breadcrumb}|{content_hash(text)}"
        dup = seen[key]
        seen[key] += 1
        chunks.append(Chunk(
            chunk_id=_chunk_id(doc_id, doc_sha, breadcrumb, text, dup), doc_id=doc_id, kind=kind, text=text,
            breadcrumb=breadcrumb, page=page, section_id=f"s{sec_idx}", seq=len(chunks), density=density,
            strategy=strategy, facets={**facets, **(extra_facets or {})},
        ))

    for si, sec in enumerate(secs):
        crumb_parts = [profile.title] if profile.title else []
        crumb_parts += [p for p in sec.path if p != profile.title]
        breadcrumb = " > ".join(crumb_parts)
        if not sec.items:
            continue
        units = _units(sec.items)
        has_table = len(units) != len(sec.items)
        words = sum(count_words(u.text) for u in units)
        # drobne sekcje (np. samo hasło + zdanie) dołączamy do następnej, żeby nie tworzyć mikro-chunków
        if not has_table and words < TINY_SECTION_WORDS and si + 1 < len(secs):
            head = sec.path[-1] if sec.path else ""
            text = (head + "\n" if head else "") + "\n".join(u.text for u in units)
            carry = _Unit((carry.text + "\n" + text) if carry else text, carry.page if carry else units[0].page)
            continue
        items = list(sec.items)
        if carry:  # dołącz do pierwszego akapitu (żeby dzielenie traktowało je razem), a przy tabeli — jako osobny blok
            if isinstance(items[0], _Unit):
                items[0] = _Unit(carry.text + "\n" + items[0].text, carry.page, items[0].atomic, items[0].lines)
            else:
                items.insert(0, carry)
            carry = None
        # przetwarzanie w kolejności dokumentu: biegi tekstu przerywane tabelami
        run: list[_Unit] = []

        def flush_run() -> None:
            if not run:
                return
            text_all = "\n".join(u.text for u in run)
            density = min(1.0, max(0.0, density_score(text_all) + bias))
            target = round(min_w + (max_w - min_w) * (1 - density))
            overlap = settings.overlap_min_ratio + (settings.overlap_max_ratio - settings.overlap_min_ratio) * density
            for text, page in _pack(run, target, max_w, overlap, min_w):
                emit("text", text, breadcrumb, page, si, round(density, 3),
                     f"adaptive/{'dense' if density >= 0.5 else 'sparse'}~{target}w")
            run.clear()

        for it in items:
            if isinstance(it, Element):
                flush_run()
                td = TableData.from_json(it.meta["table"])
                table_no += 1
                it.meta["table_id"] = f"t_{doc_sha[:8]}_{table_no}"
                card = table_card(td, it.meta.get("title", ""))
                body = card + "\n\n" + table_markdown(td, 12)
                emit("table", body, breadcrumb, it.page, si, 0.9, "table_card",
                     {"table_id": it.meta["table_id"], "n_rows": len(td.rows)})
            else:
                run.append(it)
        flush_run()
    if carry:  # ostatnia sekcja dokumentu była drobna — nie gubimy jej
        emit("text", carry.text, " > ".join([profile.title] if profile.title else []), carry.page, len(secs), 0.5,
             "adaptive/tail")
    # powiązania sąsiedzkie (small-to-big: rozszerzanie kontekstu przy odpowiedzi)
    for i, c in enumerate(chunks):
        c.prev_id = chunks[i - 1].chunk_id if i else ""
        c.next_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else ""
    return chunks


def _first_words(text: str, n: int) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n])


def build_index_text(c: Chunk) -> str:
    """Forma indeksowana (embedding): breadcrumb + tezy + pytania + początek oryginału, w limicie tokenów e5.
    Oryginał (`c.text`) jest zawsze zwracany użytkownikowi — „index ≠ storage"."""
    tpw = settings.tokens_per_word
    extra = []
    if c.propositions:
        extra.append("Tezy: " + " ".join(c.propositions))
    if c.questions:
        extra.append("Pytania: " + " ".join(c.questions))
    pre = "\n".join([c.breadcrumb, *extra]).strip()
    body_src = c.text.split("\n\n")[0] if c.kind == "table" else c.text
    room = int((settings.embed_max_tokens - 14 - est_tokens(pre, tpw)) / tpw)
    return (pre + "\n" + _first_words(body_src, max(room, 30))).strip()


def sparse_source(c: Chunk) -> str:
    """Tekst dla wektora rzadkiego/BM25: pełny (bez limitu tokenów) — słowa kluczowe nie mogą zniknąć."""
    return "\n".join([c.breadcrumb, " ".join(c.propositions), " ".join(c.questions), c.text])
