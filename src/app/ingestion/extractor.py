"""Blok 2 — Parsowanie do IR (reprezentacji pośredniej).

* PDF, DOCX, PPTX, HTML → Docling (układ strony, kolejność czytania, nagłówki/stopki jako furniture,
  tabele TableFormer, opcjonalny OCR). Obrazy są na razie pomijane (świadomie — brak VLM).
* CSV/XLSX → ścieżka tabelaryczna (typy liczbowe zachowane, nie przechodzą przez Docling).
* TXT/MD → lekki parser tekstu.
Po parsowaniu każdy tekst przechodzi normalizację typograficzną (spacje twarde, ligatury, łamanie wyrazów,
inicjały akapitów). Walidujemy sygnaturę pliku (magic bytes), nie samo rozszerzenie."""
from __future__ import annotations

import io
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import LOADER_VERSION, settings
from ..models import HEADING, LIST, PARAGRAPH, SMALL, TABLE, Element
from ..text_utils import normalize_text
from . import tabular

log = logging.getLogger(__name__)

DOCLING_EXT = {".pdf", ".docx", ".pptx", ".html", ".htm"}
TABULAR_EXT = {".csv", ".tsv", ".xlsx", ".xlsm"}
TEXT_EXT = {".txt", ".md", ".markdown"}
SUPPORTED = DOCLING_EXT | TABULAR_EXT | TEXT_EXT
PARSER_REV = 2  # podbij po zmianie logiki parsowania — unieważnia punkty kontrolne (bez zmiany ID chunków)


class UnsupportedFormat(ValueError):
    pass


@dataclass
class ExtractResult:
    elements: list[Element]
    parser: str
    pages: int = 0
    title_hint: str = ""
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    docling_dict: dict[str, Any] | None = None  # pełny DoclingDocument do magazynu IR


# ---------------------------------------------------------------------------
# normalizacja IR (czyste funkcje — łatwe do testów)
# ---------------------------------------------------------------------------
# litery będące także polskimi jednowyrazowymi przyimkami/spójnikami — nie sklejamy ich z następnym słowem
_AMBIGUOUS_ONE_LETTER = set("WZOUIA")
_DROPCAP = re.compile(r"^([A-ZĄĆĘŁŃÓŚŹŻ]) ([a-ząćęłńóśźż]{2,})")


def fix_dropcap(text: str) -> tuple[str, bool]:
    """Inicjał akapitu rozdzielony od reszty słowa („K ilka miesięcy" → „Kilka miesięcy")."""
    m = _DROPCAP.match(text)
    if m and m.group(1) not in _AMBIGUOUS_ONE_LETTER:
        return text[0] + text[2:], True
    return text, False


def clean_elements(elements: list[Element]) -> tuple[list[Element], dict[str, int]]:
    stats = {"dropcaps_fixed": 0, "empty_dropped": 0}
    out: list[Element] = []
    for e in elements:
        if e.kind == TABLE:
            out.append(e)
            continue
        text = normalize_text(e.text)
        if not text:
            stats["empty_dropped"] += 1
            continue
        if e.kind == PARAGRAPH:
            text, fixed = fix_dropcap(text)
            stats["dropcaps_fixed"] += int(fixed)
        e.text = text
        out.append(e)
    return out, stats


# ---------------------------------------------------------------------------
# Docling
# ---------------------------------------------------------------------------
_conv: Any = None
_conv_lock = threading.Lock()
_run_lock = threading.Lock()  # konwersje są CPU-ciężkie i niewspółbieżne


def _converter() -> Any:
    global _conv
    with _conv_lock:
        if _conv is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            opts = PdfPipelineOptions()
            opts.do_ocr = settings.docling_ocr
            opts.do_table_structure = True
            for attr in ("generate_picture_images", "generate_page_images", "do_picture_classification",
                         "do_picture_description"):  # obrazy pomijamy świadomie
                if hasattr(opts, attr):
                    setattr(opts, attr, False)
            if settings.docling_artifacts_path:
                opts.artifacts_path = settings.docling_artifacts_path
            if settings.docling_ocr:
                try:
                    from docling.datamodel.pipeline_options import TesseractCliOcrOptions

                    opts.ocr_options = TesseractCliOcrOptions(lang=["pol", "eng"])
                except Exception as exc:  # noqa: BLE001
                    log.warning("OCR Tesseract niedostępny, używam domyślnego silnika: %s", exc)
            _conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        return _conv


def _label(item: Any) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab))


def _page_of(item: Any) -> int | None:
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else None


def _table_element(item: Any, doc: Any, page: int | None) -> Element | None:
    label = _label(item)
    try:
        df = item.export_to_dataframe(doc)
    except TypeError:
        df = item.export_to_dataframe()
    except Exception:  # noqa: BLE001
        return None
    cols = list(df.columns)
    header: list[Any] = [None] * len(cols) if all(isinstance(c, int) for c in cols) else [str(c) for c in cols]
    rows = df.astype(object).where(df.notna(), None).values.tolist()
    if label == "document_index":  # spis treści: to nie dane, tylko tekst nawigacyjny
        lines = [" — ".join(str(c) for c in r if c not in (None, "")) for r in ([header] if any(header) else []) + rows]
        text = "Spis treści:\n" + "\n".join(ln for ln in lines if ln.strip())
        return Element(kind=PARAGRAPH, text=text, page=page, meta={"toc": True})
    try:
        title = item.caption_text(doc) or ""
    except Exception:  # noqa: BLE001
        title = ""
    warnings: list[str] = []
    td = tabular.build_table(title or f"tabela_str_{page}", header, rows, page=page, warnings=warnings)
    if td is None:
        return None
    return Element(kind=TABLE, text=tabular.table_markdown(td), page=page,
                   meta={"title": title or td.name, "table": td.to_json(), "n_rows": len(td.rows), "warnings": warnings})


def _from_docling(doc: Any) -> tuple[list[Element], dict[str, int]]:
    elements: list[Element] = []
    pending_list: list[str] = []
    list_page: int | None = None
    stats = {"pictures_skipped": 0, "tables": 0}

    def flush_list() -> None:
        nonlocal pending_list
        if pending_list:
            elements.append(Element(kind=LIST, text="\n".join(pending_list), page=list_page))
            pending_list = []

    for item, _depth in doc.iterate_items():
        label = _label(item)
        page = _page_of(item)
        if label == "list_item":
            marker = (getattr(item, "marker", "") or "").strip()
            if not pending_list:
                list_page = page
            pending_list.append(f"{marker or '-'} {(item.text or '').strip()}")
            continue
        flush_list()
        if label == "picture":
            stats["pictures_skipped"] += 1
        elif label in ("table", "document_index"):
            el = _table_element(item, doc, page)
            if el is not None:
                stats["tables"] += int(el.kind == TABLE)
                elements.append(el)
        elif label == "title":
            elements.append(Element(kind=HEADING, text=item.text, page=page, level=0))
        elif label == "section_header":
            elements.append(Element(kind=HEADING, text=item.text, page=page, level=max(1, int(getattr(item, "level", 1) or 1))))
        elif label in ("caption", "footnote"):
            elements.append(Element(kind=SMALL, text=item.text, page=page))
        elif label in ("text", "paragraph", "formula", "code", "reference", "checkbox_selected", "checkbox_unselected"):
            elements.append(Element(kind=PARAGRAPH, text=item.text, page=page))
    flush_list()
    return elements, stats


def _extract_docling(filename: str, data: bytes) -> ExtractResult:
    from docling.datamodel.base_models import DocumentStream

    with _run_lock:
        res = _converter().convert(DocumentStream(name=filename, stream=io.BytesIO(data)))
    doc = res.document
    elements, dstats = _from_docling(doc)
    pages = len(doc.pages) if getattr(doc, "pages", None) else 0
    return ExtractResult(elements=elements, parser="docling", pages=pages, stats=dstats,
                         docling_dict=doc.export_to_dict())


def _add_speaker_notes(elements: list[Element], data: bytes) -> None:
    """Docling pomija notatki prelegenta, a bywa w nich właściwa treść slajdu. Wstawiamy je po treści ich slajdu."""
    from pptx import Presentation

    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
        if not slide.has_notes_slide:
            continue
        frame = slide.notes_slide.notes_text_frame
        text = frame.text.strip() if frame is not None else ""
        if not text:
            continue
        at = next((i for i, e in enumerate(elements) if (e.page or 0) > number), len(elements))
        elements.insert(at, Element(kind=PARAGRAPH, text=f"Notatki prelegenta (slajd {number}): {text}", page=number))


# ---------------------------------------------------------------------------
# wejście
# ---------------------------------------------------------------------------
def sniff(filename: str, data: bytes) -> str:
    """Zwraca rozszerzenie po walidacji sygnatury; podnosi UnsupportedFormat dla pliku, który nie jest tym, za co się podaje."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise UnsupportedFormat(
            f"Nieobsługiwany format „{ext or 'brak'}”. Obsługiwane: {', '.join(sorted(SUPPORTED))} "
            "(starsze .doc/.xls przekonwertuj do .docx/.xlsx).")
    if ext == ".pdf" and b"%PDF-" not in data[:1024]:
        raise UnsupportedFormat("Plik ma rozszerzenie .pdf, ale nie jest PDF-em (brak sygnatury).")
    if ext in {".docx", ".pptx", ".xlsx", ".xlsm"} and not data.startswith(b"PK\x03\x04"):
        raise UnsupportedFormat(f"Plik {ext} nie jest poprawnym archiwum OOXML.")
    return ext


def parser_key() -> str:
    """Identyfikator konfiguracji parsera — punkt kontrolny jest ważny tylko dla tej samej konfiguracji."""
    try:
        from importlib.metadata import version

        dv = version("docling")
    except Exception:  # noqa: BLE001
        dv = "?"
    return f"{LOADER_VERSION}|p{PARSER_REV}|docling-{dv}|ocr={settings.docling_ocr}"


def extract(filename: str, data: bytes) -> ExtractResult:
    ext = sniff(filename, data)
    if ext in TABULAR_EXT:
        els = tabular.parse_csv(data, filename) if ext in {".csv", ".tsv"} else tabular.parse_xlsx(data, filename)
        res = ExtractResult(elements=els, parser="tabular", pages=sum(e.kind == TABLE for e in els))
    elif ext in TEXT_EXT:
        res = ExtractResult(elements=tabular.parse_text(data, filename), parser="text")
    else:
        res = _extract_docling(filename, data)
        if ext == ".pptx":
            try:
                _add_speaker_notes(res.elements, data)
            except Exception as exc:  # noqa: BLE001
                log.warning("notatki prelegenta %s: %s", filename, exc)
                res.warnings.append("Nie udało się odczytać notatek prelegenta.")
    res.elements, clean_stats = clean_elements(res.elements)
    res.stats.update(clean_stats)
    for e in res.elements:
        res.warnings.extend(e.meta.pop("warnings", []))
    heads = [e.text for e in res.elements if e.kind == HEADING]
    res.title_hint = heads[0] if heads else Path(filename).stem
    chars = sum(len(e.text) for e in res.elements if e.kind != TABLE)
    if not res.elements:
        res.warnings.append("Parser nie zwrócił żadnej treści.")
    elif ext == ".pdf" and res.pages and chars / res.pages < 200 and not any(e.kind == TABLE for e in res.elements):
        res.warnings.append(
            f"Mało tekstu ({chars} znaków na {res.pages} str.) — to może być skan; OCR jest wyłączony (DOCLING_OCR).")
    if res.stats.get("pictures_skipped"):
        res.warnings.append(f"Pominięto obrazy: {res.stats['pictures_skipped']} (indeksowanie obrazów wyłączone).")
    return res
