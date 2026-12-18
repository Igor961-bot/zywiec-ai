"""Blok 7 — Magazyn IR: źródło prawdy o treści dokumentu (elementy IR + pełny DoclingDocument + surowy plik).

Baza wektorowa jest POCHODNĄ tych danych: reindeks (zmiana chunkera, modelu embeddingów, słownika faset)
czyta stąd i nie wymaga ponownego parsowania. Układ plików jest adresowany hashem treści; docelowo za
interfejsem BlobStore (MinIO/S3)."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from ..config import settings
from ..models import Element


_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def disk_name(filename: str, limit: int = 150) -> str:
    """Bezpieczna nazwa pliku na dysku. Nazwa pochodzi od użytkownika i bywa niedozwolona w systemie plików (Windows nie przyjmie
    `<>:"|?*`, kropki ani spacji na końcu) — bez tego upload kończył się błędem 500. Prawdziwa nazwa zostaje w katalogu dokumentów;
    plik jest adresowany hashem, więc nazwa na dysku służy tylko człowiekowi."""
    name = _ILLEGAL.sub("_", Path(filename.replace("\\", "/")).name).strip(" .")
    stem, dot, ext = name.rpartition(".")
    if len(name) > limit:
        name = (stem[: limit - len(ext) - 1] + dot + ext) if dot and len(ext) < 12 else name[:limit]
    return name or "dokument"


class IRStore:
    def __init__(self, ir_dir: Path | None = None, raw_dir: Path | None = None):
        self.ir_dir = ir_dir or settings.ir_dir
        self.raw_dir = raw_dir or settings.raw_dir

    def save_raw(self, sha: str, filename: str, data: bytes) -> Path:
        d = self.raw_dir / sha[:2] / sha
        d.mkdir(parents=True, exist_ok=True)
        p = d / disk_name(filename)
        if not p.exists():
            p.write_bytes(data)
        return p

    def save(self, doc_id: str, elements: list[Element], docling_dict: dict[str, Any] | None, meta: dict[str, Any]) -> None:
        d = self.ir_dir / doc_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "elements.json").write_text(json.dumps([e.to_json() for e in elements], ensure_ascii=False), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        if docling_dict is not None:
            (d / "docling.json").write_text(json.dumps(docling_dict, ensure_ascii=False), encoding="utf-8")

    def load_elements(self, doc_id: str) -> list[Element]:
        p = self.ir_dir / doc_id / "elements.json"
        if not p.exists():
            raise FileNotFoundError(f"Brak IR dla dokumentu {doc_id}")
        return [Element.from_json(d) for d in json.loads(p.read_text(encoding="utf-8"))]

    def load_checkpoint(self, doc_id: str, parser_key: str) -> tuple[list[Element], dict[str, Any]] | None:
        """Wynik parsowania z poprzedniego (przerwanego lub ponowionego) przebiegu — o ile zrobiono go tym samym parserem."""
        meta = self.load_meta(doc_id)
        if meta.get("parser_key") != parser_key or not (self.ir_dir / doc_id / "elements.json").exists():
            return None
        return self.load_elements(doc_id), meta

    def load_meta(self, doc_id: str) -> dict[str, Any]:
        p = self.ir_dir / doc_id / "meta.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def delete(self, doc_id: str) -> None:
        shutil.rmtree(self.ir_dir / doc_id, ignore_errors=True)
