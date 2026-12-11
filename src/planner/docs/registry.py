"""The document registry: what each supplied file is and which ones replace others.

The files cannot say this about themselves in a form code can use, so it is
written by hand in config/documents.yaml. Every amend or replace link carries a
page and a quote, and ingest checks each quote against that page, so a link
cannot point at evidence that is not there.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from planner.docs.model import Correction, IngestError, Page

Status = Literal["in_force", "partly_amended", "superseded"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Change(_Strict):
    """This document amends or replaces `target`; `quote` on `page` says so."""

    kind: Literal["amends", "supersedes"]
    target: str
    page: int
    quote: str


class Document(_Strict):
    file: str
    issuer: str
    title: str
    # The date printed on the document. For consolidated regulations it is the
    # "amended up to" date, which is not when every provision took effect.
    dated: date | None
    effective: date | None = None
    status: Status
    note: str = ""
    changes: tuple[Change, ...] = ()


class Conflict(_Strict):
    """A page whose own wording contradicts itself or another source."""

    document: str
    page: int
    note: str


class _CorrectionEntry(_Strict):
    document: str
    page: int
    before: str
    insert: str


class _RegistryFile(_Strict):
    documents: tuple[Document, ...]
    conflicts: tuple[Conflict, ...] = ()
    corrections: tuple[_CorrectionEntry, ...] = ()


class Registry:
    def __init__(
        self,
        documents: tuple[Document, ...],
        conflicts: tuple[Conflict, ...],
        corrections: tuple[Correction, ...],
    ) -> None:
        self.documents = {doc.file: doc for doc in documents}
        self.conflicts = conflicts
        self.corrections = corrections

    def corrections_for(self, file: str) -> list[Correction]:
        return [fix for fix in self.corrections if fix.document == file]

    def check_files(self, files: list[str]) -> None:
        """The raw folder and the registry must list the same files."""
        on_disk = set(files)
        listed = set(self.documents)
        if on_disk != listed:
            raise IngestError(
                f"registry and documents differ: not in registry {sorted(on_disk - listed)}, "
                f"missing on disk {sorted(listed - on_disk)}"
            )

    def check_evidence(self, pages: dict[str, list[Page]]) -> None:
        """Every change quote must be on its page; every conflict page must exist."""
        for doc in self.documents.values():
            for change in doc.changes:
                text = _page_text(pages, doc.file, change.page)
                if " ".join(change.quote.split()) not in text:
                    raise IngestError(
                        f"{doc.file} p{change.page}: evidence quote not found: {change.quote!r}"
                    )
        for conflict in self.conflicts:
            _page_text(pages, conflict.document, conflict.page)


def load_registry(path: Path) -> Registry:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        parsed = _RegistryFile.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise IngestError(f"cannot read registry {path}: {error}") from error
    _check_links(parsed)
    corrections = tuple(
        Correction(**entry.model_dump()) for entry in parsed.corrections
    )
    return Registry(parsed.documents, parsed.conflicts, corrections)


def _check_links(parsed: _RegistryFile) -> None:
    """Statuses and links must agree, so a status never stands without evidence."""
    by_file = {doc.file: doc for doc in parsed.documents}
    if len(by_file) != len(parsed.documents):
        raise IngestError("registry lists a document twice")
    changed: dict[str, set[str]] = {}
    for doc in parsed.documents:
        for change in doc.changes:
            target = by_file.get(change.target)
            if target is None or target.file == doc.file:
                raise IngestError(f"{doc.file}: bad change target {change.target!r}")
            changed.setdefault(target.file, set()).add(change.kind)
    for doc in parsed.documents:
        kinds = changed.get(doc.file, set())
        expected: Status = (
            "superseded"
            if "supersedes" in kinds
            else "partly_amended"
            if "amends" in kinds
            else "in_force"
        )
        if doc.status != expected:
            raise IngestError(
                f"{doc.file}: status {doc.status} but its links say {expected}"
            )
    for item in (*parsed.conflicts, *parsed.corrections):
        if item.document not in by_file:
            raise IngestError(f"unknown document {item.document!r}")


def _page_text(pages: dict[str, list[Page]], file: str, number: int) -> str:
    doc_pages = pages.get(file, [])
    if not 1 <= number <= len(doc_pages):
        raise IngestError(f"{file} p{number}: no such page")
    return " ".join(doc_pages[number - 1].text.split())
