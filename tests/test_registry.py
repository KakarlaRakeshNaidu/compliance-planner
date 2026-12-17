from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from planner.docs.model import IngestError, Page
from planner.docs.registry import Registry, load_registry

OLD = "a_2025.pdf"
NEW = "b_2026.pdf"


def document(file: str, status: str = "in_force", **extra: object) -> dict[str, object]:
    return {
        "file": file,
        "issuer": "NSE",
        "title": file,
        "dated": "2026-01-01",
        "status": status,
        **extra,
    }


def replaces_old(
    kind: str = "supersedes", quote: str = "This circular replaces a."
) -> dict[str, object]:
    return {"kind": kind, "target": OLD, "page": 1, "quote": quote}


def write(tmp_path: Path, data: dict[str, object]) -> Path:
    path = tmp_path / "documents.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def two_versions(tmp_path: Path, **change: str) -> Registry:
    return load_registry(
        write(
            tmp_path,
            {
                "documents": [
                    document(OLD, "superseded"),
                    document(NEW, changes=[replaces_old(**change)]),
                ]
            },
        )
    )


def pages(text: str) -> dict[str, list[Page]]:
    return {OLD: [Page(OLD, 1, "old text")], NEW: [Page(NEW, 1, text)]}


def test_loads_documents_links_and_corrections(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "documents": [
                document(OLD, "superseded"),
                document(NEW, changes=[replaces_old()]),
            ],
            "conflicts": [
                {"document": NEW, "page": 1, "words": "w", "note": "says both"}
            ],
            "corrections": [{"document": OLD, "page": 1, "before": "x", "insert": "y"}],
        },
    )
    registry = load_registry(path)
    assert registry.documents[NEW].changes[0].target == OLD
    assert registry.documents[OLD].dated is not None
    assert [fix.insert for fix in registry.corrections_for(OLD)] == ["y"]
    assert registry.corrections_for(NEW) == []


def test_evidence_quote_matches_across_line_breaks(tmp_path: Path) -> None:
    registry = two_versions(tmp_path)
    registry.check_evidence(pages("Intro.\nThis circular\n  replaces a. More."))


def test_missing_evidence_quote_stops_ingest(tmp_path: Path) -> None:
    registry = two_versions(tmp_path)
    with pytest.raises(IngestError, match="evidence quote not found"):
        registry.check_evidence(pages("This circular updates a."))


def test_evidence_on_a_page_that_does_not_exist_stops_ingest(tmp_path: Path) -> None:
    registry = two_versions(tmp_path)
    with pytest.raises(IngestError, match="no such page"):
        registry.check_evidence({OLD: [], NEW: []})


@pytest.mark.parametrize(
    ("old_status", "kind"),
    [
        ("in_force", "supersedes"),  # replaced but still marked in force
        ("partly_amended", "supersedes"),
        ("superseded", "amends"),  # only amended but marked replaced
    ],
)
def test_status_must_match_the_links(
    tmp_path: Path, old_status: str, kind: str
) -> None:
    data = {
        "documents": [
            document(OLD, old_status),
            document(NEW, changes=[replaces_old(kind)]),
        ]
    }
    with pytest.raises(IngestError, match="links say"):
        load_registry(write(tmp_path, data))


def test_status_without_any_link_is_rejected(tmp_path: Path) -> None:
    data = {"documents": [document(OLD, "superseded")]}
    with pytest.raises(IngestError, match="links say in_force"):
        load_registry(write(tmp_path, data))


@pytest.mark.parametrize("target", ["missing.pdf", NEW])
def test_link_to_an_unknown_or_the_same_document_is_rejected(
    tmp_path: Path, target: str
) -> None:
    change = {**replaces_old(), "target": target}
    data = {"documents": [document(OLD), document(NEW, changes=[change])]}
    with pytest.raises(IngestError, match="bad change target"):
        load_registry(write(tmp_path, data))


def test_unknown_field_and_bad_status_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="cannot read registry"):
        load_registry(write(tmp_path, {"documents": [document(OLD, colour="red")]}))
    with pytest.raises(IngestError, match="cannot read registry"):
        load_registry(write(tmp_path, {"documents": [document(OLD, "repealed")]}))


def test_duplicate_document_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="twice"):
        load_registry(write(tmp_path, {"documents": [document(OLD), document(OLD)]}))


def test_correction_or_conflict_for_an_unlisted_document_is_rejected(
    tmp_path: Path,
) -> None:
    data = {
        "documents": [document(OLD)],
        "conflicts": [{"document": "other.pdf", "page": 1, "words": "w", "note": "n"}],
    }
    with pytest.raises(IngestError, match="unknown document"):
        load_registry(write(tmp_path, data))


def test_raw_folder_and_registry_must_list_the_same_files(tmp_path: Path) -> None:
    registry = two_versions(tmp_path)
    registry.check_files([OLD, NEW])
    with pytest.raises(IngestError, match="not in registry"):
        registry.check_files([OLD, NEW, "c.pdf"])
    with pytest.raises(IngestError, match="missing on disk"):
        registry.check_files([OLD])


def test_unreadable_registry_is_an_ingest_error(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="cannot read registry"):
        load_registry(tmp_path / "absent.yaml")


def test_shipped_registry_loads() -> None:
    registry = load_registry(Path(__file__).parents[1] / "config" / "documents.yaml")
    assert len(registry.documents) == 16
    assert len(registry.corrections) == 8
