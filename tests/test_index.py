from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from fakes import DIM, FakeEmbedder, write_pdf

from planner.docs.embed import Embedder
from planner.docs.index import connect, read_meta
from planner.docs.ingest import BuildResult, build_index, main
from planner.docs.model import IngestError

OLD = "a_2025.pdf"
NEW = "b_2026.pdf"


def document(file: str, status: str, **extra: object) -> dict[str, object]:
    return {
        "file": file,
        "issuer": "NSE",
        "title": file,
        "dated": "2026-01-01",
        "status": status,
        **extra,
    }


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_pdf(raw / OLD, ["Brokers register every algo strategy.", "Old second page."])
    write_pdf(
        raw / NEW, ["This circular replaces a. Static IP is required for API orders."]
    )
    registry = tmp_path / "documents.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "documents": [
                    document(OLD, "superseded"),
                    document(
                        NEW,
                        "in_force",
                        changes=[
                            {
                                "kind": "supersedes",
                                "target": OLD,
                                "page": 1,
                                "quote": "replaces a.",
                            }
                        ],
                    ),
                ],
                "conflicts": [
                    {
                        "document": NEW,
                        "page": 1,
                        "words": "Static IP is required",
                        "note": "unclear",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return raw, registry, tmp_path / "index" / "corpus.sqlite"


def build(
    corpus: tuple[Path, Path, Path], model: str = "fake-v1", **kw: object
) -> BuildResult:
    raw, registry, index = corpus
    loader = kw.pop("loader", FakeEmbedder)
    return build_index(raw, registry, index, model, loader, **kw)  # type: ignore[arg-type]


def test_builds_pages_chunks_search_and_vectors(
    corpus: tuple[Path, Path, Path],
) -> None:
    result = build(corpus)
    assert result == BuildResult(rebuilt=True, pages=3, chunks=3, embed_model="fake-v1")
    with contextlib.closing(connect(corpus[2])) as db:
        statuses = dict(db.execute("SELECT file, status FROM documents"))
        assert statuses == {OLD: "superseded", NEW: "in_force"}
        assert db.execute("SELECT source, kind, target FROM links").fetchall() == [
            (NEW, "supersedes", OLD)
        ]
        assert db.execute("SELECT chunk_id, note FROM conflicts").fetchall() == [
            (f"{NEW}#p1c1", "unclear")
        ]
        hits = db.execute(
            "SELECT c.chunk_id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
            " WHERE chunks_fts MATCH ?",
            ("registering",),  # porter stemming matches "register"
        ).fetchall()
        assert hits == [(f"{OLD}#p1c1",)]
        blob = db.execute("SELECT embedding FROM chunks LIMIT 1").fetchone()[0]
        assert np.frombuffer(blob, dtype=np.float32).shape == (DIM,)
    assert not list(corpus[2].parent.glob("*.tmp"))


def test_unchanged_inputs_skip_the_rebuild(corpus: tuple[Path, Path, Path]) -> None:
    build(corpus)
    embedders: list[Embedder] = []

    def loader(name: str) -> Embedder:
        embedders.append(FakeEmbedder(name))
        return embedders[-1]

    again = build(corpus, loader=loader)
    assert again.rebuilt is False
    assert (again.pages, again.chunks, again.embed_model) == (3, 3, "fake-v1")
    assert embedders == []  # the model is not even loaded


@pytest.mark.parametrize("change", ["source", "registry", "model"])
def test_changed_inputs_rebuild(corpus: tuple[Path, Path, Path], change: str) -> None:
    raw, registry, _ = corpus
    build(corpus)
    model = "fake-v1"
    if change == "source":
        write_pdf(
            raw / OLD, ["Brokers register every algo strategy.", "New second page."]
        )
    elif change == "registry":
        registry.write_text(
            registry.read_text(encoding="utf-8").replace("unclear", "vague")
        )
    else:
        model = "fake-v2"
    assert build(corpus, model).rebuilt is True


def test_force_rebuilds(corpus: tuple[Path, Path, Path]) -> None:
    build(corpus)
    assert build(corpus, force=True).rebuilt is True


def test_missing_embedder_gives_keyword_only_index_and_retries_next_time(
    corpus: tuple[Path, Path, Path],
) -> None:
    result = build(corpus, loader=lambda name: None)
    assert result.embed_model == ""
    with contextlib.closing(connect(corpus[2])) as db:
        assert db.execute(
            "SELECT count(*) FROM chunks WHERE embedding IS NULL"
        ).fetchone() == (3,)
    assert read_meta(corpus[2])["embed_model"] == ""
    assert build(corpus).rebuilt is True  # the model is back: embed this time


def test_keyword_only_build_is_reused_when_asked_for_keywords(
    corpus: tuple[Path, Path, Path],
) -> None:
    build(corpus, model="")
    assert build(corpus, model="").rebuilt is False


def test_failed_build_keeps_the_previous_index(corpus: tuple[Path, Path, Path]) -> None:
    raw, registry, index = corpus
    build(corpus)
    before = read_meta(index)
    registry.write_text(
        registry.read_text(encoding="utf-8").replace("replaces a.", "repeals a.")
    )
    with pytest.raises(IngestError, match="evidence quote not found"):
        build(corpus)
    assert read_meta(index) == before
    assert not list(index.parent.glob("*.tmp"))


def test_file_missing_from_the_registry_stops_ingest(
    corpus: tuple[Path, Path, Path],
) -> None:
    write_pdf(corpus[0] / "c_extra.pdf", ["Unlisted."])
    with pytest.raises(IngestError, match="not in registry"):
        build(corpus)


def test_missing_documents_folder_stops_ingest(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="no documents folder"):
        build_index(
            tmp_path / "absent",
            tmp_path / "d.yaml",
            tmp_path / "i.sqlite",
            "",
            FakeEmbedder,
        )


def test_unreadable_index_counts_as_absent(tmp_path: Path) -> None:
    junk = tmp_path / "corpus.sqlite"
    junk.write_bytes(b"not a database")
    assert read_meta(junk) == {}


def test_command_builds_from_environment_paths(
    corpus: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw, registry, index = corpus
    monkeypatch.chdir(raw.parent)
    monkeypatch.setenv("RAW_PATH", str(raw))
    monkeypatch.setenv("DOCUMENTS_PATH", str(registry))
    topics = raw.parent / "topics.yaml"
    topics.write_text("topics: []", encoding="utf-8")
    monkeypatch.setenv("TOPICS_PATH", str(topics))
    monkeypatch.setenv("INDEX_PATH", str(index))
    assert main(["--no-embeddings"]) == 0
    assert "built: 3 pages, 3 chunks, embeddings: none" in capsys.readouterr().out
    assert main(["--no-embeddings"]) == 0
    assert "up to date" in capsys.readouterr().out

    registry.write_text("documents: [", encoding="utf-8")
    assert main(["--no-embeddings", "--force"]) == 1
