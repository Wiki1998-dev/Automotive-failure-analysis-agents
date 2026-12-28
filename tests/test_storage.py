"""Vector store, ingestion and output files."""

import json

import pytest

import config
from mcp_servers import automation_server
from rag import setup
from rag.adapter import KnowledgeAdapter
from rag.ingestion.loader import load_all_documents
from rag.retrieval.retriever import Retriever
from rag.vectorstores.chroma_store import ChromaStore


class FakeEmbedder:
    def __init__(self, model="model-a", dim=4, broken=False):
        self.model, self.dim, self.broken = model, dim, broken

    def embed(self, text):
        if self.broken:
            raise ConnectionError("ollama is down")
        return [1.0 + text.count(c) for c in "aeiou"[: self.dim]]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]


def doc(source, category, text):
    return {"text": text, "metadata": {"source": source, "category": category}}


@pytest.fixture
def make_store(tmp_path):
    return lambda emb=None, **kw: ChromaStore(str(tmp_path / "db"), "test-kb", emb or FakeEmbedder(), **kw)


def test_same_filename_in_two_categories(make_store):
    store = make_store()
    store.upsert_documents([doc("readme.md", "a", "one"), doc("readme.md", "b", "two")])
    assert store.count == 2


def test_rebuild_drops_deleted_documents(make_store):
    store = make_store()
    store.upsert_documents([doc("old.md", "a", "one"), doc("new.md", "a", "two")])
    store.rebuild([doc("new.md", "a", "two")])
    assert [m["source"] for m in store.collection.get()["metadatas"]] == ["new.md"]


def test_model_change_is_rejected_but_can_be_rebuilt(make_store):
    make_store().upsert_documents([doc("a.md", "a", "one")])
    other = FakeEmbedder("model-b", dim=5)
    with pytest.raises(RuntimeError, match="mismatch"):
        make_store(other)
    store = make_store(other, for_rebuild=True)
    store.rebuild([doc("a.md", "a", "one")])
    assert make_store(other).search("one")[0]["metadata"]["source"] == "a.md"


def test_failed_rebuild_keeps_the_old_index(make_store):
    make_store().upsert_documents([doc("a.md", "a", "one")])
    broken = make_store(FakeEmbedder(broken=True), for_rebuild=True)
    with pytest.raises(ConnectionError):
        broken.rebuild([doc("b.md", "a", "two")])
    assert make_store().count == 1


def test_force_reingest_recovers_from_model_change(tmp_path, monkeypatch):
    data = tmp_path / "data" / "incidents"
    data.mkdir(parents=True)
    (data / "INC-1.md").write_text("camera failure")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(setup, "OllamaEmbedder", lambda model: FakeEmbedder(model))
    monkeypatch.setattr(config, "EMBED_MODEL", "first")
    setup.build_knowledge_adapter()
    monkeypatch.setattr(config, "EMBED_MODEL", "second")
    adapter = setup.build_knowledge_adapter(force_reingest=True)
    assert adapter.search("camera")[0].source == "INC-1.md"


def test_category_search_is_not_crowded_out(make_store):
    store = make_store()
    store.upsert_documents(
        [doc(f"std{i}.md", "Standards", "aaaa") for i in range(20)] + [doc("INC-1.md", "incidents", "uuuu")])
    hits = KnowledgeAdapter(Retriever(store)).search("aaaa", top_k=3, category="incidents")
    assert [h.source for h in hits] == ["INC-1.md"]


def test_stored_paths_are_relative(tmp_path):
    (tmp_path / "incidents").mkdir()
    (tmp_path / "incidents" / "INC-1.md").write_text("x")
    assert load_all_documents(tmp_path)[0]["metadata"]["path"] == "incidents/INC-1.md"


def test_tickets_created_together_do_not_overwrite():
    made = [automation_server.create_ticket(title=str(i), body="b", metadata={}) for i in range(5)]
    assert len({t.ticket_id for t in made}) == 5
    for i, t in enumerate(made):
        data = json.loads(open(t.path).read())
        assert data["title"] == str(i) and data["ticket_id"] == t.ticket_id


def test_every_report_version_is_kept():
    for i in range(4):
        path = automation_server.save_report(task_id="VERSIONS", report_markdown=f"v{i}").path
    assert open(path).read() == "v3"
    kept = {p.read_text() for p in automation_server.REPORT_DIR.glob("VERSIONS*")}
    assert kept == {"v0", "v1", "v2", "v3"}


@pytest.mark.parametrize("task_id", ["../../etc/x", r"..\..\x", "a/b", "C:x"])
def test_report_stays_in_workspace(task_id):
    from pathlib import Path
    path = Path(automation_server.save_report(task_id=task_id, report_markdown="r").path)
    assert path.parent == automation_server.REPORT_DIR and ":" not in path.name and "\\" not in path.name


@pytest.mark.parametrize("task_id", ["", "/", ".."])
def test_unusable_task_id_is_rejected(task_id):
    with pytest.raises(ValueError):
        automation_server.save_report(task_id=task_id, report_markdown="r")
