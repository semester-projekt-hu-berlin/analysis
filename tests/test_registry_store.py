"""meta/registry never grows past the Firestore document limit when entities are added."""

import json

from analysis.linker import Entity
from analysis.registry_store import (
    MAX_DOC_BYTES,
    REGISTRY_DOC,
    entry,
    load_registry,
    read_layout,
    registry_add_writes,
)
from tests.fakes import FakeFirestore


def _entity(i: int) -> Entity:
    return Entity(
        id=f"found-{i:05d}",
        name=f"Gefundene Person {i}",
        type="PER",
        description="deutscher Fernsehmoderator und Autor",
        wikidataId=f"Q9{i:07d}",
        aliases=[f"Gefundene Person {i}", f"G. Person {i}"],
        imageUrl=f"https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Person_{i}.jpg/256px-Person_{i}.jpg",
        imageKind="portrait",
        source="wikidata",
    )


def _full_registry_fs() -> FakeFirestore:
    """A meta/registry right at MAX_DOC_BYTES, as written by many runs of the Wikidata fallback."""
    entities, size, i = {}, 0, 0
    while size < MAX_DOC_BYTES - 200:
        e = _entity(i)
        entities[e.id] = entry(e)
        size = len(json.dumps(entities, ensure_ascii=False))
        i += 1
    return FakeFirestore({REGISTRY_DOC: {"entities": entities, "count": len(entities), "chunks": 1, "complete": True}})


def _doc_bytes(d: dict) -> int:
    return len(json.dumps(d, ensure_ascii=False, default=str))


def test_new_entities_go_to_a_new_chunk_when_the_registry_doc_is_full():
    fs = _full_registry_fs()
    reg = load_registry(fs)
    new = [_entity(100_000 + i) for i in range(20)]
    fs.commit(registry_add_writes(new, reg.store_layout))

    for path, d in fs.docs.items():
        if path.startswith(REGISTRY_DOC):
            assert _doc_bytes(d) < 1024 * 1024, path
    assert fs.docs[REGISTRY_DOC]["chunks"] == 2
    assert set(fs.docs[f"{REGISTRY_DOC}_1"]["entities"]) == {e.id for e in new}
    again = load_registry(fs)
    assert all(e.id in again.entities for e in new)
    assert again.store_layout.chunks == 2


def test_entities_are_merged_into_the_last_chunk_while_it_has_room():
    fs = FakeFirestore({REGISTRY_DOC: {"entities": {}, "count": 0, "chunks": 1, "complete": True}})
    layout = read_layout(fs)
    fs.commit(registry_add_writes([_entity(1)], layout))
    fs.commit(registry_add_writes([_entity(2)], layout))
    assert set(fs.docs[REGISTRY_DOC]["entities"]) == {"found-00001", "found-00002"}
    assert fs.docs[REGISTRY_DOC]["chunks"] == 1
    assert f"{REGISTRY_DOC}_1" not in fs.docs
