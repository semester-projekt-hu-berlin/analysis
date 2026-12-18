"""Entity registry and active-entity set without reading every entity doc per run.

The linkable entities come from the repo files (`data/entities.yaml`, `data/entities_generated.yaml`)
plus one compact doc `meta/registry` with the entities that exist only in Firestore (found by
the Wikidata fallback or seeded from accepted entity requests). Aggregation reads only the
entity docs of the touched (entity, day) pairs and of the entities listed in `meta/active`
(those whose rolling windows, peers or relative sentiment still change). So the reads per run
do not grow with the number of known entities.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from .firestore import Write
from .linker import TRACKED_TYPES, Entity, Registry

log = logging.getLogger(__name__)

REGISTRY_DOC = "meta/registry"
ACTIVE_DOC = "meta/active"
ENTRY_FIELDS = ["name", "type", "description", "wikidataId", "aliases", "imageUrl", "imageKind"]
MAX_DOC_BYTES = 900_000  # Firestore limit is 1 MiB per document


def entry(e: Entity | dict) -> dict:
    d = e.metadata() if isinstance(e, Entity) else e
    return {k: d.get(k) for k in ENTRY_FIELDS}


def _entry_bytes(eid: str, e: dict) -> int:
    """Upper estimate of what one entry adds to a registry doc (JSON is larger than Firestore's size)."""
    return len(json.dumps({eid: e}, ensure_ascii=False, default=str)) + 16


def _entities_bytes(entities: dict[str, dict]) -> int:
    return sum(_entry_bytes(eid, e) for eid, e in entities.items())


@dataclass
class Layout:
    """How meta/registry is split: `chunks` docs, the last one holds about `tail_bytes`."""

    chunks: int = 1
    tail_bytes: int = 0


def read_layout(fs) -> Layout:
    """The layout of meta/registry from Firestore (1 read, 2 when it has more than one chunk)."""
    doc = fs.get(REGISTRY_DOC)
    n = max(1, int(doc.data.get("chunks") or 1)) if doc else 1
    last = doc if n == 1 else fs.get(f"{REGISTRY_DOC}_{n - 1}")
    return Layout(n, _entities_bytes(dict(last.data.get("entities") or {})) if last else 0)


def _add_entries(reg: Registry, entries: dict[str, dict]) -> None:
    for eid, d in sorted(entries.items()):
        if eid in reg.entities or not d.get("wikidataId") or d["wikidataId"] in reg.by_qid:
            continue
        if d.get("type") not in TRACKED_TYPES:
            continue
        reg.add(
            Entity(
                id=eid,
                name=d.get("name", eid),
                type=d["type"],
                description=d.get("description") or "",
                wikidataId=d["wikidataId"],
                aliases=list(d.get("aliases") or [d.get("name", eid)]),
                imageUrl=d.get("imageUrl"),
                imageKind=d.get("imageKind"),
                source="wikidata",
            )
        )


def registry_entries_from_docs(docs: dict[str, dict], file_registry: Registry | None = None) -> dict[str, dict]:
    """Firestore-only entities (allowlisted, with a Wikidata id) from full entity docs."""
    reg = file_registry or Registry.from_yaml()
    out = {}
    for eid, d in docs.items():
        if eid in reg.entities or not d.get("allowlisted") or not d.get("wikidataId"):
            continue
        if d["wikidataId"] in reg.by_qid or d.get("type") not in TRACKED_TYPES:
            continue
        out[eid] = entry(d)
    return out


def _chunks(entries: dict[str, dict]) -> list[dict[str, dict]]:
    """Split the entries into docs below the 1 MiB document limit."""
    out: list[dict[str, dict]] = [{}]
    size = 0
    for eid, e in sorted(entries.items()):
        n = _entry_bytes(eid, e)
        if out[-1] and size + n > MAX_DOC_BYTES:
            out.append({})
            size = 0
        out[-1][eid] = e
        size += n
    return out


def write_registry_doc(fs, entries: dict[str, dict]) -> Layout:
    """meta/registry (+ meta/registry_1 ... when large). `complete`: built from all entity docs
    (merge-writes of single new entries alone do not make it complete)."""
    parts = _chunks(entries)
    writes = [
        Write(REGISTRY_DOC, {"entities": parts[0], "count": len(entries), "chunks": len(parts), "complete": True})
    ]
    writes += [Write(f"{REGISTRY_DOC}_{i}", {"entities": part}) for i, part in enumerate(parts[1:], 1)]
    fs.commit(writes)
    return Layout(len(parts), _entities_bytes(parts[-1]))


def load_registry(fs) -> Registry:
    """Files + meta/registry (1 read). Bootstraps meta/registry from a full scan once."""
    reg = Registry.from_yaml()
    doc = fs.get(REGISTRY_DOC)
    if doc is None or not doc.data.get("complete"):
        log.info("meta/registry missing: building it once from all entity docs")
        docs = {d.id: d.data for d in fs.query("entities", select=["allowlisted", *ENTRY_FIELDS])}
        entries = registry_entries_from_docs(docs, reg)
        reg.store_layout = write_registry_doc(fs, entries)
    else:
        entries = dict(doc.data.get("entities") or {})
        n = max(1, int(doc.data.get("chunks") or 1))
        tail = entries
        if n > 1:
            more = fs.batch_get([f"{REGISTRY_DOC}_{i}" for i in range(1, n)])
            last = more.get(f"{REGISTRY_DOC}_{n - 1}")
            tail = dict(last.data.get("entities") or {}) if last else {}
            for d in more.values():
                entries.update((d.data.get("entities") or {}) if d else {})
        reg.store_layout = Layout(n, _entities_bytes(tail))
    _add_entries(reg, entries)
    return reg


def registry_add_writes(entities: list[Entity], layout: Layout) -> list[Write]:
    """Add Firestore-only entities to meta/registry (merge, one field per entity).

    New entries go into the last chunk while it stays below MAX_DOC_BYTES, else into a new chunk
    `meta/registry_<n>` (and `chunks` is raised), so no registry doc reaches the 1 MiB limit.
    `layout` is updated in place for the next call."""
    by_doc: dict[str, dict[str, dict]] = {}
    chunks = layout.chunks
    for e in entities:
        d = entry(e)
        n = _entry_bytes(e.id, d)
        if layout.tail_bytes and layout.tail_bytes + n > MAX_DOC_BYTES:
            layout.chunks += 1
            layout.tail_bytes = 0
        path = REGISTRY_DOC if layout.chunks == 1 else f"{REGISTRY_DOC}_{layout.chunks - 1}"
        by_doc.setdefault(path, {})[e.id] = d
        layout.tail_bytes += n
    writes = [Write(p, {"entities": part}, mask=[f"entities.{eid}" for eid in part]) for p, part in by_doc.items()]
    if layout.chunks != chunks:  # after the new chunk, so a reader never expects a missing doc
        writes.append(Write(REGISTRY_DOC, {"chunks": layout.chunks}, mask=["chunks"]))
    return writes


# ------------------------------------------------------------------ active entities


def needs_upkeep(d: dict) -> bool:
    """Entity docs whose windows / relative / peer fields can still change without new mentions."""
    from .pipeline import PEER_FIELDS  # local: pipeline imports this module

    return bool(
        d.get("recentDays")
        or d.get("mentions7d")
        or d.get("mentionsPrev7d")
        or d.get("communityRecentDays")
        or d.get("communityText7d")
        or d.get("recentTerms")
        or d.get("topics7d")
        or d.get("relative7d") is not None
        or any(d.get(k) is not None for k in PEER_FIELDS)
    )


def load_active_docs(fs, fields: list[str]) -> tuple[dict[str, dict], set[str] | None]:
    """Entity docs listed in meta/active (+1 read). Returns (docs, active ids or None if missing).

    Without meta/active (first run after the upgrade) all entity docs are read once."""
    doc = fs.get(ACTIVE_DOC)
    if doc is None:
        log.info("meta/active missing: reading all entity docs once")
        return {d.id: d.data for d in fs.query("entities", select=fields)}, None
    ids = sorted(doc.data.get("ids") or [])
    got = fs.batch_get([f"entities/{i}" for i in ids], mask=fields) if ids else {}
    return {p.rsplit("/", 1)[1]: d.data for p, d in got.items() if d is not None}, set(ids)


def ensure_docs(fs, entity_docs: dict[str, dict], ids: set[str], fields: list[str]) -> None:
    """Read the entity docs of `ids` that are not loaded yet (touched entities only)."""
    missing = sorted(i for i in ids if i and i not in entity_docs)
    if not missing:
        return
    got = fs.batch_get([f"entities/{i}" for i in missing], mask=fields)
    for p, d in got.items():
        if d is not None:
            entity_docs[p.rsplit("/", 1)[1]] = d.data
