import json
import os
from pathlib import Path

from selfgraph import HydraDBStore, SelfGraph


ROLE_CLOSURE = """
MATCH (f:Entity)-[fc:RELATES]->(c:Entity)-[cr:RELATES]->(r:Entity)
WHERE f.ns = $ns AND c.ns = $ns AND r.ns = $ns
AND fc.ns = $ns AND cr.ns = $ns
AND fc.etype = 'HAS_COMPARISON' AND cr.etype = $role
AND fc.is_current = true AND cr.is_current = true
AND r.sid = $seed
RETURN f.sid AS finding, c.sid AS comparison, r.sid AS role,
fc.sid AS comparison_edge, cr.sid AS role_edge
"""


class ClinicalGraph:
    def __init__(self, namespace, extractor):
        token = Path(os.environ.get("ARMATURE_DB_TOKEN_FILE", "runtime/client-token")).read_text().strip()
        self.namespace = namespace
        self.graph = SelfGraph(
            store=HydraDBStore(
                os.environ.get("ARMATURE_DB_URI", "bolt://127.0.0.1:17687"),
                auth=("neo4j", token),
                liveness_check_timeout=0,
            ),
            namespace=namespace, extractor=extractor,
        )
        self.extractor = extractor

    async def __aenter__(self):
        await self.graph.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.graph.__aexit__(*args)

    async def insert(self, docid, text):
        if "\r" in text or text.startswith("\ufeff"):
            raise ValueError("Source must already match SelfGraph LF/BOM normalization")
        result = await self.graph.insert.text(
            text, source_id=docid, metadata={"docid": docid},
        )
        return dict(
            source_version=result.source_version,
            entities=len(result.entities), relations=len(result.relations),
            warnings=[warning.model_dump(mode="json") for warning in result.warnings],
        )

    async def roles(self, records):
        result = []
        for record in records:
            for role, kind in (
                ("intervention", "HAS_INTERVENTION"),
                ("comparator", "HAS_COMPARATOR"),
                ("outcome", "HAS_OUTCOME"),
            ):
                from .contracts import digest
                rid = role + ":" + digest([record["id"], role])[:32]
                entity = await self.graph.entities.get(rid)
                if entity is None:
                    raise ValueError("Expected role was not persisted")
                result.append(dict(id=rid, kind=kind, text=entity.name, finding=record["id"]))
        return result

    async def close_roles(self, seeds):
        paths, ids = [], []
        for seed in seeds:
            result = await self.graph.run_cypher(
                ROLE_CLOSURE,
                {"ns": self.namespace, "role": seed["kind"], "seed": seed["id"]},
            )
            for row in result.rows:
                paths.append(row)
                if row["finding"] not in ids:
                    ids.append(row["finding"])
        records = []
        for fid in ids:
            entity = await self.graph.entities.get(fid)
            record = entity.properties["record"]
            if isinstance(record, str):
                record = json.loads(record)
            records.append(record)
        return records, paths
