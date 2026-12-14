import json
from copy import deepcopy

import pytest

from armature.retrieval import RerankResult, rerank


def test_reranker_maps_short_labels_to_original_objects_without_changing_sources():
    candidates = [
        {"id": f"2194675:{index * 10000}:{index * 10000 + 4999}", "text": f"source {index}",
         "docid": "2194675", "start": index * 10000, "end": index * 10000 + 4999}
        for index in range(5)
    ]
    original = deepcopy(candidates)

    class Provider:
        def json(self, model, system, user, schema, stage):
            assert model == "fixture" and schema is RerankResult and stage == "reranking"
            payload = json.loads(user)
            assert payload["query"] == "intervention | comparator | outcome"
            assert payload["required_ids"] == ["p0", "p1", "p2"]
            assert "exactly 3 IDs" in system
            for index, candidate in enumerate(payload["candidates"]):
                assert candidate == {**original[index], "id": f"p{index}"}
            return RerankResult(ordered_ids=["p2", "p0", "p1"])

    result = rerank(Provider(), "intervention | comparator | outcome", candidates,
                    {"rerank_candidates": 3, "rerank_model": "fixture"})
    assert [id(item) for item in result] == [
        id(candidates[index]) for index in [2, 0, 1, 3, 4]
    ]
    assert candidates == original


@pytest.mark.parametrize("ids", [["p0"], ["p0", "unknown"], ["p0", "p0"], ["p0", "p1", "p2"]])
def test_short_labels_do_not_weaken_complete_unique_candidate_contract(ids):
    class Provider:
        def json(self, *args):
            return RerankResult(ordered_ids=ids)

    with pytest.raises(ValueError, match="incomplete or unknown"):
        rerank(Provider(), "query", [{"id": "long:a", "text": "a"}, {"id": "long:b", "text": "b"}],
               {"rerank_candidates": 2, "rerank_model": "fixture"})
