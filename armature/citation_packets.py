import json
import math
from itertools import groupby
from typing import Literal

from pydantic import ConfigDict

from .contracts import Answer, Citation, StrictModel, digest
from .data import SourceDocument
from .provider import tokens


RANGE_FIELDS = frozenset({"docid", "start", "end", "quote"})


class SourceAnswer(StrictModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    classification: Literal[
        "significantly increased",
        "significantly decreased",
        "no significant difference",
        "abstain",
    ]
    source_ids: list[str]
    rationale: str


def prepare_packets(contexts: list[dict], documents: dict[str, SourceDocument], *, compact=False):
    if type(compact) is not bool:
        raise ValueError("compact must be a boolean")
    if not isinstance(contexts, list) or any(not isinstance(item, dict) for item in contexts):
        raise ValueError("Contexts must be a list of source-backed packets or records")
    if not isinstance(documents, dict):
        raise ValueError("Documents must map document IDs to SourceDocument objects")
    spans = {}
    boundaries = {}
    registered_ranges = 0

    def sentence_boundaries(docid):
        if docid in boundaries:
            return boundaries[docid]
        document = documents.get(docid)
        if (
            not isinstance(document, SourceDocument) or document.docid != docid
            or not isinstance(document.text, str)
        ):
            raise ValueError("Source range refers to an unknown or invalid document")
        if not isinstance(document.sentence_char_spans, (tuple, list)):
            raise ValueError("Invalid official sentence spans")
        points, previous = [], 0
        for span in document.sentence_char_spans:
            if not isinstance(span, (tuple, list)) or len(span) != 2:
                raise ValueError("Invalid official sentence spans")
            start, end = span
            if (
                type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(document.text) or start < previous
            ):
                raise ValueError("Invalid official sentence spans")
            points.extend((start, end))
            previous = end
        boundaries[docid] = points
        return points

    def register_range(value):
        nonlocal registered_ranges
        docid, start, end, quote = (value[key] for key in ("docid", "start", "end", "quote"))
        if not isinstance(docid, str) or type(start) is not int or type(end) is not int:
            raise ValueError("Source range requires a document ID and integer character offsets")
        points = sentence_boundaries(docid)
        text = documents[docid].text
        if (
            not isinstance(quote, str) or not 0 <= start < end <= len(text)
            or text[start:end] != quote
        ):
            raise ValueError("Source range does not match exact document characters")
        cuts = [start, *(point for point in points if start < point < end), end]
        references = []
        for left, right in zip(cuts, cuts[1:]):
            if left == right:
                continue
            citation = dict(docid=docid, start=left, end=right, quote=text[left:right])
            source_id = "s_" + digest(citation)[:12 if compact else 24]
            if source_id in spans and spans[source_id] != citation:
                raise ValueError("Source ID collision")
            spans[source_id] = citation
            if not compact or not citation["quote"].isspace():
                references.append(source_id)
        registered_ranges += 1
        return references

    def transform(value):
        if isinstance(value, dict):
            is_range = RANGE_FIELDS <= value.keys()
            if is_range:
                result = {"source_refs": register_range(value)}
            else:
                if {"start", "end", "quote"} & value.keys():
                    raise ValueError("Incomplete or ungrounded source range")
                result = {}
            for key, child in value.items():
                if not isinstance(key, str) or key in {"source_ref", "source_refs"}:
                    raise ValueError("Input contains invalid or already-resolved source references")
                if is_range and key in RANGE_FIELDS:
                    continue
                if key == "source" and isinstance(child, dict) and "quote" in child:
                    if RANGE_FIELDS <= child.keys():
                        result[key] = transform(child)
                        continue
                    anchor = value if is_range else value.get("citation", value.get("finding_citation"))
                    occurrence = child.get("occurrence", 0)
                    if (
                        set(child) - {"quote", "occurrence"} or not isinstance(anchor, dict)
                        or not RANGE_FIELDS <= anchor.keys() or child["quote"] != anchor["quote"]
                        or type(occurrence) is not int or occurrence < 0
                    ):
                        raise ValueError("Occurrence must match an exact sibling citation")
                    continue
                result[key] = transform(child)
            return result
        if isinstance(value, list):
            return [transform(child) for child in value]
        if value is None or type(value) in (str, int, bool):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        raise ValueError("Packet metadata must be finite JSON values")

    records = []
    for context in contexts:
        previous = registered_ranges
        record = transform(context)
        if registered_ranges == previous:
            raise ValueError("Every packet or record must contain an exact source range")
        if not compact or context.keys() != RANGE_FIELDS:
            records.append(record)
    ordered = sorted(spans.items(), key=lambda item: (
        item[1]["docid"], item[1]["start"], item[1]["end"], item[1]["quote"],
    ))
    catalog = {
        source_id: citation for source_id, citation in ordered
        if not compact or not citation["quote"].isspace()
    }
    sources = []
    if compact:
        for _, document_spans in groupby(ordered, key=lambda item: item[1]["docid"]):
            document_sources, leading = [], ""
            for source_id, citation in document_spans:
                text = citation["quote"]
                if text.isspace():
                    if document_sources:
                        document_sources[-1]["text"] += text
                    else:
                        leading += text
                else:
                    document_sources.append({"id": source_id, "text": leading + text})
                    leading = ""
            if leading:
                document_sources.append({"id": None, "text": leading})
            sources.extend(document_sources)
    else:
        sources = [{"id": source_id, "text": citation["quote"]}
                   for source_id, citation in ordered]
    return {
        "sources": sources,
        "records": records,
    }, catalog


def resolve_answer(answer: SourceAnswer, catalog: dict[str, dict]) -> Answer:
    if len(answer.source_ids) != len(set(answer.source_ids)):
        raise ValueError("Duplicate source IDs are not permitted")
    if any(source_id not in catalog for source_id in answer.source_ids):
        raise ValueError("Answer refers to an unknown source ID")
    if answer.classification != "abstain" and not answer.source_ids:
        raise ValueError("A non-abstaining answer requires a source citation")
    citations = []
    for source_id in answer.source_ids:
        citation = Citation.model_validate(catalog[source_id], strict=True)
        if citation.start >= citation.end or citation.end - citation.start != len(citation.quote):
            raise ValueError("Invalid source catalog coordinates")
        citations.append(citation)
    return Answer(
        classification=answer.classification, citations=citations, rationale=answer.rationale,
    )


def render_payload(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)


def payload_tokens(payload: dict) -> int:
    return tokens(render_payload(payload))
