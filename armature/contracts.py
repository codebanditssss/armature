import hashlib
import json
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


LABELS = (
    "significantly increased",
    "significantly decreased",
    "no significant difference",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Occurrence(StrictModel):
    quote: str = Field(min_length=1)
    occurrence: int = Field(default=0, ge=0)


class NamedRole(StrictModel):
    name: str = Field(min_length=1)
    source: Occurrence


class Qualifier(StrictModel):
    kind: Literal["population", "timepoint", "dose", "analysis"]
    value: str = Field(min_length=1)
    source: Occurrence


class Finding(StrictModel):
    intervention: NamedRole
    comparator: NamedRole
    outcome: NamedRole
    reported_direction: Literal[
        "significantly increased",
        "significantly decreased",
        "no significant difference",
        "not established",
    ]
    source: Occurrence
    qualifiers: list[Qualifier] = Field(default_factory=list)


class FindingBatch(StrictModel):
    findings: list[Finding]


class Citation(StrictModel):
    docid: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)


class Answer(StrictModel):
    classification: Literal[
        "significantly increased",
        "significantly decreased",
        "no significant difference",
        "abstain",
    ]
    citations: list[Citation]
    rationale: str


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def resolve(text: str, occurrence: Occurrence) -> tuple[int, int]:
    cursor = -1
    for _ in range(occurrence.occurrence + 1):
        cursor = text.find(occurrence.quote, cursor + 1)
        if cursor < 0:
            raise ValueError("quote occurrence is absent from supplied source")
    return cursor, cursor + len(occurrence.quote)


def validate_citation(text: str, citation: Citation) -> bool:
    return (
        0 <= citation.start < citation.end <= len(text)
        and text[citation.start : citation.end] == citation.quote
    )


def ground_finding(text: str, docid: str, finding: Finding) -> dict:
    payload = finding.model_dump()
    warnings = []
    def align(occurrence, field):
        first = text.find(occurrence.quote)
        if (
            first >= 0 and text.find(occurrence.quote, first + 1) < 0
            and occurrence.occurrence != 0
        ):
            warnings.append({
                "field": field, "code": "unique_quote_ordinal_normalized",
                "supplied_occurrence": occurrence.occurrence, "resolved_occurrence": 0,
            })
            return first, first + len(occurrence.quote), 0
        start, end = resolve(text, occurrence)
        return start, end, occurrence.occurrence
    for name in ("intervention", "comparator", "outcome"):
        start, end, ordinal = align(getattr(finding, name).source, name)
        payload[name]["source"]["occurrence"] = ordinal
        payload[name]["citation"] = dict(
            docid=docid, start=start, end=end,
            quote=getattr(finding, name).source.quote,
        )
        payload[name]["name"] = unicodedata.normalize("NFC", payload[name]["name"].strip())
        if not payload[name]["name"]:
            raise ValueError("Role names cannot be blank")
    start, end, ordinal = align(finding.source, "finding")
    payload["source"]["occurrence"] = ordinal
    payload["citation"] = dict(
        docid=docid, start=start, end=end, quote=finding.source.quote
    )
    for index, (source, target) in enumerate(zip(finding.qualifiers, payload["qualifiers"], strict=True)):
        start, end, ordinal = align(source.source, f"qualifier:{index}")
        target["source"]["occurrence"] = ordinal
        target["citation"] = dict(
            docid=docid, start=start, end=end, quote=source.source.quote
        )
    payload["docid"] = docid
    payload["source_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    payload["id"] = "finding:" + digest(payload)[:32]
    if warnings:
        payload["alignment_warnings"] = warnings
    return payload
