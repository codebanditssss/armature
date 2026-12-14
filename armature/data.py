"""Train/validation-only ERASER inputs, exact source coordinates, and pilot freeze."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tarfile
from typing import Iterable
from urllib.request import urlopen


ARCHIVE_URL = "https://www.eraserbenchmark.com/zipped/evidence_inference.tar.gz"
ARCHIVE_SHA256 = "6b748f359d745df79f05e0ed4edf57c19279955126c3b603cb46dc23d36e0555"
LABELS = (
    "significantly decreased",
    "no significant difference",
    "significantly increased",
)
ALLOWED_SPLITS = ("train", "val")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_path(dataset_dir: str | Path, split: str) -> Path:
    if split not in ALLOWED_SPLITS:
        raise ValueError("Only official train and val splits are permitted")
    return Path(dataset_dir) / f"{split}.jsonl"


def _docid(value: str) -> str:
    if not isinstance(value, str) or not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("Document IDs must be plain filenames")
    return value


def _rows(dataset_dir: str | Path, split: str) -> list[dict]:
    with _split_path(dataset_dir, split).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = [row["annotation_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate annotation_id in official split")
    return rows


def _select(rows: list[dict], annotation_ids: Iterable[str] | None) -> list[dict]:
    if annotation_ids is None:
        return rows
    ids = tuple(annotation_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate requested annotation IDs")
    by_id = {row["annotation_id"]: row for row in rows}
    unknown = set(ids) - by_id.keys()
    if unknown:
        raise ValueError(f"Unknown annotation IDs: {sorted(unknown)}")
    return [by_id[annotation_id] for annotation_id in ids]


@dataclass(frozen=True)
class SourceDocument:
    docid: str
    text: str
    tokens: tuple[str, ...]
    token_char_spans: tuple[tuple[int, int], ...]
    sentence_token_spans: tuple[tuple[int, int], ...]
    sentence_char_spans: tuple[tuple[int, int], ...]

    @classmethod
    def from_text(cls, docid: str, text: str) -> SourceDocument:
        tokens, token_chars, sentence_tokens, sentence_chars = [], [], [], []
        offset = 0
        for line in re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", text):
            stripped = line.strip()
            if stripped:
                line_start = offset + len(line) - len(line.lstrip())
                start_token = len(tokens)
                for match in re.finditer(r"[^ ]+", stripped):
                    tokens.append(match.group())
                    token_chars.append((line_start + match.start(), line_start + match.end()))
                sentence_tokens.append((start_token, len(tokens)))
                sentence_chars.append((line_start, line_start + len(stripped)))
            offset += len(line)
        return cls(
            _docid(docid), text, tuple(tokens), tuple(token_chars),
            tuple(sentence_tokens), tuple(sentence_chars),
        )

    def token_span_chars(self, start_token: int, end_token: int) -> tuple[int, int]:
        if type(start_token) is not int or type(end_token) is not int:
            raise ValueError("Token offsets must be integers")
        if not 0 <= start_token < end_token <= len(self.tokens):
            raise ValueError("Token span is empty or out of bounds")
        return self.token_char_spans[start_token][0], self.token_char_spans[end_token - 1][1]

    def quote(self, start_token: int, end_token: int) -> str:
        start, end = self.token_span_chars(start_token, end_token)
        return self.text[start:end]

    def char_to_token_span(self, start: int, end: int, *, encompass: bool = False) -> tuple[int, int]:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(self.text):
            raise ValueError("Character span is empty or out of bounds")
        overlapping = [
            index for index, (left, right) in enumerate(self.token_char_spans)
            if left < end and right > start
        ]
        if not overlapping:
            raise ValueError("Character span contains no source token")
        token_span = (overlapping[0], overlapping[-1] + 1)
        if not encompass and self.token_span_chars(*token_span) != (start, end):
            raise ValueError("Character span does not align to exact token boundaries")
        return token_span

    def model_input(self) -> dict:
        return {
            "docid": self.docid,
            "text": self.text,
            "tokens": list(self.tokens),
            "token_char_spans": list(self.token_char_spans),
            "sentence_token_spans": list(self.sentence_token_spans),
            "sentence_char_spans": list(self.sentence_char_spans),
        }


@dataclass(frozen=True)
class ModelCase:
    annotation_id: str
    query: str
    documents: dict[str, SourceDocument]

    def model_input(self) -> dict:
        return {"query": self.query, "documents": [doc.model_input() for doc in self.documents.values()]}

    def extraction_input(self) -> dict:
        return {"documents": [doc.model_input() for doc in self.documents.values()]}


@dataclass(frozen=True)
class EvidenceSpan:
    docid: str
    start_token: int
    end_token: int
    start_sentence: int
    end_sentence: int
    text: str


@dataclass(frozen=True)
class GoldCase:
    annotation_id: str
    classification: str
    docids: tuple[str, ...]
    evidences: tuple[tuple[EvidenceSpan, ...], ...]


def load_split(
    dataset_dir: str | Path,
    split: str,
    annotation_ids: Iterable[str] | None = None,
) -> tuple[ModelCase, ...]:
    rows = _select(_rows(dataset_dir, split), annotation_ids)
    documents = {}
    cases = []
    for row in rows:
        ids = tuple(_docid(docid) for docid in row["docids"])
        if not ids:
            raise ValueError("Source docids are required; gold evidence cannot select documents")
        for docid in ids:
            if docid not in documents:
                text = (Path(dataset_dir) / "docs" / docid).read_bytes().decode("utf-8")
                documents[docid] = SourceDocument.from_text(docid, text)
        cases.append(ModelCase(
            row["annotation_id"], row["query"], {docid: documents[docid] for docid in ids},
        ))
    return tuple(cases)


def load_gold(
    dataset_dir: str | Path,
    split: str,
    annotation_ids: Iterable[str] | None = None,
) -> tuple[GoldCase, ...]:
    rows = _select(_rows(dataset_dir, split), annotation_ids)
    cases = []
    for row in rows:
        if row["classification"] not in LABELS:
            raise ValueError("Unknown gold classification")
        groups = tuple(tuple(EvidenceSpan(**span) for span in group) for group in row["evidences"])
        cases.append(GoldCase(row["annotation_id"], row["classification"], tuple(row["docids"]), groups))
    return tuple(cases)


def ensure_dataset(cache_dir: str | Path) -> Path:
    """Verify the publisher archive and materialize only train/val and their sources."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "evidence_inference.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".download")
        try:
            with urlopen(ARCHIVE_URL, timeout=120) as response, temporary.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
            if sha256_file(temporary) != ARCHIVE_SHA256:
                raise ValueError("Official archive SHA-256 mismatch")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256_file(archive) != ARCHIVE_SHA256:
        raise ValueError("Official archive SHA-256 mismatch")
    root = cache / "evidence_inference"
    root.mkdir(exist_ok=True)
    hashes = {}

    def materialize(tar, member, relative: str) -> bytes:
        if not member.isfile():
            raise ValueError("Expected an ordinary archive file")
        with tar.extractfile(member) as stream:
            content = stream.read()
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.read_bytes() != content:
            destination.write_bytes(content)
        hashes[relative] = hashlib.sha256(content).hexdigest()
        return content

    metadata_names = {
        f"evidence_inference/{relative}": relative
        for relative in ("train.jsonl", "val.jsonl", "LICENSE")
    }
    docids = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            relative = metadata_names.get(member.name)
            if relative is None:
                continue
            content = materialize(tar, member, relative)
            if relative.endswith(".jsonl"):
                for line in content.splitlines():
                    row = json.loads(line)
                    docids.update(_docid(docid) for docid in row["docids"])
    if not set(metadata_names.values()) <= hashes.keys():
        raise ValueError("Official archive lacks required train/val metadata or license")
    document_names = {f"evidence_inference/docs/{docid}": f"docs/{docid}" for docid in docids}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            relative = document_names.get(member.name)
            if relative is not None:
                materialize(tar, member, relative)
    if not set(document_names.values()) <= hashes.keys():
        raise ValueError("Official archive lacks train/val source documents")
    manifest = {
        "archive_url": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256,
        "materialized_splits": list(ALLOWED_SPLITS),
        "files_sha256": hashes,
    }
    (root / "download-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return root


def freeze_pilot(
    dataset_dir: str | Path,
    manifest_path: str | Path,
    limit: int = 12,
    *,
    split: str = "val",
) -> dict:
    """Create-once label-blind train/val selection; reject changed existing freezes."""
    if type(limit) is not int or not 1 <= limit <= 12:
        raise ValueError("Pilot limit must be between 1 and 12")
    rows = _rows(dataset_dir, split)
    rank = lambda annotation_id: hashlib.sha256(annotation_id.encode("utf-8")).hexdigest()
    ids = sorted((row["annotation_id"] for row in rows), key=lambda value: (rank(value), value))[:limit]
    manifest = {
        "schema_version": 1,
        "split": split,
        "selection": "ascending sha256(utf8(annotation_id)), then annotation_id",
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": sha256_file(_split_path(dataset_dir, split)),
        "population_size": len(rows),
        "limit": limit,
        "annotation_ids": ids,
        "annotation_id_hashes": {annotation_id: rank(annotation_id) for annotation_id in ids},
    }
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing pilot freeze differs; do not overwrite or reselect")
        return manifest
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
