from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta, timezone
from html import unescape
from pathlib import Path

from .data import LABELS, parse_timestamp


SHANGHAI = timezone(timedelta(hours=8))
SAMPLE_SEED = 42
URL = re.compile(r"https?://[^\s,，。！？；、<>]+", re.IGNORECASE)
MENTION = re.compile(r"@[^\s@,，。!?！？;；、:：<>]+")
TAG = re.compile(r"</?[A-Za-z][^<>]*>")


@dataclass(frozen=True)
class CaseMetadata:
    title: str
    source: str
    kind: str
    annotation_method: str
    collected_on: date | None = None
    access: str | None = None

    @classmethod
    def load(cls, path: Path) -> CaseMetadata:
        fields = json.loads(path.read_text(encoding="utf-8"))
        required = ("title", "source", "kind", "annotation_method")
        if not isinstance(fields, dict) or not all(
            isinstance(fields.get(key), str) and fields[key].strip() for key in required
        ):
            raise ValueError("案例元数据必须提供 " + "、".join(required))
        kind = fields["kind"]
        if kind not in ("historical", "recent", "demo"):
            raise ValueError("案例 kind 应为 historical、recent 或 demo")
        collected = date.fromisoformat(fields["collected_on"]) if fields.get("collected_on") else None
        access = fields.get("access")
        if kind == "recent" and (collected is None or access not in ("approved_api", "authorized_export")):
            raise ValueError("近期案例需注明 collected_on 和数据入口 approved_api 或 authorized_export")
        return cls(
            title=fields["title"], source=fields["source"], kind=kind,
            annotation_method=fields["annotation_method"],
            collected_on=collected, access=access,
        )


@dataclass(frozen=True)
class CaseComment:
    key: str
    date: date
    raw_text: str
    text: str
    post_id: str = ""


@dataclass(frozen=True)
class CaseDataset:
    comments: list[CaseComment]
    counts: dict[str, int]

    @property
    def post_count(self):
        return len({comment.post_id for comment in self.comments if comment.post_id})


def clean_text(raw_text: str) -> str:
    text = unicodedata.normalize("NFKC", unescape(raw_text))
    text = TAG.sub(" ", text)
    text = URL.sub(" ", text)
    return " ".join(MENTION.sub(" ", text).split())


def source_date(value: str) -> date:
    timestamp = parse_timestamp(value)
    if timestamp.tzinfo:
        timestamp = timestamp.astimezone(SHANGHAI)
    return timestamp.date()


def iter_case_rows(path: Path, aliases: dict[str, tuple[str, ...]]):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path} 的 CSV 表头有重名列")
        selected = {}
        for name, choices in aliases.items():
            source = next((choice for choice in choices if choice in fields), None)
            if source is None:
                raise ValueError(f"{path} 缺少列 {' 或 '.join(choices)}")
            selected[name] = source
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} 第 {reader.line_num} 行的列数与表头不符")
            yield {name: row[source].strip() for name, source in selected.items()}


def read_case(path: Path, metadata: CaseMetadata) -> CaseDataset:
    aliases = {"text": ("text", "评论内容", "content"), "date": ("date", "发布时间")}
    recent = metadata.kind == "recent"
    if recent:
        aliases.update(post_id=("post_id", "微博ID"), post_date=("post_date", "微博发布时间"))
        window_start = metadata.collected_on - timedelta(days=29)

    counts = dict.fromkeys(("input", "empty", "invalid_date", "out_of_window", "duplicate", "usable"), 0)
    comments = {}
    for row in iter_case_rows(path, aliases):
        counts["input"] += 1
        text = clean_text(row["text"])
        if not text:
            counts["empty"] += 1
            continue
        try:
            comment_date = source_date(row["date"])
            if recent:
                post_date = source_date(row["post_date"])
        except ValueError:
            counts["invalid_date"] += 1
            continue
        if recent and (not row["post_id"] or not window_start <= post_date <= comment_date <= metadata.collected_on):
            counts["out_of_window"] += 1
            continue

        normalized = "".join(text.split())
        key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if key in comments:
            counts["duplicate"] += 1
        else:
            comments[key] = CaseComment(key, comment_date, row["text"], text, row.get("post_id", ""))

    counts["usable"] = len(comments)
    dataset = CaseDataset(list(comments.values()), counts)
    minimum = 6 if metadata.kind == "demo" else 100
    if len(comments) < minimum:
        raise ValueError(f"清洗后有 {len(comments)} 条有效评论，案例需要至少 {minimum} 条")
    if recent and dataset.post_count < 3:
        raise ValueError(f"近期案例需要至少 3 条来源微博，目前有 {dataset.post_count} 条")
    return dataset


def reference_sample(comments: list[CaseComment], size: int) -> list[CaseComment]:
    if size < 6:
        raise ValueError("标注样本量至少为 6，每类需有训练和留出的样本")
    return random.Random(SAMPLE_SEED).sample(
        sorted(comments, key=lambda comment: comment.key), min(size, len(comments))
    )


def csv_text(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue()


def read_references(path: Path, sample: list[CaseComment]) -> dict[str, str]:
    expected = {comment.key for comment in sample}
    labels = {}
    for row in iter_case_rows(path, {"key": ("sample_key",), "label": ("label",)}):
        if row["key"] not in expected or row["key"] in labels:
            raise ValueError("标注 CSV 含未知或重复的 sample_key，请从同一个案例样本开始")
        if row["label"] not in LABELS:
            raise ValueError("每个样本的 label 须为积极、中性或消极")
        labels[row["key"]] = row["label"]
    if labels.keys() != expected:
        raise ValueError(f"已标注 {len(labels)} 条，固定样本应为 {len(expected)} 条")
    return labels


def stratified_split(sample: list[CaseComment], references: dict[str, str]):
    """Return deterministic within-label 70/30 splits of unique comments."""
    counts = Counter(references.values())
    if any(counts[label] < 2 for label in LABELS):
        raise ValueError("参考标签的每一类至少需要两条，才能留出独立评估样本")
    randomizer = random.Random(SAMPLE_SEED)
    train, test = [], []
    for label in LABELS:
        group = [comment for comment in sample if references[comment.key] == label]
        randomizer.shuffle(group)
        test_size = max(1, round(len(group) * 0.30))
        train.extend(group[test_size:])
        test.extend(group[:test_size])
    return train, test
