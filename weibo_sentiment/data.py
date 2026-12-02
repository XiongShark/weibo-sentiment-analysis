from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


POSITIVE = "积极"
NEUTRAL = "中性"
NEGATIVE = "消极"
LABELS = (POSITIVE, NEUTRAL, NEGATIVE)
BINARY_LABELS = (POSITIVE, NEGATIVE)
LABEL_INPUTS = {"1": POSITIVE, "0": NEGATIVE, **{label: label for label in LABELS}}


@dataclass(frozen=True)
class Comment:
    id: str
    date: str
    text: str


@dataclass(frozen=True)
class Prediction:
    comment: Comment
    bayes: str
    lexicon: str


def read_rows(path: Path, columns: dict[str, tuple[str, ...]]):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError(f"{path} 的 CSV 表头有重名列")

        selected = {}
        for name, aliases in columns.items():
            source = next((alias for alias in aliases if alias in fields), None)
            if source is None and name != "id":
                raise ValueError(f"{path} 缺少列 {' 或 '.join(aliases)}")
            selected[name] = source

        for index, row in enumerate(reader, start=1):
            if None in row or None in row.values():
                raise ValueError(f"{path} 第 {reader.line_num} 行的列数与表头不符")
            values = {name: row[source].strip() if source else "" for name, source in selected.items()}
            if not values["text"]:
                raise ValueError(f"{path} 第 {reader.line_num} 行的评论内容为空")
            if "id" in values:
                values["id"] = values["id"] or str(index)
            yield reader.line_num, values


def read_labeled(path: Path):
    columns = {"text": ("text", "content", "评论内容"), "label": ("label",)}
    for line, values in read_rows(path, columns):
        label = LABEL_INPUTS.get(values["label"])
        if label is None:
            raise ValueError(f"{path} 第 {line} 行的 label 应为积极、中性、消极、1 或 0")
        yield values["text"], label


def parse_timestamp(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")


def read_comments(path: Path) -> list[Comment]:
    columns = {
        "id": ("id", "评论id"),
        "date": ("date", "发布时间"),
        "text": ("text", "content", "评论内容"),
    }
    comments = []
    for line, values in read_rows(path, columns):
        try:
            timestamp = parse_timestamp(values["date"])
        except ValueError:
            raise ValueError(f"{path} 第 {line} 行的日期无法识别。请使用 YYYY-MM-DD 或原版微博时间格式") from None
        comments.append(Comment(values["id"], timestamp.date().isoformat(), values["text"]))

    if not comments:
        raise ValueError(f"{path} 没有可分析的评论")
    return comments
