from __future__ import annotations

import re
from collections import Counter, defaultdict

from .bayes import NaiveBayes
from .case_data import CaseComment, stratified_split
from .data import BINARY_LABELS, LABELS
from .lexicon import SentimentLexicon
from .text import words


METHODS = {
    "logistic": "字符 TF-IDF + 逻辑回归",
    "lexicon": "情感词典",
    "bayes": "朴素贝叶斯",
}
TERM = re.compile(r"[\u3400-\u9fff]{2,8}")
STOPWORDS = set(
    "这个 那个 这样 那样 还是 就是 其实 可以 觉得 怎么 为什么 什么 还有 已经 真的 现在 "
    "不是 知道 不能 他们 我们 自己 你们 有没有 没有 因为 所以 然后 一下 这样一来 "
    "如果 一个 几个 大家 一样 这里 那里 哪个 一些 怎么办 真的 告诉 认为 需要 ".split()
)


def label_counts(labels):
    counts = Counter(labels)
    return {label: counts[label] for label in LABELS}


def evaluate_labels(expected, observed, labels):
    """Restrict the scored labels while retaining abstentions in observed columns."""
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        expected, observed, labels=list(labels), zero_division=0,
    )
    pairs = Counter(zip(expected, observed))
    predicted_labels = [label for label in LABELS if label in labels or label in observed]
    return {
        "total": len(expected),
        "agreement": sum(pairs[(label, label)] for label in labels) / len(expected),
        "macro_f1": float(f1.mean()),
        "scores": {
            label: {
                "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n),
            }
            for label, p, r, f, n in zip(labels, precision, recall, f1, support)
        },
        "predicted_labels": predicted_labels,
        "matrix": {
            actual: {predicted: pairs[(actual, predicted)] for predicted in predicted_labels}
            for actual in labels
        },
    }


def evaluate_methods(test, references, predictions):
    scopes = {
        "three_class": (test, LABELS, ("logistic", "lexicon")),
        "binary_subset": (
            [comment for comment in test if references[comment.key] in BINARY_LABELS],
            BINARY_LABELS, tuple(METHODS),
        ),
    }
    results = {}
    for scope, (comments, labels, methods) in scopes.items():
        expected = [references[comment.key] for comment in comments]
        results[scope] = {
            method: evaluate_labels(
                expected, [predictions[comment.key][method] for comment in comments], labels,
            )
            for method in methods
        }
    return results


def analyze(comments: list[CaseComment], sample: list[CaseComment], references, lexicon: SentimentLexicon):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train, test = stratified_split(sample, references)
    logistic = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    logistic.fit([comment.text for comment in train], [references[comment.key] for comment in train])
    bayes = NaiveBayes.train(
        (comment.text, references[comment.key])
        for comment in train if references[comment.key] in BINARY_LABELS
    )
    classifications = logistic.predict([comment.text for comment in comments])
    predictions = {
        comment.key: {
            "logistic": str(classification),
            "lexicon": lexicon.predict(comment.text),
            "bayes": bayes.predict(comment.text),
        }
        for comment, classification in zip(comments, classifications)
    }
    distributions = {
        method: label_counts(predictions[comment.key][method] for comment in comments)
        for method in METHODS
    }
    daily_predictions = defaultdict(list)
    for comment in comments:
        daily_predictions[comment.date.isoformat()].append(predictions[comment.key]["logistic"])
    daily = [
        {"date": day, "total": len(labels), "labels": label_counts(labels)}
        for day, labels in sorted(daily_predictions.items())
    ]
    aggregate = {
        "reference": {
            "sample": label_counts(references.values()),
            "train": label_counts(references[comment.key] for comment in train),
            "test": label_counts(references[comment.key] for comment in test),
        },
        "evaluation": evaluate_methods(test, references, predictions),
        "distributions": distributions,
        "daily": daily,
    }
    split = {comment.key: "train" for comment in train}
    split.update({comment.key: "test" for comment in test})
    return predictions, split, aggregate


def frequent_terms(comments: list[CaseComment], allowed: set[str] | None = None):
    frequency = Counter()
    documents = Counter()
    for comment in comments:
        terms = [
            token for token in words(comment.text)
            if TERM.fullmatch(token) and token not in STOPWORDS and (allowed is None or token in allowed)
        ]
        frequency.update(terms)
        documents.update(set(terms))
    return [
        {"term": term, "count": count, "documents": documents[term]}
        for term, count in sorted(frequency.items(), key=lambda item: (-item[1], item[0]))
        if documents[term] >= 2
    ][:120]
