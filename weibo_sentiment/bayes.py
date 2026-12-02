import json
from collections import Counter
from math import isfinite, log

from .data import BINARY_LABELS, NEGATIVE, POSITIVE
from .text import words


class NaiveBayes:
    """Multinomial Naive Bayes with word counts and add-one smoothing."""

    def __init__(self, priors, likelihoods):
        self.priors = priors
        self.likelihoods = likelihoods

    @classmethod
    def train(cls, examples):
        class_counts = Counter()
        token_counts = {label: Counter() for label in BINARY_LABELS}
        for text, label in examples:
            if label not in token_counts:
                raise ValueError("朴素贝叶斯的训练样本只接受积极、消极两类")
            class_counts[label] += 1
            token_counts[label].update(words(text))

        if set(class_counts) != set(BINARY_LABELS):
            raise ValueError("训练数据必须同时包含积极和消极样本")
        vocabulary = set().union(*token_counts.values())
        if not vocabulary:
            raise ValueError("训练文本中没有可用词项")

        document_count = sum(class_counts.values())
        priors = {label: log(class_counts[label] / document_count) for label in BINARY_LABELS}
        likelihoods = {}
        for label, counts in token_counts.items():
            denominator = sum(counts.values()) + len(vocabulary)
            likelihoods[label] = {token: log((counts[token] + 1) / denominator) for token in vocabulary}
        return cls(priors, likelihoods)

    def predict(self, text):
        tokens = Counter(words(text))
        scores = {
            label: self.priors[label] + sum(count * weights.get(token, 0.0) for token, count in tokens.items())
            for label, weights in self.likelihoods.items()
        }
        return POSITIVE if scores[POSITIVE] > scores[NEGATIVE] else NEGATIVE

    def to_json(self):
        return json.dumps(
            {"version": 1, "log_priors": self.priors, "log_likelihoods": self.likelihoods},
            ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
        ) + "\n"

    @classmethod
    def load(cls, path):
        model = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(model, dict) and model.get("version") == 1:
            priors = model.get("log_priors")
            likelihoods = model.get("log_likelihoods")
            if (
                isinstance(priors, dict)
                and isinstance(likelihoods, dict)
                and set(priors) == set(likelihoods) == set(BINARY_LABELS)
                and all(isinstance(weights, dict) for weights in likelihoods.values())
                and all(isinstance(value, (int, float)) and isfinite(value)
                        for weights in (priors, *likelihoods.values()) for value in weights.values())
            ):
                return cls(priors, likelihoods)
        raise ValueError(f"{path} 不是可识别的朴素贝叶斯模型")
