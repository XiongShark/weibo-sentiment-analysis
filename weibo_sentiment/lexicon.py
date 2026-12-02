import json
import re
from math import isclose, isfinite

from .data import NEGATIVE, NEUTRAL, POSITIVE


PUNCTUATION = "。！!？?，,；;、：:\n"
SENTENCE_END = set("。！!？?\n")
CLAUSE = re.compile(rf"([^{PUNCTUATION}]+)([{PUNCTUATION}]*)")
CONTRAST = {"但", "但是", "不过"}


class SentimentLexicon:
    """Score dictionary matches with negation and degree modifiers."""

    def __init__(self, positive, negative, degree, negation):
        groups = [set(positive), set(negative), set(degree), set(negation), CONTRAST]
        terms = set().union(*groups)
        if "" in terms or sum(map(len, groups)) != len(terms):
            raise ValueError("词典条目须非空，每个条目只能属于一类")
        self.polarity = {**dict.fromkeys(positive, 1), **dict.fromkeys(negative, -1)}
        self.degree = {term: float(weight) for term, weight in degree.items()}
        if any(not isfinite(weight) or weight <= 0 for weight in self.degree.values()):
            raise ValueError("程度词权重必须是有限正数")
        self.negation = set(negation)
        alternatives = sorted(terms, key=lambda term: (-len(term), term))
        self.pattern = re.compile("|".join(map(re.escape, alternatives)))

    @classmethod
    def load(cls, path):
        config = json.loads(path.read_text(encoding="utf-8"))
        return cls(config["positive"], config["negative"], config["degree"], config["negation"])

    def predict(self, text):
        score = 0.0
        contrast = 1
        for clause, punctuation in CLAUSE.findall(text):
            modifier = 1.0
            emphasis = 2 if punctuation.startswith(("！", "!")) else 1
            for match in self.pattern.finditer(clause):
                term = match.group()
                if term in self.polarity:
                    score += self.polarity[term] * modifier * contrast * emphasis
                    modifier = 1.0
                elif term in self.negation:
                    modifier *= -1
                elif term in self.degree:
                    modifier *= self.degree[term]
                else:
                    contrast = 5
                    modifier = 1.0
            if SENTENCE_END.intersection(punctuation):
                contrast = 1

        if isclose(score, 0.0, abs_tol=1e-9):
            return NEUTRAL
        return POSITIVE if score > 0 else NEGATIVE
