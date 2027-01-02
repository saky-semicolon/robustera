"""Stress-test a text classifier with typos and missing words.

The messages are generated from short templates, so the example runs offline. The numbers
say nothing about real text.

    python examples/text_classifier.py
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from robustera import StressTest, TextArray

TOPICS = {
    "billing": ["invoice", "refund", "payment", "charged", "receipt", "subscription"],
    "delivery": ["parcel", "courier", "delivery", "tracking", "shipped", "address"],
}
TEMPLATES = [
    "Hello, I have a question about the {} and the {}.",
    "The {} is wrong, can someone check the {} today?",
    "My {} never arrived and nobody answers about the {}.",
]


def messages(n: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.choice(list(TOPICS), n)
    texts = [str(rng.choice(TEMPLATES)).format(*rng.choice(TOPICS[t], 2)) for t in y]
    return texts, y


X_train, y_train = messages(300, seed=0)
X_search, y_search = messages(300, seed=1)
X_holdout, y_holdout = messages(300, seed=2)

model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(X_train, y_train)

report = StressTest(
    model,
    scenarios=[
        {"operator": "char_typos", "params": {"rate": [0.0, 0.3]}},
        {"operator": "word_dropout", "params": {"rate": [0.0, 0.6]}},
    ],
).run(
    TextArray(X_search),  # one text per row
    y_search,
    confirm=(TextArray(X_holdout), y_holdout),
    metric="accuracy",
    threshold=0.90,
    # what the model must handle: a few typos and the odd missing word
    envelope={"char_typos.rate": [0.0, 0.05], "word_dropout.rate": [0.0, 0.1]},
    budget=60,
    seed=42,
)

print(report)
for line in report.reasons:
    print(" -", line)
if report.atlas.least_severe_failure:
    print("least severe observed failure:", report.atlas.least_severe_failure["description"])
report.save("text_classifier_run")  # replayable evidence bundle
print("wrote text_classifier_run/")
