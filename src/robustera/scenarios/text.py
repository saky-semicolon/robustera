"""Text corruption operators: typos and missing words.

Random numbers are drawn for every character or word before the rate is applied, so the
edits at a low rate are a subset of those at a higher one (common random numbers).

Labels are assumed to survive these edits. That is usually fair for topics and much less so
when a single word decides the label, such as "not" in a sentiment dataset.
"""

from __future__ import annotations

import re

import numpy as np

from robustera.core.data import EvalData, TextArray
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios.base import Operator, OperatorResult, ParamSpec, register_operator

_SWAP, _DELETE, _INSERT = range(3)
_WORD = re.compile(r"\S+\s*")


def _texts(data: EvalData, op: str) -> list[str]:
    if not isinstance(data.X, TextArray):
        raise InvalidScenarioError(
            f"operator {op!r} requires text data: wrap the texts in TextArray"
        )
    return data.X.texts


def _wrap(data: EvalData, texts: list[str]) -> EvalData:
    return EvalData(
        X=TextArray(texts),
        y=data.y,
        groups=data.groups,
        clusters=data.clusters,
        name=data.name,
    )


class _TextOperator(Operator):
    modality = "text"

    def validate_schema(self, schema, data):  # type: ignore[no-untyped-def]
        _texts(data, self.name)


def _edit_letters(
    text: str, letters: np.ndarray, picked: np.ndarray, kinds: np.ndarray, u: np.ndarray
) -> str:
    """Apply one edit to each picked position of ``text``."""
    # Every piece is sorted by its position. A swap moves a letter past its neighbour.
    pieces = [(float(i), c) for i, c in enumerate(text)]
    alphabet = np.flatnonzero(letters)
    for i in picked.tolist():
        kind = kinds[i]
        if kind == _DELETE:
            pieces[i] = (i, "")
        elif kind == _SWAP and i + 1 < len(text) and letters[i + 1]:
            pieces[i] = (i + 1.5, text[i])
        elif kind == _SWAP and i > 0 and letters[i - 1]:
            pieces[i] = (i - 1.5, text[i])
        else:  # an insertion, or a swap in a one-letter word
            extra = text[alphabet[int(u[i] * len(alphabet))]]
            pieces[i] = (i, text[i] + extra)
    return "".join(piece for _, piece in sorted(pieces, key=lambda p: p[0]))


@register_operator
class CharTypos(_TextOperator):
    """Typing errors in a ``rate`` fraction of the letters: swapped, deleted or inserted.

    Each picked letter trades places with a neighbour in its word, disappears, or is followed
    by another letter of the same text, with equal probability. Digits, spaces and
    punctuation are never picked.
    """

    name = "char_typos"
    cost_per_row = 0.1

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="rate", low=0.0, high=0.5, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        texts = _texts(data, self.name)
        rate = values["rate"]
        joined = "".join(texts)
        # drawn for every character, independently of rate (CRN)
        u_pick = rng.random(len(joined))
        kinds = rng.integers(0, 3, len(joined))
        u_extra = rng.random(len(joined))
        letters = np.fromiter(map(str.isalpha, joined), bool, len(joined))
        picked = letters & (u_pick < rate)
        if not picked.any():
            return data, OperatorResult(realised_severity=0.0)
        out = []
        start = 0
        for text in texts:
            part = slice(start, start + len(text))
            start += len(text)
            hit = np.flatnonzero(picked[part])
            out.append(
                _edit_letters(text, letters[part], hit, kinds[part], u_extra[part])
                if hit.size
                else text
            )
        return _wrap(data, out), OperatorResult(
            realised_severity=float(picked.sum() / letters.sum())
        )


@register_operator
class WordDropout(_TextOperator):
    """Remove a ``rate`` fraction of the words, but never the last one left in a text."""

    name = "word_dropout"

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="rate", low=0.0, high=1.0, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        texts = _texts(data, self.name)
        rate = values["rate"]
        out = []
        total = dropped = 0
        for text in texts:
            words = list(_WORD.finditer(text))
            u = rng.random(len(words))  # drawn independently of rate (CRN)
            total += len(words)
            drop = u < rate
            if drop.all() and len(words):
                drop[np.argmax(u)] = False  # the same word survives at every rate
            if not drop.any():
                out.append(text)
                continue
            dropped += int(drop.sum())
            kept = (w.group() for w, gone in zip(words, drop) if not gone)
            out.append(text[: words[0].start()] + "".join(kept))
        if not dropped:
            return data, OperatorResult(realised_severity=0.0)
        return _wrap(data, out), OperatorResult(realised_severity=dropped / total)
