import numpy as np
import pytest

from robustera import EvalData, StressTest, TextArray, default_space, replay, wrap_model
from robustera.core.data import row_hashes, split_overlap, take_eval
from robustera.core.errors import InvalidRunSpecError, InvalidScenarioError
from robustera.scenarios import ScenarioSpec, StepSpec, apply_scenario
from robustera.scenarios.text import CharTypos

OPS = ["char_typos", "word_dropout"]


def data(texts):
    return EvalData.build(TextArray(texts), np.arange(len(texts)) % 2)


def ap(d, op, rate, seed=0):
    spec = ScenarioSpec(steps=(StepSpec(operator=op, params={"rate": rate}),), seed=seed)
    out, evidence = apply_scenario(spec, d, None)
    return out, evidence[0]["realised_severity"]


@pytest.fixture
def docs():
    rng = np.random.default_rng(0)
    vocabulary = ["train", "ticket", "late", "42", "refund,", "Platform", "a"]
    return data([" ".join(rng.choice(vocabulary, 30)) for _ in range(40)])


# ---------------------------------------------------------------- TextArray


def test_text_array_rows_and_model_input():
    source = ["one", "two", "three"]
    a = TextArray(source)
    source[0] = "changed"
    assert a.texts == ["one", "two", "three"]
    assert len(a) == a.n_rows == 3
    assert a.to_model_input(1, 3) == ["two", "three"]
    assert a.take(np.array([2, 0, 0])).texts == ["three", "one", "one"]
    b = a.copy()
    b.texts[0] = "changed"
    assert a.texts[0] == "one"


def test_text_array_accepts_arrays_and_gives_plain_strings():
    for texts in (np.array(["a", "b"]), np.array(["a", "b"], dtype=object), ("a", "b")):
        assert [type(t) for t in TextArray(texts).texts] == [str, str]
    with pytest.raises(InvalidRunSpecError, match="got one string"):
        TextArray("abc")
    with pytest.raises(InvalidRunSpecError, match="nan in row 1"):
        TextArray(["a", float("nan")])


def test_text_fingerprint_and_row_hashes():
    assert TextArray(["a", "b"]).fingerprint() == TextArray(["a", "b"]).fingerprint()
    different = [["a", "b"], ["b", "a"], ["ab"], ["ab", ""], ["", "ab"], ["\ud800"]]
    assert len({TextArray(t).fingerprint() for t in different}) == len(different)
    h = row_hashes(TextArray(["x", "y", "x"]))
    assert h[0] == h[2] != h[1]


def test_text_eval_data_resampling_and_overlap(docs):
    t = take_eval(docs, np.array([3, 3, 5]))
    assert t.X.texts == [docs.X.texts[i] for i in (3, 3, 5)] and t.y.tolist() == [1, 1, 1]
    assert split_overlap(docs, docs)["in_search"] == 1.0


def test_unwrapped_texts_are_rejected_with_a_hint():
    with pytest.raises(InvalidRunSpecError, match="TextArray"):
        EvalData.build(["a text", "another"], [0, 1])
    with pytest.raises(InvalidRunSpecError) as e:
        EvalData.build([1.0, 2.0], [0, 1])
    assert "TextArray" not in str(e.value)


# ---------------------------------------------------------------- operators


@pytest.mark.parametrize("op", OPS)
def test_text_ops_identity_purity_and_seed(docs, op):
    before = list(docs.X.texts)
    same, severity = ap(docs, op, 0.0)
    assert same is docs and severity == 0.0
    out, severity = ap(docs, op, 0.3)
    assert docs.X.texts == before
    assert severity == pytest.approx(0.3, abs=0.03)
    assert ap(docs, op, 0.3)[0].X.texts == out.X.texts
    assert ap(docs, op, 0.3, seed=1)[0].X.texts != out.X.texts
    assert out.y is docs.y


@pytest.mark.parametrize("op", OPS)
def test_text_ops_handle_empty_and_wordless_texts(op):
    d = data(["", "  \n", "12 %"])
    out, _ = ap(d, op, 0.5)
    assert out.X.texts[:2] == ["", "  \n"]


@pytest.mark.parametrize("op", OPS)
def test_text_ops_reject_other_data(op):
    with pytest.raises(InvalidScenarioError, match="TextArray"):
        ap(EvalData.build(np.zeros((4, 3)), np.zeros(4)), op, 0.1)
    with pytest.raises(InvalidScenarioError, match="tabular"):
        ap(data(["a", "b"]), "mcar", 0.1)


class FixedRng:
    """Picks the given positions and gives all of them the same edit."""

    def __init__(self, pick, kind, u=0.0):
        self.pick, self.kind, self.u, self.calls = pick, kind, u, 0

    def random(self, n):
        self.calls += 1
        if self.calls == 1:
            return np.array([0.0 if i in self.pick else 0.9 for i in range(n)])
        return np.full(n, self.u)

    def integers(self, low, high, n):
        return np.full(n, self.kind)


SWAP, DELETE, INSERT = 0, 1, 2


@pytest.mark.parametrize(
    ("kind", "picked", "expected"),
    [
        (SWAP, {0}, "bac d1 e"),
        (SWAP, {2}, "acb d1 e"),  # the last letter of a word trades with the one before
        (SWAP, {0, 2}, "cba d1 e"),
        (SWAP, {4}, "abc dc1 e"),  # no neighbour in the word, so a letter is inserted
        (DELETE, {1, 7}, "ac d1 "),
        (INSERT, {0, 7}, "acbc d1 ec"),
        (DELETE, {3, 5, 6}, "abc d1 e"),  # spaces and digits are never picked
    ],
)
def test_char_typos_edits(kind, picked, expected):
    # letters are a b c d e, and 0.5 picks the middle one for insertions
    out, _ = CharTypos().apply(data(["abc d1 e"]), {"rate": 0.1}, FixedRng(picked, kind, 0.5), None)
    assert out.X.texts == [expected]


def test_char_typos_are_nested_across_rates():
    # distinct letters and deletions only, so the missing letters show which were picked
    letters = [chr(c) for c in range(0x4E00, 0x4E00 + 500)]
    missing = []
    for rate in (0.1, 0.2, 0.4):
        rng = np.random.default_rng(3)
        rng = type(
            "Deletes", (), {"random": rng.random, "integers": lambda *a: np.full(a[-1], 1)}
        )()
        out, _ = CharTypos().apply(data(["".join(letters)]), {"rate": rate}, rng, None)
        missing.append(set(letters) - set(out.X.texts[0]))
    assert set() < missing[0] < missing[1] < missing[2]


def test_equal_texts_get_different_typos():
    out, _ = ap(data(["the same sentence twice"] * 2), "char_typos", 0.3)
    assert out.X.texts[0] != out.X.texts[1]


def test_char_typos_insert_letters_of_the_same_text():
    texts = ["हिन्दी भाषा अच्छी है " * 20, "only latin letters here " * 20]
    out, _ = ap(data(texts), "char_typos", 0.5)
    for before, after in zip(texts, out.X.texts):
        assert before != after and set(after) <= set(before)


def test_word_dropout_is_nested_and_keeps_order():
    numbered = data([" ".join(f"w{i}" for i in range(200))])
    previous = set(numbered.X.texts[0].split())
    for rate in (0.1, 0.3, 0.6, 1.0):
        out, severity = ap(numbered, "word_dropout", rate)
        words = out.X.texts[0].split()
        assert set(words) < previous
        assert words == sorted(words, key=lambda w: int(w[1:]))
        assert severity == pytest.approx(1 - len(words) / 200)
        previous = set(words)
    assert len(previous) == 1


def test_word_dropout_keeps_the_whitespace_between_words():
    out, _ = ap(data(["  a\n\nb\tc  "]), "word_dropout", 1.0)
    assert out.X.texts[0] in ("  a\n\n", "  b\t", "  c  ")


# ---------------------------------------------------------------- end to end


def test_text_classifier_end_to_end_with_replay(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(0)
    topics = (["train", "ticket", "platform", "delay"], ["oven", "recipe", "butter", "flour"])

    def split(n):
        y = np.arange(n) % 2
        return [" ".join(rng.choice([*topics[k], "the", "and", "was"], 6)) for k in y], y

    (X0, y0), (Xs, ys), (Xc, yc) = split(200), split(120), split(120)
    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(X0, y0)
    search, confirm = TextArray(Xs), TextArray(Xc)
    result = StressTest(model).run(
        search, ys, confirm=(confirm, yc), metric="accuracy", threshold=0.9, budget=30, n_boot=50
    )
    assert {s["operator"] for s in default_space(EvalData.build(search, ys), None)} == set(OPS)
    assert result.records[0].phase == "baseline"
    assert result.summary()["observed_failures"] > 0
    bundle = result.save(tmp_path / "bundle")
    sd, cd = EvalData.build(search, ys), EvalData.build(confirm, yc)
    assert replay(bundle, wrap_model(model), sd, cd).ok
    Xs[0] += "!"
    assert not replay(bundle, wrap_model(model), EvalData.build(TextArray(Xs), ys), cd).ok
