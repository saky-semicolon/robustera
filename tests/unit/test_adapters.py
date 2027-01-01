import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC

from robustera.adapters import CallableAdapter, SklearnAdapter, wrap_model
from robustera.core.data import Table
from robustera.core.errors import AdapterError


def _xy(n=60):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    return X, (X[:, 0] > 0).astype(int)


def test_sklearn_adapter_basic():
    X, y = _xy()
    a = SklearnAdapter(LogisticRegression().fit(X, y), batch_size=7)
    assert a.capabilities.task == "classification" and a.capabilities.predict_proba
    p = a.run(Table.from_input(X))
    assert p.proba.shape == (60, 2) and p.n == 60 and p.throughput > 0
    np.testing.assert_array_equal(p.y_pred, a.estimator.predict(X))
    assert len(a.fingerprint()) == 64


def test_unfitted_and_non_models_rejected():
    with pytest.raises(AdapterError, match="not fitted"):
        SklearnAdapter(LogisticRegression())
    with pytest.raises(AdapterError):
        wrap_model(42)
    with pytest.raises(AdapterError, match="task"):
        wrap_model(lambda X: X)


def test_regression_adapter():
    X, _ = _xy()
    y = X @ np.array([1.0, 2.0, 3.0])
    a = wrap_model(LinearRegression().fit(X, y))
    assert a.capabilities.task == "regression" and a.classes_ is None
    np.testing.assert_allclose(a.run(Table.from_input(X)).y_pred, y, atol=1e-8)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_label_mode_predict_for_svc():
    X, y = _xy(80)
    svc = SVC(probability=True, random_state=0).fit(X, y)
    a = SklearnAdapter(svc, label_mode="predict")
    np.testing.assert_array_equal(a.run(Table.from_input(X)).y_pred, svc.predict(X))


def test_callable_adapter_contract_violations():
    X, _ = _xy(10)
    t = Table.from_input(X)
    with pytest.raises(AdapterError, match="explicit classes"):
        CallableAdapter(lambda X: np.zeros(len(X)), task="classification")
    bad_shape = CallableAdapter(lambda X: np.zeros(3), task="classification", classes=[0, 1])
    with pytest.raises(AdapterError, match="shape"):
        bad_shape.run(t)
    bad_label = CallableAdapter(lambda X: np.full(len(X), 7), task="classification", classes=[0, 1])
    with pytest.raises(AdapterError, match="not in classes_"):
        bad_label.run(t)
    bad_proba = CallableAdapter(
        None,
        predict_proba_fn=lambda X: np.full((len(X), 2), 0.7),
        task="classification",
        classes=[0, 1],
    )
    with pytest.raises(AdapterError, match="sum to 1"):
        bad_proba.run(t)
    nan_reg = CallableAdapter(lambda X: np.full(len(X), np.nan), task="regression")
    with pytest.raises(AdapterError, match="NaN"):
        nan_reg.run(t)
    with pytest.raises(AdapterError):
        CallableAdapter(task="classification", classes=[0, 1])
    with pytest.raises(AdapterError, match="unique"):
        CallableAdapter(lambda X: X, task="classification", classes=[0, 0])


def test_callable_proba_only_and_1d_binary_proba():
    X, _ = _xy(10)
    a = CallableAdapter(
        None,
        predict_proba_fn=lambda X: 1 / (1 + np.exp(-X[:, 0])),
        task="classification",
        classes=["neg", "pos"],
    )
    p = a.run(Table.from_input(X))
    assert p.proba.shape == (10, 2) and set(p.y_pred) <= {"neg", "pos"}
    assert a.predict(X).shape == (10,)


def test_wrap_existing_adapter_is_identity():
    X, y = _xy()
    a = wrap_model(LogisticRegression().fit(X, y))
    assert wrap_model(a) is a


@pytest.mark.torch
def test_torch_adapter():
    torch = pytest.importorskip("torch")
    from robustera.adapters.torch import TorchAdapter

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 3))
    a = wrap_model(net, task="classification", classes=[0, 1, 2], batch_size=4)
    assert isinstance(a, TorchAdapter)
    from robustera.core.data import ImageArray

    imgs = ImageArray(np.random.default_rng(0).integers(0, 255, (10, 4, 4, 3), dtype=np.uint8))
    p = a.run(imgs)
    assert p.proba.shape == (10, 3)
    np.testing.assert_allclose(p.proba.sum(1), 1, atol=1e-5)
    assert len(a.fingerprint()) == 64
    with pytest.raises(AdapterError):
        TorchAdapter(net, classes=None)
    with pytest.raises(AdapterError):
        TorchAdapter(object(), classes=[0])


@pytest.mark.torch
@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_torch_auto_device(monkeypatch, cuda, mps, expected):
    torch = pytest.importorskip("torch")
    from robustera.adapters.torch import TorchAdapter

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    # Identity has no parameters or buffers, so moving it needs no accelerator.
    net = torch.nn.Identity()
    assert TorchAdapter(net, task="regression").capabilities.device == "cpu"
    adapter = TorchAdapter(net, task="regression", device="auto")
    assert adapter.device == torch.device(expected)
    assert adapter.capabilities.device == expected


@pytest.mark.torch
def test_torch_unavailable_mps(monkeypatch):
    torch = pytest.importorskip("torch")
    from robustera.adapters.torch import TorchAdapter

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(AdapterError, match="MPS is not available"):
        TorchAdapter(torch.nn.Identity(), task="regression", device="mps")
