"""Framework-neutral data containers and tabular schemas.

Robustera never mutates user data. Inputs (NumPy arrays or pandas DataFrames) are
converted into a :class:`Table`, a column-oriented copy that scenario operators
transform. :meth:`Table.to_model_input` restores the *original container type*
(including pandas dtypes and column order) so that pipelines that expect a
DataFrame keep working.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from robustera.core.errors import InvalidRunSpecError

FeatureKind = Literal["numeric", "categorical"]


def _is_dataframe(obj: Any) -> bool:
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "columns") and hasattr(obj, "dtypes")


def _is_missing_scalar(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(isinstance(v, float) and np.isnan(v))
    except TypeError:  # pragma: no cover - defensive
        return False


class FeatureSpec(BaseModel):
    """Declared properties of a single feature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: FeatureKind = "numeric"
    lower: float | None = None
    upper: float | None = None
    categories: tuple[Any, ...] | None = None
    scale: float | None = Field(
        default=None,
        gt=0,
        description="Reference standard deviation used by scale-relative operators "
        "(gaussian_noise, affine_shift). Inferred from the search split, so a scenario is "
        "the same absolute perturbation on every split.",
    )
    immutable: bool = Field(
        default=False, description="Operators must never modify this feature (e.g. an ID)."
    )

    @model_validator(mode="after")
    def _check(self) -> FeatureSpec:
        if self.kind == "numeric" and self.categories is not None:
            raise ValueError(f"numeric feature {self.name!r} cannot declare categories")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"feature {self.name!r}: lower > upper")
        return self


class TabularSchema(BaseModel):
    """An ordered collection of :class:`FeatureSpec`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    features: tuple[FeatureSpec, ...]

    @model_validator(mode="after")
    def _unique(self) -> TabularSchema:
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        return self

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def __getitem__(self, name: str) -> FeatureSpec:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return any(f.name == name for f in self.features)

    def numeric(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "numeric"]

    def categorical(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "categorical"]

    def mutable(self) -> list[str]:
        return [f.name for f in self.features if not f.immutable]

    @classmethod
    def infer(
        cls,
        table: Table,
        categorical: Iterable[str] | None = None,
        immutable: Iterable[str] | None = None,
        max_categories: int = 20,
    ) -> TabularSchema:
        """Infer a schema from data.

        Columns of object/str/bool/category dtype are categorical. Numeric columns are
        categorical only if listed in ``categorical``. Bounds of numeric features are the
        observed min/max (operators clip to these bounds so perturbed values stay
        physically plausible unless the user declares wider ones).
        """
        cat = set(categorical or ())
        imm = set(immutable or ())
        unknown = (cat | imm) - set(table.names)
        if unknown:
            raise InvalidRunSpecError(f"unknown feature names in schema hints: {sorted(unknown)}")
        feats = []
        for name in table.names:
            col = table[name]
            is_cat = name in cat or col.dtype == object or col.dtype.kind in "USb"
            if is_cat:
                vals = [v for v in col.tolist() if not _is_missing_scalar(v)]
                cats = tuple(sorted(set(vals), key=lambda v: (str(type(v)), str(v))))
                feats.append(
                    FeatureSpec(
                        name=name, kind="categorical", categories=cats, immutable=name in imm
                    )
                )
            else:
                x = col.astype(float)
                finite = x[np.isfinite(x)]
                lo = float(finite.min()) if finite.size else None
                hi = float(finite.max()) if finite.size else None
                sd = float(np.std(finite)) if finite.size > 1 else 0.0
                feats.append(
                    FeatureSpec(
                        name=name,
                        kind="numeric",
                        lower=lo,
                        upper=hi,
                        # constant on the search split: a fixed unit scale, so every split
                        # gets the same absolute noise
                        scale=sd if np.isfinite(sd) and sd > 0 else 1.0,
                        immutable=name in imm,
                    )
                )
        del max_categories  # reserved: high-cardinality detection is a documented future option
        return cls(features=tuple(feats))


@dataclass
class Table:
    """Column-oriented, copy-on-write view of tabular model input."""

    columns: dict[str, np.ndarray]
    input_kind: Literal["numpy", "pandas"] = "numpy"
    pandas_dtypes: dict[str, Any] | None = None
    numpy_dtype: Any = None
    index: Any = None
    _names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self._names:
            self._names = list(self.columns)
        lengths = {len(v) for v in self.columns.values()}
        if len(lengths) > 1:
            raise InvalidRunSpecError("all columns must have the same length")

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_input(cls, X: Any, feature_names: Sequence[str] | None = None) -> Table:
        """Create a table from a 2-D NumPy array, a DataFrame or a mapping of columns."""
        if isinstance(X, Table):
            return X.copy()
        if _is_dataframe(X):
            names = [str(c) for c in X.columns]
            if len(set(names)) != len(names):
                raise InvalidRunSpecError("DataFrame column names must be unique")
            cols = {}
            for orig, name in zip(X.columns, names):
                s = X[orig]
                if str(s.dtype) == "category":
                    cols[name] = np.asarray(s.astype(object).to_numpy(), dtype=object)
                elif s.dtype.kind in "biuf":
                    cols[name] = s.to_numpy(dtype=float, na_value=np.nan)
                else:
                    cols[name] = np.asarray(s.to_numpy(dtype=object), dtype=object)
            return cls(
                columns=cols,
                input_kind="pandas",
                pandas_dtypes={n: X[o].dtype for o, n in zip(X.columns, names)},
                index=None,
                _names=names,
            )
        if isinstance(X, Mapping):
            cols = {str(k): np.asarray(v) for k, v in X.items()}
            return cls(
                columns={
                    k: (v.astype(float) if v.dtype.kind in "biuf" else v) for k, v in cols.items()
                }
            )
        arr = np.asarray(X)
        if arr.ndim != 2:
            hint = ""
            if arr.ndim == 1 and arr.size and all(isinstance(v, str) for v in arr.tolist()):
                hint = "; wrap texts in robustera.TextArray"
            raise InvalidRunSpecError(f"tabular input must be 2-D, got shape {arr.shape}{hint}")
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"x{i}" for i in range(arr.shape[1])]
        )
        if len(names) != arr.shape[1]:
            raise InvalidRunSpecError("feature_names length does not match number of columns")
        if arr.dtype.kind in "biuf":
            cols = {n: arr[:, i].astype(float) for i, n in enumerate(names)}
        else:
            cols = {n: arr[:, i].astype(object) for i, n in enumerate(names)}
        return cls(columns=cols, input_kind="numpy", numpy_dtype=arr.dtype, _names=names)

    # ------------------------------------------------------------------ access
    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def n_rows(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def copy(self) -> Table:
        return Table(
            columns={k: v.copy() for k, v in self.columns.items()},
            input_kind=self.input_kind,
            pandas_dtypes=self.pandas_dtypes,
            numpy_dtype=self.numpy_dtype,
            index=self.index,
            _names=list(self._names),
        )

    def take(self, idx: np.ndarray) -> Table:
        return Table(
            columns={k: v[idx] for k, v in self.columns.items()},
            input_kind=self.input_kind,
            pandas_dtypes=self.pandas_dtypes,
            numpy_dtype=self.numpy_dtype,
            _names=list(self._names),
        )

    def with_columns(self, updates: Mapping[str, np.ndarray]) -> Table:
        """Return a new table sharing unchanged columns (copy-on-write)."""
        cols = dict(self.columns)
        for k, v in updates.items():
            if k not in cols:
                raise KeyError(k)
            if len(v) != self.n_rows:
                raise ValueError("column length mismatch")
            cols[k] = v
        return Table(
            columns=cols,
            input_kind=self.input_kind,
            pandas_dtypes=self.pandas_dtypes,
            numpy_dtype=self.numpy_dtype,
            _names=list(self._names),
        )

    def missing_mask(self) -> np.ndarray:
        """Boolean matrix (n_rows, n_features) of missing entries."""
        out = np.zeros((self.n_rows, len(self._names)), dtype=bool)
        for j, n in enumerate(self._names):
            col = self.columns[n]
            if col.dtype.kind == "f":
                out[:, j] = np.isnan(col)
            else:
                out[:, j] = np.fromiter((_is_missing_scalar(v) for v in col), bool, len(col))
        return out

    # ------------------------------------------------------------------ export
    def to_model_input(self, start: int | None = None, stop: int | None = None) -> Any:
        """Rebuild the original container type for rows ``[start:stop]``."""
        sl = slice(start, stop)
        if self.input_kind == "pandas":
            import pandas as pd  # optional dependency, present because input was a DataFrame

            data = {}
            for n in self._names:
                col = self.columns[n][sl]
                dt = (self.pandas_dtypes or {}).get(n)
                s = pd.Series(col, name=n)
                if dt is not None:
                    if str(dt) == "category":
                        s = pd.Series(pd.Categorical(col, categories=dt.categories), name=n)
                    elif dt.kind in "iub" and np.isnan(np.asarray(col, dtype=float)).any():
                        s = pd.Series(col.astype(float), name=n)
                    else:
                        with contextlib.suppress(TypeError, ValueError):
                            s = s.astype(dt)
                data[n] = s
            return pd.DataFrame(data, columns=self._names)
        if all(self.columns[n].dtype.kind == "f" for n in self._names):
            return np.column_stack([self.columns[n][sl] for n in self._names]).astype(float)
        return np.column_stack([self.columns[n][sl].astype(object) for n in self._names])

    def fingerprint(self) -> str:
        """SHA-256 over names, kinds and values; identical for equal content."""
        h = hashlib.sha256()
        for n in self._names:
            col = self.columns[n]
            h.update(n.encode())
            if col.dtype.kind == "f":
                h.update(b"f")
                h.update(np.ascontiguousarray(col, dtype="<f8").tobytes())
            else:
                h.update(b"o")
                for v in col.tolist():
                    h.update(b"\x00NA" if _is_missing_scalar(v) else repr(v).encode())
                    h.update(b"\x1f")
        return h.hexdigest()


def hash_array(a: np.ndarray | None) -> str | None:
    """Stable SHA-256 of a 1-D label/group array."""
    if a is None:
        return None
    arr = np.asarray(a)
    h = hashlib.sha256()
    if arr.dtype.kind in "biuf":
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    else:
        for v in arr.tolist():
            h.update(repr(v).encode())
            h.update(b"\x1f")
    return h.hexdigest()


@dataclass
class ImageArray:
    """A batch of images, shape ``(N, H, W)`` or ``(N, H, W, C)``.

    Pixel values are either ``uint8`` in ``[0, 255]`` or floating point in ``[0, 1]``; the
    convention is detected once and preserved by every image operator.
    """

    images: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.images)
        if arr.ndim not in (3, 4):
            raise InvalidRunSpecError(f"images must be (N,H,W[,C]), got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32, copy=False)
            if arr.size and (np.nanmin(arr) < -1e-6 or np.nanmax(arr) > 1 + 1e-6):
                raise InvalidRunSpecError("float images must be scaled to [0, 1]")
        self.images = arr

    @property
    def n_rows(self) -> int:
        return int(self.images.shape[0])

    def __len__(self) -> int:
        return self.n_rows

    @property
    def is_uint8(self) -> bool:
        return self.images.dtype == np.uint8

    def as_float(self) -> np.ndarray:
        """Images as float32 in [0, 1]."""
        if self.is_uint8:
            return self.images.astype(np.float32) / 255.0
        return self.images.astype(np.float32, copy=True)

    def from_float(self, x: np.ndarray) -> ImageArray:
        """Wrap float [0,1] images back into this batch's pixel convention."""
        x = np.clip(x, 0.0, 1.0)
        if self.is_uint8:
            return ImageArray(np.rint(x * 255.0).astype(np.uint8))
        return ImageArray(x.astype(np.float32))

    def copy(self) -> ImageArray:
        return ImageArray(self.images.copy())

    def take(self, idx: np.ndarray) -> ImageArray:
        return ImageArray(self.images[idx])

    def to_model_input(self, start: int | None = None, stop: int | None = None) -> np.ndarray:
        return self.images[start:stop]

    def fingerprint(self) -> str:
        h = hashlib.sha256(str(self.images.shape).encode() + str(self.images.dtype).encode())
        h.update(np.ascontiguousarray(self.images).tobytes())
        return h.hexdigest()


@dataclass
class TextArray:
    """A batch of texts, one string per row.

    Accepts any sequence of strings, such as a list, a NumPy array or a pandas Series. Models
    receive a list of strings, which scikit-learn text pipelines accept.
    """

    texts: list[str]

    def __post_init__(self) -> None:
        if isinstance(self.texts, str):
            raise InvalidRunSpecError("texts must be a sequence of strings, got one string")
        texts = list(self.texts)
        for i, t in enumerate(texts):
            if not isinstance(t, str):
                raise InvalidRunSpecError(f"texts must be strings, got {t!r} in row {i}")
        self.texts = [str(t) for t in texts]  # NumPy strings become plain ones

    @property
    def n_rows(self) -> int:
        return len(self.texts)

    def __len__(self) -> int:
        return self.n_rows

    def copy(self) -> TextArray:
        return TextArray(self.texts)

    def take(self, idx: np.ndarray) -> TextArray:
        return TextArray([self.texts[i] for i in np.asarray(idx).tolist()])

    def to_model_input(self, start: int | None = None, stop: int | None = None) -> list[str]:
        return self.texts[start:stop]

    def fingerprint(self) -> str:
        h = hashlib.sha256(b"text")
        for t in self.texts:
            raw = _encode(t)
            h.update(len(raw).to_bytes(8, "little"))  # so that ["ab"] differs from ["a", "b"]
            h.update(raw)
        return h.hexdigest()


def _encode(text: str) -> bytes:
    # surrogatepass: scraped text may contain lone surrogates, which plain UTF-8 rejects
    return text.encode("utf-8", "surrogatepass")


ModelInput = Table | ImageArray | TextArray


@dataclass
class EvalData:
    """Labelled (or unlabelled) evaluation data plus optional grouping metadata.

    Parameters
    ----------
    X:
        Model input as a :class:`Table`, :class:`ImageArray` or :class:`TextArray`.
    y:
        Labels; ``None`` for unlabelled runs (diagnostics only, no accuracy-type metrics).
    groups:
        Mapping of group-variable name to a 1-D array of group labels (for worst-subgroup
        metrics and subgroup reweighting).
    clusters:
        Optional cluster ids for the cluster bootstrap (e.g. patient id).
    name:
        Human-readable split name (``"search"``, ``"confirm"``...).
    """

    X: ModelInput
    y: np.ndarray | None = None
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    clusters: np.ndarray | None = None
    name: str = "data"

    def __post_init__(self) -> None:
        n = self.X.n_rows
        if n == 0:
            raise InvalidRunSpecError(f"{self.name}: evaluation data is empty")
        if self.y is not None:
            self.y = np.asarray(self.y)
            if self.y.ndim != 1 or len(self.y) != n:
                raise InvalidRunSpecError(
                    f"{self.name}: y must be 1-D with {n} entries, got shape {self.y.shape}"
                )
        for g, arr in list(self.groups.items()):
            arr = np.asarray(arr)
            if arr.shape != (n,):
                raise InvalidRunSpecError(f"{self.name}: group {g!r} must have {n} entries")
            self.groups[g] = arr
        if self.clusters is not None:
            self.clusters = np.asarray(self.clusters)
            if self.clusters.shape != (n,):
                raise InvalidRunSpecError(f"{self.name}: clusters must have {n} entries")

    @property
    def n_rows(self) -> int:
        return self.X.n_rows

    @property
    def labelled(self) -> bool:
        return self.y is not None

    def fingerprint(self) -> str:
        h = hashlib.sha256(self.X.fingerprint().encode())
        h.update(str(hash_array(self.y)).encode())
        for g in sorted(self.groups):
            h.update(g.encode())
            h.update(str(hash_array(self.groups[g])).encode())
        h.update(str(hash_array(self.clusters)).encode())
        return h.hexdigest()

    @classmethod
    def build(
        cls,
        X: Any,
        y: Any = None,
        *,
        groups: Mapping[str, Any] | Sequence[str] | None = None,
        clusters: Any = None,
        feature_names: Sequence[str] | None = None,
        name: str = "data",
    ) -> EvalData:
        """Build from user inputs. ``groups`` may name columns of ``X`` (tabular only).

        3-D/4-D arrays are treated as images and a :class:`TextArray` as texts; everything
        else as a table.
        """
        table: ModelInput
        if isinstance(X, (ImageArray, TextArray)):
            table = X
        elif (
            not _is_dataframe(X)
            and not isinstance(X, (Mapping, Table))
            and np.asarray(X).ndim in (3, 4)
        ):
            table = ImageArray(np.asarray(X))
        else:
            table = Table.from_input(X, feature_names=feature_names)
        g: dict[str, np.ndarray] = {}
        if groups is not None:
            if isinstance(groups, str):  # a single column name, not a sequence of chars
                groups = [groups]
            if isinstance(groups, Mapping):
                for k, v in groups.items():
                    g[str(k)] = np.asarray(v)
            else:
                for col in groups:
                    if not isinstance(table, Table) or col not in table.names:
                        raise InvalidRunSpecError(f"group column {col!r} not in X")
                    g[col] = table[col].copy()
        yy = None if y is None else np.asarray(y)
        return cls(X=table, y=yy, groups=g, clusters=clusters, name=name)


def row_hashes(X: ModelInput) -> np.ndarray:
    """Per-row content hashes (8-byte digests), used to measure split overlap."""
    if isinstance(X, ImageArray):
        flat = np.ascontiguousarray(X.images.reshape(len(X.images), -1))
        return np.array([hashlib.blake2b(r.tobytes(), digest_size=8).hexdigest() for r in flat])
    if isinstance(X, TextArray):
        return np.array([hashlib.blake2b(_encode(t), digest_size=8).hexdigest() for t in X.texts])
    n = X.n_rows
    hs = [hashlib.blake2b(digest_size=8) for _ in range(n)]
    for name in X.names:
        col = X.columns[name]
        if col.dtype.kind == "f":
            raw = np.ascontiguousarray(col, dtype="<f8").view(np.uint8).reshape(n, 8)
            for i in range(n):
                hs[i].update(raw[i].tobytes())
        else:
            for i, v in enumerate(col.tolist()):
                hs[i].update(b"\x00NA" if _is_missing_scalar(v) else repr(v).encode())
    return np.array([h.hexdigest() for h in hs])


def _row_label_hashes(d: EvalData) -> np.ndarray:
    h = row_hashes(d.X)
    if d.y is None:
        return h
    return np.array([a + "|" + repr(b) for a, b in zip(h.tolist(), np.asarray(d.y).tolist())])


def split_overlap(search: EvalData, confirm: EvalData, seed: int = 0) -> dict[str, Any]:
    """Cross-split duplicate rate of (features, label) rows, against the rate expected by
    chance.

    Rows are compared on feature values *and* label. The reference set is a random half
    ``A`` of the search split. ``observed`` is the fraction of confirmation rows that occur
    in ``A``; ``expected`` is the fraction of the *other* half of the search split that
    occurs in ``A``, i.e. the duplicate rate of independent draws from the same data. Data
    with few distinct rows (categorical, binarised) has a high ``expected`` and is not
    flagged. A leaked row lands in ``A`` with probability 1/2, so the estimated fraction of
    leaked confirmation rows is ``leak = 2 · (observed − expected)`` (clipped to [0, 1]).
    ``in_search`` is the plain fraction of confirmation rows found anywhere in search."""
    hs, hc = _row_label_hashes(search), _row_label_hashes(confirm)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(hs))
    a, b = perm[: len(hs) // 2], perm[len(hs) // 2 :]
    ref = set(hs[a].tolist())
    observed = float(np.mean([h in ref for h in hc.tolist()])) if len(hc) else 0.0
    expected = float(np.mean([h in ref for h in hs[b].tolist()])) if len(b) else 0.0
    full = set(hs.tolist())
    # SE of the leak estimate under "no leakage" (both rates equal to ``expected``)
    se0 = 2 * float(np.sqrt(expected * (1 - expected) * (1 / max(len(hc), 1) + 1 / max(len(b), 1))))
    return {
        "method": "row (features+label) hash vs within-search duplicate rate",
        "in_search": float(np.mean([h in full for h in hc.tolist()])) if len(hc) else 0.0,
        "observed": observed,
        "expected": expected,
        "leak": float(np.clip(2 * (observed - expected), 0.0, 1.0)),
        "leak_se_null": se0,
    }


def take_eval(data: EvalData, idx: np.ndarray, name: str | None = None) -> EvalData:
    """Row subset/resample of :class:`EvalData` (labels, groups and clusters follow)."""
    idx = np.asarray(idx, dtype=np.int64)
    return EvalData(
        X=data.X.take(idx),
        y=None if data.y is None else data.y[idx],
        groups={k: v[idx] for k, v in data.groups.items()},
        clusters=None if data.clusters is None else data.clusters[idx],
        name=name or data.name,
    )
