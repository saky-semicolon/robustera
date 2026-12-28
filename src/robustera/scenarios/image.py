"""Image corruption operators (NumPy/SciPy; JPEG uses the optional Pillow extra).

Operators are modelled on the common-corruption families of Hendrycks & Dietterich (2019)
but parameterised continuously so that they can be searched. Images are processed as
float32 in [0, 1] and returned in the input pixel convention (uint8 or float).
"""

from __future__ import annotations

import io

import numpy as np
from scipy.ndimage import gaussian_filter

from robustera.core.data import EvalData, ImageArray
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios.base import Operator, OperatorResult, ParamSpec, register_operator


def _images(data: EvalData, op: str) -> ImageArray:
    if not isinstance(data.X, ImageArray):
        raise InvalidScenarioError(f"operator {op!r} requires image data")
    return data.X


def _wrap(data: EvalData, imgs: ImageArray) -> EvalData:
    return EvalData(X=imgs, y=data.y, groups=data.groups, clusters=data.clusters, name=data.name)


def _mean_abs_change(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


class _ImageOperator(Operator):
    modality = "image"

    def validate_schema(self, schema, data):  # type: ignore[no-untyped-def]
        _images(data, self.name)


@register_operator
class GaussianBlur(_ImageOperator):
    """Gaussian blur with standard deviation ``sigma`` pixels (spatial axes only)."""

    name = "gaussian_blur"
    cost_per_row = 0.2

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="sigma", low=0.0, high=5.0, identity=0.0)]

    def cost(self, values):  # type: ignore[no-untyped-def]
        # separable Gaussian filtering: kernel width (and cost) grows linearly with sigma
        return 0.0 if values["sigma"] <= 0 else self.cost_per_row * (1.0 + values["sigma"])

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        x = imgs.as_float()
        s = values["sigma"]
        if s <= 0:
            return data, OperatorResult(realised_severity=0.0)
        sig = (0, s, s) if x.ndim == 3 else (0, s, s, 0)
        y = gaussian_filter(x, sigma=sig, mode="reflect")
        return _wrap(data, imgs.from_float(y)), OperatorResult(
            realised_severity=_mean_abs_change(x, y)
        )


@register_operator
class JPEGCompression(_ImageOperator):
    """JPEG re-encoding at ``quality`` (1-100; lower is more severe). Requires Pillow."""

    name = "jpeg"
    cost_per_row = 1.0

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(name="quality", kind="int", low=1, high=100, identity=100, increasing=False)
        ]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        try:
            from PIL import Image
        except ImportError as e:  # pragma: no cover - pillow is in the dev extra
            raise InvalidScenarioError("jpeg requires `pip install robustera[vision]`") from e
        imgs = _images(data, self.name)
        q = int(values["quality"])
        if q >= 100:
            return data, OperatorResult(realised_severity=0.0)
        x8 = imgs.images if imgs.is_uint8 else np.rint(imgs.images * 255).astype(np.uint8)
        out = np.empty_like(x8)
        for i in range(len(x8)):
            buf = io.BytesIO()
            Image.fromarray(x8[i]).save(buf, format="JPEG", quality=q)
            buf.seek(0)
            out[i] = np.asarray(Image.open(buf).convert(Image.fromarray(x8[i]).mode))
        new = ImageArray(out) if imgs.is_uint8 else ImageArray(out.astype(np.float32) / 255.0)
        return _wrap(data, new), OperatorResult(
            realised_severity=_mean_abs_change(imgs.as_float(), new.as_float())
        )


@register_operator
class Brightness(_ImageOperator):
    """Additive brightness change ``delta`` in [-1, 1] (fraction of the dynamic range)."""

    name = "brightness"
    cost_per_row = 0.05

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="delta", low=-1.0, high=1.0, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        x = imgs.as_float()
        new = imgs.from_float(x + values["delta"])
        return _wrap(data, new), OperatorResult(
            realised_severity=_mean_abs_change(x, new.as_float())
        )


@register_operator
class Contrast(_ImageOperator):
    """Contrast reduction toward the per-image mean; ``reduction`` = 1 gives a flat image."""

    name = "contrast"
    cost_per_row = 0.05

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="reduction", low=0.0, high=1.0, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        x = imgs.as_float()
        axes = tuple(range(1, x.ndim))
        m = x.mean(axis=axes, keepdims=True)
        new = imgs.from_float(m + (1.0 - values["reduction"]) * (x - m))
        return _wrap(data, new), OperatorResult(
            realised_severity=_mean_abs_change(x, new.as_float())
        )


@register_operator
class Occlusion(_ImageOperator):
    """A square occluder covering ``area`` fraction of each image at a seeded position."""

    name = "occlusion"
    cost_per_row = 0.05

    class Config(Operator.Config):
        fill: float = 0.0

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="area", low=0.0, high=0.8, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        x = imgs.as_float()
        n, h, w = x.shape[:3]
        side = np.sqrt(values["area"])
        ph, pw = int(round(side * h)), int(round(side * w))
        u = rng.random((n, 2))  # positions drawn independently of the area (CRN)
        if ph == 0 or pw == 0:
            return data, OperatorResult(realised_severity=0.0)
        y = x.copy()
        for i in range(n):
            r0 = int(u[i, 0] * (h - ph + 1))
            c0 = int(u[i, 1] * (w - pw + 1))
            y[i, r0 : r0 + ph, c0 : c0 + pw] = self.config.fill
        return _wrap(data, imgs.from_float(y)), OperatorResult(realised_severity=ph * pw / (h * w))


@register_operator
class SensorNoise(_ImageOperator):
    """Sensor noise: Gaussian read noise ``sigma`` plus Poisson shot noise ``shot``
    (shot = 0 disables; larger values correspond to fewer photons)."""

    name = "sensor_noise"
    cost_per_row = 0.1

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(name="sigma", low=0.0, high=0.5, identity=0.0),
            ParamSpec(name="shot", low=0.0, high=1.0, identity=0.0),
        ]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        x = imgs.as_float()
        z = rng.standard_normal(x.shape).astype(np.float32)
        u = rng.random(x.shape).astype(np.float32)
        y = x.copy()
        if values["shot"] > 0:
            # photons per unit intensity: 1000 at shot -> 0, ~3 at shot = 1 (log scale)
            lam = float(
                np.exp(np.log(1000.0) * (1.0 - values["shot"]) + np.log(3.0) * values["shot"])
            )
            # Poisson via the normal approximation driven by the common uniform draw,
            # keeping the noise nested across severities.
            from scipy.special import ndtri

            eps = ndtri(np.clip(u, 1e-6, 1 - 1e-6)).astype(np.float32)
            y = (lam * y + np.sqrt(np.maximum(lam * y, 1e-6)) * eps) / lam
        y = y + values["sigma"] * z
        new = imgs.from_float(y)
        return _wrap(data, new), OperatorResult(
            realised_severity=_mean_abs_change(x, new.as_float())
        )


@register_operator
class SaltPepper(_ImageOperator):
    """Salt-and-pepper (impulse) noise setting ``rate`` fraction of pixels to 0 or 1."""

    name = "salt_pepper"
    cost_per_row = 0.05

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="rate", low=0.0, high=0.5, identity=0.0)]

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        imgs = _images(data, self.name)
        rate = values["rate"]
        if rate <= 0:
            return data, OperatorResult(realised_severity=0.0)
        x = imgs.as_float()
        u = rng.random(x.shape[:3])  # drawn independently of rate (CRN)
        half = 0.5 * rate
        pepper = u < half
        salt = u >= 1.0 - half
        x[pepper] = 0.0
        x[salt] = 1.0
        realised = float(np.mean(pepper | salt))
        return _wrap(data, imgs.from_float(x)), OperatorResult(realised_severity=realised)

@register_operator
class Pixelate(_ImageOperator):
    """Pixelate images by averaging squarre blocks of size ``round(factor)``."""

    name = "pixelate"
    cost_per_row = 0.05

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="factor", low=1.0, high=8.0, identity=1.0)]

    def apply(self,data, values, rng, schema):
        imgs= _images(data, self.name)
        block = int(round(values["factor"]))
        if block <= 1:
            return data, OperatorResult(realised_severity=0)

        x = imgs.as_float().copy()
        if x.ndim >= 3 and x.shape[-1] in (1, 3, 4):
            h, w = x.shape[-3], x.shape[-2]
            out = np.empty_like(x)
            for y0 in range(0, h, block):
                y1 = min(y0 + block, h)
                for x0 in range(0, w, block):
                    x1 = min(x0 + block, w)
                    out[..., y0:y1, x0:x1, :] = x[..., y0:y1, x0:x1, :].mean(
                        axis=(-3, -2), keepdims=True
                    )
        else:
            h, w = x.shape[-2], x.shape[-1]
            out = np.empty_like(x)
            for y0 in range(0, h, block):
                y1 = min(y0 + block, h)
                for x0 in range(0, w, block):
                    x1 = min(x0 + block, w)
                    out[..., y0:y1, x0:x1] = x[..., y0:y1, x0:x1].mean(
                        axis=(-2, -1), keepdims=True
                    )

        realised = float(block)
        return _wrap(data, imgs.from_float(out)), OperatorResult(realised_severity=realised)

