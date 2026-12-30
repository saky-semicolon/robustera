import numpy as np
import pytest

from robustera.core.data import EvalData
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios import ScenarioSpec, StepSpec, apply_scenario


@pytest.fixture
def imgs():
    rng = np.random.default_rng(0)
    return EvalData.build(
        rng.integers(0, 256, size=(6, 16, 16, 3), dtype=np.uint8), np.arange(6) % 2
    )


def ap(d, op, params, seed=0):
    return apply_scenario(
        ScenarioSpec(steps=(StepSpec(operator=op, params=params),), seed=seed), d, None
    )


@pytest.mark.parametrize(
    ("op", "params"),
    [
        ("gaussian_blur", {"sigma": 1.5}),
        ("jpeg", {"quality": 10}),
        ("brightness", {"delta": 0.3}),
        ("contrast", {"reduction": 0.5}),
        ("occlusion", {"area": 0.25}),
        ("sensor_noise", {"sigma": 0.1, "shot": 0.5}),
        ("salt_pepper", {"rate": 0.1}),
        ("pixelate", {"factor": 4.0}),
    ],
)
def test_image_ops_change_images_and_keep_dtype(imgs, op, params):
    if op == "jpeg":
        pytest.importorskip("PIL", reason="jpeg needs the optional vision extra")
    out, ev = ap(imgs, op, params)
    assert out.X.images.dtype == np.uint8 and out.X.images.shape == imgs.X.images.shape
    assert ev[0]["realised_severity"] > 0
    assert not np.array_equal(out.X.images, imgs.X.images)


def test_identity_and_monotone_blur(imgs):
    out, _ev = ap(imgs, "gaussian_blur", {"sigma": 0.0})
    assert out is imgs
    s1 = ap(imgs, "gaussian_blur", {"sigma": 1.0})[1][0]["realised_severity"]
    s3 = ap(imgs, "gaussian_blur", {"sigma": 3.0})[1][0]["realised_severity"]
    assert s3 > s1


def test_occlusion_area(imgs):
    _out, ev = ap(imgs, "occlusion", {"area": 0.25})
    assert ev[0]["realised_severity"] == pytest.approx(0.25, abs=0.02)


def test_float_images_supported():
    d = EvalData.build(np.random.default_rng(1).random((3, 8, 8)).astype(np.float32), np.zeros(3))
    out, _ = ap(d, "brightness", {"delta": 0.5})
    assert out.X.images.dtype == np.float32 and out.X.images.max() <= 1.0


def test_image_op_on_tabular_rejected():
    d = EvalData.build(np.zeros((4, 3)), np.zeros(4))
    with pytest.raises(InvalidScenarioError, match="image"):
        ap(d, "gaussian_blur", {"sigma": 1.0})


def test_salt_pepper_identity_reproducibility_and_values(imgs):
    out0, ev0 = ap(imgs, "salt_pepper", {"rate": 0.0})
    assert out0 is imgs and ev0[0]["realised_severity"] == 0.0

    out1, ev1 = ap(imgs, "salt_pepper", {"rate": 0.2}, seed=42)
    out2, _ = ap(imgs, "salt_pepper", {"rate": 0.2}, seed=42)
    out3, _ = ap(imgs, "salt_pepper", {"rate": 0.2}, seed=7)
    assert np.array_equal(out1.X.images, out2.X.images)
    assert not np.array_equal(out1.X.images, out3.X.images)
    assert ev1[0]["realised_severity"] == pytest.approx(0.2, abs=0.05)

    changed = np.any(out1.X.images != imgs.X.images, axis=-1)
    assert np.all(np.isin(out1.X.images[changed], [0, 255]))

    # Common random numbers: larger rate nests the corrupted pixels of smaller rate.
    out_hi, _ = ap(imgs, "salt_pepper", {"rate": 0.4}, seed=42)
    assert np.array_equal(out_hi.X.images[changed], out1.X.images[changed])


def test_salt_pepper_float_grayscale_and_bounds():
    rng = np.random.default_rng(3)
    d = EvalData.build(rng.random((4, 16, 16)).astype(np.float32), np.zeros(4))
    out, ev = ap(d, "salt_pepper", {"rate": 0.2}, seed=1)
    assert out.X.images.dtype == np.float32 and out.X.images.shape == d.X.images.shape
    changed = out.X.images != d.X.images
    assert ev[0]["realised_severity"] > 0
    assert np.all(np.isin(out.X.images[changed], [0.0, 1.0]))

    with pytest.raises(InvalidScenarioError, match="outside"):
        ap(d, "salt_pepper", {"rate": 0.6})
