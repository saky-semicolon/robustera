"""Publication figures via Matplotlib (optional extra ``robustera[plot]``).

Used for PDF (and Matplotlib-SVG) export; HTML reports use the dependency-free SVG module.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from robustera.core.result import RunResult

SERIES = "#257de0"
CRITICAL = "#dc3c3d"
INK2 = "#666666"


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("PDF figures need `pip install robustera[plot]`") from e
    return plt


def save_figures(result: RunResult, path: Path) -> Path:
    """Write stress curves and (for >=2 dims) the atlas projection into one file.

    The format follows the suffix (``.pdf``, ``.svg``, ``.png``).
    """
    plt = _plt()
    curves = list(result.atlas.curves.values())
    dims = result.manifest["space"]["dimensions"]
    n_panels = len(curves) + (1 if len(dims) >= 2 else 0)
    n_panels = max(1, n_panels)
    cols = min(3, n_panels)
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    k = 0
    for c in curves:
        ax = axes[k // cols][k % cols]
        k += 1
        pts = [p for p in c["points"] if p[1] is not None]
        try:
            xs = np.array([float(p[0]) for p in pts])
            labels = None
        except (TypeError, ValueError):
            labels = [str(p[0]) for p in pts]
            xs = np.arange(len(pts), dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        o = np.argsort(xs)
        ax.plot(xs[o], ys[o], color=SERIES, lw=2, marker="o", ms=4)
        bad = (
            ys < c["threshold"] if c.get("direction", "higher") == "higher" else ys > c["threshold"]
        )
        ax.scatter(
            xs[bad], ys[bad], marker="x", color=CRITICAL, s=50, zorder=3, label="below threshold"
        )
        ax.axhline(c["threshold"], color=INK2, ls="--", lw=1.2, label="threshold")
        if labels:
            ax.set_xticks(xs, labels, rotation=30)
        ax.set_xlabel(c["dimension"])
        ax.set_ylabel(c["metric"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3, lw=0.5)
    if len(dims) >= 2:
        ax = axes[k // cols][k % cols]
        k += 1
        recs = [r for r in result.search_records() if r.margin is not None]
        U = np.array([r.u for r in recs]).reshape(-1, len(dims))
        g = np.array([r.margin for r in recs], dtype=float)
        grid = (result.atlas.predicted or {}).get("grid")
        if grid is not None and len(dims) == 2:
            G = np.asarray(grid["u"])
            mu = np.asarray(grid["mu"])
            kk = int(round(np.sqrt(len(G))))
            if kk * kk == len(G):
                vmax = float(np.quantile(np.abs(mu), 0.95)) or 1.0
                ax.imshow(
                    mu.reshape(kk, kk).T,
                    origin="lower",
                    extent=(0, 1, 0, 1),
                    cmap="RdBu",
                    vmin=-vmax,
                    vmax=vmax,
                    alpha=0.8,
                    aspect="auto",
                )
                ax.contour(
                    np.linspace(0, 1, kk),
                    np.linspace(0, 1, kk),
                    mu.reshape(kk, kk).T,
                    levels=[0],
                    colors="k",
                    linewidths=1.5,
                )
        if len(U):
            ax.scatter(U[g >= 0, 0], U[g >= 0, 1], c="k", s=14, label="pass")
            ax.scatter(U[g < 0, 0], U[g < 0, 1], marker="x", c=CRITICAL, s=40, label="fail")
        ax.set_xlabel(f"{dims[0]['name']} (normalised)")
        ax.set_ylabel(f"{dims[1]['name']} (normalised)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper right")
    for j in range(k, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Creator": "robustera"} if path.suffix == ".pdf" else None)
    plt.close(fig)
    return path
