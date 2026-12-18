"""Parameter sensitivity of the two-pool model — desensitized demo code.

Two sweeps around the demo defaults, for the step scenario:

* one-at-a-time (OAT): six parameters, five levels each;
* Latin hypercube: ``--n`` runs over the same six ranges.

Outputs ``sensitivity_oat.csv``, ``sensitivity_lhs.csv`` and a two-panel plot.

Run directly::

    python -m src.sensitivity --out output --n 200
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .two_pool_model import Params, simulate

SWEEPS = {
    "tauE": [0.9, 1.2, 1.5, 1.8, 2.1],
    "tauR": [4.5, 5.25, 6.0, 6.75, 7.5],
    "KR": [0.375, 0.4375, 0.5, 0.5625, 0.625],
    "kA": [2.6, 3.05, 3.5, 3.95, 4.4],
    "kB": [0.09, 0.105, 0.12, 0.135, 0.15],
    "Bmax": [9.0, 10.5, 12.0, 13.5, 15.0],
}

RANGES = {
    "tauE": (0.9, 2.1),
    "tauR": (4.5, 7.5),
    "KR": (0.375, 0.625),
    "kA": (2.6, 4.4),
    "kB": (0.09, 0.15),
    "Bmax": (9.0, 15.0),
}

COLS = ["A_peak", "t_A_peak_h", "A_retention", "B_end", "B_t50_h", "ratio_t50_tA"]


def run_case(p: Params):
    """Step scenario -> the six summary metrics."""
    t, _, sol = simulate("step", p, 96.0, 3000)
    A = np.clip(sol[:, 1], 0, None)
    B = np.clip(sol[:, 2], 0, None)
    ipk = int(np.argmax(A))
    Apeak = float(A[ipk])
    tA = float(t[ipk])
    Aret = float(A[-1] / Apeak) if Apeak > 0 else float("nan")
    Bend = float(B[-1])
    if Bend > 0:
        idx = np.where(B >= 0.5 * Bend)[0]
        t50 = float(t[idx[0]]) if len(idx) else float("nan")
    else:
        t50 = float("nan")
    ratio = float(t50 / tA) if tA > 0 and not math.isnan(t50) else float("nan")
    return Apeak, tA, Aret, Bend, t50, ratio


def one_at_a_time(base: Params):
    rows = []
    for name, values in SWEEPS.items():
        for v in values:
            met = run_case(replace(base, **{name: v}))
            rows.append([name, v] + list(met))
    return rows


def lhs(base: Params, n: int = 200, seed: int = 12345):
    rng = np.random.default_rng(seed)
    cols = {}
    for k, (lo, hi) in RANGES.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        cols[k] = lo + u * (hi - lo)
    rows = []
    for i in range(n):
        p = replace(base, **{k: float(cols[k][i]) for k in RANGES})
        met = run_case(p)
        rows.append([i + 1] + [cols[k][i] for k in RANGES] + list(met))
    return rows


def run_all(out: str | Path = "output", n: int = 200, seed: int = 12345):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = Params()

    oat = one_at_a_time(base)
    with open(out / "sensitivity_oat.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value"] + COLS)
        w.writerows(oat)

    lhs_rows = lhs(base, n=n, seed=seed)
    names = list(RANGES)
    with open(out / "sensitivity_lhs.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run"] + names + COLS)
        w.writerows(lhs_rows)

    _plot(lhs_rows, out / "sensitivity.png")
    return {"oat": oat, "lhs": lhs_rows}


def _plot(lhs_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.array([r[-6:] for r in lhs_rows], dtype=float)
    tA = arr[:, 1]
    t50 = arr[:, 4]
    ratio = arr[:, 5]
    ok = np.isfinite(tA) & np.isfinite(t50) & np.isfinite(ratio)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=200)
    ax = axes[0]
    sc = ax.scatter(tA[ok], t50[ok], c=ratio[ok], s=12, cmap="viridis", alpha=0.75, linewidths=0)
    ax.set_xlabel("A peak time (h)")
    ax.set_ylabel("B$_{t50}$ (h)")
    ax.set_title("a  Latin-hypercube runs", loc="left", fontsize=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("B$_{t50}$ / A peak", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    ax = axes[1]
    ax.hist(ratio[ok], bins=20, color="#4c78a8", edgecolor="white", alpha=0.9)
    ax.axvline(np.nanmedian(ratio[ok]), color="0.2", lw=1.0, ls=":",
               label="median %.1f" % np.nanmedian(ratio[ok]))
    ax.set_xlabel("B$_{t50}$ / A peak time")
    ax.set_ylabel("runs")
    ax.set_title("b  ratio distribution", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7.5)
    fig.suptitle("Parameter sensitivity of the two-pool model (demo parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args(argv)
    res = run_all(out=args.out, n=args.n, seed=args.seed)
    print("OAT rows:", len(res["oat"]), "| LHS runs:", len(res["lhs"]))


if __name__ == "__main__":
    main()
