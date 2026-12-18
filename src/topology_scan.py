"""Response-shape scan of a reduced E-A-R circuit — desensitized demo code.

Circuit: enzyme E, fast pool A, delayed repressor R, driven by a step input.

Part a  scan feedback strength (KR) x delay (tauR) at fixed Hill coefficient
        and classify the shape of A(t):
            0  sustained   A_end / A_peak >= 0.60
            1  adapting    0.20 <= ratio < 0.60
            2  transient   ratio < 0.20
            3  multi-peak  two or more peaks
Part b  dose-response of the peak of A for Hill coefficient n = 1 and n = 4.
Part c  three representative time courses at n = 3.

The constants below are arbitrary demo defaults.

Run directly::

    python -m src.topology_scan --out output
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import odeint
from scipy.signal import find_peaks


@dataclass(frozen=True)
class CircuitParams:
    """Demo constants of the reduced circuit."""

    KS: float = 0.55
    tauE: float = 1.3
    kA: float = 3.6
    dA: float = 0.9
    Amax: float = 9.0
    Kfb: float = 1.8


Y0 = (0.05, 0.05, 0.0)

TAU_R_GRID = [2.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0]
KR_GRID = [0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.90, 1.40]

CLASS_NAMES = {0: "sustained", 1: "adapting", 2: "transient", 3: "multi-peak"}


def rhs(y, t, n, KR, tauR, c: CircuitParams):
    E, A, R = [max(0.0, v) for v in y]
    act = 1.0 ** n / (c.KS ** n + 1.0 ** n)
    dE = (act - E) / c.tauE
    dA = c.kA * E * (1.0 - A / c.Amax) / (1.0 + (A / c.Kfb) ** 2) / (1.0 + (R / KR) ** 2) - c.dA * A
    dR = (act - R) / tauR
    return [dE, dA, dR]


def simulate(n, KR, tauR=8.0, tend=96.0, npts=4000, c: CircuitParams | None = None):
    c = c or CircuitParams()
    t = np.linspace(0.0, tend, npts)
    sol = odeint(rhs, Y0, t, args=(n, KR, tauR, c), rtol=1e-7, atol=1e-9, hmax=0.05)
    return t, np.clip(sol, 0.0, None)


def classify(A):
    """Return (class id, number of peaks, A_end / A_peak)."""
    A = np.asarray(A)
    if A.max() <= 1e-9:
        return 0, 0, 0.0
    pk, _ = find_peaks(A, prominence=0.04 * A.max())
    ratio = float(A[-1] / A.max())
    if len(pk) >= 2:
        cls = 3
    elif ratio < 0.20:
        cls = 2
    elif ratio < 0.60:
        cls = 1
    else:
        cls = 0
    return cls, len(pk), ratio


def dose_response(n, KR=0.4, tauR=8.0, tend=48.0, c: CircuitParams | None = None):
    """Peak of A as a function of input strength S."""
    c = c or CircuitParams()
    S = np.linspace(0.0, 2.0, 41)
    peaks = []
    for s in S:
        act = s ** n / (c.KS ** n + s ** n) if s > 0 else 0.0

        def f(y, t):
            E, A, R = [max(0.0, v) for v in y]
            dE = (act - E) / c.tauE
            dA = c.kA * E * (1.0 - A / c.Amax) / (1.0 + (A / c.Kfb) ** 2) / (1.0 + (R / KR) ** 2) - c.dA * A
            dR = (act - R) / tauR
            return [dE, dA, dR]

        t = np.linspace(0.0, tend, 1200)
        sol = odeint(f, Y0, t, rtol=1e-6, atol=1e-8, hmax=0.1)
        peaks.append(max(0.0, sol[:, 1].max()))
    peaks = np.array(peaks)
    if peaks.max() > 0:
        peaks = peaks / peaks.max()
    return S, peaks


def run_all(out: str | Path = "output", c: CircuitParams | None = None):
    c = c or CircuitParams()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_fixed = 3.0
    grid = np.zeros((len(TAU_R_GRID), len(KR_GRID)))
    rows = []
    for i, tauR in enumerate(TAU_R_GRID):
        for j, KR in enumerate(KR_GRID):
            t, sol = simulate(n_fixed, KR, tauR, c=c)
            cls, npk, ratio = classify(sol[:, 1])
            grid[i, j] = cls
            rows.append([n_fixed, KR, tauR, npk, round(ratio, 4), cls])

    with open(out / "topology_scan.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n_Hill", "KR_repression", "tauR_delay_h", "n_peaks",
                    "A_end_over_peak", "class_id", "class_name"])
        for r in rows:
            w.writerow(r + [CLASS_NAMES[int(r[5])]])

    S, p1 = dose_response(1.0, c=c)
    _, p4 = dose_response(4.0, c=c)
    with open(out / "topology_dose_response.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["S", "peak_n1", "peak_n4"])
        for i in range(len(S)):
            w.writerow([round(float(S[i]), 3), round(float(p1[i]), 5), round(float(p4[i]), 5)])

    _plot(grid, S, p1, p4, c, out / "topology_scan.png")
    return grid


def _plot(grid, S, p1, p4, c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(["#4292C6", "#FDBB84", "#D94801", "#7A0177"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7))

    ax = axes[0]
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                   extent=[-0.5, len(KR_GRID) - 0.5, -0.5, len(TAU_R_GRID) - 0.5])
    marks = {0: "S", 1: "A", 2: "T", 3: "M"}
    for i in range(len(TAU_R_GRID)):
        for j in range(len(KR_GRID)):
            ax.text(j, i, marks[int(grid[i, j])], ha="center", va="center", fontsize=10,
                    color="white" if grid[i, j] in (2, 3) else "#222222")
    ax.set_xticks(range(len(KR_GRID)))
    ax.set_xticklabels([str(k) for k in KR_GRID], fontsize=8.5)
    ax.set_yticks(range(len(TAU_R_GRID)))
    ax.set_yticklabels([str(k) for k in TAU_R_GRID], fontsize=8.5)
    ax.set_xlabel("KR (smaller = stronger repression)")
    ax.set_ylabel("tauR (delay, h)")
    ax.set_title("a  response-shape map of one circuit", fontsize=11.5)
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], pad=0.02)
    cb.ax.set_yticklabels(["sustained", "adapting", "transient", "multi-peak"], fontsize=8)

    ax = axes[1]
    ax.plot(S, p1, color="#4292C6", lw=2.4, label="n = 1 (graded)")
    ax.plot(S, p4, color="#D94801", lw=2.4, label="n = 4 (switch-like)")
    ax.axhline(0.5, color="#999999", ls=":", lw=1.0)
    ax.set_xlabel("input strength S (normalised)")
    ax.set_ylabel("peak of A (normalised)")
    ax.set_title("b  dose-response for two Hill coefficients", fontsize=11.5)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(alpha=0.25, ls=":")

    ax = axes[2]
    cases = [(1.40, 8.0, "#4292C6"), (0.40, 8.0, "#FDBB84"), (0.15, 8.0, "#D94801")]
    for KR, tauR, color in cases:
        t, sol = simulate(3.0, KR, tauR, tend=72.0, c=c)
        A = sol[:, 1] / max(sol[:, 1].max(), 1e-9)
        ax.plot(t, A, color=color, lw=2.4, label="KR = %.2f" % KR)
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("A / A_max")
    ax.set_title("c  three representative time courses (n = 3)", fontsize=11.5)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle("Response-shape scan of a reduced circuit (demo parameters)", fontsize=12.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    args = ap.parse_args(argv)
    grid = run_all(out=args.out)
    print(grid.astype(int))


if __name__ == "__main__":
    main()
