"""Two-pool adaptive response model — desensitized demo code.

Five dimensionless state variables describe one stressed system:

    E   enzyme level
    A   fast, adaptive pool
    B   slow, cumulative reservoir
    Pp  precursor supply
    R   delayed repressor

The external input S(t) takes one of four shapes: a sustained step, a short
pulse, a linear ramp, or a train of repeated pulses.

All parameter values in ``Params`` are arbitrary demo defaults.  They are not
the configuration behind any reported result.

Run directly::

    python -m src.two_pool_model --out output
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import odeint


@dataclass(frozen=True)
class Params:
    """Demo parameter set (dimensionless, arbitrary)."""

    n: float = 2.2      # Hill coefficient of the input -> enzyme step
    KS: float = 0.6     # input half-saturation
    m: float = 1.2      # feedback Hill coefficient
    KI: float = 1.2     # feedback half-saturation
    tauE: float = 1.2   # enzyme turnover time
    kA: float = 3.5     # maximal production rate of A
    dA: float = 0.9     # first-order loss of A
    Amax: float = 8.0   # ceiling of A
    kB: float = 0.12    # production rate constant of B
    Bmax: float = 12.0  # ceiling of B
    pP: float = 2.2     # Hill coefficient of precursor supply
    KP: float = 0.6     # precursor half-saturation
    tauP: float = 2.5   # precursor relaxation time
    Kfb: float = 1.5    # saturation constant of the A -> E feedback
    tauR: float = 6.0   # delay of the repressor
    KR: float = 0.5     # repression threshold


Y0 = (0.05, 0.05, 0.0, 0.05, 0.0)

#: scenario name -> end time (h)
SCENARIOS = {"step": 96.0, "pulse": 96.0, "ramp": 96.0, "repeated": 72.0}

TITLES = {
    "step": "sustained step",
    "pulse": "short pulse (2 h)",
    "ramp": "linear ramp (12 h)",
    "repeated": "repeated pulse (2 h / 12 h)",
}


def signal(t: float, kind: str) -> float:
    """External input S(t) for the four scenario shapes."""
    if kind == "step":
        return 1.0
    if kind == "pulse":
        return 1.0 if t < 2.0 else 0.0
    if kind == "ramp":
        return min(t / 12.0, 1.0)
    if kind == "repeated":
        return 1.0 if (t % 12.0) < 2.0 else 0.0
    raise ValueError("unknown scenario: %r" % (kind,))


def rhs(y, t, p: Params, kind: str):
    """Right-hand side of the five-state ODE system."""
    E, A, B, Pp, R = [max(0.0, v) for v in y]
    S = signal(t, kind)
    act = (S ** p.n) / (p.KS ** p.n + S ** p.n) if S > 0 else 0.0
    fb = 1.0 / (1.0 + (A / p.KI) ** p.m)
    dE = (act * fb - E) / p.tauE
    adapt = 1.0 / (1.0 + (R / p.KR) ** 2)
    dA = p.kA * E * (1.0 - A / p.Amax) / (1.0 + (A / p.Kfb) ** 2) * adapt - p.dA * A
    dB = p.kB * E * Pp * (1.0 - B / p.Bmax)
    dP = (S ** p.pP / (p.KP ** p.pP + S ** p.pP) - Pp) / p.tauP if S > 0 else -Pp / p.tauP
    dR = (act - R) / p.tauR
    return [dE, dA, dB, dP, dR]


def simulate(kind: str, params: Params | None = None, tend: float | None = None,
             npts: int = 4000):
    """Integrate one scenario.  Returns ``(t, S, solution)``."""
    params = params or Params()
    if tend is None:
        tend = SCENARIOS.get(kind, 96.0)
    t = np.linspace(0.0, tend, npts)
    sol = odeint(rhs, Y0, t, args=(params, kind), rtol=1e-7, atol=1e-9, hmax=0.05)
    sol = np.clip(sol, 0.0, None)
    S = np.array([signal(tt, kind) for tt in t])
    return t, S, sol


def metrics(t, sol) -> dict:
    """Summary numbers for one simulated scenario."""
    A = sol[:, 1]
    B = sol[:, 2]
    ipk = int(np.argmax(A))
    peak = float(A[ipk])
    return {
        "A_peak": peak,
        "t_peak": float(t[ipk]),
        "A_end": float(A[-1]),
        "A_retention": float(A[-1] / peak) if peak > 0 else float("nan"),
        "B_end": float(B[-1]),
    }


def run_all(params: Params | None = None, out: str | Path = "output"):
    """Run the four scenarios, write CSVs and a four-panel figure."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = {k: simulate(k, params) for k in SCENARIOS}
    rows = []
    for kind in SCENARIOS:
        m = metrics(res[kind][0], res[kind][2])
        m["scenario"] = kind
        rows.append(m)

    with open(out / "two_pool_metrics.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario", "A_peak", "t_peak", "A_end",
                                           "A_retention", "B_end"])
        w.writeheader()
        w.writerows(rows)

    with open(out / "two_pool_timeseries.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "t_h", "S", "E", "A_pool", "B_reservoir", "P_precursor", "R_repressor"])
        for kind, (t, S, sol) in res.items():
            for i in range(0, len(t), 4):
                w.writerow([kind, round(float(t[i]), 3), round(float(S[i]), 3)] +
                           [round(float(v), 5) for v in sol[i]])

    _plot(res, out / "two_pool_response.png")
    return rows


def _plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
    order = list(SCENARIOS)
    amax = max(res[k][2][:, 1].max() for k in order)
    bmax = max(res[k][2][:, 2].max() for k in order)
    rmax = max(res[k][2][:, 4].max() for k in order)
    for ax, kind in zip(axes.ravel(), order):
        t, S, sol = res[kind]
        A, B, R = sol[:, 1], sol[:, 2], sol[:, 4]
        on = S > 0.01
        ax.fill_between(t, 0, 1.05, where=on, color="#BDBDBD", alpha=0.22, linewidth=0)
        ax.plot(t, A / max(amax, 1e-9), color="#D94801", lw=2.4, label="fast pool A")
        ax.plot(t, B / max(bmax, 1e-9), color="#2171B5", lw=2.4, ls="--", label="slow reservoir B")
        ax.plot(t, R / max(rmax, 1e-9), color="#636363", lw=1.2, ls="-.", label="repressor R")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, t[-1])
        ax.set_title(TITLES[kind], fontsize=12)
        ax.set_xlabel("time (h)")
        ax.set_ylabel("relative level (normalised across scenarios)")
        ax.grid(alpha=0.25, ls=":")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10.5)
    fig.suptitle("Two-pool model: response to four input shapes (demo parameters)", fontsize=13.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output", help="output directory")
    args = ap.parse_args(argv)
    rows = run_all(out=args.out)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
