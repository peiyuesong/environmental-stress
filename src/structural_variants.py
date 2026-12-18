"""Structural variants of the two-pool model — desensitized demo code.

V1  single slow reservoir                        (the base two-pool model)
V2  two slow reservoirs with an equal flux split (ceilings Bmax/2 and Bmax)
V3  reversible storage pool S exchanging with A; the measured fast signal
    is A + S

All variants share the same demo parameters; only the structure differs.
Everything here is illustrative and not fitted to data.

Run directly::

    python -m src.structural_variants --out output
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import odeint

from .two_pool_model import Params, Y0, rhs, signal

K_STORE = 0.5
K_RELEASE = 0.05
TEND = 96.0
NPTS = 3000


def _v2_rhs(y, t, p: Params, kind):
    """Two slow reservoirs B1, B2 fed by the same flux (50:50)."""
    E, A, B1, B2, Pp, R = [max(0.0, v) for v in y]
    S = signal(t, kind)
    act = (S ** p.n) / (p.KS ** p.n + S ** p.n) if S > 0 else 0.0
    fb = 1.0 / (1.0 + (A / p.KI) ** p.m)
    dE = (act * fb - E) / p.tauE
    adapt = 1.0 / (1.0 + (R / p.KR) ** 2)
    dA = p.kA * E * (1.0 - A / p.Amax) / (1.0 + (A / p.Kfb) ** 2) * adapt - p.dA * A
    flux = p.kB * E * Pp
    dB1 = 0.5 * flux * (1.0 - B1 / (p.Bmax / 2.0))
    dB2 = 0.5 * flux * (1.0 - B2 / p.Bmax)
    dP = (S ** p.pP / (p.KP ** p.pP + S ** p.pP) - Pp) / p.tauP if S > 0 else -Pp / p.tauP
    dR = (act - R) / p.tauR
    return [dE, dA, dB1, dB2, dP, dR]


def _v3_rhs(y, t, p: Params, kind):
    """Reversible storage pool S exchanging with A."""
    E, A, Sp, B, Pp, R = [max(0.0, v) for v in y]
    S = signal(t, kind)
    act = (S ** p.n) / (p.KS ** p.n + S ** p.n) if S > 0 else 0.0
    fb = 1.0 / (1.0 + (A / p.KI) ** p.m)
    dE = (act * fb - E) / p.tauE
    adapt = 1.0 / (1.0 + (R / p.KR) ** 2)
    dA = (p.kA * E * (1.0 - A / p.Amax) / (1.0 + (A / p.Kfb) ** 2) * adapt
          - p.dA * A - K_STORE * A + K_RELEASE * Sp)
    dS = K_STORE * A - K_RELEASE * Sp
    dB = p.kB * E * Pp * (1.0 - B / p.Bmax)
    dP = (S ** p.pP / (p.KP ** p.pP + S ** p.pP) - Pp) / p.tauP if S > 0 else -Pp / p.tauP
    dR = (act - R) / p.tauR
    return [dE, dA, dS, dB, dP, dR]


Y0_6 = (0.05, 0.05, 0.0, 0.0, 0.05, 0.0)


def simulate(variant: str, kind: str = "step", p: Params | None = None, tend=TEND,
             npts=NPTS):
    """Integrate one variant.  Returns (t, channels) with named arrays."""
    p = p or Params()
    t = np.linspace(0.0, tend, npts)
    if variant == "V1":
        sol = odeint(rhs, Y0, t, args=(p, kind), rtol=1e-7, atol=1e-9, hmax=0.05)
        sol = np.clip(sol, 0.0, None)
        return t, {"E": sol[:, 0], "A": sol[:, 1], "B": sol[:, 2], "Pp": sol[:, 3], "R": sol[:, 4]}
    f = _v2_rhs if variant == "V2" else _v3_rhs
    sol = odeint(f, Y0_6, t, args=(p, kind), rtol=1e-7, atol=1e-9, hmax=0.05)
    sol = np.clip(sol, 0.0, None)
    if variant == "V2":
        return t, {"E": sol[:, 0], "A": sol[:, 1], "B1": sol[:, 2], "B2": sol[:, 3],
                   "Pp": sol[:, 4], "R": sol[:, 5]}
    return t, {"E": sol[:, 0], "A": sol[:, 1], "S": sol[:, 2], "B": sol[:, 3],
               "Pp": sol[:, 4], "R": sol[:, 5]}


def _t50(t, y):
    ymax = float(y[-1])
    if ymax <= 0:
        return float("nan")
    idx = np.where(y >= 0.5 * ymax)[0]
    return float(t[idx[0]]) if len(idx) else float("nan")


def variant_metrics(variant: str, kind: str, p: Params | None = None) -> dict:
    t, ch = simulate(variant, kind, p)
    if variant == "V1":
        fast, slow = ch["A"], {"B": ch["B"]}
    elif variant == "V2":
        fast, slow = ch["A"], {"B1": ch["B1"], "B2": ch["B2"]}
    else:
        fast, slow = ch["A"] + ch["S"], {"B": ch["B"]}
    ipk = int(np.argmax(fast))
    tA, Apk = float(t[ipk]), float(fast[ipk])
    out = {"variant": variant, "input": kind, "A_peak": round(Apk, 4),
           "t_A_peak": round(tA, 3),
           "A_retention": round(float(fast[-1] / Apk), 4) if Apk > 0 else float("nan")}
    for name, y in slow.items():
        t50 = _t50(t, y)
        out[name + "_end"] = round(float(y[-1]), 4)
        out[name + "_t50"] = round(t50, 3)
        out[name + "_ratio"] = round(t50 / tA, 2) if tA > 0 else float("nan")
    return out


def run_all(out: str | Path = "output", p: Params | None = None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [variant_metrics(v, k, p) for v in ("V1", "V2", "V3") for k in ("step", "pulse")]

    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(out / "structural_variants_metrics.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    t1, c1 = simulate("V1", "step", p)
    _, c2 = simulate("V2", "step", p)
    _, c3 = simulate("V3", "step", p)
    with open(out / "structural_variants_timeseries.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_h", "V1_A", "V1_B", "V2_A", "V2_B1", "V2_B2",
                    "V3_A_total", "V3_B"])
        for i in range(len(t1)):
            w.writerow([round(float(t1[i]), 4), round(float(c1["A"][i]), 6),
                        round(float(c1["B"][i]), 6), round(float(c2["A"][i]), 6),
                        round(float(c2["B1"][i]), 6), round(float(c2["B2"][i]), 6),
                        round(float(c3["A"][i] + c3["S"][i]), 6), round(float(c3["B"][i]), 6)])

    _plot(t1, c1, c2, c3, out / "structural_variants.png")
    return rows


def _plot(t, c1, c2, c3, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200)
    ax = axes[0]
    ax.plot(t, c1["A"], color="#2b8cbe", lw=1.6, label="A (V1)")
    ax.plot(t, c1["B"], color="#d95f0e", lw=1.6, label="B (V1)")
    ax.plot(t, c2["B1"], color="#d95f0e", lw=1.1, ls="--", label="B1 (V2)")
    ax.plot(t, c2["B2"], color="#8c510a", lw=1.1, ls=":", label="B2 (V2)")
    ax.set_xlim(0, 96)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("level")
    ax.set_title("a  single vs two slow reservoirs", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    ax = axes[1]
    ax.plot(t, c3["A"] + c3["S"], color="#2b8cbe", lw=1.6, label="A + S (V3)")
    ax.plot(t, c3["B"], color="#d95f0e", lw=1.6, label="B (V3)")
    ax.set_xlim(0, 96)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("level")
    ax.set_title("b  reversible storage pool (V3)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7.5)
    fig.suptitle("Structural variants of the two-pool model (demo parameters)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    args = ap.parse_args(argv)
    for r in run_all(out=args.out):
        print(r)


if __name__ == "__main__":
    main()
