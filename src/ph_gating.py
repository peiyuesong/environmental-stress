"""pH-gated branch allocation toy model — desensitized demo code.

Three entry enzymes are represented by Gaussian activity curves over pH:

    PAL  phenylpropanoid entry gate   optimum ~9.0, width 1.6
    GAD  GABA-branch gate             optimum ~5.8, width 0.70
    TPS  terpenoid-branch gate        optimum ~6.5, width 0.80

The PAL gate is split into two outputs (a polymeric share and a soluble
share); the other gates feed one output each.  Fractions are the normalised
activities of the four outputs.

The values are illustrative, not a fit to any dataset.

Run directly::

    python -m src.ph_gating --out output
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GateParams:
    """Illustrative gate positions, widths and branch shares."""

    pal_opt: float = 9.0
    pal_width: float = 1.6
    gad_opt: float = 5.8
    gad_width: float = 0.70
    tps_opt: float = 6.5
    tps_width: float = 0.80
    polymer_share: float = 0.60   # polymeric share within the PAL branch
    soluble_share: float = 0.40   # soluble share within the PAL branch


def gauss(x, opt, width):
    """Gaussian activity gate, peak 1 at ``opt``."""
    return np.exp(-((np.asarray(x, dtype=float) - opt) / width) ** 2)


def fractions(ph, p: GateParams | None = None):
    """Return (polymer, soluble, terpenoid, gaba) fractions at ``ph``."""
    p = p or GateParams()
    pal = gauss(ph, p.pal_opt, p.pal_width)
    gad = gauss(ph, p.gad_opt, p.gad_width)
    tps = gauss(ph, p.tps_opt, p.tps_width)
    polymer = p.polymer_share * pal
    soluble = p.soluble_share * pal
    tot = polymer + soluble + tps + gad
    if np.ndim(ph) == 0:
        if tot <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        return (float(polymer / tot), float(soluble / tot), float(tps / tot), float(gad / tot))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (polymer / tot, soluble / tot, tps / tot, gad / tot)


def run_all(p: GateParams | None = None, out: str | Path = "output"):
    p = p or GateParams()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ph = np.linspace(5.8, 8.4, 600)

    rows = []
    for x in [6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.8, 8.0, 8.2]:
        lig, fla, mep, gaba = fractions(x, p)
        rows.append([x, float(gauss(x, p.pal_opt, p.pal_width)),
                     float(gauss(x, p.gad_opt, p.gad_width)),
                     float(gauss(x, p.tps_opt, p.tps_width)),
                     lig, fla, mep, gaba, (fla + mep + gaba) / max(lig, 1e-9)])
    with open(out / "ph_gating_fractions.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pH", "PAL_rel", "GAD_rel", "TPS_rel", "polymer_frac",
                    "soluble_frac", "terpenoid_frac", "gaba_frac", "soluble_over_polymer"])
        for r in rows:
            w.writerow([round(float(v), 4) for v in r])

    _plot(ph, p, out / "ph_gating.png")
    return rows


def _plot(ph, p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    ax = axes[0]
    ax.axvspan(6.0, 6.9, color="#FDD0A2", alpha=0.35, linewidth=0)
    ax.axvspan(7.6, 8.2, color="#C6DBEF", alpha=0.35, linewidth=0)
    ax.plot(ph, gauss(ph, p.pal_opt, p.pal_width), color="#2171B5", lw=2.4, label="PAL gate")
    ax.plot(ph, gauss(ph, p.gad_opt, p.gad_width), color="#238B45", lw=2.4, label="GAD gate")
    ax.plot(ph, gauss(ph, p.tps_opt, p.tps_width), color="#D94801", lw=2.4, label="TPS gate")
    ax.set_xlim(5.8, 8.4)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("pH")
    ax.set_ylabel("relative activity (own optimum = 1)")
    ax.set_title("a  three pH-gated entry enzymes")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.25, ls=":")
    for a in ax.spines.values():
        a.set_visible(True)

    ax = axes[1]
    phs = [6.4, 6.8, 7.2, 7.8]
    fr = [fractions(x, p) for x in phs]
    x = np.arange(len(phs))
    lig = np.array([f[0] for f in fr])
    fla = np.array([f[1] for f in fr])
    mep = np.array([f[2] for f in fr])
    gab = np.array([f[3] for f in fr])
    ax.bar(x, lig, 0.62, color="#2171B5", label="polymer fraction")
    ax.bar(x, fla, 0.62, bottom=lig, color="#6BAED6", label="soluble fraction")
    ax.bar(x, mep, 0.62, bottom=lig + fla, color="#D94801", label="terpenoid fraction")
    ax.bar(x, gab, 0.62, bottom=lig + fla + mep, color="#238B45", label="GABA fraction")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in phs])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("pH")
    ax.set_ylabel("branch fraction")
    ax.set_title("b  allocation at selected pH")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=7.8)

    ax = axes[2]
    allfr = fractions(ph, p)
    ratio = (allfr[1] + allfr[2] + allfr[3]) / np.maximum(allfr[0], 1e-9)
    ax.semilogy(ph, ratio, color="#7A0177", lw=2.4)
    ax.axvspan(6.0, 6.9, color="#FDD0A2", alpha=0.30, linewidth=0)
    ax.axvspan(7.6, 8.2, color="#C6DBEF", alpha=0.30, linewidth=0)
    ax.set_xlim(5.8, 8.4)
    ax.set_xlabel("pH")
    ax.set_ylabel("soluble / polymer ratio (log)")
    ax.set_title("c  ratio across the pH range")
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle("pH-gated allocation toy model (illustrative parameters)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    args = ap.parse_args(argv)
    rows = run_all(out=args.out)
    for r in rows[:3]:
        print(r)


if __name__ == "__main__":
    main()
