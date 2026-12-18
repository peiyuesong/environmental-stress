# Environmental Stress — Desensitized Version

Public, **desensitized** release of the computational code for a modelling
study on plant stress-response kinetics.

This repository contains only the numerical machinery. The manuscript text,
the curated literature data and all reported results are deliberately
withheld; see *What is withheld* below.

## Contents

| Module | What it does |
|---|---|
| `src/two_pool_model.py` | Two-pool ODE model: a fast, adaptive pool `A` and a slow, cumulative reservoir `B` driven by an input `S(t)` — sustained step, short pulse, linear ramp, repeated pulse. |
| `src/ph_gating.py` | Toy pH-gating model: three Gaussian activity gates (PAL, GAD, TPS) sharing one allocation. |
| `src/topology_scan.py` | Scan of a reduced three-variable circuit over feedback strength × delay, with response-shape classification and dose–response curves. |
| `src/structural_variants.py` | Three structural variants of the two-pool model (single reservoir, two reservoirs, reversible storage pool). |
| `src/sensitivity.py` | One-at-a-time and Latin-hypercube parameter sweeps of the two-pool model. |
| `run_all.py` | Runs all demos into one output directory. |
| `tests/test_smoke.py` | Smoke tests. |

## What is withheld

By design, this desensitized release does **not** include:

- the manuscript text, figures or tables;
- the curated literature dataset and the scripts that encode it;
- the parameter configuration, outputs and numbers reported in the manuscript.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

python run_all.py --out output      # all demos (LHS n = 200 by default)
python -m unittest discover -s tests
```

Requires Python 3.9+ and the packages in `requirements.txt`
(numpy, scipy, matplotlib).

## Parameter values

Every default in this repository is an **arbitrary demo value**, chosen only so
that the code runs and shows recognisable qualitative behaviour (a transient
fast pool and a slowly accumulating reservoir). These are **not** the values
behind any reported result, and the numbers printed or plotted here must not
be quoted.

## Reproducibility notes

- All randomness is seeded (`--seed`, default `12345`).
- `run_all.py` writes CSVs and PNG figures to the output directory
  (default `output/`, ignored by git).
- Individual modules can be run on their own, e.g.
  `python -m src.two_pool_model --out output`.

## License

MIT — see [LICENSE](LICENSE).
