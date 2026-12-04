# Monitoring Marginal Coverage Is Not Enough

Code, result tables and manuscript source for

> **Monitoring Marginal Coverage Is Not Enough: A Layered Conditional-Coverage Audit of Conformal Interval Forecasts for Time Series**
> Peng Wei, Hao Jiang, Jiaqi Li, Yunjie Gao, Shiqi Huang, He Wang
> Harbin Institute of Information Technology

The study audits conformal prediction intervals for time-series forecasts along a five-layer
group ladder (marginal, horizon, channel, cell, cell x ex-ante volatility band), judges each
layer against a block-bootstrap null band with dual max/FDR criteria, and measures what four
post-hoc corrections repair and what that repair costs in the width actually shipped.

---

## Repository layout

```
sci2/
├── audit-v4/                     # the audit instrument and every experiment
│   ├── cp_audit/                 # library: protocol, metrics, null band, backbones
│   ├── run_*.py                  # batch runners (one per experiment)
│   ├── probe_*.py                # diagnostic probes
│   ├── rerun_ladders*.py         # rebuild the per-combination ladder CSVs
│   ├── make_*.py                 # table / figure generators
│   ├── results/                  # every CSV and PNG quoted in the paper
│   ├── data/                     # NOT versioned — see "Data" below
│   └── cache/                    # NOT versioned (15 GB of forecast caches)
├── paper/
│   ├── manuscript.md             # readable Markdown manuscript
│   ├── references.bib
│   └── latex/                    # main.tex, sn-jnl.cls, sn-basic.bst, main.pdf, figures/
├── requirements.txt
└── LICENSE
```

`results/` is the payload: every number in the paper is read from these CSVs, and no number
was transcribed by hand.

---

## Environment

Python 3.12.16, exact versions in `requirements.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A machine with ~32 GB RAM is recommended: Electricity (321 channels) and Traffic (862 channels)
are processed in 48-channel chunks.

---

## Data (not included)

The raw series total ~290 MB and are all public; they are excluded from the repository.
Place them in `audit-v4/data/` with these names:

| File | Source | Shape |
|---|---|---|
| `ETTh1.csv`, `ETTh2.csv` | Informer ETT-small (hf-mirror dataset `ailuntz/ETT-small`), 17,420 rows | 7 channels |
| `ETTm1.csv`, `ETTm2.csv` | same source, 69,680 rows | 7 channels |
| `electricity.csv` | UCI Electricity Load Diagrams 2011–2014 (321 clients), TSLib preprocessing: drop first 32 days, 15 min → 1 h mean | 26,304 × 321 |
| `traffic.npy` | Monash Traffic Hourly (Zenodo record 4656132, Godahewa et al. 2021); parse `traffic_hourly_dataset.zip` (.tsf) | 17,544 × 862 |

`download_parallel.py` is a 12-thread ranged downloader used when a mirror throttles a single
connection:

```bash
python download_parallel.py <url> <destination>
```

`run_electricity.py` and `run_traffic.py` document the exact preprocessing and the chronological
splits (TSLib boundaries; ETT per Informer, x4 for the minute-level series). No shuffling is
applied anywhere, and the calibration segment always precedes the test segment.

---

## Reproducing the results

All commands are run from `audit-v4/`. Caches in `cache/` are reused when present, so an
interrupted run resumes where it stopped.

```bash
# 1. forecasts -> cache/*.npz -> results/<dataset>_<backbone>_ladder.csv
python run_grid.py --datasets ETTh1 ETTh2 ETTm1 ETTm2 --backbones dlinear patchtst itransformer
python run_electricity.py            # DLinear x Electricity
python run_electricity_it.py         # iTransformer x Electricity
python run_traffic.py                # DLinear x Traffic
python run_traffic_it.py             # iTransformer x Traffic

# 2. rebuild all 16 ladders with the L4big / L4shape / QT / PI columns
python rerun_ladders_all.py
python run_grid_summary.py           # -> results/grid_summary_95.csv

# 3. null band and verdicts
python run_null_band.py              # -> results/null_band.csv
python run_null_band_robust.py       # -> results/null_band_robust.csv (blocks 48/96/384)
python run_traffic_null.py           # append Traffic block lengths
python run_fdr_selfcheck.py          # -> results/fdr_selfcheck.csv
python run_autocorr_check.py         # -> results/autocorr_block.csv (block-length evidence)

# 4. mechanism and cost probes
python probe_decay_front.py          # -> decay_front.csv, width_stability_key.csv
python probe_block_coverage.py       # -> block_coverage.csv      (384-window layer)
python probe_online_gain_map.py      # -> online_gain_diagnostic.csv
python probe_width_stability.py      # -> width_stability.csv
python run_c1b.py                    # -> c1b_var_drift.csv        (variance-drift probe)
python run_multiseed.py              # -> multiseed.csv (torch backbones, seeds 1 and 2)
python aggregate_multiseed.py        # -> multiseed_summary.csv
python run_selection_deployable.py   # -> selection_deployable.csv
```

### Result file -> paper object

| Paper object | Data file | Producer |
|---|---|---|
| Table 1 (grid, marginal vs L4big) | `results/grid_summary_95.csv` | `run_grid_summary.py` |
| Table 2 (null-band verdicts) | `results/null_band.csv`, `results/null_band_robust.csv` | `run_null_band*.py`, `run_traffic_null.py` |
| Table 3 (correction x layer) | the 16 `results/*_ladder.csv` | `rerun_ladders_all.py` |
| Table 4 (reach and cost) | `results/decay_front.csv` | `probe_decay_front.py` |
| Table 5 (what each correction closes) | `decay_front.csv` + `c1b_var_drift.csv` + `*_hetnorm_ladder.csv` | as above |
| Table 6 (deployable selection keys) | `results/width_stability_key.csv` | `probe_decay_front.py` |
| Table 7 (tracking–stability budget) | `results/decay_front.csv` (medians) | `probe_decay_front.py` |
| Figure 1 (ladder morphology) | `paper/latex/figures/fig1_ladder.png` | `make_fig134.py` |
| Figure 2 (16-combination L4big grid) | `paper/latex/figures/fig3_grid_L4big.png` | `make_fig134.py` |
| Figure 3 (failure map) | `paper/latex/figures/fig5_failure_map.png` | `make_fig5.py` |
| Figure 4 (variance-drift probe) | `paper/latex/figures/fig4_var_drift.png` | `make_fig134.py` |
| Figure 5 (tracking–stability frontier) | `paper/latex/figures/fig6_frontier.png` | `make_fig6.py` |

**Naming note.** The figure filenames (`fig3_*`, `fig5_*`, `fig6_*`) are legacy internal
numbering from earlier drafts. The mapping to the figures of the paper is the one above.

All figures are rendered at 600 dpi (the frontier figure at 300 dpi), line-art quality.

---

## The audit in one paragraph

For a nominal level `1-alpha`, every group `G` in layer `l` has a coverage gap
`Delta(G) = (1-alpha) - coverage(G)`. Layers are nested: L0 all windows; L1 by horizon;
L2 by channel; L3 by (channel, horizon) cell; L4 by (cell, ex-ante volatility band), with the
large-group discipline **L4big** (`n >= 200`) used for all conditional judgments. A group is
called out-of-band when its gap exceeds the q95 of a circular block bootstrap over calibration
scores with **resampling indices shared across all cells** (preserving cross-cell dependence),
group-mean-centred p-values and Benjamini–Hochberg FDR at 0.05. The primary block length is
**384** (= 4 x the 96-step forecast horizon); 48 and 96 are sensitivity settings.

---

## Manuscript

```bash
cd paper/latex
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`sn-jnl.cls` and `sn-basic.bst` are included. The figures are read from `figures/` inside the same `latex/` directory, so the folder is self-contained apart from `../references.bib`.

---

## Determinism

DLinear is a closed-form ridge solution and has no seed variance. PatchTST and iTransformer use
seed 0 for the main tables and seeds 1 and 2 for the seed-robustness replay (`run_multiseed.py`:
no verdict flips from in-band to out-of-band in 20 re-runs). CSVs are UTF-8 with BOM.

---

## Citation

If you use the instrument or the result tables, please cite the paper and the archived release:

```bibtex
@misc{wei2026coverage,
  title  = {Monitoring Marginal Coverage Is Not Enough: A Layered Conditional-Coverage
            Audit of Conformal Interval Forecasts for Time Series},
  author = {Wei, Peng and Jiang, Hao and Li, Jiaqi and Gao, Yunjie and Huang, Shiqi and Wang, He},
  year   = {2026},
  note   = {Code and results: https://github.com/shikeaidemuyiya/conformal-coverage-audit},
  doi    = {10.5281/zenodo.24808403}
}
```

Archived release: [10.5281/zenodo.24808403](https://doi.org/10.5281/zenodo.24808403).

---

## License

Code (`audit-v4/`) is released under the MIT License (see `LICENSE`). The manuscript text,
figures and result tables are released under CC BY 4.0.

## Contact

Peng Wei — weipeng@hrbiit.edu.cn
