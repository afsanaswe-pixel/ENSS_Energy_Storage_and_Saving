# How much can a battery management system know about its state of health error without capacity labels?

**Code and data for the article:** *How much can a battery management system know about its state of health error
without capacity labels? A cross-domain evaluation on 387 lithium-ion cells.* The article has been submitted to
*Energy Storage and Saving* (ENSS, KeAi). Author names and the citation will be added when it is published.

| Notebook | What it does | Run |
|---|---|---|
| `Figure1_Methodology_Colab.ipynb` | draws Figure 1, the study design | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afsanaswe-pixel/ENSS_Energy_Storage_and_Saving/blob/main/Figure1_Methodology_Colab.ipynb) |
| `Graphical_Abstract_Colab.ipynb` | draws the graphical abstract | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afsanaswe-pixel/ENSS_Energy_Storage_and_Saving/blob/main/Graphical_Abstract_Colab.ipynb) |

Every table and every other figure is regenerated and checked by `Code_and_Others_for_ENSS/run_all.py` (Quick start).

## What the study does

Battery management systems in electric vehicles and stationary energy storage increasingly use data-driven
state-of-health (SOH) estimators. These are trained on one set of cells and deployed on cells of another chemistry,
charging protocol or test bench, where capacity is not measured. The study asks how much an operator can learn about
such an estimator's error without capacity labels, and how many capacity measurements are still needed.

- **Data and estimators.** Eleven estimators, from ridge regression to a physics-informed neural network, were
  evaluated with leave-one-domain-out testing. The data are 387 public lithium-ion cells (NCM, NCA and LFP) in 13
  domains, 310,554 cycles in total.
- **Label-free certificate.** Capacity does not increase over life, so each predicted SOH trajectory p is projected
  onto non-increasing sequences, giving q. The distance between them, `LB = RMS(p − q)`, is a provable lower bound on
  the true error.
- **Further tests:**
  - four label-free warning signals and an online alarm;
  - four conformal error bounds;
  - reference capacity checks with schedules that can run online;
  - two control datasets: a simulated pack with known truth (GMP) and cells with capacity regeneration (NASA);
  - the reliability, explainability and generalizability of the findings.

## Quick start

### Google Colab (no installation)

Open a new notebook at [colab.research.google.com](https://colab.research.google.com), paste these lines into one
cell and run it:

```
!git clone -q --depth 1 https://github.com/afsanaswe-pixel/ENSS_Energy_Storage_and_Saving.git
%cd ENSS_Energy_Storage_and_Saving/Code_and_Others_for_ENSS
!pip -q install -r requirements.txt
!python run_all.py
```

No restart is needed, because every step runs in a fresh Python process with the installed versions. The run takes
about 10 minutes and ends with:

```
tables identical to the article: 18 of 18
figures pixel-identical to the article: 9 of 9
ALL TABLES AND FIGURES REPRODUCED EXACTLY
```

### Local computer (Python 3.12 or newer)

```bash
git clone https://github.com/afsanaswe-pixel/ENSS_Energy_Storage_and_Saving.git
cd ENSS_Energy_Storage_and_Saving/Code_and_Others_for_ENSS
pip install -r requirements.txt
python run_all.py            # reference mode, about 10 minutes
python run_all.py --full     # full mode, retrains every estimator, about 2 hours on 2 CPU cores
```

Linux is recommended for full mode, because `run_all.py` sets the number of CPU cores there.

## Two modes

**Reference mode (default)** reproduces the article exactly.
1. It restores the per-cycle predictions of the reported run from `reference/outputs_part1.zip` and
   `reference/outputs_part2.zip`.
2. It recomputes every analysis that does not train an SOH estimator: the certificate, warning signals, meta-model,
   reference checks, GMP and NASA controls, statistics and conformal bounds.
3. It redraws every table and figure.

This mode was verified in a clean Python 3.13 environment on Linux with the versions in `requirements.txt`.

**Full mode** also retrains all eleven estimators from the public cell data.
- The cell data are downloaded automatically by a `git clone` of
  [PINN4SOH](https://github.com/wang-fujin/PINN4SOH) at commit `cc3cc50`.
- The reported run used two cores of an x86-64 CPU with AVX-512 (Intel Xeon) and single-threaded OpenBLAS.
- The MLP, 1D-CNN and PINN are trained by long chains of floating-point operations. Their results depend on the
  processor type and the number of cores, so on other hardware their rows can differ from the article.
- `22_verify.py` lists every table cell that differs.

## What makes the results identical

| Source of variation | How it is fixed |
|---|---|
| Library versions | Exact versions in `requirements.txt`. |
| Threads | `run_all.py` sets `OPENBLAS_NUM_THREADS=1` and uses 2 CPU cores, as in the reported run. |
| Random numbers | Seed 0 everywhere. |
| Figure style | `common.py` sets the fonts (Inter and Liberation Sans, shipped in `fonts/`), hinting and resolution explicitly, so figures do not depend on local matplotlib settings. |
| Checking | `22_verify.py` compares every table cell as text, and every figure by the SHA-256 of its decoded pixels. |

## Figure 1 and the graphical abstract

The article's Figure 1 and graphical abstract are drawn by the two notebooks in the top folder.

**Figure 1** is a visual workflow of the Materials and methods section in three bands:
- data and features;
- estimation and label-free monitoring;
- calibration and trustworthiness.

It shows the method settings, such as the alarm threshold θ = 0.25–2% SOH, K = 1–5 capacity checks and the 90%
conformal bound. Two result figures appear only as small thumbnails, without values.

**The graphical abstract** has five panels: problem, data, approach, key findings and contribution.

Both notebooks:
- copy the data from this repository (or ask for an upload of `ENSS_data_and_reference.zip` if the repository
  cannot be reached; a zip of the folder `ENSS_data_and_referencs/` works);
- read every number from `reference/tables/` and `reference/outputs_part2.zip`, and print the values;
- check that no text crosses a box border;
- save the files in journal formats:
  - Figure 1: PDF, plus TIFF and PNG at 600 dpi, 190 × 150 mm;
  - graphical abstract: TIFF at 600 dpi, PDF, EPS and PNG, 13.28 × 5.31 cm.

The pipeline step `08_workflow.py` draws a data-driven sketch of the study design (`figures/ENSS/Figure_1.png`),
which `22_verify.py` checks. The Figure 1 printed in the article is the one drawn by
`Figure1_Methodology_Colab.ipynb`.

## Repository contents

```
├── README.md
├── Figure1_Methodology_Colab.ipynb   draws Figure 1 (study design)
├── Graphical_Abstract_Colab.ipynb    draws the graphical abstract
├── Code_and_Others_for_ENSS/         the analysis pipeline
│   ├── run_all.py                    runs the steps in order and checks the result
│   ├── requirements.txt              exact library versions
│   ├── common.py                     data loading, monotone projection, certificate, figure style
│   ├── 00_nasa_features.py … 22_verify.py   the analysis steps (table below)
│   ├── data/
│   │   ├── GMP.csv                   GMP LiFePO4 pack, 3,000 cycles
│   │   └── nasa_cycle_features.csv   NASA cells B0005, B0006, B0007, B0018, one row per discharge cycle
│   ├── fonts/                        Inter and Liberation Sans (SIL Open Font License, see FONTS_LICENSE.txt)
│   └── reference/
│       ├── outputs_part1.zip, outputs_part2.zip   predictions and per-cell results of the reported run
│       ├── tables/                   the 18 tables of the article as CSV (Tables 4–6, S1–S14)
│       └── figures.json              pixel fingerprints of the figure files
└── ENSS_data_and_referencs/          copy of data/, fonts/ and reference/ only, for downloading the data without the code
```

## Analysis steps

All scripts are in `Code_and_Others_for_ENSS/`.

| Script | What it does | Article items |
|---|---|---|
| `00_nasa_features.py` | builds `data/nasa_cycle_features.csv` from the original NASA `.mat` files (optional; the file is included) | data for the NASA control |
| `01_lodo.py` | leave-one-domain-out estimation: GBR, ridge and MLP with raw and self-referenced features | Table 4, Fig. 2 |
| `02_certificate.py` | monotone projection and certificate, offline and online | Table 4, Table S1, Fig. 3 |
| `03_signals.py` | four label-free warning signals and the certificate as error rankers | Table 5 |
| `04_meta.py` | meta-model of per-cell error from the signals | input to step 17 |
| `05_checks.py` | offline placements of reference capacity checks | Table S4 |
| `06_controls.py` | GMP simulation with known truth; NASA cells with capacity regeneration | Fig. 4, Table S2 |
| `07_figures.py` | draws Figs. 2–6 | Figs. 2–6 |
| `08_workflow.py` | draws a data-driven sketch of the study design | – |
| `09_reliability.py` | five seeds × five training offsets; domain-cluster bootstrap | Table S3, Fig. S1 |
| `10_explain.py` | TreeSHAP importance and its stability | Table 6, Fig. 7a |
| `11_generalize.py` | leave-one-dataset-out; number of training domains | Table S14, Fig. 8 |
| `12_figures_trends.py` | draws Figs. 7, 8 and S1 | Figs. 7, 8, S1 |
| `13_tables.py` | writes every table under the article numbering | all tables |
| `14_strong.py` | tuned GBR, GBR on all cycles, 1D-CNN, and PINN with deployable and with published scaling | Table 4, Table S8 |
| `15_stats.py` | domain-level Wilcoxon tests and mixed models, Holm correction | Tables 4, S1, S4 |
| `16_checks_causal.py` | online (causal) reference-check schedules; alarm operating curve | Tables S5, S13, Fig. 6 |
| `17_conformal.py` | split, weighted, group and hierarchical conformal bounds | Tables S10, S12, Fig. 5 |
| `18_xai_error.py` | error-centred decomposition against a target-trained oracle | Table 6, Table S11, Fig. 7b |
| `19_diag.py` | data provenance, SOH reference, MLP diagnostics, autocorrelated noise | Tables S6, S7, S9, Fig. 4d |
| `20_enss_assets.py` | collects the figure files under the article numbering in `figures/ENSS/` | – |
| `22_verify.py` | compares every table cell and figure pixel with `reference/` | – |

**Outputs** (inside `Code_and_Others_for_ENSS/`):
- **Tables** are written to `outputs/tables/`: `Table4_*` to `Table6_*` and `TableS1_*` to `TableS14b_*`, all
  collected in `all_tables.html`.
- **Figures** are written to `figures/ENSS/`: `Figure_1.png` to `Figure_8.png` and `Figure_S1.png`.

## Data sources

| Data | Source | In this repository |
|---|---|---|
| XJTU, TJU, HUST and MIT cells: 13 domains, 387 cells | Processed release of Wang et al. (2024), [PINN4SOH](https://github.com/wang-fujin/PINN4SOH), commit `cc3cc50`. Original data: XJTU (Wang et al., 2024), TJU (Zhu et al., 2022), HUST (Ma et al., 2022), MIT (Severson et al., 2019). | No; downloaded in full mode. |
| NASA cells B0005, B0006, B0007, B0018 | B. Saha and K. Goebel, Battery Data Set, NASA Ames Prognostics Center of Excellence (2007). | Per-cycle features: `data/nasa_cycle_features.csv`. |
| GMP 25.6 V, 40 Ah LiFePO4 pack | Mendeley Data, v2 (2026), [doi:10.17632/k675pxrd83.2](https://doi.org/10.17632/k675pxrd83.2); described in *Data in Brief* 69 (2026) 113252, [doi:10.1016/j.dib.2026.113252](https://doi.org/10.1016/j.dib.2026.113252). | `data/GMP.csv` |

**Rebuilding the NASA file:**
1. Put `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from the NASA repository in
   `Code_and_Others_for_ENSS/data/nasa_raw/`.
2. Run `python 00_nasa_features.py` in `Code_and_Others_for_ENSS/`.

The study uses five discharge features per cycle:
- mean voltage and mean current up to the 2.7 V cut-off;
- voltage at 600 s;
- initial temperature and maximum temperature.

Features that measure discharge duration are written to the file but not used, because they are proxies of capacity.

## Citation

The citation of the article will be added on publication. If you use the GMP data, please cite the dataset and its
data article (DOIs in the table above).

## Acknowledgments

- The authors of PINN4SOH, for distributing the processed XJTU, TJU, HUST and MIT cells.
- The NASA Ames Prognostics Center of Excellence, for the battery aging data.
- GMP Lithium Ltd., Bangladesh, for permission to publish the pack dataset.
