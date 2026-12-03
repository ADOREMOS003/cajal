# Cajal Benchmarks & Reproducibility Guide

This directory documents all three quantitative validation suites included in **The Cajal Project (`v0.3.0`)** and how to reproduce every table and exported artifact from scratch.

---

## Overview of Benchmark Suites

| Suite | Scope | Variants ($N$) | Primary Readouts | Command |
| :--- | :--- | :---: | :--- | :--- |
| **1. Reference GRCh38 Benchmark** | Full-length human `SCN2A` (2,005 aa) + `SYNGAP1` (1,343 aa) | `122` ClinVar + `26` Patch-Clamp/Variomics | Pathogenicity AUROC/AUPRC vs. `CADD`, `Evo2-7B`, `GPN-MSA`, `NT-v2`, `ESM-1b`; 3-way GoF/LoF/Benign | `cajal benchmark` |
| **2. Zero-Shot Held-Out Generalization** | Unseen `SCN8A`, `SCN1A` (`-`), `SCN9A` (`-`), `NF1` (58 exons), `RASA1` | `240` balanced ClinVar (`120` Path / `120` Ben) | Out-of-gene zero-shot AUROC/AUPRC across coding missense, splice/intronic, and nonsense variants | `cajal benchmark-heldout` |
| **3. Pan-Channelopathy & E–I Neurophysiology Suite** | `SCN1A`, `SCN2A`, `SCN8A`, `SCN9A`, `SYNGAP1` with Two-State Cryo-EM (`7FBS` vs. `6J8E`/`7DTD`/`8FHD`/`7W9K`) + `8THG` $\text{Na}^+$ Blocker | `66` published experimental human variants (`40` held-out) | 1,000-bootstrap 95% CIs on 3-way GoF/LoF/Benign, continuous $V(t)$ traces, $f\text{–}I$ curves, dendritic bAPs, and Dravet E–I disinhibition | `python scripts/run_neurophysiology_suite.py` |

---

## Headline Results (`v0.3.0`)

### A. Zero-Shot Held-Out Multi-Gene ClinVar Pathogenicity (`N = 240`, 50/50 Balanced)

Evaluated with **zero parameter retuning** across five unseen GRCh38 genes (`SCN8A`, `SCN1A`, `SCN9A`, `NF1`, `RASA1`; `24` Pathogenic + `24` Benign per gene):

| Predictor | All Variants (`N=240`) AUROC | All Variants AUPRC | Missense-Only (`N=76`) AUROC | Splice / Intronic (`N=101`) AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **`Cajal` (Full Cryo-EM + Cryo-ET Plant)** | **`0.9734`** | **`0.9842`** | **`0.9394`** | **`0.9871`** |
| `phyloP` (241-mammal conservation) | `0.9606` | `0.9670` | `0.9318` | `0.9926` |
| `CADD` (GRCh38 ensemble VEP) | `0.9371` | `0.9666` | `0.8864` | `0.9994` |
| `phastCons` | `0.9181` | `0.8625` | `0.8848` | `0.9754` |
| `ESM-2 35M` Masked Marginal Alone | `0.8121` | `0.8482` | `0.8394` | `0.5000` |
| `Pangolin` Human Brain ResNet Alone | `0.6894` | `0.7548` | `0.5720` | `0.9650` |

### B. Published Experimental Patch-Clamp & Functional Variomics (`N = 66`, 1,000 Bootstrap Resamples)

Scalar VEP tools (`CADD`, `ESM-1b`, `GPN-MSA`, `Evo2-7B`) output unsigned pathogenicity scores and have no directional (`GoF` vs. `LoF`) capability. Using experimental two-state cryo-EM (`Open 7FBS` vs. `Fast-Inactivated 6J8E/7DTD/8FHD/7W9K`):

| Evaluation Split | Variants ($N$) | 3-Way Accuracy (`95% CI`) | Macro-F1 (`95% CI`) | $\text{Na}_V$ `GoF`-vs-`LoF` AUROC (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: |
| **Pan-Cohort (`SCN1A`, `SCN2A`, `SCN8A`, `SCN9A`, `SYNGAP1`)** | **`66`** | **`92.4%`** (`[86.4%, 98.5%]`) | **`0.916`** (`[0.840, 0.981]`) | **`0.9861`** (`[0.9452, 1.0000]`) |
| **Zero-Shot Held-Out Paralogs (`SCN8A`, `SCN1A`, `SCN9A`)** | **`40`** | **`87.5%`** (`[77.5%, 97.5%]`) | **`0.872`** (`[0.748, 0.967]`) | **`0.9792`** (`[0.9190, 1.0000]`) |

- **Per-gene accuracy:** `SCN2A` = `100.0%` (`18/18`), `SYNGAP1` = `100.0%` (`8/8`), `SCN1A` = `91.7%` (`11/12`), `SCN8A` = `87.5%` (`14/16`), `SCN9A` = `83.3%` (`10/12`).
- **Benign missense specificity:** `100.0%` (`13/13` across population and functional controls).

---

## Rebuilding All Data Fixtures From Raw Public Sources

All compact runtime fixtures (`< 200 KB` total) are pre-bundled in `src/cajal/data/`. To regenerate them from raw wwPDB cryo-EM structures and HuggingFace GRCh38/ClinVar/Swiss-Prot tables:

```bash
pip install -e ".[dev,data-build]"
bash scripts/download_external_weights.sh --with-pdbs

# 1. Rebuild two-state Nav cryo-EM table (6J8E, 7DTD, 8FHD, 7W9K, 6J8G, 7FBS, 8THG) + cryo-ET census
python scripts/build_cryoem_and_cryoet_tables.py

# 2. Rebuild GRCh38 SCN2A + SYNGAP1 exon models and ClinVar cohort
python scripts/build_grch38_benchmark_fixture.py

# 3. Rebuild held-out 5-gene (SCN8A, SCN1A, SCN9A, NF1, RASA1) GRCh38 models and balanced ClinVar cohort
PYTHONPATH=scripts python scripts/build_heldout_genes_fixture.py

# 4. Run full benchmarks and regenerate exported CSV/JSON/TXT reports in exports/
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/export_heldout_benchmark.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/run_neurophysiology_suite.py
```

Pre-generated CSV, JSON, and text outputs are archived in [`../exports/`](../exports/).
