# The Cajal Project (`cajal` v0.3.0)

**Bridging Genomic Variants to Subcellular Neuronal Turnover, Single-Cell Electrophysiology, and Cortical E–I Circuit Pathology.**

`cajal` is an open-source mammalian (Human GRCh38 + Mouse) **Sequence-to-Parameter Compiler**, **Cryo-EM / Cryo-ET Grounded Neuronal Compartment Plant**, and **Coupled Excitatory–Inhibitory (E–I) Microcircuit Simulator**. Rather than stopping at an unsigned binary pathogenicity score, Cajal translates raw genomic coordinates (`VCF` / `SNV` / `indel` / splice) into mechanistic physiological readouts:
- **Subcellular proteostasis** across 6 neuronal compartments (`soma`, `axon_initial_segment`, `proximal_dendrite`, `distal_dendrite`, `spine`, `bouton`) grounded in **EMPIAR / EMDB in-situ neuronal cryo-electron tomography** ribosome, 26S proteasome, and PSD nanoblock densities.
- **Two-state single-particle cryo-EM structural biophysics** (`Open PDB: 7FBS` vs. `Fast-Inactivated 6J8E / 7DTD / 8FHD / 7W9K / 6J8G` + `8THG` Riluzole blocker site) separating channel **Gain-of-Function (`GoF`)** from **Loss-of-Function (`LoF`)** without manual 1D domain intervals.
- **Continuous Hodgkin–Huxley & Wang–Buzsáki voltage traces $V(t)$**, $f\text{–}I$ curves, spatial apical dendritic back-propagating action potential (`bAP`) profiles ($0\text{–}400\ \mu\text{m}$), and **coupled $\text{PV}^+$ fast-spiking interneuron + L5 pyramidal microcircuit dynamics**—resolving the clinical ***SCN1A* Dravet syndrome disinhibition & $\text{Na}^+$ channel blocker paradox**.

---

## Architecture Overview

```mermaid
flowchart LR
    V["Genomic Variant (GRCh38)\nSNV / Indel / Splice"] --> SE["SequenceExtractor\nPromoter • U2/U12 Splice • UTRs • 55-nt NMD"]
    SE --> H["7-Slot Compiler + Isoform GFlowNet\nPangolin Brain ResNet • Meta ESM-2\nTwo-State Cryo-EM (7FBS vs 6J8E/7W9K)"]
    H --> DT["Δθ Parameter Bundle\n+ Clean-Room ToS Guard"]
    DT --> CP["6-Compartment Cryo-ET Plant\nEMPIAR Ribosome / 26S Proteasome / PSD ODEs\n+ Ca²⁺ / Kv Homeostasis"]
    CP --> EI["Biophysical Traces & E–I Circuit\nL5 Pyramidal HH + PV⁺ Basket WB\nV(t) • f–I • bAP • Na⁺ Blocker (8THG)"]
```

---

## Headline Validation Results (`v0.3.0`)

| Benchmark Task | Genes Evaluated | Cohort ($N$) | Metric | Result |
| :--- | :--- | :---: | :--- | :--- |
| **Zero-Shot Held-Out ClinVar** | `SCN8A`, `SCN1A` (`-`), `SCN9A` (`-`), `NF1` (58 exons), `RASA1` | `240` (`120` Path / `120` Ben) | **AUROC / AUPRC** | **`0.9734` / `0.9842`** *(vs. CADD `0.9371`)* |
| **Reference GRCh38 ClinVar** | `SCN2A` (2,005 aa), `SYNGAP1` (1,343 aa) | `122` (coding + splice) | **Coding / All AUROC** | **`0.9444` / `0.9320`** |
| **Pan-Cohort Patch-Clamp & Variomics** | `SCN1A`, `SCN2A`, `SCN8A`, `SCN9A`, `SYNGAP1` | **`66`** published human variants | **3-Way Acc (`GoF`/`LoF`/`Ben`)** | **`92.4%`** (`95% CI [86.4%, 98.5%]`) |
| **Zero-Shot Held-Out Paralogs** | `SCN8A` ($\text{Na}_V1.6$), `SCN1A` ($\text{Na}_V1.1$), `SCN9A` ($\text{Na}_V1.7$) | **`40`** published patch-clamp | **`GoF`-vs-`LoF` AUROC** | **`0.9792`** (`95% CI [0.919, 1.000]`) |
| **Dravet vs. DEE Pharmacology** | `SCN1A p.R946C` vs. `SCN8A p.R1872W` / `SCN2A p.R1882Q` | Coupled E–I Circuit | **10 µM $\text{Na}^+$ Blocker (`8THG`)** | Rescues *SCN8A*/*SCN2A* GoF; flags *SCN1A* disinhibition |

See [`benchmarks/README.md`](benchmarks/README.md) and [`exports/`](exports/) for complete per-gene breakdowns, baseline comparisons (`CADD`, `phyloP`, `phastCons`, `GPN-MSA`, `Evo2-7B`, `NT-v2`, `ESM-1b`), and raw fixture rebuild scripts.

---

## Installation & Quickstart

```bash
# 1. Create virtual environment and install Cajal
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Download external pretrained Pangolin Human Brain ResNet weights (~8.4 MB)
#    (Meta ESM-2 35M downloads automatically from HuggingFace on first run)
bash scripts/download_external_weights.sh

# 3. Run the full 14-test verification suite
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v
```

### Command-Line Interface (`cajal`)

```bash
# Inspect all 7 sequence-to-parameter compiler slots and ToS license policies
cajal slots

# Run fast flagship variant-to-physiology report cards (supports --stage neonatal|juvenile|adult)
cajal demo

# Run GRCh38 SCN2A + SYNGAP1 ClinVar & Patch-Clamp benchmark
cajal benchmark

# Run zero-shot held-out 5-gene generalization benchmark (SCN8A, SCN1A, SCN9A, NF1, RASA1)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 cajal benchmark-heldout
```

### Python API Example

```python
from cajal import (
    CajalEngine,
    CellularContext,
    build_heldout_patch_clamp_cohort,
    build_pretrained_wave1_registry,
    load_heldout_transcripts,
)

models = load_heldout_transcripts()
cohort = {r.variant.variant_id: r for r in build_heldout_patch_clamp_cohort()}

engine = CajalEngine(registry=build_pretrained_wave1_registry(), n_mc_samples=8)
report = engine.run_variant(
    models["SCN1A"],
    cohort["SCN1A_p.R946C"].variant,
    context=CellularContext(),
)

print(report.electrophysiology)
print(report.ei_microcircuit)
# -> PV+ basket rate: 130.0 -> 30.0 Hz (depolarization block)
# -> Coupled L5 pyramidal rate: 32.4 -> 50.2 Hz (network_hyperexcitability_disinhibition)
```

---

## Tutorials & Interactive Figures

| Resource | Description |
| :--- | :--- |
| [`tutorials/01_quickstart_variant_to_physiology.py`](tutorials/01_quickstart_variant_to_physiology.py) | 7-slot compiler inspection, EMPIAR cryo-ET priors, developmental `5N`/`5A` `IsoformGFlowNet` switching, and `ModelLicensePolicy` enforcement (runs offline in `<1s`). |
| [`tutorials/02_cryoem_and_ei_microcircuit_paradox.py`](tutorials/02_cryoem_and_ei_microcircuit_paradox.py) | Two-state cryo-EM (`7FBS` vs. `6J8E`/`7W9K`), continuous $V(t)$ & $f\text{–}I$ simulation, and resolving the *SCN1A* Dravet $\text{Na}^+$ blocker paradox. |
| [`tutorials/03_custom_gene_and_predictor_head.py`](tutorials/03_custom_gene_and_predictor_head.py) | Registering custom `PredictorHead` plugins and simulating 58-exon human `NF1` nonsense-mediated decay & spine maturation. |
| [`tutorials/cajal_tutorial_walkthrough.ipynb`](tutorials/cajal_tutorial_walkthrough.ipynb) | Interactive Jupyter Notebook walkthrough with `matplotlib` voltage-trace plotting. |
| [`docs/cajal_neurophysiology_explorer.html`](docs/cajal_neurophysiology_explorer.html) | Standalone interactive browser figure for exploring simulated $V(t)$ spike trains, $f\text{–}I$ curves, dendritic bAP profiles, and `10 µM` $\text{Na}^+$ blocker responses. |

---

## Repository Layout

```text
cajal/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff + unit + GRCh38 pretrained suite)
├── benchmarks/README.md            # Benchmark methodology, tables & rebuild instructions
├── docs/                           # Standalone interactive HTML neurophysiology explorer
├── exports/                        # Precomputed CSV, JSON & TXT benchmark outputs
├── scripts/                        # Reproducible fixture builders & weight download scripts
├── src/cajal/
│   ├── benchmark/                  # Reference GRCh38 & held-out multi-gene benchmark runners
│   ├── data/                       # Two-state cryo-EM, EMPIAR cryo-ET & GRCh38 locus loaders
│   ├── heads/                      # 7-slot registry, ToS policy guards & Wave 1–3 heads
│   ├── isoforms/                   # Trajectory-Balance GFlowNet over U2/U12 splice graphs
│   ├── plant/                      # 6-compartment cryo-ET ODE plant, HH/WB traces & E-I circuit
│   ├── sequence/                   # Strand-aware DNA/RNA/protein slicer & 55-nt EJC NMD
│   ├── cli.py                      # Click CLI (`cajal slots|demo|benchmark|benchmark-heldout`)
│   ├── engine.py                   # End-to-end CajalEngine orchestrator
│   └── schemas.py                  # Frozen Pydantic v2 data contracts
├── tests/                          # 14 unit & integration tests (compiler, GRCh38, cryo-EM, E-I)
├── tutorials/                      # Runnable Python tutorials + Jupyter Notebook
├── CITATION.cff                    # Citation metadata
├── LICENSE                         # Apache License 2.0
├── NOTICE.md                       # Third-party wwPDB/EMDB/EMPIAR & model attributions
└── pyproject.toml                  # Modern PEP 621 package configuration
```

---

## Clean-Room Foundation-Model Governance

Cajal enforces machine-checkable `ModelLicensePolicy` checks inside `PredictorRegistry`:
- All default trainable heads (`Wave 1–3`) use permissive open-weights models (`MIT` / `Apache-2.0`) and `CC0-1.0` structural data (`wwPDB` / `EMDB` / `EMPIAR`).
- Restricted non-commercial APIs (such as `AlphaGenomeInferenceOnlyHead`) are blocked at runtime from `UsageMode.DOWNSTREAM_ML_TRAINING` and `UsageMode.LLM_AGENT_INGESTION`, and may only execute when the caller explicitly opts into `UsageMode.NONCOMMERCIAL_INFERENCE_ONLY`.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
