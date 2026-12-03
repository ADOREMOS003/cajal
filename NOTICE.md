# Third-Party Data & Model Attributions (`NOTICE`)

The Cajal Project (`cajal`) source code is licensed under the **Apache License 2.0** (`LICENSE`).

## 1. Structural & Cryo-ET Data Bundles (`CC0-1.0` Public Domain)

- **`src/cajal/data/nav_cryoem_3d_6j8e_6j8g_7w9k.json.gz`**: Derived from experimental single-particle cryo-EM structures deposited in the Worldwide Protein Data Bank (`wwPDB`) and Electron Microscopy Data Bank (`EMDB`) under `CC0-1.0`:
  - `PDB: 6J8E` / `EMD-9781` — Human $\text{Na}_V1.2$ (Pan et al., *Science* 2019)
  - `PDB: 7DTD` — Human $\text{Na}_V1.1$ (Pan et al., *Nature* 2021)
  - `PDB: 8FHD` — Human $\text{Na}_V1.6$ (Fan et al., *Nature Communications* 2023)
  - `PDB: 7W9K` — Human $\text{Na}_V1.7$ apo at $2.2\text{ \AA}$ (Huang et al., *PNAS* 2022)
  - `PDB: 6J8G` — Human $\text{Na}_V1.7$ toxin complex (Shen et al., *Science* 2019)
  - `PDB: 7FBS` — Mammalian $\text{Na}_V1.5\text{-QQQ}$ open-pore state (Jiang et al., *Cell* 2021)
  - `PDB: 8THG` — Human $\text{Na}_V1.7$–Riluzole complex (Huang et al., *PNAS* 2023)
- **`src/cajal/data/neuronal_cryoet_compartment_census.json`**: Quantitative subcellular compartment ribosome, 26S proteasome, and postsynaptic density (PSD) priors curated from published neuronal cryo-electron tomography studies (`EMPIAR-10804`, `EMPIAR-12109`, `EMPIAR-11984`, `EMD-2830`, `EMD-13197`, `EMD-14179`).
- **Genomic & Clinical Variant Fixtures (`GRCh38` / `ClinVar` / `UniProt`)**: Derived from NCBI ClinVar (U.S. public domain), GRCh38 human coding exons (`gonzalobenegas/human-genome-cds`), and UniProtKB/Swiss-Prot (`CC BY 4.0`).

## 2. External Pretrained Model Checkpoints (Downloaded Separately)

- **Meta ESM-2 (`facebook/esm2_t12_35M_UR50D`)**: Downloaded automatically via HuggingFace `transformers` under the **MIT License** (Lin et al., *Science* 2023).
- **Pangolin Human Brain Splice ResNet (`tkzeng/Pangolin`)**: Downloaded into `vendor/Pangolin` (git-ignored) via `scripts/download_external_weights.sh` (Zeng & Li, *Genome Biology* 2022, **GPL-3.0**). No Pangolin source files or weights are distributed inside this repository.
- **AlphaGenome Terms-of-Service Guard (`AlphaGenomeInferenceOnlyHead`)**: Cajal enforces machine-checkable `ModelLicensePolicy` guards blocking restricted non-commercial APIs from `UsageMode.DOWNSTREAM_ML_TRAINING` and `UsageMode.LLM_AGENT_INGESTION`.
