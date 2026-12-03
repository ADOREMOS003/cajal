# Cajal Tutorials

Run any tutorial from the repository root after installing `cajal` (`pip install -e ".[dev]"`):

1. **`01_quickstart_variant_to_physiology.py`** *(runs offline in `< 1s`)*:
   ```bash
   python tutorials/01_quickstart_variant_to_physiology.py
   ```
   Covers the 7-slot `PredictorRegistry`, EMPIAR neuronal cryo-ET compartment census, developmental isoform switching (`neonatal` 5N vs. `adult` 5A via `IsoformGFlowNet`), and `ModelLicensePolicy` enforcement.

2. **`02_cryoem_and_ei_microcircuit_paradox.py`** *(requires `bash scripts/download_external_weights.sh`)*:
   ```bash
   OMP_NUM_THREADS=1 python tutorials/02_cryoem_and_ei_microcircuit_paradox.py
   ```
   Demonstrates two-state cryo-EM (`PDB: 7FBS` Open vs. `6J8E`/`7W9K`/`8FHD`/`7DTD` Fast-Inactivated) packing shifts, continuous Hodgkin–Huxley / Wang–Buzsáki $V(t)$ and $f\text{–}I$ curves, and the *SCN1A* Dravet interneuron disinhibition & $\text{Na}^+$ channel blocker (`PDB: 8THG`) paradox.

3. **`03_custom_gene_and_predictor_head.py`** *(runs offline in `< 1s`)*:
   ```bash
   python tutorials/03_custom_gene_and_predictor_head.py
   ```
   Shows how to implement and register a custom `PredictorHead` into one of Cajal's 7 slots and simulate nonsense-mediated decay + spine remodeling on full-length 58-exon human `NF1`.

4. **`cajal_tutorial_walkthrough.ipynb`**:
   Interactive Jupyter Notebook combining tutorials 1 & 2 with `matplotlib` membrane-potential trace plots (`pip install -e ".[notebooks]"`).
