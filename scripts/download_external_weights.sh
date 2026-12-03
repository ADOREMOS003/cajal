#!/usr/bin/env bash
set -euo pipefail

# Download external pretrained Pangolin checkpoints and optional raw RCSB cryo-EM PDBs.
# Note: Bundled cryo-EM/cryo-ET feature tables in `src/cajal/data/` are already included in Git;
# raw PDB files in `.pdb_cache/` are only needed if re-running `scripts/build_cryoem_and_cryoet_tables.py`.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/vendor"
PDB_DIR="${ROOT_DIR}/.pdb_cache"

mkdir -p "${VENDOR_DIR}"

if [ ! -d "${VENDOR_DIR}/Pangolin/pangolin/models" ]; then
  echo "[1/2] Cloning Pangolin Human Brain ResNet checkpoints into vendor/Pangolin..."
  git clone --depth 1 https://github.com/tkzeng/Pangolin.git "${VENDOR_DIR}/Pangolin"
else
  echo "[1/2] Pangolin checkpoints already present at ${VENDOR_DIR}/Pangolin."
fi

if [ "${1:-}" = "--with-pdbs" ]; then
  echo "[2/2] Downloading raw RCSB cryo-EM structures into .pdb_cache/..."
  mkdir -p "${PDB_DIR}"
  for pdb in 6J8E 6J8G 7W9K 7DTD 8FHD 7FBS 8THG; do
    if [ ! -f "${PDB_DIR}/${pdb}.pdb.gz" ]; then
      echo "  -> Fetching ${pdb}.pdb.gz"
      curl -sSL "https://files.rcsb.org/download/${pdb}.pdb.gz" -o "${PDB_DIR}/${pdb}.pdb.gz"
    fi
  done
else
  echo "[2/2] Skipping raw PDB download (pass --with-pdbs to rebuild cryo-EM tables from raw PDBs)."
fi

echo "External model setup complete."
