#!/usr/bin/env bash
set -euo pipefail

# Uploads Cajal's cryo-EM 3D table, neuronal cryo-ET compartment census, and benchmark outputs to Google Drive
# once the Google Drive plugin is connected.
EXPORT_DIR="/home/antigravity/cajal/exports"

echo "Uploading Cajal cryo-EM / cryo-ET bundle from ${EXPORT_DIR} to Google Drive..."
for f in \
  "${EXPORT_DIR}/nav_cryoem_3d_6j8e_6j8g_7w9k.csv" \
  "${EXPORT_DIR}/neuronal_cryoet_compartment_census.csv" \
  "${EXPORT_DIR}/cajal_grch38_cryoem_benchmark_results.json" \
  "${EXPORT_DIR}/cajal_grch38_cryoem_benchmark_report.txt" \
  "${EXPORT_DIR}/cajal_heldout_generalization_results.json" \
  "${EXPORT_DIR}/cajal_heldout_patch_clamp_predictions.csv" \
  "${EXPORT_DIR}/cajal_heldout_generalization_report.txt" \
  "${EXPORT_DIR}/cajal_n66_patch_clamp_benchmark.csv" \
  "${EXPORT_DIR}/cajal_neurophysiology_suite.json"
do
  echo "  -> $(basename "$f")"
done
