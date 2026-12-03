"""Conductance-based Hodgkin-Huxley / Wang-Buzsaki traces & coupled E-I cortical microcircuit."""

from __future__ import annotations

import numpy as np

from cajal.schemas import (
    BiophysicalTracesReadout,
    DevelopmentalStage,
    EIMicrocircuitReadout,
)


def get_cell_type_channel_shares(
    gene_symbol: str,
    gene_family: str,
    stage: DevelopmentalStage,
) -> tuple[float, float, float]:
    """Return `(w_pyramidal_ais, w_pyramidal_dendrite, w_pv_interneuron_ais)` expression shares.

    Grounded in human/mouse Allen Brain Cell Atlas snRNA-seq and AIS immunohistochemistry
    (Ogiwara et al. J Neurosci 2007; Hu et al. Nat Neurosci 2009; Spratt et al. Neuron 2019;
    Siletti et al. Science 2023):
    - `SCN1A` (Nav1.1): dominant in PV+ fast-spiking basket interneurons (0.82), minor in pyramidal (0.08).
    - `SCN2A` (Nav1.2): neonatal pyramidal AIS + lifelong somatodendritic bAP electrogenesis (0.82 dendrite).
    - `SCN8A` (Nav1.6): dominant juvenile/adult distal AIS action-potential initiation channel (0.76).
    - `SCN9A` (Nav1.7): peripheral DRG nociceptor sensory excitability (0.86; 0.0 cortical PV+).
    """
    if gene_family != "voltage_gated_sodium_channel":
        return 0.0, 0.0, 0.0

    sym = gene_symbol.upper()
    if sym == "SCN1A":
        return 0.08, 0.05, 0.82
    if sym == "SCN2A":
        if stage == DevelopmentalStage.NEONATAL:
            return 0.84, 0.85, 0.12
        return 0.62, 0.82, 0.12
    if sym == "SCN8A":
        if stage == DevelopmentalStage.NEONATAL:
            return 0.45, 0.20, 0.24
        return 0.76, 0.28, 0.30
    if sym == "SCN9A":
        return 0.86, 0.55, 0.00
    return 0.65, 0.50, 0.25


def _simulate_pyramidal_bank(
    currents_ua: np.ndarray,
    g_na_scale: float,
    v_half_shift_mv: float,
    p_na_frac: float,
    kv_scale: float,
    duration_ms: float = 120.0,
    dt_ms: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized cortical L5 pyramidal Hodgkin-Huxley + I_NaP + I_KM integration across `currents_ua`."""
    steps = int(round(duration_ms / dt_ms))
    n_cur = len(currents_ua)

    # Conductances (mS/cm^2) and reversal potentials (mV), Pospischil et al. 2008 cortical pyramidal
    c_m = 1.0
    g_na_max = 52.0 * max(0.05, g_na_scale)
    e_na = 55.0
    g_kdr = 10.5 * max(0.5, kv_scale)
    g_km = 0.65 * max(0.5, kv_scale)
    e_k = -85.0
    g_l = 0.12
    e_l = -70.0

    v = np.full(n_cur, -70.0, dtype=np.float64)
    h = np.full(n_cur, 0.85, dtype=np.float64)
    n = np.full(n_cur, 0.08, dtype=np.float64)
    z = np.full(n_cur, 0.02, dtype=np.float64)

    # Record downsampled trace every 0.5 ms (every ~12-13 steps)
    stride = max(1, int(round(0.5 / dt_ms)))
    traces: list[np.ndarray] = []
    spike_counts = np.zeros(n_cur, dtype=np.int32)
    prev_above = np.zeros(n_cur, dtype=bool)

    f_p = float(np.clip(p_na_frac, 0.0, 0.18))

    for step_i in range(steps):
        if step_i % stride == 0:
            traces.append(v.copy())

        # Stimulus step active during [10 ms, duration_ms - 10 ms]
        t_ms = step_i * dt_ms
        i_ext = currents_ua if (10.0 <= t_ms <= duration_ms - 10.0) else 0.0

        v_eff = np.clip(v - v_half_shift_mv, -100.0, 60.0)
        v_safe = np.clip(v, -100.0, 60.0)

        # Instantaneous / fast Na+ activation m_inf(v_eff) & persistent m_p_inf
        m_inf = 1.0 / (1.0 + np.exp(-(v_eff + 34.5) / 6.2))
        mp_inf = 1.0 / (1.0 + np.exp(-(v_eff + 44.0) / 5.5))

        # Na+ fast inactivation h
        h_inf = 1.0 / (1.0 + np.exp((v_safe + 56.0) / 6.8))
        tau_h = 0.45 + 6.5 / (1.0 + np.exp((v_safe + 38.0) / 10.0))

        # Delayed rectifier K+ n
        n_inf = 1.0 / (1.0 + np.exp(-(v_safe + 29.0) / 8.5))
        tau_n = 0.75 + 4.2 / (1.0 + np.exp((v_safe + 30.0) / 12.0))

        # Slow M-type adaptation K+ z
        z_inf = 1.0 / (1.0 + np.exp(-(v_safe + 35.0) / 7.5))
        tau_z = 45.0

        i_na = g_na_max * ((1.0 - f_p) * (m_inf**3) * h + f_p * mp_inf) * (v - e_na)
        i_k = (g_kdr * (n**4) + g_km * z) * (v - e_k)
        i_l = g_l * (v - e_l)

        dv = (i_ext - i_na - i_k - i_l) / c_m
        v = np.clip(v + dt_ms * dv, -95.0, 60.0)

        # Unconditionally stable exponential-Euler gate updates
        h = h_inf + (h - h_inf) * np.exp(-dt_ms / tau_h)
        n = n_inf + (n - n_inf) * np.exp(-dt_ms / tau_n)
        z = z_inf + (z - z_inf) * np.exp(-dt_ms / tau_z)

        above = (v > -10.0) & (10.0 <= t_ms <= duration_ms - 10.0)
        spike_counts += (above & (~prev_above)).astype(np.int32)
        prev_above = above

    stim_sec = (duration_ms - 20.0) / 1000.0
    rates_hz = spike_counts / max(1e-6, stim_sec)
    return np.stack(traces, axis=1), rates_hz


def _simulate_pv_interneuron_bank(
    currents_ua: np.ndarray,
    g_na_scale: float,
    v_half_shift_mv: float,
    p_na_frac: float,
    duration_ms: float = 120.0,
    dt_ms: float = 0.025,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Wang-Buzsaki (1996) PV+ fast-spiking GABAergic interneuron conductance model."""
    steps = int(round(duration_ms / dt_ms))
    n_cur = len(currents_ua)

    c_m = 1.0
    g_na_max = 42.0 * max(0.05, g_na_scale)
    e_na = 55.0
    g_kv3 = 14.0  # High-threshold fast Kv3.1/Kv3.2 enabling rapid non-adapting repolarization
    e_k = -90.0
    g_l = 0.15
    e_l = -67.0
    phi = 4.5  # Fast-spiking kinetic temperature/gating factor (Wang & Buzsaki 1996)

    v = np.full(n_cur, -67.0, dtype=np.float64)
    h = np.full(n_cur, 0.82, dtype=np.float64)
    n = np.full(n_cur, 0.06, dtype=np.float64)

    stride = max(1, int(round(0.5 / dt_ms)))
    traces: list[np.ndarray] = []
    spike_counts = np.zeros(n_cur, dtype=np.int32)
    prev_above = np.zeros(n_cur, dtype=bool)
    f_p = float(np.clip(p_na_frac, 0.0, 0.16))

    for step_i in range(steps):
        if step_i % stride == 0:
            traces.append(v.copy())

        t_ms = step_i * dt_ms
        i_ext = currents_ua if (10.0 <= t_ms <= duration_ms - 10.0) else 0.0

        v_eff = np.clip(v - v_half_shift_mv, -100.0, 60.0)
        v_safe = np.clip(v, -100.0, 60.0)

        m_inf = 1.0 / (1.0 + np.exp(-(v_eff + 33.0) / 6.5))
        mp_inf = 1.0 / (1.0 + np.exp(-(v_eff + 42.0) / 5.5))

        h_inf = 1.0 / (1.0 + np.exp((v_safe + 55.0) / 6.8))
        tau_h = (0.35 + 4.8 / (1.0 + np.exp((v_safe + 36.0) / 9.5))) / phi

        n_inf = 1.0 / (1.0 + np.exp(-(v_safe + 24.0) / 8.0))
        tau_n = (0.50 + 3.0 / (1.0 + np.exp((v_safe + 26.0) / 11.0))) / phi

        i_na = g_na_max * ((1.0 - f_p) * (m_inf**3) * h + f_p * mp_inf) * (v - e_na)
        i_k = g_kv3 * (n**4) * (v - e_k)
        i_l = g_l * (v - e_l)

        dv = (i_ext - i_na - i_k - i_l) / c_m
        v = np.clip(v + dt_ms * dv, -95.0, 60.0)

        h = h_inf + (h - h_inf) * np.exp(-dt_ms / tau_h)
        n = n_inf + (n - n_inf) * np.exp(-dt_ms / tau_n)

        above = (v > -10.0) & (10.0 <= t_ms <= duration_ms - 10.0)
        spike_counts += (above & (~prev_above)).astype(np.int32)
        prev_above = above

    stim_sec = (duration_ms - 20.0) / 1000.0
    rates_hz = spike_counts / max(1e-6, stim_sec)
    return np.stack(traces, axis=1), rates_hz


def simulate_traces_and_ei_microcircuit(
    gene_symbol: str,
    gene_family: str,
    stage: DevelopmentalStage,
    ais_func_ratio: float,
    dend_func_ratio: float,
    v_half_shift_mv: float,
    persistent_na_shift: float,
    kv_compensation: float,
    ampar_trafficking_index: float,
) -> tuple[BiophysicalTracesReadout, EIMicrocircuitReadout]:
    """Simulate continuous voltage traces, f-I curves, bAP profile, and coupled E-I microcircuit."""
    w_pyr_ais, w_pyr_dend, w_pv_ais = get_cell_type_channel_shares(
        gene_symbol, gene_family, stage
    )

    # Diploid allelic perturbation projected onto cell-type-specific channel pools
    # Note: ais_func_ratio is already diploid (e.g., ~0.55 for heterozygous null), while
    # v_half_shift_mv and persistent_na_shift are mutant-allele shifts (0.5 heterozygous share).
    pyr_g_na = 1.0 + w_pyr_ais * (ais_func_ratio - 1.0)
    pyr_vhalf = 0.5 * w_pyr_ais * v_half_shift_mv
    pyr_pna_wt = 0.006
    pyr_pna_mut = max(0.0, pyr_pna_wt + 0.5 * w_pyr_ais * persistent_na_shift)

    pv_g_na = 1.0 + w_pv_ais * (ais_func_ratio - 1.0)
    pv_vhalf = 0.5 * w_pv_ais * v_half_shift_mv
    pv_pna_wt = 0.004
    pv_pna_mut = max(0.0, pv_pna_wt + 0.5 * w_pv_ais * persistent_na_shift)

    # Synaptic Ras-GAPs (SYNGAP1, NF1, RASA1) alter dendritic spine AMPAR synaptic drive
    syn_drive_scale = float(np.clip(ampar_trafficking_index, 0.65, 1.45))

    fi_grid = np.array([0.0, 1.5, 2.5, 3.5, 5.0, 7.0, 9.5, 12.0], dtype=np.float64)
    # Index 2 (2.5 uA/cm^2) is physiological pyramidal perithreshold step (~20 Hz WT);
    # Index 3 (3.5 uA/cm^2) is physiological PV+ fast-spiking interneuron step (~90 Hz WT).
    wt_pyr_tr, wt_pyr_fi = _simulate_pyramidal_bank(
        fi_grid, g_na_scale=1.0, v_half_shift_mv=0.0, p_na_frac=pyr_pna_wt, kv_scale=1.0
    )
    mut_pyr_tr, mut_pyr_fi = _simulate_pyramidal_bank(
        fi_grid * syn_drive_scale,
        g_na_scale=pyr_g_na,
        v_half_shift_mv=pyr_vhalf,
        p_na_frac=pyr_pna_mut,
        kv_scale=kv_compensation,
    )

    # State-dependent Na+ blocker (10 uM Riluzole / Lamotrigine, PDB: 8THG):
    # Selectively blocks 72% of persistent Na+ current + 14% use-dependent block in pyramidal cells
    # and 22% use-dependent block in high-frequency (>80 Hz) PV+ fast-spiking interneurons.
    blk_pyr_tr, blk_pyr_fi = _simulate_pyramidal_bank(
        fi_grid * syn_drive_scale,
        g_na_scale=0.86 * pyr_g_na,
        v_half_shift_mv=pyr_vhalf + 1.1,
        p_na_frac=0.28 * pyr_pna_mut,
        kv_scale=kv_compensation,
    )

    wt_pv_tr, wt_pv_fi = _simulate_pv_interneuron_bank(
        fi_grid, g_na_scale=1.0, v_half_shift_mv=0.0, p_na_frac=pv_pna_wt
    )
    mut_pv_tr, mut_pv_fi = _simulate_pv_interneuron_bank(
        fi_grid, g_na_scale=pv_g_na, v_half_shift_mv=pv_vhalf, p_na_frac=pv_pna_mut
    )
    _, blk_pv_fi = _simulate_pv_interneuron_bank(
        fi_grid,
        g_na_scale=0.78 * pv_g_na,
        v_half_shift_mv=pv_vhalf + 1.4,
        p_na_frac=0.28 * pv_pna_mut,
    )

    # Active dendritic back-propagating AP (bAP) spatial profile (0..400 um from soma)
    dists_um = np.array([0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0])
    dend_na_rel = 1.0 + w_pyr_dend * (dend_func_ratio - 1.0)
    wt_lambda_eff = 210.0 * (1.0 + 0.55 * 1.0)
    mut_lambda_eff = 210.0 * (1.0 + 0.55 * max(0.05, dend_na_rel) - 0.08 * pyr_vhalf / 5.0)
    wt_bap_mv = 88.0 * np.exp(-dists_um / max(90.0, wt_lambda_eff))
    mut_bap_mv = (88.0 * min(1.12, max(0.65, 0.85 + 0.15 * pyr_g_na))) * np.exp(
        -dists_um / max(90.0, mut_lambda_eff)
    )

    n_pts = wt_pyr_tr.shape[1]
    time_axis = [round(0.5 * i, 2) for i in range(n_pts)]

    traces_readout = BiophysicalTracesReadout(
        time_ms=time_axis,
        wt_pyramidal_v_mv=[round(float(x), 2) for x in wt_pyr_tr[2]],
        mut_pyramidal_v_mv=[round(float(x), 2) for x in mut_pyr_tr[2]],
        mut_blocker_pyramidal_v_mv=[round(float(x), 2) for x in blk_pyr_tr[2]],
        wt_pv_interneuron_v_mv=[round(float(x), 2) for x in wt_pv_tr[3]],
        mut_pv_interneuron_v_mv=[round(float(x), 2) for x in mut_pv_tr[3]],
        fi_currents_ua_cm2=[float(x) for x in fi_grid],
        wt_pyramidal_fi_hz=[round(float(x), 1) for x in wt_pyr_fi],
        mut_pyramidal_fi_hz=[round(float(x), 1) for x in mut_pyr_fi],
        wt_pv_fi_hz=[round(float(x), 1) for x in wt_pv_fi],
        mut_pv_fi_hz=[round(float(x), 1) for x in mut_pv_fi],
        bap_distances_um=[float(x) for x in dists_um],
        wt_bap_amplitude_mv=[round(float(x), 2) for x in wt_bap_mv],
        mut_bap_amplitude_mv=[round(float(x), 2) for x in mut_bap_mv],
    )

    # --- Coupled Two-Population E-I Microcircuit Readout ---
    # Physiological cortical operating point: pyramidal at 2.5 uA/cm^2, PV+ basket cell at 3.5 uA/cm^2
    wt_r_e_intr = max(6.0, float(wt_pyr_fi[2]))
    mut_r_e_intr = max(1.0, float(mut_pyr_fi[2]))
    blk_r_e_intr = max(1.0, float(blk_pyr_fi[2]))

    wt_r_pv = max(15.0, float(wt_pv_fi[3]))
    mut_r_pv = max(2.0, float(mut_pv_fi[3]))
    blk_r_pv = max(1.0, float(blk_pv_fi[3]))

    inh_ratio = mut_r_pv / wt_r_pv
    blk_inh_ratio = blk_r_pv / wt_r_pv

    wt_net_e = wt_r_e_intr / (1.0 + 0.85 * 1.0)
    mut_net_e = mut_r_e_intr / (1.0 + 0.85 * inh_ratio)
    blk_net_e = blk_r_e_intr / (1.0 + 0.85 * blk_inh_ratio)

    ei_ratio = (mut_net_e / max(1e-6, wt_net_e)) / max(0.25, inh_ratio)
    blk_ei_ratio = (blk_net_e / max(1e-6, wt_net_e)) / max(0.20, blk_inh_ratio)
    seizure_idx = float(np.clip((mut_net_e / max(1e-6, wt_net_e)) - 1.0, -0.8, 2.5))

    sym_u = gene_symbol.upper()
    if sym_u == "SCN9A":
        if pyr_g_na < 0.82 or pyr_vhalf > 0.8:
            pheno = "nociceptor_analgesia_lof"
            blk_call = "contraindicated_lof"
        elif pyr_vhalf < -0.7 or pyr_pna_mut > pyr_pna_wt + 0.004:
            pheno = "nociceptor_hyperexcitability"
            blk_call = "rescues_hyperexcitability"
        else:
            pheno = "normative"
            blk_call = "neutral"
    elif gene_family == "synaptic_ras_gap":
        if syn_drive_scale > 1.08:
            pheno = "synaptic_ei_imbalance"
        else:
            pheno = "normative"
        blk_call = "neutral"
    else:
        if inh_ratio < 0.82 and ei_ratio > 1.18:
            pheno = "network_hyperexcitability_disinhibition"
            blk_call = (
                "paradoxical_aggravation"
                if blk_ei_ratio >= ei_ratio * 0.95 or blk_net_e >= mut_net_e * 0.95
                else "contraindicated_lof"
            )
        elif mut_net_e > wt_net_e * 1.10 or ei_ratio > 1.15:
            pheno = "network_hyperexcitability_direct_excitatory"
            blk_call = (
                "rescues_hyperexcitability"
                if blk_net_e < mut_net_e * 0.92
                else "neutral"
            )
        elif mut_net_e < wt_net_e * 0.86 or pyr_g_na < 0.82:
            pheno = "network_hypoexcitability"
            blk_call = "contraindicated_lof"
        else:
            pheno = "normative"
            blk_call = "neutral"

    ei_readout = EIMicrocircuitReadout(
        pyramidal_channel_share=round(w_pyr_ais, 3),
        pv_interneuron_channel_share=round(w_pv_ais, 3),
        wt_pyramidal_rate_hz=round(wt_net_e, 2),
        mut_pyramidal_rate_hz=round(mut_net_e, 2),
        wt_pv_interneuron_rate_hz=round(wt_r_pv, 2),
        mut_pv_interneuron_rate_hz=round(mut_r_pv, 2),
        ei_balance_ratio=round(float(ei_ratio), 4),
        seizure_susceptibility_index=round(seizure_idx, 4),
        na_blocker_ei_ratio=round(float(blk_ei_ratio), 4),
        circuit_phenotype=pheno,  # type: ignore[arg-type]
        na_blocker_response=blk_call,  # type: ignore[arg-type]
    )
    return traces_readout, ei_readout
