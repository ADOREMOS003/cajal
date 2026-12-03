"""Two-speed neuronal compartment plant coupling UOT molecular turnover to fast physiology."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cajal.schemas import (
    Compartment,
    CompartmentSummary,
    DeltaThetaBundle,
    ElectrophysiologyReadout,
    HeadSlot,
    MechanismAttribution,
    ParameterShift,
    PhysiologyReportCard,
    SpineStructureReadout,
    TranscriptModel,
    VariantSpec,
    Zygosity,
)

COMPARTMENT_ORDER: tuple[Compartment, ...] = (
    Compartment.SOMA,
    Compartment.AIS,
    Compartment.PROXIMAL_DENDRITE,
    Compartment.DISTAL_DENDRITE,
    Compartment.SPINE,
    Compartment.BOUTON,
)

# Undirected edges on the canonical 6-compartment neuronal tree
GRAPH_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),  # SOMA <-> AIS
    (1, 5),  # AIS <-> BOUTON
    (0, 2),  # SOMA <-> PROXIMAL_DENDRITE
    (2, 3),  # PROXIMAL_DENDRITE <-> DISTAL_DENDRITE
    (3, 4),  # DISTAL_DENDRITE <-> SPINE
)


@dataclass
class AlleleParams:
    """Resolved scalar biophysical rates for a single allele inside the compartment plant."""

    te_rate: float
    mrna_decay: float
    prot_decay: float
    mrna_transport_cost: float
    capture_cost: float
    ca_txn_gain: float
    unit_activity: float
    v_half_shift_mv: float
    persistent_na_shift: float
    psd_pdz_retention: float
    template_integrity: float


@dataclass
class SingleRunResult:
    """Deterministic simulation outputs for a single Monte Carlo parameter realization."""

    wt_prot: np.ndarray
    mut_total_prot: np.ndarray
    func_ratio: np.ndarray
    turnover_flux: np.ndarray
    ap_thresh_shift_mv: float
    firing_gain_ratio: float
    dendritic_bap_ratio: float
    kv_compensation: float
    psd_fold: float
    spine_vol_fold: float
    ampar_index: float


class CompartmentPlant:
    """Simulates allele-resolved compartment turnover (slow) coupled to ephys & spine readouts."""

    def __init__(self, n_mc_samples: int = 48, seed: int = 7) -> None:
        self.n_mc_samples = n_mc_samples
        self.seed = seed

    def simulate_report(
        self,
        variant: VariantSpec,
        transcript: TranscriptModel,
        delta_theta: DeltaThetaBundle,
    ) -> PhysiologyReportCard:
        rng = np.random.default_rng(self.seed)
        mc_runs: list[SingleRunResult] = []

        for sample_idx in range(self.n_mc_samples):
            noise_scale = 0.0 if sample_idx == 0 else 1.0
            sampled_shifts = self._sample_shifts(delta_theta.shifts, rng, noise_scale)
            run = self._run_single(
                transcript=transcript,
                delta_theta=delta_theta,
                sampled_shifts=sampled_shifts,
                enable_feedback=delta_theta.context.enable_homeostatic_feedback,
            )
            mc_runs.append(run)

        compartments = self._aggregate_compartments(mc_runs)
        ephys = self._aggregate_ephys(mc_runs, transcript.gene_family)
        spine = self._aggregate_spine(mc_runs)
        attribution = self._compute_attribution(transcript, delta_theta, mc_runs[0])

        from cajal.plant.biophysical_traces import simulate_traces_and_ei_microcircuit

        det_wt_p = self._extract_allele_params(
            self._sample_shifts(delta_theta.shifts, np.random.default_rng(0), 0.0),
            is_mutant=False,
        )
        det_mut_p = self._extract_allele_params(
            self._sample_shifts(delta_theta.shifts, np.random.default_rng(0), 0.0),
            is_mutant=True,
        )
        _ = det_wt_p  # WT reference extracted inside det_mut_p shifts
        ais_ratio = float(mc_runs[0].func_ratio[1])
        dend_ratio = float(0.5 * (mc_runs[0].func_ratio[2] + mc_runs[0].func_ratio[3]))
        traces_ro, ei_ro = simulate_traces_and_ei_microcircuit(
            gene_symbol=transcript.gene_symbol,
            gene_family=transcript.gene_family,
            stage=delta_theta.context.developmental_stage,
            ais_func_ratio=ais_ratio,
            dend_func_ratio=dend_ratio,
            v_half_shift_mv=det_mut_p.v_half_shift_mv,
            persistent_na_shift=det_mut_p.persistent_na_shift,
            kv_compensation=ephys.homeostatic_kv_compensation_mean,
            ampar_trafficking_index=spine.ampar_trafficking_index_mean,
        )

        return PhysiologyReportCard(
            variant=variant,
            context=delta_theta.context,
            delta_theta=delta_theta,
            compartments=compartments,
            electrophysiology=ephys,
            spine_structure=spine,
            attribution=attribution,
            ei_microcircuit=ei_ro,
            biophysical_traces=traces_ro,
        )

    @staticmethod
    def _sample_shifts(
        shifts: list[ParameterShift],
        rng: np.random.Generator,
        noise_scale: float,
    ) -> dict[str, tuple[float, float]]:
        """Return mapping `parameter_name -> (wt_value, sampled_mut_value)`."""
        out: dict[str, tuple[float, float]] = {}
        for s in shifts:
            eps = float(rng.normal(0.0, s.delta_std)) * noise_scale
            mut_val = s.wt_value + s.delta_mean + eps
            out[s.parameter_name] = (s.wt_value, mut_val)
        return out

    def _extract_allele_params(
        self,
        sampled: dict[str, tuple[float, float]],
        is_mutant: bool,
    ) -> AlleleParams:
        idx = 1 if is_mutant else 0

        def _val(name: str, default: float, minimum: float | None = None) -> float:
            pair = sampled.get(name)
            v = pair[idx] if pair is not None else default
            return max(minimum, v) if minimum is not None else v

        wt_vhalf = sampled.get("nav_v_half_act_mv", (-32.0, -32.0))[0]
        cur_vhalf = _val("nav_v_half_act_mv", -32.0)
        wt_pna = sampled.get("nav_persistent_current_frac", (0.015, 0.015))[0]
        cur_pna = _val("nav_persistent_current_frac", 0.015, minimum=0.0)

        return AlleleParams(
            te_rate=_val("translation_efficiency_rate", 1.0, minimum=0.05),
            mrna_decay=_val("mrna_decay_rate_hr", 0.09, minimum=0.01),
            prot_decay=_val("protein_decay_rate_hr", 0.05, minimum=0.008),
            mrna_transport_cost=_val("dendritic_mrna_transport_cost", 0.80, minimum=0.15),
            capture_cost=_val("target_compartment_capture_cost", 0.45, minimum=0.12),
            ca_txn_gain=_val("ca_activity_txn_gain", 0.90, minimum=0.10),
            unit_activity=_val("intrinsic_unit_activity", 1.0, minimum=0.0),
            v_half_shift_mv=(cur_vhalf - wt_vhalf) if is_mutant else 0.0,
            persistent_na_shift=(cur_pna - wt_pna) if is_mutant else 0.0,
            psd_pdz_retention=_val("psd_pdz_retention", 1.0, minimum=0.05),
            template_integrity=_val("cryo_et_template_integrity", 1.0, minimum=0.05),
        )

    def _integrate_diploid_plant(
        self,
        allele_a: AlleleParams,
        allele_b: AlleleParams,
        gene_family: str,
        hours: float,
        enable_feedback: bool,
        wt_baseline_ais_func: float | None = None,
        init_per_allele: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, tuple[np.ndarray, np.ndarray]]:
        """Integrate slow compartment ODEs with UOT source/sink/transport and Ca2+ feedback."""
        dt = 0.20
        steps = max(20, int(hours / dt))

        if init_per_allele is not None:
            mrna_a = init_per_allele[0].copy()
            mrna_b = init_per_allele[0].copy()
            prot_a = init_per_allele[1].copy()
            prot_b = init_per_allele[1].copy()
        else:
            mrna_a = np.zeros(6, dtype=np.float64)
            mrna_b = np.zeros(6, dtype=np.float64)
            prot_a = np.zeros(6, dtype=np.float64)
            prot_b = np.zeros(6, dtype=np.float64)
            mrna_a[0] = 0.5
            mrna_b[0] = 0.5

        kv_scale = 1.0
        ca_signal = 1.0

        target_idx = 1 if gene_family == "voltage_gated_sodium_channel" else 4
        from cajal.data.cryoet_census import get_cryoet_plant_vectors

        ribosome_weights, proteasome_multipliers, _ = get_cryoet_plant_vectors()

        def _step_allele(
            mrna: np.ndarray,
            prot: np.ndarray,
            p: AlleleParams,
            ca_level: float,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            d_mrna = np.zeros(6, dtype=np.float64)
            d_prot = np.zeros(6, dtype=np.float64)

            # Somatic Ca2+-coupled transcription (half-diploid dosage = 0.5 per allele)
            d_mrna[0] += 0.5 * p.ca_txn_gain * (0.65 + 0.35 * ca_level)

            # Graph mRNA transport (soma -> dendritic arbor inversely proportional to transport cost)
            mrna_diff_rate = 0.22 / p.mrna_transport_cost
            for u, v in GRAPH_EDGES:
                edge_rate = mrna_diff_rate if v in (2, 3, 4) else 0.04
                flux = edge_rate * (mrna[u] - 0.85 * mrna[v])
                d_mrna[u] -= flux
                d_mrna[v] += flux

            # UOT mRNA sink (degradation + NMD)
            d_mrna -= p.mrna_decay * mrna

            # UOT protein source grounded in EMPIAR-10804 / EMD-14179 / EMPIAR-12109 ribosome & polysome census
            synthesis = p.te_rate * ribosome_weights * mrna
            d_prot += synthesis

            # Directed protein trafficking & anchoring bias on compartment graph
            for u, v in GRAPH_EDGES:
                forward_bias = 1.0
                if v == target_idx:
                    forward_bias = 1.35 / p.capture_cost
                elif u == target_idx:
                    forward_bias = 0.35 * p.capture_cost
                p_flux = 0.16 * (forward_bias * prot[u] - 0.55 * prot[v])
                d_prot[u] -= p_flux
                d_prot[v] += p_flux

            # UOT protein sink grounded in EMD-2830 in-situ 26S proteasome density & substrate-engaged state
            degradation = p.prot_decay * proteasome_multipliers * prot
            d_prot -= degradation

            new_mrna = np.maximum(0.0, mrna + dt * d_mrna)
            new_prot = np.maximum(0.0, prot + dt * d_prot)
            turnover = synthesis + degradation
            return new_mrna, new_prot, turnover

        turnover_a = np.zeros(6, dtype=np.float64)
        turnover_b = np.zeros(6, dtype=np.float64)

        for _ in range(steps):
            mrna_a, prot_a, turnover_a = _step_allele(mrna_a, prot_a, allele_a, ca_signal)
            mrna_b, prot_b, turnover_b = _step_allele(mrna_b, prot_b, allele_b, ca_signal)

            if enable_feedback and wt_baseline_ais_func is not None:
                if gene_family == "voltage_gated_sodium_channel":
                    func_ais = (
                        prot_a[1] * allele_a.unit_activity
                        + prot_b[1] * allele_b.unit_activity
                    )
                    rel_na = func_ais / max(1e-6, wt_baseline_ais_func)
                    kv_target = np.clip(0.55 + 0.45 * rel_na, 0.62, 1.35)
                    kv_scale += dt * 0.08 * (kv_target - kv_scale)
                    ca_signal = np.clip(rel_na / max(0.4, kv_scale), 0.5, 1.6)
                elif gene_family == "synaptic_ras_gap":
                    func_spine = (
                        prot_a[4] * allele_a.unit_activity * allele_a.psd_pdz_retention
                        + prot_b[4] * allele_b.unit_activity * allele_b.psd_pdz_retention
                    )
                    rel_gap = func_spine / max(1e-6, wt_baseline_ais_func)
                    ca_signal = np.clip(1.35 - 0.35 * rel_gap, 0.7, 1.5)
                    kv_target = np.clip(1.0 - 0.12 * (1.0 - rel_gap), 0.80, 1.15)
                    kv_scale += dt * 0.05 * (kv_target - kv_scale)

        total_prot = prot_a + prot_b
        if gene_family == "synaptic_ras_gap":
            func_prot = (
                prot_a * allele_a.unit_activity * allele_a.psd_pdz_retention
                + prot_b * allele_b.unit_activity * allele_b.psd_pdz_retention
            )
        else:
            func_prot = prot_a * allele_a.unit_activity + prot_b * allele_b.unit_activity

        return total_prot, func_prot, turnover_a + turnover_b, float(kv_scale), (mrna_a, prot_a)

    def _run_single(
        self,
        transcript: TranscriptModel,
        delta_theta: DeltaThetaBundle,
        sampled_shifts: dict[str, tuple[float, float]],
        enable_feedback: bool,
    ) -> SingleRunResult:
        wt_p = self._extract_allele_params(sampled_shifts, is_mutant=False)
        mut_p = self._extract_allele_params(sampled_shifts, is_mutant=True)

        hours = delta_theta.context.simulation_hours
        fam = transcript.gene_family

        # Equilibrate WT baseline to steady state first
        wt_tot, wt_func, _, _, wt_steady_allele = self._integrate_diploid_plant(
            wt_p, wt_p, fam, max(hours, 72.0), enable_feedback=False
        )

        ref_anchor = wt_func[1] if fam == "voltage_gated_sodium_channel" else wt_func[4]
        allele_1 = (
            wt_p if delta_theta.context.zygosity == Zygosity.HETEROZYGOUS else mut_p
        )
        allele_2 = mut_p

        mut_tot, mut_func, mut_flux, kv_scale, _ = self._integrate_diploid_plant(
            allele_1,
            allele_2,
            fam,
            hours,
            enable_feedback=enable_feedback,
            wt_baseline_ais_func=float(ref_anchor),
            init_per_allele=wt_steady_allele,
        )

        func_ratio = mut_func / np.maximum(wt_func, 1e-6)

        # Fast-layer electrophysiological decode
        if fam == "voltage_gated_sodium_channel":
            # Weight voltage-shift by fraction of functional channels contributed by mutant allele
            mut_weight = (
                0.5 if delta_theta.context.zygosity == Zygosity.HETEROZYGOUS else 1.0
            )
            eff_vhalf_shift = mut_weight * mut_p.v_half_shift_mv * max(0.25, mut_p.unit_activity)
            eff_pna_shift = mut_weight * mut_p.persistent_na_shift * max(0.25, mut_p.unit_activity)

            ais_ratio = float(func_ratio[1])
            dend_ratio = float(0.5 * (func_ratio[2] + func_ratio[3]))

            # Depolarized V1/2 or lost AIS Nav raises threshold; Kv downregulation lowers threshold!
            ap_thresh_shift = (
                0.75 * eff_vhalf_shift
                - 4.2 * (ais_ratio - 1.0)
                - 28.0 * eff_pna_shift
                + 9.5 * (kv_scale - 1.0)
            )
            # Firing rate gain combines intrinsic Nav gating + Kv input-resistance compensation
            firing_gain = float(
                np.clip(
                    1.0
                    - 0.065 * eff_vhalf_shift
                    + 0.42 * (ais_ratio - 1.0)
                    + 4.0 * eff_pna_shift
                    - 1.45 * (kv_scale - 1.0),
                    0.20,
                    2.80,
                )
            )
            # Back-propagating dendritic AP depends directly on somatodendritic Nav1.2 density
            bap_ratio = float(np.clip(0.25 + 0.75 * dend_ratio - 0.03 * eff_vhalf_shift, 0.15, 1.85))

            # Activity-dependent spine trophic effect
            psd_fold = float(np.clip(1.0 + 0.12 * (bap_ratio - 1.0), 0.70, 1.40))
            spine_vol_fold = float(np.clip(1.0 + 0.15 * (bap_ratio - 1.0), 0.65, 1.45))
            ampar_idx = float(np.clip(1.0 + 0.10 * (firing_gain - 1.0), 0.70, 1.45))
        elif fam == "synaptic_ras_gap":
            from cajal.data.cryoet_census import get_cryoet_plant_vectors

            _, _, spine_census = get_cryoet_plant_vectors()
            spine_gap_ratio = float(func_ratio[4])
            gap_deficit = max(-0.5, 1.0 - spine_gap_ratio)

            # Grounded in EMPIAR-12109 (3.4 PSD nanoblocks, 0.076 um^2) & EMPIAR-11984 (54 GluA2-AMPAR/PSD):
            # SynGAP1 loss vacates PSD-95 PDZ slots, recruiting TARP-AMPAR nanoblocks & expanding spine head
            nanoblock_capacity = (spine_census.psd_nanoblock_count or 3.4) / 3.4
            ampar_idx = float(np.clip(1.0 + 0.80 * nanoblock_capacity * gap_deficit, 0.75, 2.20))
            psd_fold = float(np.clip(1.0 + 0.66 * nanoblock_capacity * gap_deficit, 0.75, 1.95))
            spine_vol_fold = float(np.clip(1.0 + 0.77 * nanoblock_capacity * gap_deficit, 0.75, 2.10))

            # Synaptic AMPAR potentiation increases network/synaptic drive & lowers effective rheobase
            ap_thresh_shift = -1.6 * gap_deficit + 4.0 * (kv_scale - 1.0)
            firing_gain = float(
                np.clip(1.0 + 0.34 * gap_deficit - 0.6 * (kv_scale - 1.0), 0.5, 2.0)
            )
            bap_ratio = float(np.clip(1.0 + 0.12 * gap_deficit, 0.8, 1.35))
        else:
            ap_thresh_shift = 0.0
            firing_gain = 1.0
            bap_ratio = 1.0
            psd_fold = 1.0
            spine_vol_fold = 1.0
            ampar_idx = 1.0

        return SingleRunResult(
            wt_prot=wt_tot,
            mut_total_prot=mut_tot,
            func_ratio=func_ratio,
            turnover_flux=mut_flux,
            ap_thresh_shift_mv=float(ap_thresh_shift),
            firing_gain_ratio=firing_gain,
            dendritic_bap_ratio=bap_ratio,
            kv_compensation=kv_scale,
            psd_fold=psd_fold,
            spine_vol_fold=spine_vol_fold,
            ampar_index=ampar_idx,
        )

    @staticmethod
    def _aggregate_compartments(runs: list[SingleRunResult]) -> list[CompartmentSummary]:
        mut_stack = np.stack([r.mut_total_prot for r in runs], axis=0)
        ratio_stack = np.stack([r.func_ratio for r in runs], axis=0)
        flux_mean = np.mean(np.stack([r.turnover_flux for r in runs], axis=0), axis=0)
        wt_ref = runs[0].wt_prot

        summaries: list[CompartmentSummary] = []
        for idx, comp in enumerate(COMPARTMENT_ORDER):
            summaries.append(
                CompartmentSummary(
                    compartment=comp,
                    wt_protein=round(float(wt_ref[idx]), 4),
                    mut_total_protein_mean=round(float(np.mean(mut_stack[:, idx])), 4),
                    mut_total_protein_std=round(float(np.std(mut_stack[:, idx])), 4),
                    functional_activity_ratio_mean=round(float(np.mean(ratio_stack[:, idx])), 4),
                    functional_activity_ratio_std=round(float(np.std(ratio_stack[:, idx])), 4),
                    local_turnover_flux=round(float(flux_mean[idx]), 4),
                )
            )
        return summaries

    @staticmethod
    def _aggregate_ephys(
        runs: list[SingleRunResult],
        gene_family: str,
    ) -> ElectrophysiologyReadout:
        thresh = np.array([r.ap_thresh_shift_mv for r in runs])
        gain = np.array([r.firing_gain_ratio for r in runs])
        bap = np.array([r.dendritic_bap_ratio for r in runs])
        kv = np.array([r.kv_compensation for r in runs])

        mean_gain = float(np.mean(gain))
        mean_bap = float(np.mean(bap))
        mean_kv = float(np.mean(kv))
        mean_thresh = float(np.mean(thresh))

        if gene_family == "synaptic_ras_gap" and mean_gain > 1.08:
            call = "synaptic_dysregulation"
        elif mean_bap < 0.80 and mean_kv < 0.90 and mean_gain > 0.98:
            # Classic Scn2a+/- paradox: dendritic bAP loss + homeostatic Kv reduction -> preserved/elevated f-I slope
            call = "compensated_hyperexcitability"
        elif mean_gain > 1.12 or mean_thresh < -1.8:
            call = "gain_of_function"
        elif mean_gain < 0.88 or mean_thresh > 1.8 or mean_bap < 0.78:
            call = "loss_of_function"
        else:
            call = "neutral"

        return ElectrophysiologyReadout(
            ap_threshold_shift_mv_mean=round(mean_thresh, 4),
            ap_threshold_shift_mv_std=round(float(np.std(thresh)), 4),
            firing_rate_gain_ratio_mean=round(mean_gain, 4),
            firing_rate_gain_ratio_std=round(float(np.std(gain)), 4),
            dendritic_bap_ratio_mean=round(mean_bap, 4),
            dendritic_bap_ratio_std=round(float(np.std(bap)), 4),
            homeostatic_kv_compensation_mean=round(mean_kv, 4),
            functional_call=call,
        )

    @staticmethod
    def _aggregate_spine(runs: list[SingleRunResult]) -> SpineStructureReadout:
        psd = np.array([r.psd_fold for r in runs])
        vol = np.array([r.spine_vol_fold for r in runs])
        ampar = np.array([r.ampar_index for r in runs])

        mean_vol = float(np.mean(vol))
        if mean_vol > 1.15:
            state = "premature_maturation"
        elif mean_vol < 0.88:
            state = "hypotrophic"
        else:
            state = "normative"

        return SpineStructureReadout(
            psd_area_fold_change_mean=round(float(np.mean(psd)), 4),
            psd_area_fold_change_std=round(float(np.std(psd)), 4),
            spine_volume_fold_change_mean=round(mean_vol, 4),
            spine_volume_fold_change_std=round(float(np.std(vol)), 4),
            ampar_trafficking_index_mean=round(float(np.mean(ampar)), 4),
            spine_maturation_state=state,
        )

    def _compute_attribution(
        self,
        transcript: TranscriptModel,
        delta_theta: DeltaThetaBundle,
        full_run: SingleRunResult,
    ) -> MechanismAttribution:
        """Counterfactual single-branch knockouts to attribute phenotype magnitude."""
        base_map = {s.parameter_name: (s.wt_value, s.mut_value) for s in delta_theta.shifts}

        def _ablate_slots(slots_to_zero: set[HeadSlot], feedback: bool) -> SingleRunResult:
            ablated: dict[str, tuple[float, float]] = {}
            for s in delta_theta.shifts:
                if s.head_slot in slots_to_zero:
                    ablated[s.parameter_name] = (s.wt_value, s.wt_value)
                else:
                    ablated[s.parameter_name] = base_map[s.parameter_name]
            return self._run_single(transcript, delta_theta, ablated, enable_feedback=feedback)

        def _metric(r: SingleRunResult) -> np.ndarray:
            return np.array(
                [
                    r.firing_gain_ratio - 1.0,
                    r.dendritic_bap_ratio - 1.0,
                    r.spine_vol_fold - 1.0,
                    0.15 * r.ap_thresh_shift_mv,
                ]
            )

        full_vec = _metric(full_run)
        no_splice_kin = _ablate_slots(
            {HeadSlot.FAST_SPLICE_KINETICS}, delta_theta.context.enable_homeostatic_feedback
        )
        no_sink = _ablate_slots(
            {HeadSlot.UOT_SINK}, delta_theta.context.enable_homeostatic_feedback
        )
        no_source_trans = _ablate_slots(
            {HeadSlot.UOT_SOURCE, HeadSlot.TRANSPORT_COST, HeadSlot.CA_TO_TXN},
            delta_theta.context.enable_homeostatic_feedback,
        )
        no_feedback = _ablate_slots(set(), feedback=False)

        raw_impacts = {
            "splicing_and_kinetics": float(np.linalg.norm(full_vec - _metric(no_splice_kin))),
            "turnover_and_nmd_sink": float(np.linalg.norm(full_vec - _metric(no_sink))),
            "translation_transport_txn": float(
                np.linalg.norm(full_vec - _metric(no_source_trans))
            ),
            "homeostatic_compensation": float(np.linalg.norm(full_vec - _metric(no_feedback))),
        }
        total = sum(raw_impacts.values())
        if total < 1e-8:
            norm_impacts = {k: 0.25 for k in raw_impacts}
            primary = "none"
        else:
            norm_impacts = {k: round(v / total, 4) for k, v in raw_impacts.items()}
            primary = max(norm_impacts, key=lambda k: norm_impacts[k])

        # Homeostatic reversal: uncompensated firing drops (<1), compensated firing rebounds (>0.98)
        reversal = bool(
            no_feedback.firing_gain_ratio < 0.90 and full_run.firing_gain_ratio >= 0.98
        )
        return MechanismAttribution(
            branch_contributions=norm_impacts,
            primary_driver=primary,
            homeostatic_reversal_detected=reversal,
        )
