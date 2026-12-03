"""Typed schemas for Cajal's sequence-to-parameter compiler and compartment plant."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Compartment(StrEnum):
    """Canonical subcellular compartments on the neuronal compartment graph."""

    SOMA = "soma"
    AIS = "axon_initial_segment"
    PROXIMAL_DENDRITE = "proximal_dendrite"
    DISTAL_DENDRITE = "distal_dendrite"
    SPINE = "spine"
    BOUTON = "bouton"


class HeadSlot(StrEnum):
    """Seven plug-in head slots of the Cajal sequence-to-parameter compiler."""

    UOT_SOURCE = "uot_source"  # 5'UTR & codons -> translation efficiency (RiboNN, Optimus 5-Prime)
    UOT_SINK = "uot_sink"  # mRNA half-life, NMD, degrons -> decay rate (Saluki, Orthrus, ESM)
    TRANSPORT_COST = "transport_cost"  # 3'UTR & protein targeting -> graph transport cost (DeepLoc 2)
    CA_TO_TXN = "ca_to_txn"  # Enhancer/promoter -> Ca2+-coupled transcription gain (Borzoi, AlphaGenome)
    FAST_SPLICE_KINETICS = "fast_splice_kinetics"  # Splice isoforms & channel gating (SpliceAI, Pangolin)
    CRYO_ET_TEMPLATE = "cryo_et_template"  # Structural template & fold stability (AlphaFold3, ESMFold)
    GENE_EMBEDDING = "gene_embedding"  # Compressed sequence embedding (ESM C, Evo 2, Nucleotide Transformer)


class DevelopmentalStage(StrEnum):
    """Developmental window controlling isoform switches and critical-period feedback."""

    NEONATAL = "neonatal"
    JUVENILE = "juvenile"
    ADULT = "adult"


class Zygosity(StrEnum):
    """Allelic dosage configuration for diploid neuronal simulation."""

    HETEROZYGOUS = "heterozygous"
    HOMOZYGOUS_ALT = "homozygous_alt"


class Species(StrEnum):
    """Supported mammalian coordinate and parameterization contexts."""

    HUMAN = "human"
    MOUSE = "mouse"


class UsageMode(StrEnum):
    """Execution governance mode enforcing upstream foundation-model Terms of Service."""

    DOWNSTREAM_ML_TRAINING = "downstream_ml_training"
    LLM_AGENT_INGESTION = "llm_agent_ingestion"
    NONCOMMERCIAL_INFERENCE_ONLY = "noncommercial_inference_only"


class ModelLicensePolicy(BaseModel):
    """Machine-checkable license & Terms-of-Service metadata for a PredictorHead."""

    model_config = ConfigDict(frozen=True)

    license_id: str
    allows_downstream_ml_training: bool = True
    allows_commercial_use: bool = True
    allows_external_llm_prompting: bool = True
    notes: str | None = None


class CellularContext(BaseModel):
    """Biological context conditioning both sequence heads and plant simulation."""

    model_config = ConfigDict(frozen=True)

    species: Species = Species.HUMAN
    cell_type: str = "L5_pyramidal_neuron"
    developmental_stage: DevelopmentalStage = DevelopmentalStage.JUVENILE
    zygosity: Zygosity = Zygosity.HETEROZYGOUS
    simulation_hours: float = Field(default=48.0, gt=0.0)
    enable_homeostatic_feedback: bool = True
    usage_mode: UsageMode = UsageMode.DOWNSTREAM_ML_TRAINING


class ExonSpec(BaseModel):
    """0-indexed half-open exon interval [start, end) on the locus sequence."""

    model_config = ConfigDict(frozen=True)

    exon_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    is_alternative: bool = False
    mutually_exclusive_group: str | None = None
    developmental_bias: dict[DevelopmentalStage, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExonSpec:
        if self.end <= self.start:
            raise ValueError(f"Exon {self.exon_id} end ({self.end}) must exceed start ({self.start}).")
        return self


class FunctionalDomain(BaseModel):
    """Annotated protein residue interval [aa_start, aa_end) for biophysical interpretation."""

    model_config = ConfigDict(frozen=True)

    name: str
    role: Literal[
        "voltage_sensor",
        "inactivation_gate",
        "pore_loop",
        "ais_anchoring",
        "ras_gap_catalytic",
        "pdz_ligand",
        "scaffold",
    ]
    aa_start: int = Field(ge=0)
    aa_end: int = Field(gt=0)


class TranscriptModel(BaseModel):
    """Reference genomic locus and transcript structure for WT/Mut slicing."""

    model_config = ConfigDict(frozen=True)

    gene_symbol: str
    transcript_id: str
    gene_family: Literal["voltage_gated_sodium_channel", "synaptic_ras_gap", "generic_neuronal"]
    genomic_dna: str
    promoter_end: int = Field(ge=0, description="Start coordinate of first transcribed base.")
    exons: list[ExonSpec]
    default_included_exons: list[str]
    cds_start_in_mrna: int = Field(ge=0, description="0-indexed start of AUG in default mature mRNA.")
    ortholog_conservation_mask: list[bool] | None = None
    domains: list[FunctionalDomain] = Field(default_factory=list)


class VariantSpec(BaseModel):
    """Normalized genomic variant relative to a TranscriptModel's locus DNA."""

    model_config = ConfigDict(frozen=True)

    variant_id: str
    gene_symbol: str
    pos: int = Field(ge=0, description="0-indexed coordinate on TranscriptModel.genomic_dna.")
    ref: str = Field(min_length=1)
    alt: str = Field(min_length=1)
    clinical_label: str | None = None

    @model_validator(mode="after")
    def _uppercase_alleles(self) -> VariantSpec:
        for allele in (self.ref, self.alt):
            if any(base not in "ACGT" for base in allele.upper()):
                raise ValueError(f"Alleles must contain only A/C/G/T bases; got {allele!r}.")
        return self


class SpliceJunctionContext(BaseModel):
    """Local sequence windows around each exon's 5' donor and 3' acceptor splice sites."""

    model_config = ConfigDict(frozen=True)

    exon_id: str
    acceptor_dinucleotide: str
    donor_dinucleotide: str
    acceptor_window: str
    donor_window: str
    exonic_body: str


class PrematureStopInfo(BaseModel):
    """Translation termination metadata for nonsense-mediated decay (NMD) evaluation."""

    model_config = ConfigDict(frozen=True)

    has_premature_stop: bool
    is_frameshift: bool
    stop_mrna_pos: int | None
    last_exon_junction_mrna_pos: int | None
    nt_upstream_of_last_ejc: int
    triggers_nmd_55nt_rule: bool
    truncated_fraction: float = Field(ge=0.0, le=1.0)


class AlleleSequenceSlices(BaseModel):
    """Synchronized sequence slices extracted for a single allele (WT or Mutant)."""

    model_config = ConfigDict(frozen=True)

    genomic_dna: str
    promoter_dna: str
    mature_mrna: str
    utr5: str
    kozak_window: str
    cds_rna: str
    utr3: str
    protein_aa: str
    exon_junction_mrna_positions: list[int]
    splice_junctions: list[SpliceJunctionContext]
    ptc_info: PrematureStopInfo


class SequenceSliceBundle(BaseModel):
    """Paired WT and Mutant sequence slices produced once by SequenceExtractor."""

    model_config = ConfigDict(frozen=True)

    variant: VariantSpec
    transcript: TranscriptModel
    wt: AlleleSequenceSlices
    mut: AlleleSequenceSlices
    aa_change_summary: str
    conserved_locus_position: bool
    slice_sha256: str


class ParameterShift(BaseModel):
    """Standardized output contract returned by every PredictorHead."""

    model_config = ConfigDict(frozen=True)

    head_slot: HeadSlot
    model_name: str
    model_version: str
    parameter_name: str
    compartment_scope: list[Compartment]
    wt_value: float
    mut_value: float
    delta_mean: float
    delta_std: float = Field(ge=0.0)
    ood_flag: bool = False
    ood_reason: str | None = None
    tier: Literal[1, 2] = 1


class IsoformPosterior(BaseModel):
    """Posterior distribution over discrete splice isoforms sampled by the Isoform GFlowNet."""

    model_config = ConfigDict(frozen=True)

    isoform_names: list[str]
    wt_probabilities: dict[str, float]
    mut_probabilities: dict[str, float]
    js_divergence: float = Field(ge=0.0)


class DeltaThetaBundle(BaseModel):
    """Compiled multi-head parameter bundle passed from sequence heads into the Cajal plant."""

    model_config = ConfigDict(frozen=True)

    variant_id: str
    gene_symbol: str
    transcript_id: str
    aa_change_summary: str
    context: CellularContext
    shifts: list[ParameterShift]
    isoform_posterior: IsoformPosterior | None = None
    wt_embedding: list[float] = Field(default_factory=list)
    mut_embedding: list[float] = Field(default_factory=list)
    tier1_tier2_disagreement_flag: bool = False
    ood_flags: list[str] = Field(default_factory=list)

    def get_shift(self, parameter_name: str) -> ParameterShift | None:
        """Look up a compiled parameter shift by name."""
        for shift in self.shifts:
            if shift.parameter_name == parameter_name:
                return shift
        return None


class CompartmentSummary(BaseModel):
    """Steady-state / end-of-window molecular state per neuronal compartment."""

    model_config = ConfigDict(frozen=True)

    compartment: Compartment
    wt_protein: float
    mut_total_protein_mean: float
    mut_total_protein_std: float
    functional_activity_ratio_mean: float
    functional_activity_ratio_std: float
    local_turnover_flux: float


class ElectrophysiologyReadout(BaseModel):
    """Fast-layer electrophysiological feature predictions with uncertainty."""

    model_config = ConfigDict(frozen=True)

    ap_threshold_shift_mv_mean: float
    ap_threshold_shift_mv_std: float
    firing_rate_gain_ratio_mean: float
    firing_rate_gain_ratio_std: float
    dendritic_bap_ratio_mean: float
    dendritic_bap_ratio_std: float
    homeostatic_kv_compensation_mean: float
    functional_call: Literal[
        "gain_of_function",
        "loss_of_function",
        "compensated_hyperexcitability",
        "synaptic_dysregulation",
        "neutral",
    ]


class SpineStructureReadout(BaseModel):
    """Ultrastructural spine & postsynaptic density (PSD) predictions."""

    model_config = ConfigDict(frozen=True)

    psd_area_fold_change_mean: float
    psd_area_fold_change_std: float
    spine_volume_fold_change_mean: float
    spine_volume_fold_change_std: float
    ampar_trafficking_index_mean: float
    spine_maturation_state: Literal["premature_maturation", "hypotrophic", "normative"]


class MechanismAttribution(BaseModel):
    """Variance-based attribution decomposing phenotype shifts across mechanistic branches."""

    model_config = ConfigDict(frozen=True)

    branch_contributions: dict[str, float]
    primary_driver: str
    homeostatic_reversal_detected: bool


class BiophysicalTracesReadout(BaseModel):
    """Simulated Hodgkin-Huxley / Wang-Buzsaki voltage traces, f-I curves, and dendritic bAP profiles."""

    model_config = ConfigDict(frozen=True)

    time_ms: list[float]
    wt_pyramidal_v_mv: list[float]
    mut_pyramidal_v_mv: list[float]
    mut_blocker_pyramidal_v_mv: list[float]
    wt_pv_interneuron_v_mv: list[float]
    mut_pv_interneuron_v_mv: list[float]
    fi_currents_ua_cm2: list[float]
    wt_pyramidal_fi_hz: list[float]
    mut_pyramidal_fi_hz: list[float]
    wt_pv_fi_hz: list[float]
    mut_pv_fi_hz: list[float]
    bap_distances_um: list[float]
    wt_bap_amplitude_mv: list[float]
    mut_bap_amplitude_mv: list[float]


class EIMicrocircuitReadout(BaseModel):
    """Coupled L5 Pyramidal + PV+ Fast-Spiking GABAergic Interneuron E-I microcircuit & Na+ blocker readout."""

    model_config = ConfigDict(frozen=True)

    pyramidal_channel_share: float
    pv_interneuron_channel_share: float
    wt_pyramidal_rate_hz: float
    mut_pyramidal_rate_hz: float
    wt_pv_interneuron_rate_hz: float
    mut_pv_interneuron_rate_hz: float
    ei_balance_ratio: float
    seizure_susceptibility_index: float
    na_blocker_ei_ratio: float
    circuit_phenotype: Literal[
        "network_hyperexcitability_direct_excitatory",
        "network_hyperexcitability_disinhibition",
        "network_hypoexcitability",
        "nociceptor_hyperexcitability",
        "nociceptor_analgesia_lof",
        "synaptic_ei_imbalance",
        "normative",
    ]
    na_blocker_response: Literal[
        "rescues_hyperexcitability",
        "paradoxical_aggravation",
        "contraindicated_lof",
        "neutral",
    ]


class PhysiologyReportCard(BaseModel):
    """End-to-end multi-output variant-to-physiology report card."""

    model_config = ConfigDict(frozen=True)

    variant: VariantSpec
    context: CellularContext
    delta_theta: DeltaThetaBundle
    compartments: list[CompartmentSummary]
    electrophysiology: ElectrophysiologyReadout
    spine_structure: SpineStructureReadout
    attribution: MechanismAttribution
    ei_microcircuit: EIMicrocircuitReadout | None = None
    biophysical_traces: BiophysicalTracesReadout | None = None
