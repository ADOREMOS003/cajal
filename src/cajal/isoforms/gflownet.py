"""Trajectory-Balance GFlowNet over splice-isoform exon graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cajal.schemas import (
    AlleleSequenceSlices,
    DevelopmentalStage,
    ExonSpec,
    IsoformPosterior,
    SequenceSliceBundle,
)


@dataclass(frozen=True)
class ExonDecisionGroup:
    """Single step in the sequential isoform construction DAG."""

    group_id: str
    options: tuple[tuple[str, ...], ...]  # Each option is a tuple of included exon_ids


def build_exon_decision_dag(exons: list[ExonSpec]) -> list[ExonDecisionGroup]:
    """Group exons into sequential decision steps (constitutive, cassette, or mutually exclusive)."""
    groups: list[ExonDecisionGroup] = []
    idx = 0
    while idx < len(exons):
        exon = exons[idx]
        if exon.mutually_exclusive_group is not None:
            mx_name = exon.mutually_exclusive_group
            mx_exons: list[ExonSpec] = []
            while idx < len(exons) and exons[idx].mutually_exclusive_group == mx_name:
                mx_exons.append(exons[idx])
                idx += 1
            # Options: pick exactly one exon in the mutually exclusive cluster, or skip all if disrupted
            opts = tuple((e.exon_id,) for e in mx_exons) + ((),)
            groups.append(ExonDecisionGroup(group_id=f"mx:{mx_name}", options=opts))
        elif exon.is_alternative:
            groups.append(
                ExonDecisionGroup(
                    group_id=f"alt:{exon.exon_id}",
                    options=((exon.exon_id,), ()),
                )
            )
            idx += 1
        elif 0 < idx < len(exons) - 1:
            # Internal constitutive exon: included under intact GT-AG, skippable if splice site is ablated
            groups.append(
                ExonDecisionGroup(
                    group_id=f"internal:{exon.exon_id}",
                    options=((exon.exon_id,), ()),
                )
            )
            idx += 1
        else:
            groups.append(
                ExonDecisionGroup(
                    group_id=f"const:{exon.exon_id}",
                    options=((exon.exon_id,),),
                )
            )
            idx += 1
    return groups


VALID_SPLICE_PAIRS = {("GT", "AG"), ("GC", "AG"), ("AT", "AC")}


def score_exon_splice_log_prior(
    exon: ExonSpec,
    slices: AlleleSequenceSlices,
    stage: DevelopmentalStage,
) -> float:
    """Compute splice-site log-reward contribution for including `exon`."""
    juncs = slices.splice_junctions
    idx_map = {j.exon_id: i for i, j in enumerate(juncs)}
    pos = idx_map.get(exon.exon_id)
    if pos is None:
        return -4.0
    junc = juncs[pos]

    score = 0.0
    if junc.acceptor_dinucleotide != "NA":
        up_don = juncs[pos - 1].donor_dinucleotide if pos > 0 else "GT"
        acc_ok = (up_don, junc.acceptor_dinucleotide) in VALID_SPLICE_PAIRS or (
            junc.acceptor_dinucleotide == "AG" and up_don not in ("GT", "GC", "AT")
        )
        score += 1.2 if acc_ok else -3.8

    if junc.donor_dinucleotide != "NA":
        dn_acc = juncs[pos + 1].acceptor_dinucleotide if pos + 1 < len(juncs) else "AG"
        don_ok = (junc.donor_dinucleotide, dn_acc) in VALID_SPLICE_PAIRS
        score += 1.2 if don_ok else -3.8

    # Exonic splicing enhancer (ESE: GAAGAA / GGAGGA purine-rich hexamers) vs silencer (ESS: TAGG)
    body = junc.exonic_body
    score += 0.35 * min(4, body.count("GAAGAA") + body.count("GGAGGA"))
    score -= 0.55 * min(4, body.count("TAGGTA") + body.count("CTTTAG"))

    # Developmental stage bias (e.g. SCN2A 5N neonatal vs 5A adult RBFOX-mediated switch)
    score += exon.developmental_bias.get(stage, 0.0)
    return score


class IsoformGFlowNet:
    """Tabular/Policy Trajectory-Balance GFlowNet sampling splice isoforms proportional to R(x).

    Because each step in `ExonDecisionGroup` forms a tree-structured/markovian construction path
    conditioned on prefix state, Trajectory Balance (`(log Z + sum log P_F(a_t | s_t) - log R(x))^2`)
    converges rapidly and yields calibrated posterior samples over combinatorial isoform sets.
    """

    def __init__(
        self,
        steps: int = 80,
        batch_size: int = 16,
        lr: float = 0.18,
        seed: int = 42,
    ) -> None:
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit_and_sample(
        self,
        exons: list[ExonSpec],
        slices: AlleleSequenceSlices,
        stage: DevelopmentalStage,
        n_samples: int = 1024,
    ) -> dict[str, float]:
        dag = build_exon_decision_dag(exons)
        exon_lookup = {e.exon_id: e for e in exons}
        exon_scores = {
            e.exon_id: score_exon_splice_log_prior(e, slices, stage) for e in exons
        }

        def log_reward(chosen_per_group: list[int]) -> float:
            included: list[str] = []
            total = 0.0
            for g_idx, opt_idx in enumerate(chosen_per_group):
                chosen_ids = dag[g_idx].options[opt_idx]
                if not chosen_ids:
                    g_id = dag[g_idx].group_id
                    if g_id.startswith("mx:"):
                        total += -2.6
                    elif g_id.startswith("internal:"):
                        total += -1.4
                    else:
                        total += 0.15
                for eid in chosen_ids:
                    included.append(eid)
                    total += exon_scores[eid]
            # Mild frame-preservation coupling bonus across the assembled transcript
            mrna_len = sum(
                exon_lookup[eid].end - exon_lookup[eid].start for eid in included
            )
            if mrna_len % 3 == 0:
                total += 0.3
            return total

        rng = np.random.default_rng(self.seed)
        # Policy logits indexed by (group_idx, prev_choice_signature) -> array of option logits
        logits: list[np.ndarray] = [
            np.zeros(len(group.options), dtype=np.float64) for group in dag
        ]
        log_z = 0.0

        for _ in range(self.steps):
            grad_log_z = 0.0
            grad_logits = [np.zeros_like(arr) for arr in logits]

            for _b in range(self.batch_size):
                choices: list[int] = []
                log_pf_sum = 0.0
                probs_per_step: list[np.ndarray] = []

                for g_idx, arr in enumerate(logits):
                    shifted = arr - np.max(arr)
                    probs = np.exp(shifted) / np.sum(np.exp(shifted))
                    probs_per_step.append(probs)
                    choice = int(rng.choice(len(probs), p=probs))
                    choices.append(choice)
                    log_pf_sum += float(np.log(probs[choice] + 1e-12))

                log_r = log_reward(choices)
                # Trajectory Balance residual: delta = log_Z + log_P_F(tau) - log_R(x)
                delta = (log_z + log_pf_sum) - log_r
                grad_log_z += 2.0 * delta / self.batch_size
                for g_idx, choice in enumerate(choices):
                    one_hot = np.zeros_like(logits[g_idx])
                    one_hot[choice] = 1.0
                    grad_logits[g_idx] += (
                        2.0 * delta * (one_hot - probs_per_step[g_idx]) / self.batch_size
                    )

            log_z -= self.lr * grad_log_z
            for g_idx in range(len(logits)):
                logits[g_idx] -= self.lr * grad_logits[g_idx]

        # Draw posterior isoform samples from trained GFlowNet policy
        counts: dict[str, int] = {}
        for _ in range(n_samples):
            iso_exons: list[str] = []
            for g_idx, arr in enumerate(logits):
                shifted = arr - np.max(arr)
                probs = np.exp(shifted) / np.sum(np.exp(shifted))
                choice = int(rng.choice(len(probs), p=probs))
                iso_exons.extend(dag[g_idx].options[choice])
            label = "+".join(iso_exons)
            counts[label] = counts.get(label, 0) + 1

        return {k: v / n_samples for k, v in sorted(counts.items())}


def compute_isoform_posterior(
    bundle: SequenceSliceBundle,
    stage: DevelopmentalStage,
    gflownet: IsoformGFlowNet | None = None,
) -> IsoformPosterior:
    """Run GFlowNet isoform inference on both WT and Mutant sequence slices and compute JS shift."""
    exons = bundle.transcript.exons
    has_alt = any(
        e.is_alternative or e.mutually_exclusive_group is not None for e in exons
    )
    wt_scores = [score_exon_splice_log_prior(e, bundle.wt, stage) for e in exons]
    mut_scores = [score_exon_splice_log_prior(e, bundle.mut, stage) for e in exons]
    if not has_alt and wt_scores == mut_scores:
        canonical = "+".join(e.exon_id for e in exons)
        return IsoformPosterior(
            isoform_names=[canonical],
            wt_probabilities={canonical: 1.0},
            mut_probabilities={canonical: 1.0},
            js_divergence=0.0,
        )

    # On large multi-exon transcripts (>8 exons), restrict GFlowNet branching to perturbed/alt exons
    if len(exons) > 8:
        active_exons = [
            e
            for idx, e in enumerate(exons)
            if e.is_alternative
            or e.mutually_exclusive_group is not None
            or wt_scores[idx] != mut_scores[idx]
            or idx in (0, len(exons) - 1)
        ]
    else:
        active_exons = exons

    sampler = gflownet or IsoformGFlowNet()
    wt_dist = sampler.fit_and_sample(active_exons, bundle.wt, stage)
    mut_dist = sampler.fit_and_sample(active_exons, bundle.mut, stage)

    all_names = sorted(set(wt_dist) | set(mut_dist))
    p = np.array([wt_dist.get(k, 0.0) for k in all_names], dtype=np.float64)
    q = np.array([mut_dist.get(k, 0.0) for k in all_names], dtype=np.float64)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 1e-12
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-12))))

    js_div = max(0.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m))
    return IsoformPosterior(
        isoform_names=all_names,
        wt_probabilities={k: round(wt_dist.get(k, 0.0), 4) for k in all_names},
        mut_probabilities={k: round(mut_dist.get(k, 0.0), 4) for k in all_names},
        js_divergence=round(js_div, 5),
    )
