"""Real open-weights Wave-1 heads: PyTorch Pangolin Brain ResNet + Meta ESM-2 Masked Marginals."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, EsmForMaskedLM

from cajal.heads.base import PERMISSIVE_OPEN_POLICY, PredictorHead
from cajal.isoforms.gflownet import compute_isoform_posterior
from cajal.schemas import (
    AlleleSequenceSlices,
    CellularContext,
    Compartment,
    HeadSlot,
    ParameterShift,
    SequenceSliceBundle,
)

# --- Exact Pangolin Dilated-ResNet Architecture (Zeng & Li, Genome Biology 2022) ---
PANGOLIN_L = 32
PANGOLIN_W = np.asarray([11, 11, 11, 11, 11, 11, 11, 11, 21, 21, 21, 21, 41, 41, 41, 41])
PANGOLIN_AR = np.asarray([1, 1, 1, 1, 4, 4, 4, 4, 10, 10, 10, 10, 25, 25, 25, 25])
PANGOLIN_CL = int(2 * np.sum(PANGOLIN_AR * (PANGOLIN_W - 1)))  # 10,000 bp context

_ONE_HOT_MAP = np.asarray(
    [
        [0.0, 0.0, 0.0, 0.0],  # N
        [1.0, 0.0, 0.0, 0.0],  # A
        [0.0, 1.0, 0.0, 0.0],  # C
        [0.0, 0.0, 1.0, 0.0],  # G
        [0.0, 0.0, 0.0, 1.0],  # T
    ],
    dtype=np.float32,
)
_BASE_TO_IDX = np.zeros(256, dtype=np.int8)
_BASE_TO_IDX[ord("A")] = 1
_BASE_TO_IDX[ord("C")] = 2
_BASE_TO_IDX[ord("G")] = 3
_BASE_TO_IDX[ord("T")] = 4


class _PangolinResBlock(nn.Module):
    def __init__(self, channels: int, width: int, dilation: int) -> None:
        super().__init__()
        padding = int(0.5 * (dilation * (width - 1)))
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, width, dilation=dilation, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, width, dilation=dilation, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(torch.relu(self.bn1(x)))
        out = self.conv2(torch.relu(self.bn2(out)))
        return out + x


class _PangolinNet(nn.Module):
    """Matches state_dict keys of tkzeng/Pangolin pretrained `.v2` checkpoints."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, PANGOLIN_L, 1)
        self.skip = nn.Conv1d(PANGOLIN_L, PANGOLIN_L, 1)
        self.resblocks = nn.ModuleList()
        self.convs = nn.ModuleList()
        for i in range(len(PANGOLIN_W)):
            self.resblocks.append(
                _PangolinResBlock(PANGOLIN_L, int(PANGOLIN_W[i]), int(PANGOLIN_AR[i]))
            )
            if ((i + 1) % 4 == 0) or ((i + 1) == len(PANGOLIN_W)):
                self.convs.append(nn.Conv1d(PANGOLIN_L, PANGOLIN_L, 1))
        self.conv_last1 = nn.Conv1d(PANGOLIN_L, 2, 1)
        self.conv_last2 = nn.Conv1d(PANGOLIN_L, 1, 1)
        self.conv_last3 = nn.Conv1d(PANGOLIN_L, 2, 1)
        self.conv_last4 = nn.Conv1d(PANGOLIN_L, 1, 1)
        self.conv_last5 = nn.Conv1d(PANGOLIN_L, 2, 1)
        self.conv_last6 = nn.Conv1d(PANGOLIN_L, 1, 1)
        self.conv_last7 = nn.Conv1d(PANGOLIN_L, 2, 1)
        self.conv_last8 = nn.Conv1d(PANGOLIN_L, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv1(x)
        skip = self.skip(conv)
        j = 0
        for i, block in enumerate(self.resblocks):
            conv = block(conv)
            if ((i + 1) % 4 == 0) or ((i + 1) == len(PANGOLIN_W)):
                skip = skip + self.convs[j](conv)
                j += 1
        half = PANGOLIN_CL // 2
        skip = F.pad(skip, (-half, -half))
        out1 = F.softmax(self.conv_last1(skip), dim=1)
        out2 = torch.sigmoid(self.conv_last2(skip))
        out3 = F.softmax(self.conv_last3(skip), dim=1)
        out4 = torch.sigmoid(self.conv_last4(skip))
        out5 = F.softmax(self.conv_last5(skip), dim=1)
        out6 = torch.sigmoid(self.conv_last6(skip))
        out7 = F.softmax(self.conv_last7(skip), dim=1)
        out8 = torch.sigmoid(self.conv_last8(skip))
        return torch.cat([out1, out2, out3, out4, out5, out6, out7, out8], dim=1)


def _encode_dna_one_hot(seq: str) -> torch.Tensor:
    ascii_bytes = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    mapped = _BASE_TO_IDX[ascii_bytes]
    mat = _ONE_HOT_MAP[mapped].T  # (4, L)
    return torch.from_numpy(mat).unsqueeze(0)


class PangolinBrainRunner:
    """Singleton loader and evaluator for pretrained Pangolin Human Brain ResNet models."""

    _instance: ClassVar[PangolinBrainRunner | None] = None

    def __init__(self, models_dir: Path | None = None) -> None:
        import os

        env_dir = os.environ.get("CAJAL_PANGOLIN_MODELS_DIR")
        default_dir = (
            Path(env_dir)
            if env_dir
            else Path(__file__).resolve().parents[3] / "vendor" / "Pangolin" / "pangolin" / "models"
        )
        mdir = models_dir or default_dir
        if not mdir.exists():
            raise FileNotFoundError(
                f"Pangolin weights directory not found at {mdir}. "
                "Run `bash scripts/download_external_weights.sh` or set CAJAL_PANGOLIN_MODELS_DIR."
            )

        # Tissue index 4 = Human Brain splice-site probability (channel 7 in forward output)
        self.brain_models: list[nn.Module] = []
        for rep in (1, 2, 3):
            ckpt = mdir / f"final.{rep}.4.3.v2"
            net = _PangolinNet()
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            self.brain_models.append(net)
        self._cache: dict[tuple[int, int, str, str, int], tuple[float, float]] = {}

    @classmethod
    def shared(cls) -> PangolinBrainRunner:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def score_variant_window(
        self,
        wt_locus_dna: str,
        var_pos: int,
        ref: str,
        alt: str,
        exons: list | None = None,
        distance: int = 50,
    ) -> tuple[float, float]:
        """Compute `(max_brain_splice_loss, max_brain_splice_gain)` in [-1, 1] around `var_pos`."""
        exon_sig = len(exons) if exons is not None else 0
        cache_key = (hash(wt_locus_dna), var_pos, ref, alt, exon_sig + distance)
        if cache_key in self._cache:
            return self._cache[cache_key]

        half_ctx = PANGOLIN_CL // 2 + distance
        left_start = var_pos - half_ctx
        right_end = var_pos + len(ref) + half_ctx

        left_pad = "N" * max(0, -left_start)
        right_pad = "N" * max(0, right_end - len(wt_locus_dna))
        core_wt = wt_locus_dna[max(0, left_start) : min(len(wt_locus_dna), right_end)]
        wt_win = left_pad + core_wt + right_pad
        alt_win = wt_win[:half_ctx] + alt.upper() + wt_win[half_ctx + len(ref) :]

        wt_t = _encode_dna_one_hot(wt_win)
        alt_t = _encode_dna_one_hot(alt_win)

        ref_preds: list[np.ndarray] = []
        alt_preds: list[np.ndarray] = []
        target_len = 2 * distance + 1
        models_to_run = (
            self.brain_models
            if (
                exons is None
                or any(
                    abs(var_pos - ex.start) <= 60 or abs(var_pos - ex.end) <= 60
                    for ex in exons
                )
            )
            else self.brain_models[:1]
        )
        with torch.no_grad():
            if len(ref) == len(alt):
                paired = torch.cat([wt_t, alt_t], dim=0)
                for model in models_to_run:
                    out = model(paired)[:, 7, :].numpy()
                    ref_preds.append(out[0])
                    alt_preds.append(out[1])
            else:
                for model in models_to_run:
                    ref_p = model(wt_t)[0, 7, :].numpy()
                    alt_p = model(alt_t)[0, 7, :].numpy()
                    ndiff = abs(len(ref_p) - len(alt_p))
                    if len(ref_p) > len(alt_p):
                        alt_p = np.concatenate(
                            [alt_p[: target_len // 2 + 1], np.zeros(ndiff), alt_p[target_len // 2 + 1 :]]
                        )
                    elif len(ref_p) < len(alt_p):
                        mid_max = np.max(
                            alt_p[target_len // 2 : target_len // 2 + ndiff + 1], keepdims=True
                        )
                        alt_p = np.concatenate(
                            [alt_p[: target_len // 2], mid_max, alt_p[target_len // 2 + ndiff + 1 :]]
                        )
                    ref_preds.append(ref_p)
                    alt_preds.append(alt_p)

        mean_ref = np.mean(np.stack(ref_preds, axis=0), axis=0)
        mean_alt = np.mean(np.stack(alt_preds, axis=0), axis=0)
        delta = mean_alt - mean_ref

        if exons:
            annot_sites: set[int] = set()
            for ex in exons[:-1]:
                annot_sites.add(ex.end - 1)
                annot_sites.add(ex.end)
            for ex in exons[1:]:
                annot_sites.add(ex.start)
                annot_sites.add(ex.start - 1)
            g_coords = np.arange(var_pos - distance, var_pos - distance + len(delta))
            is_annot = np.array([int(g) in annot_sites for g in g_coords], dtype=bool)
            # Official Pangolin --mask=True: splice loss at annotated splice sites; cryptic gain elsewhere
            masked_loss = np.where(is_annot, np.minimum(delta, 0.0), 0.0)
            masked_gain = np.where((~is_annot) & (mean_alt >= 0.35), np.maximum(delta, 0.0), 0.0)
        else:
            masked_loss = np.where(mean_ref >= 0.35, np.minimum(delta, 0.0), 0.0)
            masked_gain = np.where(mean_alt >= 0.35, np.maximum(delta, 0.0), 0.0)

        max_loss = float(np.min(masked_loss))
        max_gain = float(np.max(masked_gain))
        res = (round(max_loss, 5), round(max_gain, 5))
        self._cache[cache_key] = res
        return res

    def prewarm_variants(
        self,
        wt_locus_dna: str,
        variants: list,
        exons: list | None = None,
        distance: int = 50,
        chunk_size: int = 8,
    ) -> None:
        """Precompute exact Pangolin Brain splice deltas using tiled WT pass + alt-only windows."""
        import os

        if (os.cpu_count() or 2) <= 2:
            torch.set_num_threads(1)

        exon_sig = len(exons) if exons is not None else 0
        locus_hash = hash(wt_locus_dna)
        half_cl = PANGOLIN_CL // 2
        half_ctx = half_cl + distance

        pending: list[tuple[tuple[int, int, str, str, int], object, bool]] = []
        for v in variants:
            if len(v.ref) != len(v.alt):
                continue
            ck = (locus_hash, v.pos, v.ref, v.alt, exon_sig + distance)
            if ck in self._cache:
                continue
            near_splice = exons is None or any(
                abs(v.pos - ex.start) <= 60 or abs(v.pos - ex.end) <= 60 for ex in exons
            )
            pending.append((ck, v, near_splice))

        if not pending:
            return

        annot_sites: set[int] = set()
        if exons:
            for ex in exons[:-1]:
                annot_sites.add(ex.end - 1)
                annot_sites.add(ex.end)
            for ex in exons[1:]:
                annot_sites.add(ex.start)
                annot_sites.add(ex.start - 1)

        n_dna = len(wt_locus_dna)
        padded_wt = ("N" * half_cl) + wt_locus_dna + ("N" * half_cl)
        need_3reps = any(ns for _, _, ns in pending)
        n_wt_models = 3 if need_3reps else 1

        # 1. Compute WT splice probability track across covered regions in 40 kb tiles
        tile_sz = 40000
        wt_tracks = [np.zeros(n_dna, dtype=np.float32) for _ in range(n_wt_models)]
        needed_positions = sorted({v.pos for _, v, _ in pending})

        with torch.no_grad():
            t_start = 0
            while t_start < n_dna:
                t_end = min(n_dna, t_start + tile_sz)
                # Only evaluate 40 kb tile if at least one variant window overlaps [t_start, t_end)
                if any((t_start - distance) <= p <= (t_end + distance) for p in needed_positions):
                    tile_seq = padded_wt[t_start : t_end + PANGOLIN_CL]
                    tile_t = _encode_dna_one_hot(tile_seq)
                    for m_idx in range(n_wt_models):
                        wt_tracks[m_idx][t_start:t_end] = (
                            self.brain_models[m_idx](tile_t)[0, 7, :].numpy()
                        )
                t_start = t_end

            # 2. Evaluate ONLY the mutant window per SNV (cutting Conv1d FLOPs by >50%)
            groups: dict[int, list] = {1: [], 3: []}
            for ck, v, ns in pending:
                groups[3 if ns else 1].append((ck, v))

            for n_reps, items in groups.items():
                if not items:
                    continue
                models_to_run = self.brain_models[:n_reps]
                for start_i in range(0, len(items), chunk_size):
                    batch_items = items[start_i : start_i + chunk_size]
                    alt_tensors: list[torch.Tensor] = []
                    for _, v in batch_items:
                        left_start = v.pos - half_ctx
                        right_end = v.pos + len(v.ref) + half_ctx
                        left_pad = "N" * max(0, -left_start)
                        right_pad = "N" * max(0, right_end - n_dna)
                        core_wt = wt_locus_dna[max(0, left_start) : min(n_dna, right_end)]
                        wt_win = left_pad + core_wt + right_pad
                        alt_win = (
                            wt_win[:half_ctx] + v.alt.upper() + wt_win[half_ctx + len(v.ref) :]
                        )
                        alt_tensors.append(_encode_dna_one_hot(alt_win))

                    big_alt = torch.cat(alt_tensors, dim=0)
                    alt_outs = [m(big_alt)[:, 7, :].numpy() for m in models_to_run]
                    mean_alts = np.mean(np.stack(alt_outs, axis=0), axis=0)

                    for idx_b, (ck, v) in enumerate(batch_items):
                        mean_alt = mean_alts[idx_b]
                        g_lo = v.pos - distance
                        g_hi = g_lo + len(mean_alt)
                        # Slice matching WT probabilities (pad 0 outside [0, n_dna))
                        ref_stack = []
                        for m_idx in range(n_reps):
                            arr = np.zeros(len(mean_alt), dtype=np.float32)
                            src_lo = max(0, g_lo)
                            src_hi = min(n_dna, g_hi)
                            if src_hi > src_lo:
                                arr[src_lo - g_lo : src_hi - g_lo] = wt_tracks[m_idx][
                                    src_lo:src_hi
                                ]
                            ref_stack.append(arr)
                        mean_ref = np.mean(np.stack(ref_stack, axis=0), axis=0)
                        delta = mean_alt - mean_ref

                        if exons:
                            g_coords = np.arange(g_lo, g_hi)
                            is_annot = np.array(
                                [int(g) in annot_sites for g in g_coords], dtype=bool
                            )
                            masked_loss = np.where(is_annot, np.minimum(delta, 0.0), 0.0)
                            masked_gain = np.where(
                                (~is_annot) & (mean_alt >= 0.35), np.maximum(delta, 0.0), 0.0
                            )
                        else:
                            masked_loss = np.where(mean_ref >= 0.35, np.minimum(delta, 0.0), 0.0)
                            masked_gain = np.where(mean_alt >= 0.35, np.maximum(delta, 0.0), 0.0)
                        self._cache[ck] = (
                            round(float(np.min(masked_loss)), 5),
                            round(float(np.max(masked_gain)), 5),
                        )


class Esm2Runner:
    """Singleton loader and evaluator for Meta's open-weights ESM-2 protein language model."""

    _instances: ClassVar[dict[str, Esm2Runner]] = {}

    def __init__(self, model_id: str = "facebook/esm2_t12_35M_UR50D") -> None:
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = EsmForMaskedLM.from_pretrained(model_id)
        self.model.eval()
        # Deterministic orthonormal sketch from hidden_size -> 16 dims for compact Tier-2 bundle
        rng = np.random.default_rng(2026)
        hidden = int(self.model.config.hidden_size)
        raw_proj = rng.standard_normal((hidden, 16))
        q, _ = np.linalg.qr(raw_proj)
        self._proj_16 = q.astype(np.float32)
        self._cache: dict[tuple[str, str], tuple[float, np.ndarray, np.ndarray, float]] = {}

    @classmethod
    def shared(cls, model_id: str = "facebook/esm2_t12_35M_UR50D") -> Esm2Runner:
        if model_id not in cls._instances:
            cls._instances[model_id] = cls(model_id)
        return cls._instances[model_id]

    @staticmethod
    def _slice_window(seq: str, center_idx: int, max_aa: int = 1000) -> tuple[str, int]:
        if len(seq) <= max_aa:
            return seq, center_idx
        half = max_aa // 2
        start = max(0, min(len(seq) - max_aa, center_idx - half))
        return seq[start : start + max_aa], center_idx - start

    def score_protein_variant(
        self,
        wt_aa: str,
        mut_aa: str,
    ) -> tuple[float, np.ndarray, np.ndarray, float]:
        """Compute `(masked_marginal_llr, wt_emb_16, mut_emb_16, full_hidden_l2_shift)`.

        `masked_marginal_llr` is negative for evolutionary-disruptive substitutions and ~0 for neutral.
        """
        if not wt_aa:
            z = np.zeros(16, dtype=np.float64)
            return 0.0, z, z, 0.0

        cache_key = (wt_aa, mut_aa)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if wt_aa == mut_aa:
            z = np.zeros(16, dtype=np.float64)
            res = (0.0, z, z, 0.0)
            self._cache[cache_key] = res
            return res

        # Locate first amino-acid difference
        diff_positions = [
            i for i in range(min(len(wt_aa), len(mut_aa))) if wt_aa[i] != mut_aa[i]
        ]
        focal_idx = diff_positions[0] if diff_positions else min(len(wt_aa) - 1, len(mut_aa))

        wt_win, _ = self._slice_window(wt_aa, focal_idx, max_aa=256)
        mut_win, _ = self._slice_window(
            mut_aa if len(mut_aa) > 0 else wt_aa[:1],
            min(focal_idx, max(0, len(mut_aa) - 1)),
            max_aa=256,
        )

        if not hasattr(self, "_wt_h_cache"):
            self._wt_h_cache: dict[str, np.ndarray] = {}

        # 1. Contextual representations + batched single-site masked marginal when same length
        with torch.no_grad():
            if wt_win not in self._wt_h_cache:
                wt_tok = self.tokenizer(wt_win, return_tensors="pt", add_special_tokens=True)
                wt_out = self.model(**wt_tok, output_hidden_states=True)
                self._wt_h_cache[wt_win] = wt_out.hidden_states[-1][0, 1:-1, :].mean(dim=0).numpy()
            wt_h = self._wt_h_cache[wt_win]

            llr = 0.0
            if len(wt_aa) == len(mut_aa) and len(diff_positions) == 1:
                pos = diff_positions[0]
                w_sub, loc = self._slice_window(wt_aa, pos, max_aa=256)
                mut_tok = self.tokenizer(mut_win, return_tensors="pt", add_special_tokens=True)
                msk_tok = self.tokenizer(w_sub, return_tensors="pt", add_special_tokens=True)
                tok_pos = loc + 1
                msk_tok["input_ids"][0, tok_pos] = self.tokenizer.mask_token_id

                paired_ids = torch.cat([mut_tok["input_ids"], msk_tok["input_ids"]], dim=0)
                paired_mask = torch.cat(
                    [mut_tok["attention_mask"], msk_tok["attention_mask"]], dim=0
                )
                paired_out = self.model(
                    input_ids=paired_ids, attention_mask=paired_mask, output_hidden_states=True
                )
                mut_h = paired_out.hidden_states[-1][0, 1:-1, :].mean(dim=0).numpy()
                logits = paired_out.logits[1, tok_pos]
                log_probs = torch.log_softmax(logits, dim=-1)
                wt_id = self.tokenizer.convert_tokens_to_ids(wt_aa[pos])
                mut_id = self.tokenizer.convert_tokens_to_ids(mut_aa[pos])
                llr = float(log_probs[mut_id] - log_probs[wt_id])
            else:
                mut_tok = self.tokenizer(mut_win, return_tensors="pt", add_special_tokens=True)
                mut_out = self.model(**mut_tok, output_hidden_states=True)
                mut_h = mut_out.hidden_states[-1][0, 1:-1, :].mean(dim=0).numpy()
                if len(wt_aa) == len(mut_aa) and diff_positions:
                    for pos in diff_positions[:3]:
                        w_sub, loc = self._slice_window(wt_aa, pos, max_aa=256)
                        toks = self.tokenizer(w_sub, return_tensors="pt", add_special_tokens=True)
                        tok_pos = loc + 1
                        toks["input_ids"][0, tok_pos] = self.tokenizer.mask_token_id
                        logits = self.model(**toks).logits[0, tok_pos]
                        log_probs = torch.log_softmax(logits, dim=-1)
                        wt_id = self.tokenizer.convert_tokens_to_ids(wt_aa[pos])
                        mut_id = self.tokenizer.convert_tokens_to_ids(mut_aa[pos])
                        llr += float(log_probs[mut_id] - log_probs[wt_id])
                elif len(mut_aa) < len(wt_aa):
                    len_ratio_tmp = len(mut_aa) / max(1, len(wt_aa))
                    llr = -12.0 * (1.0 - len_ratio_tmp) - 3.5

            len_ratio = len(mut_aa) / max(1, len(wt_aa))
            mut_h_scaled = mut_h * len_ratio

            hidden_l2 = float(np.linalg.norm(mut_h_scaled - wt_h))
            wt_16 = np.round((wt_h @ self._proj_16).astype(np.float64), 6)
            mut_16 = np.round((mut_h_scaled @ self._proj_16).astype(np.float64), 6)

        res = (round(llr, 5), wt_16, mut_16, round(hidden_l2, 5))
        self._cache[cache_key] = res
        return res


POSITIVE_AA = set("RKH")
NEGATIVE_AA = set("DE")


class PretrainedSpliceAndGatingHead(PredictorHead):
    """Real Wave-1 `FAST_SPLICE_KINETICS`: Pangolin Brain ResNet + ESM-2 LLR + domain biophysics."""

    slot = HeadSlot.FAST_SPLICE_KINETICS
    model_name = "PangolinBrain_ESM2_35M_Biophys"
    model_version = "1.0.0"
    wave = 1
    license_policy = PERMISSIVE_OPEN_POLICY

    def __init__(self, esm_model_id: str = "facebook/esm2_t12_35M_UR50D") -> None:
        self.esm_model_id = esm_model_id

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        pangolin = PangolinBrainRunner.shared()
        esm = Esm2Runner.shared(self.esm_model_id)

        splice_loss, splice_gain = pangolin.score_variant_window(
            wt_locus_dna=bundle.wt.genomic_dna,
            var_pos=bundle.variant.pos,
            ref=bundle.variant.ref,
            alt=bundle.variant.alt,
            exons=bundle.transcript.exons,
        )
        pangolin_disruption = max(abs(splice_loss), splice_gain)

        isoform_post = compute_isoform_posterior(bundle, context.developmental_stage)
        eff_splice_shift = max(isoform_post.js_divergence, pangolin_disruption)

        esm_llr, _, _, hidden_l2 = esm.score_protein_variant(
            bundle.wt.protein_aa, bundle.mut.protein_aa
        )
        # Calibrated to ESM-2 35M empirical LLR + contextual hidden-state displacement
        llr_sev = float(1.0 / (1.0 + np.exp(1.15 * (esm_llr + 1.45)))) if esm_llr < 0.0 else 0.0
        emb_sev = float(np.clip((hidden_l2 - 0.042) / 0.06, 0.0, 1.0))
        esm_severity = max(llr_sev, 0.75 * emb_sev)

        shifts: list[ParameterShift] = [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="pangolin_brain_max_splice_delta",
                compartment_scope=[Compartment.SOMA, Compartment.AIS, Compartment.SPINE],
                wt_value=0.0,
                mut_value=round(pangolin_disruption, 5),
                delta_mean=round(pangolin_disruption, 5),
                delta_std=0.03,
            ),
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="esm2_masked_marginal_llr",
                compartment_scope=list(Compartment),
                wt_value=0.0,
                mut_value=esm_llr,
                delta_mean=esm_llr,
                delta_std=0.35,
            ),
        ]

        wt_aa = bundle.wt.protein_aa
        mut_aa = bundle.mut.protein_aa

        def _nonconservative_chem_shift(w: str, m: str) -> float:
            """Return chemical class disruption in [0, 1] (0.05 for conservative R<->K, D<->E, S<->T, G<->A)."""
            if {w, m} in ({"R", "K"}, {"D", "E"}, {"S", "T"}, {"I", "V"}, {"L", "I"}, {"G", "A"}):
                return 0.05
            w_chg = 1 if w in POSITIVE_AA else (-1 if w in NEGATIVE_AA else 0)
            m_chg = 1 if m in POSITIVE_AA else (-1 if m in NEGATIVE_AA else 0)
            if abs(w_chg - m_chg) == 2:
                return 0.90  # Charge reversal (e.g. E->K, G->R/E)
            if abs(w_chg - m_chg) == 1:
                return 0.75  # Charge loss/gain in salt-bridge latch (e.g. R->Q, K->N)
            if "P" in (w, m):
                return 0.85  # Proline helix breaker
            return 0.45

        if bundle.transcript.gene_family == "voltage_gated_sodium_channel":
            from cajal.data.cryoem_3d import map_nav_sequence_to_cryoem

            v_half_act_shift_mv = 0.0
            inact_persistent_shift = 0.0
            conductance_scale = 1.0 - bundle.mut.ptc_info.truncated_fraction

            if pangolin_disruption >= 0.20:
                conductance_scale *= max(0.08, 1.0 - 1.15 * pangolin_disruption)

            use_3d_cryoem = len(wt_aa) >= 1900 and not bundle.transcript.domains
            cryoem_map = map_nav_sequence_to_cryoem(wt_aa) if use_3d_cryoem else {}

            min_len = min(len(wt_aa), len(mut_aa))
            for idx in range(min_len):
                if wt_aa[idx] == mut_aa[idx]:
                    continue
                chem_sev = _nonconservative_chem_shift(wt_aa[idx], mut_aa[idx])

                if use_3d_cryoem:
                    feat = cryoem_map.get(idx + 1)
                    # 1. Cryo-EM disorder / local-resolution filter: unresolved cytoplasmic loops
                    #    or flexible non-latch linkers (B > 82 A^2) are structurally tolerant, whereas
                    #    two-state mobile latches (e.g. IFM hinged lid: unbound in 7FBS, buried in 7W9K) are active!
                    if feat is None or (
                        not feat.is_well_ordered_cryoem_density
                        and not feat.stabilizes_inactivated_over_open
                    ):
                        continue

                    # Weight biophysical coupling by cryo-EM map order (or 0.85 for mobile IFM latch)
                    res_conf = (
                        0.88
                        if feat.stabilizes_inactivated_over_open
                        else float(np.clip((4.45 - (feat.local_res_a or 4.0)) / 1.45, 0.25, 1.0))
                    )
                    joint_sev = res_conf * max(esm_severity, 0.78 * chem_sev)

                    d_pore = feat.dist_pore_axis_a if feat.dist_pore_axis_a is not None else 99.0
                    d_inact = (
                        feat.dist_inactivation_pocket_a
                        if feat.dist_inactivation_pocket_a is not None
                        else 99.0
                    )
                    d_vsd = (
                        feat.dist_vsd_gating_center_a
                        if feat.dist_vsd_gating_center_a is not None
                        else 99.0
                    )

                    if feat.stabilizes_inactivated_over_open:
                        # Two-State Cryo-EM ΔΔG (Open 7FBS -> Fast-Inactivated 6J8E/7W9K/8FHD/7DTD):
                        # Residue docks or gains packing specifically in the Fast-Inactivated state
                        # (IFM lid, CTD EF-hand latch, DIV-S5 receptor, distal DIV-S6 latch).
                        # Perturbing it raises ΔG_inact relative to ΔG_open -> persistent I_NaP GoF!
                        if chem_sev <= 0.10 and esm_llr > -0.8:
                            continue
                        v_half_act_shift_mv -= 5.2 * max(0.48, joint_sev)
                        inact_persistent_shift += 0.72 * max(0.48, joint_sev)
                    elif d_pore <= 16.0:
                        # Rigid / Open-Stabilized Central Pore & S6 Permeation Hinge (7FBS dN <= 0) -> LoF
                        if chem_sev <= 0.10 and esm_llr > -0.8:
                            continue
                        conductance_scale *= max(0.12, 1.0 - 0.88 * joint_sev)
                        v_half_act_shift_mv += 3.6 * joint_sev
                    elif d_vsd <= 12.0 and d_inact > 16.0:
                        # 3D Voltage-Sensor Gating-Charge Transfer Center (S4 R1-R4 / S2 ENC)
                        if wt_aa[idx] in POSITIVE_AA and mut_aa[idx] not in POSITIVE_AA:
                            v_half_act_shift_mv += 5.8 * max(0.45, joint_sev)
                            conductance_scale *= max(0.32, 1.0 - 0.65 * joint_sev)
                        elif chem_sev >= 0.50:
                            v_half_act_shift_mv -= 4.2 * joint_sev
                            inact_persistent_shift += 0.25 * joint_sev
                    elif d_inact <= 17.5:
                        # Peripheral Cytoplasmic S4-S5 / DIV Inactivation Collar (open-packed dN <= 0)
                        if chem_sev <= 0.10 and esm_llr > -0.8:
                            continue
                        if (
                            mut_aa[idx] in NEGATIVE_AA
                            and wt_aa[idx] not in POSITIVE_AA
                            and esm_llr < -3.0
                        ):
                            conductance_scale *= max(0.18, 1.0 - 0.82 * joint_sev)
                            v_half_act_shift_mv += 3.2 * joint_sev
                        else:
                            v_half_act_shift_mv -= 5.2 * max(0.45, joint_sev)
                            inact_persistent_shift += 0.68 * max(0.45, joint_sev)
                    continue

                # Fallback for mini-loci without full-length 3D cryo-EM table
                matched_role: str | None = None
                for dom in bundle.transcript.domains:
                    if dom.aa_start <= idx < dom.aa_end:
                        matched_role = dom.role
                        break
                joint_sev = max(esm_severity, 0.75 * chem_sev) if matched_role else esm_severity
                if matched_role == "pore_loop":
                    conductance_scale *= max(0.12, 1.0 - 0.85 * joint_sev)
                    v_half_act_shift_mv += 3.5 * joint_sev
                elif matched_role == "voltage_sensor":
                    if wt_aa[idx] in POSITIVE_AA and mut_aa[idx] not in POSITIVE_AA:
                        v_half_act_shift_mv += 6.2 * max(0.5, joint_sev)
                        conductance_scale *= max(0.35, 1.0 - 0.55 * joint_sev)
                    else:
                        v_half_act_shift_mv -= 4.5 * joint_sev
                elif matched_role == "inactivation_gate":
                    v_half_act_shift_mv -= 5.0 * max(0.45, joint_sev)
                    inact_persistent_shift += 0.65 * max(0.45, joint_sev)

            shifts.extend(
                [
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="nav_v_half_act_mv",
                        compartment_scope=[
                            Compartment.AIS,
                            Compartment.PROXIMAL_DENDRITE,
                            Compartment.DISTAL_DENDRITE,
                        ],
                        wt_value=-32.0,
                        mut_value=round(-32.0 + v_half_act_shift_mv, 4),
                        delta_mean=round(v_half_act_shift_mv, 4),
                        delta_std=0.85 if abs(v_half_act_shift_mv) > 0.1 else 0.20,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="nav_persistent_current_frac",
                        compartment_scope=[Compartment.AIS, Compartment.PROXIMAL_DENDRITE],
                        wt_value=0.015,
                        mut_value=round(0.015 + inact_persistent_shift * 0.06, 5),
                        delta_mean=round(inact_persistent_shift * 0.06, 5),
                        delta_std=0.004 if inact_persistent_shift > 0 else 0.001,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="intrinsic_unit_activity",
                        compartment_scope=[
                            Compartment.AIS,
                            Compartment.PROXIMAL_DENDRITE,
                            Compartment.DISTAL_DENDRITE,
                        ],
                        wt_value=1.0,
                        mut_value=round(conductance_scale, 4),
                        delta_mean=round(conductance_scale - 1.0, 4),
                        delta_std=0.06 if conductance_scale < 0.95 else 0.02,
                    ),
                ]
            )
        elif bundle.transcript.gene_family == "synaptic_ras_gap":
            gap_activity = 1.0 - bundle.mut.ptc_info.truncated_fraction
            if pangolin_disruption >= 0.20:
                gap_activity *= max(0.08, 1.0 - 1.15 * pangolin_disruption)

            if len(wt_aa) == len(mut_aa):
                for idx in range(len(wt_aa)):
                    if wt_aa[idx] == mut_aa[idx]:
                        continue
                    in_core_dom = any(
                        dom.aa_start <= idx < dom.aa_end
                        and dom.role in ("ras_gap_catalytic", "scaffold")
                        for dom in bundle.transcript.domains
                    )
                    chem_sev = _nonconservative_chem_shift(wt_aa[idx], mut_aa[idx])
                    if chem_sev <= 0.10 and esm_llr > -1.0:
                        continue  # Conservative benign substitution (e.g. S535T)
                    dom_sev = max(esm_severity, 0.70 * chem_sev if in_core_dom else 0.0)
                    if dom_sev > 0.30:
                        gap_activity *= max(0.18, 1.0 - 0.80 * dom_sev)

            wt_has_pdz = wt_aa.endswith(("QTRV", "NTADH"))
            mut_has_pdz = (
                mut_aa.endswith(("QTRV", "NTADH")) and not bundle.mut.ptc_info.has_premature_stop
            )
            wt_pdz_val = 1.0 if wt_has_pdz else 0.35
            if wt_has_pdz:
                mut_pdz_val = (1.0 if mut_has_pdz else 0.12) * max(
                    0.15, 1.0 - 0.85 * eff_splice_shift
                )
            else:
                mut_pdz_val = (
                    0.35
                    * (1.0 - bundle.mut.ptc_info.truncated_fraction)
                    * max(0.15, 1.0 - 0.85 * eff_splice_shift)
                )

            shifts.extend(
                [
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="intrinsic_unit_activity",
                        compartment_scope=[Compartment.SPINE, Compartment.DISTAL_DENDRITE],
                        wt_value=1.0,
                        mut_value=round(gap_activity, 4),
                        delta_mean=round(gap_activity - 1.0, 4),
                        delta_std=0.06 if gap_activity < 0.95 else 0.02,
                    ),
                    ParameterShift(
                        head_slot=self.slot,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        parameter_name="psd_pdz_retention",
                        compartment_scope=[Compartment.SPINE],
                        wt_value=wt_pdz_val,
                        mut_value=round(mut_pdz_val, 4),
                        delta_mean=round(mut_pdz_val - wt_pdz_val, 4),
                        delta_std=0.05,
                    ),
                ]
            )
        return shifts


class PretrainedTurnoverSinkHead(PredictorHead):
    """Real Wave-1 `UOT_SINK`: 55-nt EJC NMD + Pangolin PTC-splice + ESM-2 missense destabilization."""

    slot = HeadSlot.UOT_SINK
    model_name = "NMD55_Pangolin_ESM2_Stability"
    model_version = "1.0.0"
    wave = 1
    license_policy = PERMISSIVE_OPEN_POLICY

    def __init__(self, esm_model_id: str = "facebook/esm2_t12_35M_UR50D") -> None:
        self.esm_model_id = esm_model_id

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        pangolin = PangolinBrainRunner.shared()
        esm = Esm2Runner.shared(self.esm_model_id)

        splice_loss, splice_gain = pangolin.score_variant_window(
            wt_locus_dna=bundle.wt.genomic_dna,
            var_pos=bundle.variant.pos,
            ref=bundle.variant.ref,
            alt=bundle.variant.alt,
            exons=bundle.transcript.exons,
        )
        pangolin_disruption = max(abs(splice_loss), splice_gain)
        esm_llr, _, _, _ = esm.score_protein_variant(
            bundle.wt.protein_aa, bundle.mut.protein_aa
        )

        are_count = bundle.wt.utr3.count("AUUUA")
        wt_mrna_k = round(0.08 + 0.02 * min(6, are_count), 5)
        mut_mrna_k = wt_mrna_k
        if bundle.mut.ptc_info.triggers_nmd_55nt_rule:
            mut_mrna_k = round(wt_mrna_k * 9.5, 5)
        elif pangolin_disruption >= 0.35:
            # Canonical splice disruption frequently induces out-of-frame exon skipping + NMD
            mut_mrna_k = round(wt_mrna_k * (1.0 + 6.5 * pangolin_disruption), 5)

        wt_prot_k = 0.045
        mut_prot_k = wt_prot_k
        if bundle.mut.ptc_info.has_premature_stop:
            mut_prot_k = round(wt_prot_k + 0.22 * bundle.mut.ptc_info.truncated_fraction, 5)
        elif esm_llr < -6.5:
            # Strongly unfavorable ESM-2 LLR reflects hydrophobic core packing defects & clearance
            mut_prot_k = round(wt_prot_k + 0.015 * abs(esm_llr + 6.5), 5)

        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="mrna_decay_rate_hr",
                compartment_scope=list(Compartment),
                wt_value=wt_mrna_k,
                mut_value=mut_mrna_k,
                delta_mean=round(mut_mrna_k - wt_mrna_k, 5),
                delta_std=round(0.07 * abs(mut_mrna_k - wt_mrna_k) + 0.004, 5),
            ),
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="protein_decay_rate_hr",
                compartment_scope=list(Compartment),
                wt_value=wt_prot_k,
                mut_value=mut_prot_k,
                delta_mean=round(mut_prot_k - wt_prot_k, 5),
                delta_std=round(0.08 * abs(mut_prot_k - wt_prot_k) + 0.003, 5),
            ),
        ]


class PretrainedEsm2EmbeddingHead(PredictorHead):
    """Real Wave-1 `GENE_EMBEDDING` (Tier 2): ESM-2 35M hidden-state displacement."""

    slot = HeadSlot.GENE_EMBEDDING
    model_name = "Meta_ESM2_t12_35M_UR50D"
    model_version = "1.0.0"
    wave = 1
    license_policy = PERMISSIVE_OPEN_POLICY

    def __init__(self, esm_model_id: str = "facebook/esm2_t12_35M_UR50D") -> None:
        self.esm_model_id = esm_model_id

    def predict(
        self,
        bundle: SequenceSliceBundle,
        context: CellularContext,
    ) -> list[ParameterShift]:
        esm = Esm2Runner.shared(self.esm_model_id)
        _, _, _, hidden_l2 = esm.score_protein_variant(
            bundle.wt.protein_aa, bundle.mut.protein_aa
        )
        ood = hidden_l2 > 2.5 or (not bundle.conserved_locus_position)
        reason = (
            f"Large ESM-2 hidden-state shift (L2={hidden_l2:.2f})"
            if hidden_l2 > 2.5
            else None
        )
        return [
            ParameterShift(
                head_slot=self.slot,
                model_name=self.model_name,
                model_version=self.model_version,
                parameter_name="tier2_embedding_l2_shift",
                compartment_scope=list(Compartment),
                wt_value=0.0,
                mut_value=hidden_l2,
                delta_mean=hidden_l2,
                delta_std=round(0.05 * hidden_l2 + 0.01, 5),
                ood_flag=ood,
                ood_reason=reason,
                tier=2,
            )
        ]
