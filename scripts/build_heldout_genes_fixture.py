"""Reconstruct exact GRCh38 exon models & ClinVar cohorts for 5 held-out genes (SCN8A, SCN1A, SCN9A, NF1, RASA1)."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from build_grch38_benchmark_fixture import _translate_dna, map_protein_exons_to_grch38

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


HELDOUT_GENE_SPECS: list[tuple[str, str, str, str, int, int]] = [
    # (gene_symbol, chrom, strand, uniprot_id, lo_bound_0b, hi_bound_0b)
    ("SCN8A", "12", "+", "Q9UQD0", 51590000, 51820000),
    ("SCN1A", "2", "-", "P35498", 165980000, 166150000),
    ("SCN9A", "2", "-", "Q15858", 166190000, 166380000),
    ("NF1", "17", "+", "P21359", 31090000, 31380000),
    ("RASA1", "5", "+", "P20936", 87260000, 87400000),
]


def load_heldout_swissprot_proteins() -> dict[str, str]:
    target_uids = {g[3] for g in HELDOUT_GENE_SPECS}
    prots: dict[str, str] = {}
    for shard in (
        "data/train-00000-of-00001-20760e7ed8f9d083.parquet",
        "data/test-00000-of-00001-8ac8dbd0650934e1.parquet",
    ):
        p = hf_hub_download("wesleywt/uniprot_sprot", shard, repo_type="dataset")
        t = pq.read_table(p)
        for i in range(t.num_rows):
            uid = t["uniprot_id"][i].as_py()
            if uid in target_uids:
                prots[uid] = t["sequences"][i].as_py()
    return prots


def stitch_grch38_stranded_locus(
    chrom: str,
    strand: str,
    min_pos: int,
    max_pos: int,
) -> tuple[int, int, str]:
    """Stitch 5'->3' sense GRCh38 genomic DNA locus for `+` or `-` strand genes.

    In `gonzalobenegas/human-genome-cds`, `[start, end)` are 0-based forward-strand GRCh38 coordinates,
    while `seq` is already oriented 5'->3' on the transcript strand (i.e. reverse-complemented when
    `strand == '-'`). For `-` strand genes we place `revcomp(seq)` on the forward canvas `[lo, hi)`
    and reverse-complement the entire stitched canvas once to obtain contiguous 5'->3' transcript-sense DNA.
    """
    tiles: list[dict] = []
    for split in ("train.jsonl.gz", "validation.jsonl.gz", "test.jsonl.gz"):
        p = hf_hub_download("gonzalobenegas/human-genome-cds", split, repo_type="dataset")
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["strand"] == strand and r["chrom"] == chrom:
                    if min_pos <= r["start"] <= max_pos:
                        tiles.append(r)
    if not tiles:
        raise RuntimeError(f"No CDS tiles found for chr{chrom} ({strand}) in [{min_pos}, {max_pos}]")

    tiles.sort(key=lambda x: x["start"])
    lo = min(x["start"] for x in tiles)
    hi = max(x["end"] for x in tiles)
    fwd_canvas = ["N"] * (hi - lo)
    for x in tiles:
        s = x["start"] - lo
        seq_fwd = x["seq"].upper() if strand == "+" else revcomp(x["seq"].upper())
        for i, ch in enumerate(seq_fwd):
            fwd_canvas[s + i] = ch

    fwd_str = "".join(fwd_canvas)
    locus_dna = fwd_str if strand == "+" else revcomp(fwd_str)
    return lo, hi, locus_dna


def classify_variant_consequence(
    dna: str,
    exons: list[tuple[int, int]],
    cds_start_in_mrna: int,
    local_pos: int,
    ref_locus: str,
    alt_locus: str,
    wt_prot: str,
) -> str:
    """Determine exact transcript-level molecular consequence on the reconstructed GRCh38 model."""
    in_exon = any(s <= local_pos < e for s, e in exons)
    if not in_exon:
        min_splice_dist = min(min(abs(local_pos - s), abs(local_pos - e)) for s, e in exons)
        return "splice_region" if min_splice_dist <= 8 else "intronic"

    if len(ref_locus) != len(alt_locus):
        return "frameshift_or_indel"

    mut_dna = dna[:local_pos] + alt_locus + dna[local_pos + len(ref_locus) :]
    mut_mrna = "".join(mut_dna[s:e] for s, e in exons)
    mut_cds = mut_mrna[cds_start_in_mrna:]
    mut_prot = _translate_dna(mut_cds)

    if len(mut_prot) < len(wt_prot):
        return "nonsense"
    if mut_prot == wt_prot:
        return "synonymous"
    return "missense"


def main() -> None:
    prots = load_heldout_swissprot_proteins()
    out_loci: dict[str, dict] = {}

    for sym, chrom, strand, uid, lo_bound, hi_bound in HELDOUT_GENE_SPECS:
        print(f"=== Reconstructing held-out GRCh38 {sym} (chr{chrom} {strand}, {uid}) ===")
        lo_0b, hi_0b, dna = stitch_grch38_stranded_locus(chrom, strand, lo_bound, hi_bound)
        exons = map_protein_exons_to_grch38(dna, prots[uid])
        print(f"  SUCCESS: {sym} mapped across {len(exons)} exact GRCh38 coding exons ({len(prots[uid])} aa)!")

        first_s, first_e = exons[0]
        utr5_s = first_s
        while utr5_s > 0 and first_s - utr5_s < 36 and dna[utr5_s - 1] != "N":
            utr5_s -= 1
        last_s, last_e = exons[-1]
        utr3_e = last_e
        while utr3_e < len(dna) and utr3_e - last_e < 60 and dna[utr3_e] != "N":
            utr3_e += 1

        full_exons = [(utr5_s, first_e)] + exons[1:-1] + [(last_s, utr3_e)]
        out_loci[sym] = {
            "chrom": chrom,
            "strand": strand,
            "origin_0based": lo_0b,
            "end_0based": hi_0b,
            "uniprot_id": uid,
            "protein_len": len(prots[uid]),
            "cds_start_in_mrna": first_s - utr5_s,
            "exons_local": full_exons,
            "genomic_dna": dna,
        }

    # Load all three ClinVar benchmark tables and merge by (chrom, pos_1b, ref_fwd, alt_fwd)
    t_gb = pq.read_table(
        hf_hub_download("gonzalobenegas/clinvar", "test.parquet", repo_type="dataset")
    )
    t_vep_cod = pq.read_table(
        hf_hub_download(
            "HuggingFaceBio/clinvar-vep", "coding/clinvar_coding.parquet", repo_type="dataset"
        )
    )
    t_vep_nc = pq.read_table(
        hf_hub_download(
            "HuggingFaceBio/clinvar-vep",
            "non_coding/clinvar_non_coding.parquet",
            repo_type="dataset",
        )
    )
    t_song = pq.read_table(
        hf_hub_download("songlab/clinvar", "test.parquet", repo_type="dataset")
    )

    # Build lookup maps for VEP and SongLab foundation model scores
    vep_lookup: dict[tuple[str, int, str, str], dict] = {}
    for i in range(t_vep_cod.num_rows):
        key = (
            str(t_vep_cod["chrom"][i].as_py()),
            int(t_vep_cod["pos"][i].as_py()),
            str(t_vep_cod["ref"][i].as_py()).upper(),
            str(t_vep_cod["alt"][i].as_py()).upper(),
        )
        vep_lookup[key] = {
            "label": int(t_vep_cod["label"][i].as_py()),
            "CADD": t_vep_cod["CADD"][i].as_py(),
            "GPN-MSA": t_vep_cod["GPN-MSA"][i].as_py(),
            "NT-v2": t_vep_cod["NT-v2"][i].as_py(),
            "Evo2-7B": t_vep_cod["Evo2-7B"][i].as_py(),
        }

    song_lookup: dict[tuple[str, int, str, str], dict] = {}
    for i in range(t_song.num_rows):
        key = (
            str(t_song["chrom"][i].as_py()),
            int(t_song["pos"][i].as_py()),
            str(t_song["ref"][i].as_py()).upper(),
            str(t_song["alt"][i].as_py()).upper(),
        )
        song_lookup[key] = {
            "label": int(t_song["label"][i].as_py()),
            "CADD": t_song["CADD"][i].as_py(),
            "GPN-MSA": t_song["GPN-MSA"][i].as_py(),
            "phyloP": t_song["phyloP-241m"][i].as_py(),
            "phastCons": t_song["phastCons-100v"][i].as_py(),
            "ESM-1b": t_song["ESM-1b"][i].as_py(),
        }

    rng = random.Random(42)
    sampled_clinvar: list[dict] = []

    for sym, chrom, strand, uid, _, _ in HELDOUT_GENE_SPECS:
        meta = out_loci[sym]
        lo_0b = meta["origin_0based"]
        hi_0b = meta["end_0based"]
        dna = meta["genomic_dna"]
        exons = meta["exons_local"]
        cds_start = meta["cds_start_in_mrna"]
        wt_prot = prots[uid]

        # Collect candidate variants across all 3 sources within [lo_0b + 1, hi_0b]
        merged_by_key: dict[tuple[str, int, str, str], dict] = {}

        sub_gb = t_gb.filter(
            (pc.field("chrom") == chrom)
            & (pc.field("pos") >= lo_0b + 1)
            & (pc.field("pos") <= hi_0b)
        )
        for i in range(sub_gb.num_rows):
            sig = str(sub_gb["clin_sig"][i].as_py())
            if sig not in ("Pathogenic", "Benign"):
                continue
            pos_1b = int(sub_gb["pos"][i].as_py())
            ref_f = str(sub_gb["ref"][i].as_py()).upper()
            alt_f = str(sub_gb["alt"][i].as_py()).upper()
            key = (chrom, pos_1b, ref_f, alt_f)
            merged_by_key[key] = {
                "label": 1 if sig == "Pathogenic" else 0,
                "CADD": sub_gb["CADD"][i].as_py(),
                "phyloP": sub_gb["phyloP"][i].as_py(),
                "phastCons": sub_gb["phastCons"][i].as_py(),
                "GPN-MSA": None,
                "NT-v2": None,
                "Evo2-7B": None,
                "ESM-1b": None,
            }

        sub_nc = t_vep_nc.filter(pc.field("gene_symbol") == sym)
        for i in range(sub_nc.num_rows):
            pos_1b = int(sub_nc["pos"][i].as_py())
            ref_f = str(sub_nc["ref"][i].as_py()).upper()
            alt_f = str(sub_nc["alt"][i].as_py()).upper()
            key = (chrom, pos_1b, ref_f, alt_f)
            merged_by_key.setdefault(
                key,
                {
                    "label": int(sub_nc["label"][i].as_py()),
                    "CADD": None,
                    "phyloP": None,
                    "phastCons": None,
                    "GPN-MSA": None,
                    "NT-v2": None,
                    "Evo2-7B": None,
                    "ESM-1b": None,
                },
            )

        # Also pull any coding variants from VEP / SongLab in [lo_0b + 1, hi_0b]
        for lookup in (vep_lookup, song_lookup):
            for key, bdict in lookup.items():
                if key[0] == chrom and (lo_0b + 1) <= key[1] <= hi_0b:
                    entry = merged_by_key.setdefault(
                        key,
                        {
                            "label": bdict["label"],
                            "CADD": None,
                            "phyloP": None,
                            "phastCons": None,
                            "GPN-MSA": None,
                            "NT-v2": None,
                            "Evo2-7B": None,
                            "ESM-1b": None,
                        },
                    )
                    for bk, bv in bdict.items():
                        if bk != "label" and bv is not None and entry.get(bk) is None:
                            entry[bk] = bv

        # Validate strand-aware genomic mapping onto `dna`
        valid_gene_rows: list[dict] = []
        for (_, pos_1b, ref_f, alt_f), entry in sorted(merged_by_key.items()):
            if "N" in ref_f or "N" in alt_f or len(ref_f) != 1 or len(alt_f) != 1:
                continue
            if strand == "+":
                local_pos = pos_1b - 1 - lo_0b
                ref_loc = ref_f
                alt_loc = alt_f
            else:
                local_pos = hi_0b - (pos_1b - 1 + len(ref_f))
                ref_loc = revcomp(ref_f)
                alt_loc = revcomp(alt_f)

            if not (0 <= local_pos and local_pos + len(ref_loc) <= len(dna)):
                continue
            if dna[local_pos : local_pos + len(ref_loc)] != ref_loc:
                continue

            conseq = classify_variant_consequence(
                dna, exons, cds_start, local_pos, ref_loc, alt_loc, wt_prot
            )
            valid_gene_rows.append(
                {
                    "gene_symbol": sym,
                    "chrom": chrom,
                    "strand": strand,
                    "pos_1based": pos_1b,
                    "local_pos": local_pos,
                    "ref": ref_loc,
                    "alt": alt_loc,
                    "ref_fwd": ref_f,
                    "alt_fwd": alt_f,
                    "label": int(entry["label"]),
                    "category": conseq,
                    "CADD": entry["CADD"],
                    "phyloP": entry["phyloP"],
                    "phastCons": entry["phastCons"],
                    "GPN-MSA": entry["GPN-MSA"],
                    "NT-v2": entry["NT-v2"],
                    "Evo2-7B": entry["Evo2-7B"],
                    "ESM-1b": entry["ESM-1b"],
                }
            )

        # Stratified class-balanced sampling (up to 24 Pathogenic + 24 Benign per gene)
        # Always keep 100% of Benign missense and Benign splice_region variants!
        ben_all = [r for r in valid_gene_rows if r["label"] == 0]
        pat_all = [r for r in valid_gene_rows if r["label"] == 1]

        ben_priority = [r for r in ben_all if r["category"] in ("missense", "splice_region")]
        ben_other = [r for r in ben_all if r["category"] not in ("missense", "splice_region")]
        rng.shuffle(ben_other)
        ben_keep = ben_priority + ben_other[: max(0, 24 - len(ben_priority))]

        pat_mis = [r for r in pat_all if r["category"] == "missense"]
        pat_spl = [r for r in pat_all if r["category"] in ("splice_region", "intronic")]
        pat_ptc = [r for r in pat_all if r["category"] == "nonsense"]
        rng.shuffle(pat_mis)
        rng.shuffle(pat_spl)
        rng.shuffle(pat_ptc)

        pat_keep = pat_mis[:14] + pat_spl[:5] + pat_ptc[:5]
        if len(pat_keep) < 24:
            used_pos = {r["pos_1based"] for r in pat_keep}
            rem_pat = [r for r in pat_all if r["pos_1based"] not in used_pos]
            rng.shuffle(rem_pat)
            pat_keep.extend(rem_pat[: 24 - len(pat_keep)])

        gene_selected = sorted(ben_keep + pat_keep, key=lambda x: x["pos_1based"])
        sampled_clinvar.extend(gene_selected)

        from collections import Counter

        c_cat = Counter((r["label"], r["category"]) for r in gene_selected)
        print(
            f"  {sym}: {len(valid_gene_rows)} valid total -> selected {len(gene_selected)} "
            f"(Path={sum(r['label']==1 for r in gene_selected)}, "
            f"Ben={sum(r['label']==0 for r in gene_selected)}) | breakdown={dict(c_cat)}"
        )

    dest = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "cajal"
        / "data"
        / "grch38_heldout_genes.json.gz"
    )
    with gzip.open(dest, "wt", encoding="utf-8") as gz:
        json.dump({"loci": out_loci, "clinvar": sampled_clinvar}, gz)
    print(
        f"Saved held-out 5-gene GRCh38 fixture ({len(sampled_clinvar)} variants) "
        f"to {dest} ({dest.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
