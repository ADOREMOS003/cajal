"""Reconstruct exact GRCh38 SCN2A & SYNGAP1 exon models and extract ClinVar + Patch-Clamp cohorts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

CODON_TO_AA: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "UGA": "*", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGA": "R", "AGG": "R", "AGT": "S", "AGC": "S",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

SINGLE_BASE_CODONS: dict[str, list[str]] = {}
for _cod, _aa in CODON_TO_AA.items():
    SINGLE_BASE_CODONS.setdefault(_aa, []).append(_cod)


def _translate_dna(cds_dna: str) -> str:
    out: list[str] = []
    for i in range(0, len(cds_dna) - 2, 3):
        aa = CODON_TO_AA.get(cds_dna[i : i + 3], "X")
        if aa == "*":
            break
        out.append(aa)
    return "".join(out)


def load_swissprot_proteins() -> dict[str, str]:
    prots: dict[str, str] = {}
    for shard in (
        "data/train-00000-of-00001-20760e7ed8f9d083.parquet",
        "data/test-00000-of-00001-8ac8dbd0650934e1.parquet",
    ):
        p = hf_hub_download("wesleywt/uniprot_sprot", shard, repo_type="dataset")
        t = pq.read_table(p)
        for i in range(t.num_rows):
            uid = t["uniprot_id"][i].as_py()
            if uid in ("Q99250", "Q96PV0"):
                prots[uid] = t["sequences"][i].as_py()
    return prots


def stitch_grch38_locus(chrom: str, min_pos: int, max_pos: int) -> tuple[int, str]:
    """Stitch 0-indexed GRCh38 genomic DNA canvas from gonzalobenegas/human-genome-cds."""
    tiles: list[dict] = []
    for split in ("train.jsonl.gz", "validation.jsonl.gz", "test.jsonl.gz"):
        p = hf_hub_download("gonzalobenegas/human-genome-cds", split, repo_type="dataset")
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["strand"] == "+" and r["chrom"] == chrom:
                    if min_pos <= r["start"] <= max_pos:
                        tiles.append(r)
    tiles.sort(key=lambda x: x["start"])
    lo = tiles[0]["start"]
    hi = max(x["end"] for x in tiles)
    canvas = ["N"] * (hi - lo)
    for x in tiles:
        s = x["start"] - lo
        for i, ch in enumerate(x["seq"].upper()):
            canvas[s + i] = ch
    return lo, "".join(canvas)


def map_protein_exons_to_grch38(dna: str, target_aa: str) -> list[tuple[int, int]]:
    """Exact spliced-alignment DP mapping `target_aa + '*'` onto `dna` via GT/GC...AG introns.

    Because `gonzalobenegas/human-genome-cds` consists of 512-bp windows centered on every CDS exon
    separated by `N`-filled deep intronic gaps, every contiguous non-`N` island contains one or more
    exons flanked by exact intronic splice sites! We use nucleotide-phase DP across candidate exons.
    """
    full_aa = target_aa + "*"
    total_nt = 3 * len(full_aa)

    # Identify contiguous sequenced islands (non-'N' blocks)
    islands: list[tuple[int, int]] = []
    i = 0
    n = len(dna)
    while i < n:
        if dna[i] != "N":
            j = i
            while j < n and dna[j] != "N":
                j += 1
            islands.append((i, j))
            i = j
        else:
            i += 1

    print(f"  Sequenced islands: {len(islands)}, target CDS nt: {total_nt}")

    # DP state: mRNA nt offset `k` -> `(last_genomic_end, expected_acceptor, list_of_exons)`
    states: dict[int, tuple[int, str, list[tuple[int, int]]]] = {0: (-1, "START", [])}

    for isl_start, isl_end in islands:
        processed_in_island: set[int] = set()
        changed = True
        while changed:
            changed = False
            new_entries: dict[int, tuple[int, str, list[tuple[int, int]]]] = {}
            for k, (prev_end, req_acc, exons_so_far) in list(states.items()):
                if k >= total_nt or k in processed_in_island:
                    continue
                processed_in_island.add(k)
                search_lo = max(isl_start, prev_end + 20 if prev_end >= 0 else isl_start)
                if search_lo >= isl_end:
                    continue

                for s in range(search_lo, isl_end - 2):
                    if k == 0:
                        if dna[s : s + 3] != "ATG":
                            continue
                    else:
                        if s < 2 or dna[s - 2 : s] != req_acc:
                            continue

                    phase = k % 3
                    if phase != 0:
                        prev_e = exons_so_far[-1][1]
                        tail = dna[prev_e - phase : prev_e]
                        need = 3 - phase
                        if s + need > isl_end:
                            continue
                        split_codon = tail + dna[s : s + need]
                        aa_idx = k // 3
                        if CODON_TO_AA.get(split_codon) != full_aa[aa_idx]:
                            continue
                        cur_g = s + need
                        cur_k = k + need
                    else:
                        cur_g = s
                        cur_k = k

                    while True:
                        if cur_k == total_nt:
                            new_entries[cur_k] = (cur_g, "DONE", exons_so_far + [(s, cur_g)])
                            break

                        for split_rem in (0, 1, 2):
                            e_cand = cur_g + split_rem
                            k_cand = cur_k + split_rem
                            if k_cand >= total_nt or e_cand + 2 > isl_end:
                                continue
                            donor = dna[e_cand : e_cand + 2]
                            if donor in ("GT", "GC", "AT"):
                                next_acc = "AC" if donor == "AT" else "AG"
                                if split_rem > 0:
                                    pref = dna[cur_g : e_cand]
                                    target_res = full_aa[cur_k // 3]
                                    if not any(
                                        c.startswith(pref)
                                        for c in SINGLE_BASE_CODONS[target_res]
                                    ):
                                        continue
                                if k_cand not in states and k_cand not in new_entries:
                                    new_entries[k_cand] = (
                                        e_cand,
                                        next_acc,
                                        exons_so_far + [(s, e_cand)],
                                    )

                        if cur_g + 3 > isl_end or cur_k + 3 > total_nt:
                            break
                        codon = dna[cur_g : cur_g + 3]
                        if CODON_TO_AA.get(codon) != full_aa[cur_k // 3]:
                            break
                        cur_g += 3
                        cur_k += 3

            for nk, val in new_entries.items():
                if nk not in states:
                    states[nk] = val
                    changed = True

        # Prune spurious lagging branches more than 600 nt behind the leading mRNA frontier
        frontier_k = max(states)
        if total_nt not in states:
            states = {k: v for k, v in states.items() if k >= frontier_k - 600}

    if total_nt not in states:
        best_k = max(states)
        raise RuntimeError(
            f"Could only align up to nt {best_k}/{total_nt} (aa {best_k // 3}/{len(full_aa)})."
        )
    exons = states[total_nt][2]
    spliced_cds = "".join(dna[s:e] for s, e in exons)
    translated = _translate_dna(spliced_cds)
    assert translated == target_aa, f"Translation mismatch: {len(translated)} vs {len(target_aa)}"
    return exons


def main() -> None:
    prots = load_swissprot_proteins()
    out_data: dict[str, dict] = {}

    for sym, chrom, uid, lo_bound, hi_bound in [
        ("SCN2A", "2", "Q99250", 165290000, 165395000),
        ("SYNGAP1", "6", "Q96PV0", 33419000, 33457000),
    ]:
        print(f"=== Reconstructing GRCh38 {sym} ({uid}) ===")
        origin_0based, dna = stitch_grch38_locus(chrom, lo_bound, hi_bound)
        exons = map_protein_exons_to_grch38(dna, prots[uid])
        print(f"  SUCCESS: {sym} mapped across {len(exons)} exact GRCh38 coding exons!")

        # Extend first exon 30 bp upstream (5'UTR) and last exon 60 bp downstream (3'UTR) within sequenced island
        first_s, first_e = exons[0]
        utr5_s = first_s
        while utr5_s > 0 and first_s - utr5_s < 36 and dna[utr5_s - 1] != "N":
            utr5_s -= 1
        last_s, last_e = exons[-1]
        utr3_e = last_e
        while utr3_e < len(dna) and utr3_e - last_e < 60 and dna[utr3_e] != "N":
            utr3_e += 1

        full_exons = [(utr5_s, first_e)] + exons[1:-1] + [(last_s, utr3_e)]
        out_data[sym] = {
            "chrom": chrom,
            "origin_0based": origin_0based,
            "uniprot_id": uid,
            "protein_len": len(prots[uid]),
            "cds_start_in_mrna": first_s - utr5_s,
            "exons_local": full_exons,
            "genomic_dna": dna,
        }

    # Extract ClinVar variants overlapping covered (non-'N') positions in SCN2A and SYNGAP1!
    t_cod = pq.read_table(
        hf_hub_download(
            "HuggingFaceBio/clinvar-vep", "coding/clinvar_coding.parquet", repo_type="dataset"
        )
    )
    t_song = pq.read_table(
        hf_hub_download("songlab/clinvar", "test.parquet", repo_type="dataset")
    )
    # Index ESM-1b scores from songlab/clinvar by (chrom, pos, ref, alt)
    esm1b_lookup: dict[tuple[str, int, str, str], float] = {}
    for i in range(t_song.num_rows):
        v_esm = t_song["ESM-1b"][i].as_py()
        if v_esm is not None:
            key = (
                str(t_song["chrom"][i].as_py()),
                int(t_song["pos"][i].as_py()),
                str(t_song["ref"][i].as_py()),
                str(t_song["alt"][i].as_py()),
            )
            esm1b_lookup[key] = float(v_esm)

    t_nc = pq.read_table(
        hf_hub_download(
            "HuggingFaceBio/clinvar-vep",
            "non_coding/clinvar_non_coding.parquet",
            repo_type="dataset",
        )
    )

    clinvar_records: list[dict] = []
    for sym in ("SCN2A", "SYNGAP1"):
        meta = out_data[sym]
        ch = meta["chrom"]
        orig = meta["origin_0based"]
        dna = meta["genomic_dna"]

        sub = t_cod.filter(
            (pc.field("chrom") == ch)
            & (pc.field("pos") >= orig + 1)
            & (pc.field("pos") <= orig + len(dna))
        )
        for i in range(sub.num_rows):
            pos_1b = int(sub["pos"][i].as_py())
            ref = str(sub["ref"][i].as_py()).upper()
            alt = str(sub["alt"][i].as_py()).upper()
            local_pos = pos_1b - 1 - orig
            if dna[local_pos : local_pos + len(ref)] == ref:
                clinvar_records.append(
                    {
                        "gene_symbol": sym,
                        "chrom": ch,
                        "pos_1based": pos_1b,
                        "local_pos": local_pos,
                        "ref": ref,
                        "alt": alt,
                        "label": int(sub["label"][i].as_py()),
                        "category": "coding",
                        "CADD": sub["CADD"][i].as_py(),
                        "GPN-MSA": sub["GPN-MSA"][i].as_py(),
                        "NT-v2": sub["NT-v2"][i].as_py(),
                        "Evo2-7B": sub["Evo2-7B"][i].as_py(),
                        "ESM-1b": esm1b_lookup.get((ch, pos_1b, ref, alt)),
                    }
                )

        sub_nc = t_nc.filter(pc.field("gene_symbol") == sym)
        for i in range(sub_nc.num_rows):
            pos_1b = int(sub_nc["pos"][i].as_py())
            ref = str(sub_nc["ref"][i].as_py()).upper()
            alt = str(sub_nc["alt"][i].as_py()).upper()
            local_pos = pos_1b - 1 - orig
            if 0 <= local_pos < len(dna) and dna[local_pos : local_pos + len(ref)] == ref:
                clinvar_records.append(
                    {
                        "gene_symbol": sym,
                        "chrom": ch,
                        "pos_1based": pos_1b,
                        "local_pos": local_pos,
                        "ref": ref,
                        "alt": alt,
                        "label": int(sub_nc["label"][i].as_py()),
                        "category": str(sub_nc["region_subtype"][i].as_py()),
                        "CADD": None,
                        "GPN-MSA": None,
                        "NT-v2": None,
                        "Evo2-7B": None,
                        "ESM-1b": None,
                    }
                )

    print(
        "Matched GRCh38 ClinVar records:",
        len(clinvar_records),
        "SCN2A:",
        sum(1 for r in clinvar_records if r["gene_symbol"] == "SCN2A"),
        "SYNGAP1:",
        sum(1 for r in clinvar_records if r["gene_symbol"] == "SYNGAP1"),
    )

    dest = Path(__file__).resolve().parents[1] / "src" / "cajal" / "data" / "grch38_loci_and_clinvar.json.gz"
    with gzip.open(dest, "wt", encoding="utf-8") as gz:
        json.dump({"loci": out_data, "clinvar": clinvar_records}, gz)
    print(f"Saved compressed GRCh38 fixture to {dest} ({dest.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
