"""Prepare and annotate the aber/doch design variants.

Offsets refer to 'sentence' (no speaker labels); end offsets are exclusive.
Particle-absent b/d duplicates are collapsed, with source labels preserved.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = tuple(x + target + p for x in "xy" for target in "an" for p in "bd")
# (particle present, first AI/NAI lexical divergence, one-based)
DESIGNS = {
    "V1_ohne_Partikel": (False, 1),
    "V2_ohne_Genushinweis": (True, 2),
    "V3_mit_wollen": (True, 4),
    "V3b": (True, 4),
    "V3c": (True, 4),
    "V4_lexikalisch": (False, 3),
    "V4b": (False, 3),
    "V4c": (False, 3),
}
MATCHED_FAMILIES = {
    "V3_mit_wollen": "V3_V4_original",
    "V4_lexikalisch": "V3_V4_original",
    "V3b": "V3_V4_b",
    "V4b": "V3_V4_b",
    "V3c": "V3_V4_c",
    "V4c": "V3_V4_c",
}
REGIONS = ("pre_particle", "particle", "post_particle",
           "disambiguation_onset", "denial_end")
WORD = re.compile(r"\b\w+(?:[-'’]\w+)*\b", re.UNICODE)


def variant_name(path: Path) -> str:
    # Also accepts download suffixes such as "(1)".
    return re.sub(r"\(\d+\)$", "", path.stem).removeprefix("stimuli_")


def words(text: str):
    return list(WORD.finditer(text))


def first_divergence(left: str, right: str) -> int:
    a = [m.group() for m in words(left)]
    b = [m.group() for m in words(right)]
    for i, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return i
    raise ValueError(f"No differing word in denials: {left!r}, {right!r}")


def preprocess_stimuli(input_file: Path) -> pd.DataFrame:
    variant = variant_name(input_file)
    if variant not in DESIGNS:
        raise ValueError(f"Unknown design variant: {variant}")
    present, divergence = DESIGNS[variant]

    raw = pd.read_csv(input_file, sep=";", encoding="utf-8-sig")
    df = raw[raw["condition"].isin(CONDITIONS)].copy()
    if df.empty:
        raise ValueError(f"No experimental rows in {input_file}")
    df["item"] = df["item_number_original"]
    df["list"] = df["list_partial"]
    for column in ("statement", "denial"):
        if df[column].isna().any():
            raise ValueError(f"Missing {column} in {input_file}")
        df[column] = df[column].str.strip()

    if df.duplicated(["item", "condition"]).any():
        raise ValueError(f"Duplicate item-condition combination in {input_file}")
    lookup = df.set_index(["item", "condition"])
    # Fail explicitly if a changed item no longer fits the design.
    for item, group in df.groupby("item", sort=False):
        if set(group["condition"]) != set(CONDITIONS):
            raise ValueError(f"{variant}: item {item} lacks some conditions")
        for order in "xy":
            statements = [lookup.loc[(item, order + a + p), "statement"]
                          for a in "an" for p in "bd"]
            if len(set(statements)) != 1:
                raise ValueError(f"{variant}: item {item}, {order}: statements differ")
            for p in "bd":
                a = lookup.loc[(item, order + "a" + p), "denial"]
                n = lookup.loc[(item, order + "n" + p), "denial"]
                actual = first_divergence(a, n)
                if actual != divergence:
                    raise ValueError(f"{variant}: item {item}, {order}{p}: "
                                     f"divergence at word {actual}, expected {divergence}")
            for target in "an":
                b = lookup.loc[(item, order + target + "b"), "denial"]
                d = lookup.loc[(item, order + target + "d"), "denial"]
                if present:
                    # Only the particle itself may differ between b and d.
                    bw, dw = words(b), words(d)
                    if len(bw) < 3 or len(dw) < 3:
                        raise ValueError(f"{variant}: short denial in item {item}")
                    if bw[2].group() != "aber" or dw[2].group() != "doch":
                        raise ValueError(f"{variant}: expected particle at word 3, item {item}")
                    replaced = b[:bw[2].start()] + "doch" + b[bw[2].end():]
                    if replaced != d:
                        raise ValueError(f"{variant}: b/d denials differ beyond particle, item {item}")
                elif b != d:
                    raise ValueError(f"{variant}: particle-absent denials differ, item {item}")

    df["actual_condition"] = df["condition"] if present else df["condition"].str[:2]
    records = []
    for (item, condition), group in df.groupby(["item", "actual_condition"], sort=False):
        group = group.sort_values("condition")
        row = group.iloc[0]
        if len(group) != (1 if present else 2):
            raise ValueError(f"{variant}: unexpected source rows for {item}/{condition}")
        for col in ("statement", "denial", "question", "answer_A", "answer_B", "correct_answer"):
            if group[col].nunique(dropna=False) != 1:
                raise ValueError(f"{variant}: inconsistent duplicate {col}, item {item}/{condition}")
        statement, denial = row["statement"], row["denial"]
        sentence = statement + " " + denial
        denial_start = len(statement) + 1
        dw = words(denial)
        if len(dw) < (4 if present else 3):
            raise ValueError(f"{variant}: short denial, item {item}/{condition}")

        particle = ("aber" if condition[-1] == "b" else "doch") if present else "none"
        if present and dw[2].group() != particle:
            raise ValueError(f"{variant}: unexpected particle, item {item}/{condition}")
        if not present and any(m.group().lower() in {"aber", "doch"} for m in dw):
            raise ValueError(f"{variant}: unexpected particle, item {item}/{condition}")

        # The NAI relative clause begins after the first comma and ends at the second.
        # Matrix (AI proxy) = lexical material outside these two delimiters.
        commas = [m.start() for m in re.finditer(",", statement)]
        if len(commas) != 2 or "übrigens" not in statement[commas[0]:commas[1]]:
            raise ValueError(f"{variant}: unexpected relative-clause structure, item {item}")
        nai_start = commas[0] + 1
        while statement[nai_start].isspace():
            nai_start += 1
        nai_end = commas[1]
        while statement[nai_end - 1].isspace():
            nai_end -= 1

        source_conditions = "|".join(group["condition"].astype(str))
        source_lists = "|".join(group["list"].astype(str))
        record = {
            "variant": variant,
            "stimulus_id": f"{variant}:{item}:{condition}",
            "item": item,
            "list": source_lists,
            "condition": condition,
            "source_conditions": source_conditions,
            "source_lists": source_lists,
            "statement_order": condition[0],
            "denial_target": "AI" if condition[1] == "a" else "NAI",
            "particle_present": present,
            "particle_identity": particle,
            "matched_family": MATCHED_FAMILIES.get(variant, ""),
            "matched_id": (f"{MATCHED_FAMILIES[variant]}:{item}:{condition[:2]}"
                           if variant in MATCHED_FAMILIES else ""),
            "statement": "A: " + statement,
            "denial": "B: " + denial,
            "question": row["question"],
            "answer_A": row["answer_A"],
            "answer_B": row["answer_B"],
            "correct_answer": row["correct_answer"],
            "sentence": sentence,
            "statement_start": 0,
            "statement_end": len(statement),
            "denial_start": denial_start,
            "nai_start": nai_start,
            "nai_end": nai_end,
        }
        region_positions = {
            "pre_particle": 2,
            "particle": 3 if present else None,
            "post_particle": 4 if present else 3,
            "disambiguation_onset": divergence,
            "denial_end": len(dw),
        }
        for region, position in region_positions.items():
            match = dw[position - 1] if position is not None else None
            record[f"{region}_text"] = match.group() if match else None
            record[f"{region}_start"] = denial_start + match.start() if match else None
            record[f"{region}_end"] = denial_start + match.end() if match else None
            record[f"{region}_word_position"] = position

        records.append(record)

    result = pd.DataFrame(records)
    for region in REGIONS:
        for suffix in ("start", "end", "word_position"):
            col = f"{region}_{suffix}"
            result[col] = result[col].astype("Int64")
    if result["stimulus_id"].duplicated().any():
        raise ValueError(f"{variant}: nonunique stimulus IDs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "data/raw/aber_doch_design_variants")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/preprocessed/aber_doch_design_variants")
    parser.add_argument("--variant", choices=DESIGNS, help="Process only this variant")
    args = parser.parse_args()
    files = [p for p in sorted(args.input_dir.glob("stimuli_*.csv"))
             if variant_name(p) in DESIGNS
             and (args.variant is None or variant_name(p) == args.variant)]
    if not files:
        parser.error(f"No matching stimulus files in {args.input_dir}")
    if len({variant_name(p) for p in files}) != len(files):
        parser.error("More than one input file for a design variant")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        df = preprocess_stimuli(path)
        out = args.output_dir / f"stimuli_{variant_name(path)}_preprocessed.csv"
        df.to_csv(out, index=False, encoding="utf-8")
        print(f"Saved: {out.name} ({len(df)} unique stimuli)", flush=True)


if __name__ == "__main__":
    main()
