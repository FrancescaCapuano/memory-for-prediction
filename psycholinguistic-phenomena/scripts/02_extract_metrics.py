"""Extract causal-LM surprisal and attention at annotated denial regions.

Reads the output of 01_preprocessing.py. Inference is performed once per
unique stimulus. Layer, head, and model token indices are zero-based.
Character offsets are half-open. Outputs are streamed to three CSV files.
"""
from __future__ import annotations

import argparse
import csv
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ("pre_particle", "particle", "post_particle",
           "disambiguation_onset", "denial_end")
DEFAULT_MODEL = "dbmdz/german-gpt2"
REQUIRED = (
    "variant", "stimulus_id", "item", "condition", "particle_present",
    "particle_identity", "sentence", "statement_start", "statement_end",
    "denial_start", "nai_start", "nai_end",
) + tuple(f"{region}_{part}" for region in REGIONS for part in ("text", "start", "end"))
# Attention is token-level and large. Keep identifiers and experimental factors
# here; all original metadata are retained in surprisal.csv and summary.csv.
ATTENTION_METADATA = (
    "variant", "stimulus_id", "item", "condition", "source_conditions", "source_lists",
    "statement_order", "denial_target", "particle_present", "particle_identity",
    "matched_family", "matched_id",
)
SURPRISAL_FIELDS = (
    "token_idx", "model_token", "token_text", "char_start", "char_end",
    "token_region", "is_critical_subword", "region_types", "surprisal_bits",
)
QUERY_FIELDS = (
    "region_type", "region_text", "region_start", "region_end", "layer", "head",
    "critical_model_token_idx",
)
ATTENTION_FIELDS = QUERY_FIELDS + (
    "context_token_idx", "context_model_token", "context_token_text",
    "context_char_start", "context_char_end", "context_region", "attention",
    "conditional_attention", "statement_conditional_attention",
)
SUMMARY_FIELDS = QUERY_FIELDS + (
    "n_critical_subwords", "n_context_tokens", "critical_surprisal_bits",
    "attention_entropy_bits", "normalized_attention_entropy", "preceding_attention_mass",
    "n_statement_tokens", "statement_attention_mass", "statement_entropy_bits",
    "normalized_statement_entropy", "n_ai_tokens", "n_nai_tokens",
    "ai_attention_mass", "nai_attention_mass", "ai_share_of_clause_attention",
    "nai_share_of_clause_attention", "ai_mean_attention", "nai_mean_attention",
)


def annotated_regions(row):
    """Validate all region offsets, including deliberately absent particles."""
    sentence = row["sentence"]
    if not isinstance(sentence, str) or not sentence:
        raise ValueError("sentence must be nonempty text")
    stmt_a, stmt_b, denial_a, nai_a, nai_b = (
        int(row[k]) for k in ("statement_start", "statement_end", "denial_start",
                             "nai_start", "nai_end")
    )
    if not (stmt_a == 0 < nai_a < nai_b < stmt_b < denial_a < len(sentence)):
        raise ValueError("Invalid statement, relative-clause, or denial offsets")
    flag = str(row["particle_present"]).lower()
    if flag not in ("true", "false"):
        raise ValueError("particle_present must be True or False")
    present = flag == "true"
    if row["particle_identity"] not in (("aber", "doch") if present else ("none",)):
        raise ValueError("particle_identity disagrees with particle_present")
    result = {}
    for region in REGIONS:
        t, a, b = (row[f"{region}_{part}"] for part in ("text", "start", "end"))
        missing = [pd.isna(v) for v in (t, a, b)]
        if region == "particle" and not present:
            if not all(missing):
                raise ValueError("Particle region should be empty in particle-absent stimuli")
            continue
        if any(missing):
            raise ValueError(f"Missing annotation for {region}")
        a, b = int(a), int(b)
        if not (denial_a <= a < b <= len(sentence)) or sentence[a:b] != t:
            raise ValueError(f"{region}={t!r} does not match sentence at [{a}:{b}]")
        if region == "particle" and t != row["particle_identity"]:
            raise ValueError("Particle region does not match particle_identity")
        result[region] = (t, a, b)
    return result


def region_token_indices(offsets, span, label, sentence):
    """Map a character region to all overlapping model subwords."""
    a, b = span
    indices = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
    if not indices:
        raise ValueError(f"No tokenizer tokens overlap {label}")
    if offsets[indices[0]][0] > a or offsets[indices[-1]][1] < b:
        raise ValueError(f"Incomplete tokenizer coverage for {label}")
    # Tokens may contain leading whitespace; do not silently include other words.
    if offsets[indices[0]][0] < a and sentence[offsets[indices[0]][0]:a].strip():
        raise ValueError(f"{label} begins inside a model token")
    if offsets[indices[-1]][1] > b:
        raise ValueError(f"{label} ends inside a model token")
    return indices


def token_context_regions(row, offsets):
    """AI = matrix lexical material; NAI = lexical material inside relative clause.

    Punctuation/whitespace-only statement tokens count toward statement entropy
    but not toward the lexical AI/NAI mass. The shared antecedent outside the
    relative clause is assigned to the matrix (AI proxy).
    """
    sentence = row["sentence"]
    end, nai_a, nai_b = (int(row[k]) for k in ("statement_end", "nai_start", "nai_end"))
    labels = []
    for a, b in offsets:
        if a >= end:
            labels.append("denial")
            continue
        lexical = [i for i in range(a, min(b, end)) if sentence[i].isalnum()]
        in_nai = any(nai_a <= i < nai_b for i in lexical)
        in_ai = any(not (nai_a <= i < nai_b) for i in lexical)
        if in_ai and in_nai:
            labels.append("statement_boundary")
        elif in_nai:
            labels.append("statement_nai")
        elif in_ai:
            labels.append("statement_ai")
        else:
            labels.append("statement_other")
    return labels


def entropy_metrics(weights):
    """Return mass, entropy in bits, and entropy normalized by log2(N)."""
    mass = float(np.sum(weights, dtype=np.float64))
    if mass <= 0:
        return mass, math.nan, math.nan
    p = np.asarray(weights, dtype=np.float64) / mass
    p = p[p > 0]
    entropy = float(-np.sum(p * np.log2(p)))
    normalized = entropy / math.log2(len(weights)) if len(weights) > 1 else math.nan
    return mass, entropy, normalized


def ratio(a, b):
    return float(a / b) if b > 0 else math.nan


def load_model(model_name, device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for character-offset alignment")
    model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager")
    model.to(device).eval()
    return model, tokenizer, device, torch


def infer_sentence(sentence, loaded):
    """One forward pass yields all token surprisal and attention matrices."""
    model, tokenizer, device, torch = loaded
    encoding = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=False)
    ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    max_positions = (getattr(model.config, "max_position_embeddings", None)
                     or getattr(model.config, "n_positions", None))
    if not ids or (max_positions is not None and len(ids) > max_positions):
        raise ValueError(f"Invalid sequence length {len(ids)} (model maximum {max_positions})")
    input_ids = torch.tensor([ids], device=device)
    with torch.inference_mode():
        output = model(input_ids=input_ids, output_attentions=True, use_cache=False)
        log_probs = torch.log_softmax(output.logits[0, :-1, :].float(), dim=-1)
        next_ids = input_ids[0, 1:].unsqueeze(1)
        surprisals = [math.nan] + (-log_probs.gather(1, next_ids).squeeze(1)
                                  / math.log(2)).cpu().tolist()
        if output.attentions is None or any(a is None for a in output.attentions):
            raise ValueError("Model did not return attention matrices")
        attentions = [a[0].float().cpu().numpy() for a in output.attentions]
    return tokenizer.convert_ids_to_tokens(ids), offsets, surprisals, attentions


def metric_records(row_id, row, tokens, offsets, surprisals, attentions):
    """Yield (output_name, record); pure NumPy calculations, no model inference."""
    sentence = row["sentence"]
    annotations = annotated_regions(row)
    aligned = {
        label: region_token_indices(offsets, (a, b), label, sentence)
        for label, (_, a, b) in annotations.items()
    }
    context_regions = token_context_regions(row, offsets)
    n = len(tokens)
    if len(offsets) != n or len(surprisals) != n:
        raise ValueError("Mismatched token/offset/surprisal lengths")
    metadata = {k: ("" if pd.isna(v) else v) for k, v in row.items()}
    full_meta = {"row_id": row_id, **metadata}
    att_meta = {"row_id": row_id, **{k: metadata.get(k, "") for k in ATTENTION_METADATA}}

    # A model token can belong to multiple requested regions.
    for i, (token, (a, b)) in enumerate(zip(tokens, offsets)):
        labels = [r for r, idx in aligned.items() if i in idx]
        yield "surprisal", {
            **full_meta, "token_idx": i, "model_token": token,
            "token_text": sentence[a:b], "char_start": a, "char_end": b,
            "token_region": context_regions[i], "is_critical_subword": bool(labels),
            "region_types": "|".join(labels), "surprisal_bits": surprisals[i],
        }

    # Compute once per distinct query span, emit each requested region label.
    query_groups = {}
    for label, indices in aligned.items():
        query_groups.setdefault(tuple(indices), []).append(label)
    for indices, labels in query_groups.items():
        first, query_idx = indices[0], indices[-1]
        critical_surprisal = (sum(surprisals[i] for i in indices)
                              if all(math.isfinite(surprisals[i]) for i in indices)
                              else math.nan)
        preceding_labels = context_regions[:first]
        stmt_mask = np.array([s.startswith("statement_") for s in preceding_labels], dtype=bool)
        ai_mask = np.array([s == "statement_ai" for s in preceding_labels], dtype=bool)
        nai_mask = np.array([s == "statement_nai" for s in preceding_labels], dtype=bool)
        n_stmt, n_ai, n_nai = (int(m.sum()) for m in (stmt_mask, ai_mask, nai_mask))

        for layer, layer_attn in enumerate(attentions):
            if layer_attn.ndim != 3 or layer_attn.shape[1:] != (n, n):
                raise ValueError(f"Unexpected attention shape {layer_attn.shape} at layer {layer}")
            # Exclude the entire critical span, even earlier subwords of the query.
            for head, weights in enumerate(layer_attn[:, query_idx, :first]):
                mass, entropy, normalized = entropy_metrics(weights)
                stmt_mass, stmt_entropy, stmt_normalized = entropy_metrics(weights[stmt_mask])
                ai_mass = float(np.sum(weights[ai_mask], dtype=np.float64))
                nai_mass = float(np.sum(weights[nai_mask], dtype=np.float64))
                clause_mass = ai_mass + nai_mass

                for label in labels:
                    text, a, b = annotations[label]
                    common = {
                        "region_type": label, "region_text": text, "region_start": a,
                        "region_end": b, "layer": layer, "head": head,
                        "critical_model_token_idx": query_idx,
                    }
                    yield "summary", {
                        **full_meta, **common, "n_critical_subwords": len(indices),
                        "n_context_tokens": first, "critical_surprisal_bits": critical_surprisal,
                        "attention_entropy_bits": entropy, "normalized_attention_entropy": normalized,
                        "preceding_attention_mass": mass, "n_statement_tokens": n_stmt,
                        "statement_attention_mass": stmt_mass, "statement_entropy_bits": stmt_entropy,
                        "normalized_statement_entropy": stmt_normalized, "n_ai_tokens": n_ai,
                        "n_nai_tokens": n_nai, "ai_attention_mass": ai_mass,
                        "nai_attention_mass": nai_mass,
                        "ai_share_of_clause_attention": ratio(ai_mass, clause_mass),
                        "nai_share_of_clause_attention": ratio(nai_mass, clause_mass),
                        "ai_mean_attention": ratio(ai_mass, n_ai),
                        "nai_mean_attention": ratio(nai_mass, n_nai),
                    }
                    for j, weight in enumerate(weights):
                        ca, cb = offsets[j]
                        w = float(weight)
                        yield "attention", {
                            **att_meta, **common, "context_token_idx": j,
                            "context_model_token": tokens[j], "context_token_text": sentence[ca:cb],
                            "context_char_start": ca, "context_char_end": cb,
                            "context_region": preceding_labels[j], "attention": w,
                            "conditional_attention": ratio(w, mass),
                            "statement_conditional_attention": (ratio(w, stmt_mass)
                                                                if stmt_mask[j] else math.nan),
                        }


def read_and_validate(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = [k for k in REQUIRED if k not in df.columns]
    if missing or df.empty:
        raise ValueError(f"{path.name}: missing columns {missing}; rows={len(df)}. "
                         "Run the updated 01_preprocessing.py first.")
    if df["stimulus_id"].isna().any() or df["stimulus_id"].duplicated().any():
        raise ValueError(f"{path.name}: stimulus IDs must be unique and nonempty")
    for row_id, (_, row) in enumerate(df.iterrows()):
        try:
            annotated_regions(row)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path.name}, row {row_id}, {row['stimulus_id']}: {exc}") from exc
    return df


def extract_file(df, output_dir, loaded):
    """Stream results per stimulus; only install CSVs after extraction succeeds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_meta = ["row_id", *df.columns]
    att_meta = ["row_id", *ATTENTION_METADATA]
    fields = {
        "surprisal": [*all_meta, *SURPRISAL_FIELDS],
        "attention": [*att_meta, *ATTENTION_FIELDS],
        "summary": [*all_meta, *SUMMARY_FIELDS],
    }
    # Detect accidental duplicate columns rather than overwrite metadata silently.
    for name, names in fields.items():
        if len(set(names)) != len(names):
            raise ValueError(f"Input columns conflict with {name} metric columns")
    counts = dict.fromkeys(fields, 0)
    with TemporaryDirectory(prefix=".extract_", dir=output_dir) as tmp:
        temp = Path(tmp)
        with ExitStack() as stack:
            writers = {}
            for name, names in fields.items():
                handle = stack.enter_context((temp / f"{name}.csv").open(
                    "w", newline="", encoding="utf-8"))
                writers[name] = csv.DictWriter(handle, fieldnames=names)
                writers[name].writeheader()
            for row_id, (_, row) in enumerate(df.iterrows()):
                try:
                    outputs = infer_sentence(row["sentence"], loaded)
                    for name, record in metric_records(row_id, row, *outputs):
                        writers[name].writerow(record)
                        counts[name] += 1
                except Exception as exc:
                    raise RuntimeError(f"Stimulus {row['stimulus_id']} (row {row_id}): {exc}") from exc
                if (row_id + 1) % 10 == 0 or row_id + 1 == len(df):
                    print(f"  {row_id + 1}/{len(df)} stimuli", flush=True)
        for name in fields:
            (temp / f"{name}.csv").replace(output_dir / f"{name}.csv")
            print(f"Saved {counts[name]} rows to {output_dir / (name + '.csv')}", flush=True)


def variant_name(path):
    return path.stem.removeprefix("stimuli_").removesuffix("_preprocessed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "data/preprocessed/aber_doch_design_variants")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/metrics/aber_doch_design_variants")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None, help="cpu or cuda; default: auto")
    parser.add_argument("--variant", help="Exact variant name, e.g. V3b; default: all")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing CSVs")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check all input annotations without loading the model")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*_preprocessed.csv"))
    if args.variant:
        files = [p for p in files if variant_name(p) == args.variant]
    if not files:
        parser.error(f"No matching preprocessed CSV files in {args.input_dir}")
    model_folder = args.model.replace("/", "--")
    if model_folder in ("", ".", ".."):
        parser.error("Invalid model name")
    jobs = []
    for path in files:
        df = read_and_validate(path)
        if set(df["variant"]) != {variant_name(path)}:
            parser.error(f"Variant metadata does not match {path.name}")
        print(f"Validated {path.name}: {len(df)} unique stimuli", flush=True)
        if args.validate_only:
            continue
        out = args.output_dir / variant_name(path) / model_folder
        existing = [out / f"{n}.csv" for n in ("surprisal", "attention", "summary")
                    if (out / f"{n}.csv").exists()]
        if existing and not args.overwrite:
            if len(existing) == 3:
                with (out / "summary.csv").open(newline="", encoding="utf-8") as handle:
                    columns = next(csv.reader(handle), [])
                if set(SUMMARY_FIELDS).issubset(columns):
                    print(f"Skipping {path.name}: outputs exist. Use --overwrite to recompute.")
                    continue
            parser.error(f"Partial or old outputs in {out}; use --overwrite to regenerate")
        jobs.append((path, out, df))
    if args.validate_only or not jobs:
        return

    loaded = load_model(args.model, args.device)
    for i, (path, out, df) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {path.name} ({len(df)} unique stimuli)", flush=True)
        extract_file(df, out, loaded)


if __name__ == "__main__":
    main()
