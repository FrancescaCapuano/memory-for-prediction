"""Extract GPT-style token surprisal and critical-token attention metrics.

Input columns: sentence, critical_token. Other columns are retained.
The critical word/phrase may contain multiple model subwords: the last subword
is the attention query, while surprisal is summed across all its subwords.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REQUIRED = ("sentence", "critical_token")


def locate_span(sentence: str, region: str, label: str) -> tuple[int, int]:
    """Locate a region, rejecting ambiguous repeated text unless an offset is supplied."""
    if not isinstance(region, str) or not region:
        raise ValueError(f"{label} must be a nonempty string")
    matches = []
    pos = sentence.find(region)
    while pos != -1:
        matches.append(pos)
        pos = sentence.find(region, pos + 1)
    if len(matches) != 1:
        raise ValueError(f"{label}={region!r} has {len(matches)} exact matches; critical token must occur exactly once")
    return matches[0], matches[0] + len(region)


def region_token_indices(offsets, span, label, sentence):
    a, b = span
    indices = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
    if not indices:
        raise ValueError(f"No tokenizer tokens overlap {label}")
    # A character region should align with tokenizer boundaries, not cut a subword.
    if offsets[indices[0]][0] > a or offsets[indices[-1]][1] < b:
        raise ValueError(f"Incomplete tokenizer coverage for {label}")
    # Leading whitespace in a token is fine, but not part of a neighboring word.
    if offsets[indices[0]][0] < a and sentence[offsets[indices[0]][0]:a].strip():
        raise ValueError(f"{label} begins inside a model token")
    if offsets[indices[-1]][1] > b:
        raise ValueError(f"{label} ends inside a model token")
    return indices


def extract_metrics(df: pd.DataFrame, model_name: str = "dbmdz/german-gpt2", device: str | None = None):
    """Return (surprisal_df, attention_df, summary_df), with zero-based layer/head indices."""
    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for character offset alignment")
    model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="eager")
    model.to(device).eval()
    max_positions = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", None)

    token_rows, attention_rows, summary_rows = [], [], []
    for row_id, (_, row) in enumerate(df.iterrows()):
        sentence = row["sentence"]
        if not isinstance(sentence, str) or not sentence:
            raise ValueError(f"Row {row_id}: sentence must be nonempty text")
        metadata = {col: row[col] for col in df.columns}
        try:
            critical_span = locate_span(sentence, row["critical_token"], "critical_token")
            encoding = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=False)
            ids = encoding["input_ids"]
            offsets = encoding["offset_mapping"]
            if max_positions is not None and len(ids) > max_positions:
                raise ValueError(f"Sentence has {len(ids)} tokens; model maximum is {max_positions}")
            crit_ids = region_token_indices(offsets, critical_span, "critical_token", sentence)
            critical_idx = crit_ids[-1]
            # The context excludes the entire critical region, including earlier subwords.
            context_indices = list(range(crit_ids[0]))
            input_ids = torch.tensor([ids], device=device)
            with torch.inference_mode():
                output = model(input_ids=input_ids, output_attentions=True, use_cache=False)
                log_probs = torch.log_softmax(output.logits[0, :-1, :].float(), dim=-1)
                next_ids = input_ids[0, 1:].unsqueeze(1)
                surprisal = [math.nan] + (-log_probs.gather(1, next_ids).squeeze(1) / math.log(2)).cpu().tolist()
            critical_surprisal = (sum(surprisal[i] for i in crit_ids)
                                  if all(math.isfinite(surprisal[i]) for i in crit_ids) else math.nan)
            tokens = tokenizer.convert_ids_to_tokens(ids)
            for i, (token, (a, b)) in enumerate(zip(tokens, offsets)):
                token_rows.append({"row_id": row_id, **metadata, "token_idx": i, "model_token": token,
                                   "token_text": sentence[a:b], "char_start": a, "char_end": b,
                                   "is_critical_subword": i in crit_ids,
                                   "surprisal_bits": surprisal[i]})
            if output.attentions is None:
                raise ValueError("Model did not return attention matrices")
            for layer, layer_attn in enumerate(output.attentions):
                # [heads, sequence, sequence] -> [heads, preceding_context]
                weights = layer_attn[0, :, critical_idx, :crit_ids[0]].float().cpu()
                for head in range(weights.shape[0]):
                    w = weights[head]
                    mass = float(w.sum())
                    p = w / mass if mass > 0 else w
                    positive = p[p > 0]
                    entropy = float(-(positive * positive.log2()).sum()) if mass > 0 else math.nan
                    normalized_entropy = (entropy / math.log2(len(context_indices))
                                          if len(context_indices) > 1 and mass > 0 else math.nan)
                    summary_rows.append({"row_id": row_id, **metadata, "layer": layer, "head": head,
                                         "critical_model_token_idx": critical_idx,
                                         "n_critical_subwords": len(crit_ids),
                                         "n_context_tokens": len(context_indices),
                                         "critical_surprisal_bits": critical_surprisal,
                                         "attention_entropy_bits": entropy,
                                         "normalized_attention_entropy": normalized_entropy,
                                         "preceding_attention_mass": mass,
})
                    for j, weight in enumerate(w.tolist()):
                        a, b = offsets[j]
                        attention_rows.append({"row_id": row_id, **metadata, "layer": layer, "head": head,
                                               "critical_model_token_idx": critical_idx,
                                               "context_token_idx": j, "context_model_token": tokens[j],
                                               "context_token_text": sentence[a:b],
                                               "context_char_start": a, "context_char_end": b,
                                               "attention": weight,
                                               "conditional_attention": weight / mass if mass > 0 else math.nan})
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Input row {row_id}: {exc}") from exc
    return pd.DataFrame(token_rows), pd.DataFrame(attention_rows), pd.DataFrame(summary_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Input CSV with sentence, critical_token")
    parser.add_argument("--model", default="dbmdz/german-gpt2", help="Hugging Face causal LM (default: german gpt2)")
    parser.add_argument("--output-dir", default="psycholinguistic-phenomena/results")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    surprisal_df, attention_df, summary_df = extract_metrics(df, model_name=args.model, device=args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, result in (("surprisal", surprisal_df), ("attention", attention_df), ("summary", summary_df)):
        path = out / f"{name}.csv"
        result.to_csv(path, index=False)
        print(f"Saved {len(result)} rows to {path}")


if __name__ == "__main__":
    main()
