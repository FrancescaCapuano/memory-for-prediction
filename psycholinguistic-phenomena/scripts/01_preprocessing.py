from pathlib import Path
import pandas as pd


# Paths (relative to the repository root)
input_dir = Path(
    "psycholinguistic-phenomena/data/raw/aber_doch_design_variants"
)

output_dir = Path(
    "psycholinguistic-phenomena/data/preprocessed/aber_doch_design_variants"
)

output_dir.mkdir(parents=True, exist_ok=True)


# Experimental conditions
conditions = [
    "xab", "xad", "xnb", "xnd",
    "yab", "yad", "ynb", "ynd"
]


def preprocess_stimuli(input_file):

    # Read original stimuli
    df = pd.read_csv(input_file, sep=";", encoding="utf-8-sig")

    # Retain experimental items only
    df = df[df["condition"].isin(conditions)].copy()

    # Retain original item numbers and partial lists
    df["item"] = df["item_number_original"]
    df["list"] = df["list_partial"]

    # Remove leading and trailing whitespace
    df["statement"] = df["statement"].str.strip()
    df["denial"] = df["denial"].str.strip()

    # Create concatenated sentence without speaker labels
    df["sentence"] = df["statement"] + " " + df["denial"]

    # Identify critical token based on experimental condition
    df["critical_token"] = df["condition"].str[-1].map({
        "b": "aber",
        "d": "doch"
    })

    # Add speaker labels
    df["statement"] = "A: " + df["statement"]
    df["denial"] = "B: " + df["denial"]

    # Select and order columns as in aber_doch_prepared.csv
    df = df[
        [
            "item",
            "list",
            "condition",
            "statement",
            "denial",
            "question",
            "answer_A",
            "answer_B",
            "correct_answer",
            "sentence",
            "critical_token"
        ]
    ].reset_index(drop=True)

    return df


# Preprocess all stimulus versions
for input_file in sorted(input_dir.glob("*.csv")):

    df_preprocessed = preprocess_stimuli(input_file)

    output_file = output_dir / f"{input_file.stem}_preprocessed.csv"

    df_preprocessed.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print(f"Saved: {output_file.name} ({len(df_preprocessed)} rows)")