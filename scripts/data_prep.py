import pandas as pd
from datasets import Dataset, load_dataset

from scripts.prompt_formation import (
    ifeval_prompt_formation,
    mmlu_prompt_formation,
    prompt_chat_formation,
    wiki_prompt_formation,
    xlsum_prompt_formation,
)


def load_mmlu(split):
    splits = {
        "test": "data/test-00000-of-00001.parquet",
        "dev": "data/dev-00000-of-00001.parquet",
        "validation": "data/validation-00000-of-00001.parquet",
    }

    return pd.read_parquet("hf://datasets/INSAIT-Institute/mmlu_ukr/" + splits[split])


def load_ifeval():
    return pd.read_parquet(
        "hf://datasets/INSAIT-Institute/ifeval_ukr/data/train-00000-of-00001.parquet"
    )


def load_xlsum(root, split):
    ds = load_dataset(
        "parquet",
        data_files={
            split: str(root / "data" / "raw" / "xlsum" / "ukrainian" / split / "0000.parquet")
        },
        split=split,
    )

    return ds.to_pandas()


def load_wiki(split="train"):
    ds = load_dataset("lapa-llm/wiki-instruction-dialogs", split=split)
    return ds.to_pandas()


def clean_wiki(df):
    df = df.copy()
    df = df.drop_duplicates(subset=["instruction", "input", "output"]).copy()

    return df


def clean_xlsum(df):
    df = df.copy()
    df = df.drop_duplicates(subset=["text"], keep="first").copy()
    return df


def mmlu_input_keys(df):
    return list(zip(df["question"], df["choices"].map(tuple)))


def clean_mmlu(df, evaluation_df):
    evaluation_keys = set(mmlu_input_keys(evaluation_df))
    keep = [key not in evaluation_keys for key in mmlu_input_keys(df)]

    return df.loc[keep].copy()


def prepare_calibration_data(
    mmlu_df, ifeval_df, xlsum_df, wiki_df, records_num=128, random_state=42, include_ifeval=True
):
    """Sample calibration prompts from every source.

    ifeval_ukr is also the IFEval evaluation set: with include_ifeval=False it is left
    out, so IFEval can be scored on all 541 prompts. With the default (True) drop the
    sampled prompts from the IFEval evaluation of every model (see calibration_evaluation).
    """
    datasets = {"mmlu": mmlu_df, "ifeval": ifeval_df, "xlsum": xlsum_df, "wiki": wiki_df}
    if not include_ifeval:
        del datasets["ifeval"]
    calibration_records = {}

    for name, df in datasets.items():
        calibration_records[name] = df.sample(
            n=records_num, random_state=random_state, replace=False
        )

    return calibration_records


def prepare_prompt_dataset(tokenizer, records, calibration=False):
    prompt_creation = {
        "mmlu": mmlu_prompt_formation,
        "ifeval": ifeval_prompt_formation,
        "xlsum": xlsum_prompt_formation,
        "wiki": wiki_prompt_formation,
    }

    all_records, evaluation_datasets = [], {}

    for name, df in records.items():
        prompt_function = prompt_creation[name]
        dataset_records = []

        for name_idx, record in df.iterrows():
            prompt, reference = prompt_function(record)

            example = {
                "name": name,
                "name_idx": str(name_idx),
                "text": prompt_chat_formation(tokenizer, prompt),
            }

            if not calibration:
                example["reference"] = reference

            dataset_records.append(example)

        if calibration:
            all_records.extend(dataset_records)
        else:
            evaluation_datasets[name] = Dataset.from_list(dataset_records)

    if calibration:
        return Dataset.from_list(all_records)

    return evaluation_datasets


def calibration_evaluation(calibration_df, ifeval_df, wiki_df):
    if not isinstance(calibration_df, pd.DataFrame):
        calibration_df = calibration_df.to_pandas()

    datasets = {"ifeval": ifeval_df, "wiki": wiki_df}
    evaluation_data = {}

    for name, df in datasets.items():
        calibration_indices = set(
            calibration_df.loc[calibration_df["name"] == name, "name_idx"].astype(str)
        )
        keep = ~df.index.astype(str).isin(calibration_indices)
        evaluation_data[name] = df.loc[keep].copy()

    return evaluation_data
