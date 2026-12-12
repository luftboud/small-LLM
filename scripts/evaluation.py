import re
import unicodedata

import torch
from ignite.metrics import RougeL
from tqdm.auto import tqdm

from scripts.prompt_formation import mmlu_prompt_formation


class UnicodeWordTokenizer:
    def tokenize(self, text):
        text = unicodedata.normalize("NFC", text).lower()
        text = text.replace("’", "'").replace("ʼ", "'")
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


@torch.inference_mode()
def evaluate_mmlu(model, tokenizer, eval_df, demos, max_new_tokens=8):
    model.eval()

    history = []
    for demo in demos.to_dict("records"):
        prompt, answer = mmlu_prompt_formation(demo)
        history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": str(answer)},
            ]
        )

    correct = 0
    progress = tqdm(
        eval_df.to_dict("records"), desc="MMLU evaluation", unit="sample", mininterval=1.0
    )

    for evaluated, row in enumerate(progress, start=1):
        prompt, answer = mmlu_prompt_formation(row)
        text = tokenizer.apply_chat_template(
            [*history, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)

        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )
        prompt_length = inputs["input_ids"].shape[1]
        prediction = tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()

        correct += prediction == str(answer)
        progress.set_postfix(accuracy=f"{correct / evaluated:.4f}", refresh=False)

        if evaluated % 20 == 0 or evaluated == len(eval_df):
            tqdm.write(
                f"MMLU: evaluated {evaluated}/{len(eval_df)} samples | "
                f"accuracy: {correct / evaluated:.4f}"
            )

    return correct / len(eval_df)


@torch.inference_mode()
def _generate_batch(model, tokenizer, encoded, indices, max_new_tokens):
    padding_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        inputs = tokenizer.pad(
            [{key: values[index] for key, values in encoded.items()} for index in indices],
            padding=True,
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = padding_side

    inputs = inputs.to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=False,
    )

    prompt_length = inputs["input_ids"].shape[1]
    predictions = tokenizer.batch_decode(outputs[:, prompt_length:], skip_special_tokens=True)
    return [prediction.strip() for prediction in predictions]


def _prepare_batches(tokenizer, texts, batch_size, sort_by_length):
    if not texts:
        raise ValueError("Evaluation data is empty.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if tokenizer.pad_token_id is None:
        raise ValueError("Set tokenizer.pad_token before batched generation.")

    encoded = tokenizer(
        texts, add_special_tokens=False, padding=False, truncation=False, return_attention_mask=True
    )
    indices = list(range(len(texts)))
    if sort_by_length:
        indices.sort(key=lambda index: len(encoded["input_ids"][index]), reverse=True)
    return encoded, indices


@torch.inference_mode()
def evaluate_rouge(model, tokenizer, dataset, max_new_tokens=2048):
    model.eval()
    word_tokenizer = UnicodeWordTokenizer()
    rouge_l = RougeL(alpha=0.5)

    progress = tqdm(
        dataset, total=len(dataset), desc="XL-Sum evaluation", unit="sample", mininterval=1.0
    )

    for evaluated, record in enumerate(progress, start=1):
        inputs = tokenizer(record["text"], add_special_tokens=False, return_tensors="pt").to(
            model.device
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )

        prompt_length = inputs["input_ids"].shape[1]
        prediction = tokenizer.decode(outputs[0, prompt_length:], skip_special_tokens=True).strip()

        pred_tokens = word_tokenizer.tokenize(prediction)
        ref_tokens = word_tokenizer.tokenize(record["reference"])
        rouge_l.update(([pred_tokens], [[ref_tokens]]))

        if evaluated % 20 == 0 or evaluated == len(dataset):
            tqdm.write(f"XL-Sum: evaluated {evaluated}/{len(dataset)} samples")

    return {"rougeL": rouge_l.compute()["Rouge-L-F"]}


@torch.inference_mode()
def evaluate_rouge_batch(
    model, tokenizer, dataset, max_new_tokens=2048, batch_size=4, sort_by_length=True
):
    model.eval()
    word_tokenizer = UnicodeWordTokenizer()
    rouge_l = RougeL(alpha=0.5)

    records = list(dataset)
    texts = [record["text"] for record in records]
    encoded, indices = _prepare_batches(tokenizer, texts, batch_size, sort_by_length)

    with tqdm(
        total=len(records), desc="XL-Sum evaluation", unit="sample", mininterval=1.0
    ) as progress:

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            predictions = _generate_batch(model, tokenizer, encoded, batch_indices, max_new_tokens)

            for index, prediction in zip(batch_indices, predictions):
                pred_tokens = word_tokenizer.tokenize(prediction)
                ref_tokens = word_tokenizer.tokenize(records[index]["reference"])
                rouge_l.update(([pred_tokens], [[ref_tokens]]))

            progress.update(len(batch_indices))

    return {"rougeL": rouge_l.compute()["Rouge-L-F"]}
