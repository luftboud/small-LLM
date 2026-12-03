import re
import unicodedata
import torch
import pandas as pd
from rouge_score import rouge_scorer

class UnicodeWordTokenizer:
  def tokenize(self, text):
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("ʼ", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)

def evaluate_rouge(model, tokenizer, dataset, max_new_tokens=2048):
    model.eval()
    rouge_res = []
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=UnicodeWordTokenizer())

    for record in dataset:
        inputs = tokenizer(record["text"], add_special_tokens=False, return_tensors="pt").to(model.device)

        with torch.inference_mode():
            outputs = model.generate( **inputs, max_new_tokens=max_new_tokens, do_sample=False)

        input_length = inputs["input_ids"].shape[1]
        prediction = tokenizer.decode(outputs[0, input_length:], skip_special_tokens=True).strip()

        scores = scorer.score(target=record["reference"], prediction=prediction)
        rouge_res.append({name: score.fmeasure  for name, score in scores.items()})

    details = pd.DataFrame(rouge_res)

    return details[["rouge1", "rouge2", "rougeL"]].mean().to_dict()