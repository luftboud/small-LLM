---
library_name: transformers
license: apache-2.0
base_model: google/bert_uncased_L-2_H-128_A-2
datasets:
- nyu-mll/glue
tags:
- text-classification
- knowledge-distillation
metrics:
- accuracy
model-index:
- name: tiny-bert-sst2
  results: []
---

# TinyBERT · SST-2 distillation

This checkpoint is the student from the project's early English sentiment classification experiment. The student starts from [google/bert_uncased_L-2_H-128_A-2](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) and learns from the [textattack/bert-base-uncased-SST-2](https://huggingface.co/textattack/bert-base-uncased-SST-2) teacher on [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue). It predicts positive or negative sentiment for an English sentence.

The [distillation notebook](../../notebooks/02-knowledge-distillation.ipynb) trains the student, compares it with the teacher and a supervised control, and exports the student and tokenizer to `models/tiny-bert-best/`. This checkpoint supplies the BERT tab in the [local demo](../../app/README.md). Its scores apply to SST-2 sentiment classification. The Ukrainian-language evaluation is documented in [the main results](../../results/README.md).

## Training and validation

| Setting | Value |
| --- | --- |
| Learning rate | 0.0008258879417208129 |
| Train and evaluation batch sizes | 128 each |
| Seed | 33 |
| Optimizer | Fused AdamW, betas (0.9, 0.999), epsilon 1e-8 |
| Schedule | Linear |
| Epochs | 8 |
| Mixed precision | Native AMP |

The saved run reached **81.65% validation accuracy** with **2.1711 validation loss** at epoch 8.

| Training Loss | Epoch | Step | Validation Loss | Accuracy |
|:-------------:|:-----:|:----:|:---------------:|:--------:|
| 1.6890        | 1.0   | 474  | 2.0359          | 0.8096   |
| 0.7278        | 2.0   | 948  | 2.2928          | 0.8108   |
| 0.4772        | 3.0   | 1422 | 2.0593          | 0.8119   |
| 0.3505        | 4.0   | 1896 | 2.2381          | 0.8131   |
| 0.2623        | 5.0   | 2370 | 2.3309          | 0.8131   |
| 0.2077        | 6.0   | 2844 | 2.2255          | 0.8119   |
| 0.1655        | 7.0   | 3318 | 2.1711          | 0.8165   |
| 0.1351        | 8.0   | 3792 | 2.1343          | 0.8096   |

## Framework versions

- Transformers 5.20.2
- Pytorch 2.14.0+cu130
- Datasets 5.1.0
- Tokenizers 0.23.3
