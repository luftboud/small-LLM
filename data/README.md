# Data card · Ukrainian datasets

| Dataset | Role in the project | Source |
| --- | --- | --- |
| MMLU-ukr | Validation questions for distillation and calibration, `dev` examples for 5-shot prompts, and held-out `test` questions for evaluation | [INSAIT-Institute/mmlu_ukr](https://huggingface.co/datasets/INSAIT-Institute/mmlu_ukr) |
| IFEval-ukr | Instruction-following evaluation. The combined benchmark excludes the 32 prompts listed in the calibration index. | [INSAIT-Institute/ifeval_ukr](https://huggingface.co/datasets/INSAIT-Institute/ifeval_ukr) |
| Ukrainian XL-Sum | News summarization pairs for distillation and calibration, validation for KD sweeps, and held-out test articles for evaluation | [XL-Sum dataset](https://huggingface.co/datasets/csebuetnlp/xlsum) |
| Wiki Instruction Dialogs | Wikipedia-based instructions and reference responses for distillation and calibration | [lapa-llm/wiki-instruction-dialogs](https://huggingface.co/datasets/lapa-llm/wiki-instruction-dialogs) |
| Ukrainian C4 | Text used for calibration in the introductory Gemma 270M quantization experiment | [allenai/c4](https://huggingface.co/datasets/allenai/c4) |

## Loading the data

From the repository root, download the Ukrainian XL-Sum split files. The loader expects them under `data/raw/xlsum/ukrainian/<split>/0000.parquet`.

```bash
hf download csebuetnlp/xlsum --repo-type dataset --revision refs/convert/parquet \
  --include 'ukrainian/**' --local-dir data/raw/xlsum
```

[`scripts/data_prep.py`](../scripts/data_prep.py) reads MMLU-ukr and IFEval-ukr directly from Hugging Face Parquet and loads Wiki Instruction Dialogs through `datasets`. The first download requires network access. The [exploration notebook](../notebooks/01-data-exploration.ipynb) shows the loading and prompt construction. The distillation preparation step writes generated splits under `data/processed/distillation/` by default.

## Schema and prompts

| Dataset | Fields used | Prompt or target |
| --- | --- | --- |
| MMLU-ukr | `question`, `subject`, `choices`, `answer` | Number the options from 0 and request the correct option index. |
| IFEval-ukr | `prompt`, `instruction_id_list`, `kwargs` | Generate from the prompt and use the instruction IDs and arguments to check the response. |
| XL-Sum | `title`, `url`, `text`, `summary` | Prompt with the article and compare the output with its reference summary. |
| Wiki Instruction Dialogs | `task`, `instruction`, `input`, `output` | Combine task, instruction, and input, then use the reference output as the target. |

The prompt functions are in [`scripts/prompt_formation.py`](../scripts/prompt_formation.py). The upstream IFEval-ukr split is named `train`. The distillation pipeline holds out all 541 of those prompts. For the shared benchmark, [the calibration CSV](../results/evaluation/ifeval_calibration.csv) records which 32 prompts to exclude for all compared models. See the [evaluation indices](../results/evaluation/eval_split_indices.csv) and [distillation indices](../results/distillation/eval_split_indices.csv) for the saved subsets.

## Attribution and limitations

Use the dataset cards above for current license terms and citations. For XL-Sum, see the [upstream license](https://github.com/csebuetnlp/xl-sum#license) and [Hasan et al. (2021)](https://aclanthology.org/2021.findings-acl.413/).

These benchmarks cover academic questions, constrained instructions, news summarization, and encyclopedic text. Scores depend on the selected tasks and prompt format. Public benchmark content may overlap with model pretraining data.
