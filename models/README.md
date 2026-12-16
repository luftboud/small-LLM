# Model checkpoints

The repository tracks evaluation artifacts and model documentation. Our published weights are available on [Hugging Face · small-mamay](https://huggingface.co/small-mamay). Local checkpoint paths below are relative to the repository root.

## MamayLM benchmark

| Evaluation label | Checkpoint | How it is obtained |
| --- | --- | --- |
| `mamaylm-4b` | `models/mamaylm-4b` or [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) | Original instruction-tuned baseline. |
| `gptq-w4a16` | `models/mamaylm-gemma3-4b-gptq-w4a16` | [Quantization notebook](../notebooks/06-quantization.ipynb) or [Hub checkpoint](https://huggingface.co/small-mamay/mamaylm-gemma3-4b-gptq-w4a16). |
| `hqq-w4a16` | `models/mamaylm-gemma3-4b-hqq-w4a16` | [HQQ notebook](../notebooks/07-quantization-hqq.ipynb) or [Hub checkpoint](https://huggingface.co/small-mamay/mamaylm-gemma3-4b-hqq-w4a16). |
| `pruned-combined` | `models/mamaylm-gemma3-4b-combined` | [Pruning notebook](../notebooks/11-pruning.ipynb) or [pruned Hub checkpoint](https://huggingface.co/small-mamay/mamaylm-gemma3-4b-pruned). |
| `pruned-gptq` | `models/mamaylm-pruned-gptq-w4a16` | [Pruning and GPTQ notebook](../notebooks/15-prunning-quantization.ipynb). |
| `pruned-kd-gptq` | `models/mamaylm-pruned-gptq-kd-w4a16` | [Pruned-student KD](../notebooks/10-distillation-pruned-mamaylm.ipynb) produces the [distilled checkpoint](https://huggingface.co/small-mamay/mamaylm-gemma3-4b-pruned-kd) used in the [final GPTQ notebook](../notebooks/16-prunning-kd-quantization.ipynb). |
| `gemma3-1b` | `models/gemma-3-1b-it` or [Gemma-3-1B-IT](https://huggingface.co/google/gemma-3-1b-it) | Undistilled student baseline. |
| `kd` | `models/gemma3-1b-kd-mamaylm` | `python -m scripts.distillation train --method kd` after data preparation. |
| `gkd` | `models/gemma3-1b-gkd-mamaylm` | `python -m scripts.distillation train --method gkd` after data preparation. |

The MamayLM HQQ checkpoint uses `hqq_weights.pt` and the loader in [`scripts/model_utils.py`](../scripts/model_utils.py). That loader requires `hqq` in the evaluation environment. Pruned checkpoints use [`PrunableGemma3`](../scripts/prunable_gemma3.py) and mapped attention where required. Use the checkpoint-specific loading cells in the [evaluation notebook](../notebooks/14-evaluation.ipynb) and the [pipeline notebooks](../notebooks/README.md#mamaylm-experiments).

For the Gemma-3-1B-IT distillation runs, configure `distillation.hub.repos.kd` and `distillation.hub.repos.gkd` in [`config/default.yaml`](../config/default.yaml) if you want the notebook to fetch those checkpoints from the Hub. See the [distillation runbook](../docs/kd-mamaylm-runbook.md) for training and publishing.

## Early demo checkpoints

The existing server reads its BERT, Qwen, and Gemma 270M checkpoint paths from [`config/default.yaml`](../config/default.yaml). See the [app README](../app/README.md#planned-mamaylm-comparisons) for the planned MamayLM comparisons and the [TinyBERT card](tiny-bert-best/README.md) for the earlier SST-2 experiment.
