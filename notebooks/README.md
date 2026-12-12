# Notebook conventions

- `01-data-exploration` - Exploration of Ukrainian datasets, data quality checks, and prompt preparation.
- `02-knowledge-distillation` - Experiments with transferring knowledge from a larger teacher model to a smaller student model.
- `03-pruning-notebook` - Experiments with removing model weights and evaluating the effect on model performance.
- `04-quantization-intro` - Implementation and comparison of quantization methods, examining model quality and memory usage.
- `05-generalised-knowledge-distillation` - Experiments with generalised knowledge distillation using student-generated responses and teacher feedback.
- `07-distillation-mamaylm` - Distillation of the Ukrainian MamayLM-4B into gemma-3-1b-it (logit KD and GKD), compared on XL-Sum and MMLU-ukr; reads the tables in `results/distillation/` and downloads the distilled weights from the Hub.

The five notebooks in this folder are executed.
