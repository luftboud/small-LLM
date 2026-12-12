# Runbook: MamayLM-4B → gemma-3-1b-it distillation on a rented GPU

Target machine: 1× RTX 5090 (32 GB), ≥16 CPU threads, ≥64 GB RAM, NVMe. Budget: ~20–30 GPU-hours.
Everything is driven by `scripts/distillation.py`; settings live in `distillation:` of `config/default.yaml`
and can be overridden per run with `--set key=value`.

## 0. Before renting

0. Push the branch from your machine, otherwise the clone below has nothing to check out:
   `git push -u origin feature/mamay-kd`.
1. Accept the Gemma licence for [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) on Hugging Face (the model is gated).
2. Create a Hugging Face token: *read* is enough for training; *write* is needed for `push`.
3. Pick an image with PyTorch built for CUDA ≥ 12.8 (the RTX 5090 is Blackwell, `sm_120`).
4. The image needs **Python 3.11 or newer**: `pandas==3.0.5` and the rest of `requirements.txt`
   do not install on 3.10, which many stock images still ship. Check with `python3 --version`;
   if it says 3.10, pick another image or install `python3.11` / `python3.12` and use it for the venv.

## 1. Set up the instance

```bash
git clone https://github.com/luftboud/small-LLM.git && cd small-LLM
git checkout feature/mamay-kd
python3 -c "import sys; assert sys.version_info >= (3, 11), sys.version"   # see step 0.4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "HF_TOKEN=<token>" > .env                      # put your real token instead of <token>; never commit .env
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"   # expect (12, 0)
hf download csebuetnlp/xlsum --repo-type dataset --revision refs/convert/parquet \
  --include "ukrainian/**" --local-dir data/raw/xlsum
tmux new -s kd                                      # long runs survive a dropped SSH session
```

`tmux new` opens a fresh shell without the venv, so activate it again inside the session:

```bash
cd ~/small-LLM && source .venv/bin/activate
```

If the SSH connection drops, reconnect and run `tmux attach -t kd`.

## 2. Checks and data (≈30 min)

```bash
python -m scripts.distillation check     # must print COMPATIBLE; writes results/distillation/compatibility.csv
python -m scripts.distillation prepare   # fixed splits + teacher answers for ifeval; writes eval_split_indices.csv
```

## 3. Measure speed before spending the budget (≈15 min)

```bash
python -m scripts.distillation train --method kd  --max-steps 20 --no-save
python -m scripts.distillation train --method gkd --max-steps 20 --no-save
```

`train_runtime / 20` × (rows / (batch_size × grad_accum)) gives the full-run time. If it does not fit,
lower `data.n_xlsum_train` / `data.n_wiki_train` and rerun `prepare`. On out-of-memory:
`--set train.batch_size=1 --set train.grad_accum=16`, then `--set train.optim=adamw_8bit`
(needs `pip install bitsandbytes`), then a smaller `train.chunk_size`.

## 4. Baselines (≈3–4 h)

```bash
python -m scripts.distillation evaluate --models teacher student_base
```

## 5. Hyperparameter sweep (≈3–4 h, validation data only)

```bash
python -m scripts.distillation sweep --method kd
python -m scripts.distillation sweep --method gkd
```

Each sweep prints the exact `train` command for its best setting. Use those values in place of
the `...` in step 6 (the full table is in `results/distillation/hparam_sweep.csv`).

## 6. Full training (≈12–16 h) and evaluation (≈2 h)

```bash
python -m scripts.distillation train --method kd  --set train.learning_rate=... --set kd.temperature=...
python -m scripts.distillation train --method gkd --set train.learning_rate=... --set gkd.beta=...
python -m scripts.distillation evaluate --models kd gkd
```

## 7. Save everything before destroying the instance

1. Upload the weights to the Hub (the token in `.env` needs *write* access). The repo names are
   passed with `--set`, so nothing has to be edited on the instance:
   ```bash
   python -m scripts.distillation push --method kd  --set hub.repos.kd=<user>/gemma3-1b-kd-mamaylm
   python -m scripts.distillation push --method gkd --set hub.repos.gkd=<user>/gemma3-1b-gkd-mamaylm
   ```
   The repos are private by default (`distillation.hub.private`).
2. Copy the result tables to your own machine. Run this **on your machine**, from the project root;
   host and port are shown on the instance page in vast.ai:
   ```bash
   scp -P <port> -r root@<host>:small-LLM/results/distillation results/
   ```
   (Pushing from the instance also works, but needs GitHub credentials there.)
3. Check that the copy is complete (`ls results/distillation`), then destroy the instance.

## 8. On your machine: tables, notebook, commit

1. Put the same repo names into `distillation.hub.repos` in `config/default.yaml`, so the notebook
   knows where to download the weights from.
2. If the repos are private, add `HF_TOKEN=<token>` (read access is enough) to the local `.env`.
3. Run the notebook. It only reads `results/distillation/*.csv`, except two cells that download
   the weights into `models/` and run a short demo. On a Mac, Gemma 3 generation hangs on the
   MPS backend, so start Jupyter with the CPU forced:
   ```bash
   KD_DEVICE=cpu jupyter notebook notebooks/07-distillation-mamaylm.ipynb
   ```
4. Commit the tables, the config change and the executed notebook, then push.

## Output tables (`results/distillation/`)

| File | Written by | Contents |
|---|---|---|
| `compatibility.csv` | `check` | vocab sizes, token-id mismatches, chat template, GPU |
| `eval_split_indices.csv` | `prepare` | source indices of every train / eval / sweep / demo row |
| `hparam_sweep.csv` (+ per method) | `sweep` | grid, validation ROUGE-L and MMLU, GPU-hours |
| `train_log_kd.csv`, `train_log_gkd.csv` | `train` | loss per logging step (`ce`/`kl` or `jsd`), lr, grad norm |
| `train_runs.csv` | `train` | one row per full run: steps, loss, GPU-hours, peak VRAM, hyperparameters |
| `metrics.csv` | `evaluate` | one row per model: ROUGE-L, MMLU (strict and parsed) with 95% CIs, size, tokens/s, VRAM |
| `predictions_<model>.csv` | `evaluate` | every generation with its reference and score |

## Stage 2: pruned MamayLM as the student

Same commands with `--set student.id=<path or hub id of the pruned model>` and new `paths.output_dirs`.
The teacher, splits and evaluation stay the same, so the rows in `metrics.csv` remain comparable.
