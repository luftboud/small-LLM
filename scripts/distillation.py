"""Knowledge distillation of a teacher LLM into a smaller student.

Stage 1: MamayLM-Gemma-3-4B-IT (teacher) -> gemma-3-1b-it (student).
Stage 2: same teacher -> pruned MamayLM (set `distillation.student` in the config).

Two methods share the data, the tokenization and the evaluation:
  * kd  - classic off-policy logit distillation: alpha * CE(gold) + (1 - alpha) * T^2 * KL(t || s)
  * gkd - on-policy generalized JSD (TRL GKDTrainer, Agarwal et al. 2024)

The 4B teacher has 262208 output rows (64 extra image tokens), gemma-3-1b has 262144;
teacher logits are cut to the student's vocabulary. The loss is computed only on
answer tokens and in chunks, re-materializing logits in the backward pass, so the
262k vocabulary never sits in memory for the whole sequence.

Usage (from the project root):
    python -m scripts.distillation check
    python -m scripts.distillation prepare
    python -m scripts.distillation sweep --method kd
    python -m scripts.distillation train --method kd --set train.learning_rate=3e-5
    python -m scripts.distillation evaluate --models teacher student_base kd gkd
    python -m scripts.distillation push --method kd
"""

from __future__ import annotations

import argparse
import copy
import gc
import itertools
import json
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import Dataset
from torch.utils.checkpoint import checkpoint
from transformers import (
    AttentionInterface,
    AttentionMaskInterface,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
# Chat-template tokens around the answer (<end_of_turn>\n) plus slack for prompts that
# re-tokenize slightly longer after clipping. DataCollatorForChatML truncates from the
# left, so a too-tight max_length would cut <bos> and the start of the prompt.
TEMPLATE_MARGIN_TOKENS = 16


# --------------------------------------------------------------------------- config


def _parse_value(text):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML 1.1 reads "3e-5" as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def load_config(path=DEFAULT_CONFIG, overrides=()):
    """Load the `distillation` section; overrides look like `train.learning_rate=3e-5`."""
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)["distillation"]
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[leaf] = _parse_value(value)
    return cfg


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def device():
    """CUDA > MPS > CPU; KD_DEVICE=cpu forces a device (Gemma 3 generation hangs on MPS)."""
    if os.environ.get("KD_DEVICE"):
        return torch.device(os.environ["KD_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_dtype(cfg):
    if device().type == "cpu":
        return torch.float32
    return getattr(torch, cfg["dtype"])


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --------------------------------------------------------------------------- models


def model_spec(cfg, name):
    """Map a short name to {id, revision}. Unknown names are treated as a path or hub id."""
    if name in ("teacher", "student_base"):
        spec = cfg["teacher" if name == "teacher" else "student"]
        return {"id": spec["id"], "revision": spec.get("revision")}
    if name in cfg["paths"]["output_dirs"]:
        local = resolve(cfg["paths"]["output_dirs"][name])
        ensure_local_model(local, cfg["hub"]["repos"].get(name))
        return {"id": str(local), "revision": None}
    return {"id": name, "revision": None}


def ensure_local_model(local_dir, repo_id=None):
    """Download distilled weights from the Hub when they are not on this machine yet."""
    local_dir = Path(local_dir)
    if (local_dir / "config.json").exists():
        return local_dir
    if not repo_id:
        raise FileNotFoundError(
            f"{local_dir} does not exist and no hub repo is configured for it "
            "(distillation.hub.repos in config/default.yaml)."
        )
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, local_dir=local_dir)
    return local_dir


def mapped_gqa(module, query, key, value, attention_mask, **kwargs):
    # Keep the original KV heads in the cache and gather one per surviving query.
    indices = module.query_to_kv.to(key.device)
    return AttentionInterface()["sdpa"](
        module,
        query,
        key.index_select(1, indices),
        value.index_select(1, indices),
        attention_mask,
        **kwargs,
    )


class PrunableGemma3(Gemma3ForConditionalGeneration):
    """Restore the narrowed projections and head mapping from 07-pruning.ipynb."""

    def __init__(self, config):
        super().__init__(config)
        decoder = self.model.language_model
        text_config = decoder.config
        head_map = text_config.query_to_kv
        width = len(head_map) * text_config.head_dim
        text_config._attn_implementation = "mapped_gqa"

        for layer in decoder.layers:
            attention = layer.self_attn
            attention.q_proj = nn.Linear(
                text_config.hidden_size, width, bias=text_config.attention_bias
            )
            attention.o_proj = nn.Linear(
                width, text_config.hidden_size, bias=text_config.attention_bias
            )
            attention.num_key_value_groups = 1
            attention.register_buffer(
                "query_to_kv",
                torch.tensor(head_map, dtype=torch.long, device=attention.q_proj.weight.device),
            )


def load_tokenizer(spec):
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(cfg, spec, dtype=None, trainable=False):
    config = AutoConfig.from_pretrained(spec["id"], revision=spec["revision"])
    mapped_queries = (
        config.model_type == "gemma3"
        and getattr(config.get_text_config(), "query_to_kv", None) is not None
    )
    if mapped_queries:
        AttentionInterface.register("mapped_gqa", mapped_gqa)
        AttentionMaskInterface.register("mapped_gqa", AttentionMaskInterface()["sdpa"])
        loader = PrunableGemma3
    elif any("ConditionalGeneration" in arch for arch in (config.architectures or [])):
        loader = AutoModelForImageTextToText
    else:
        loader = AutoModelForCausalLM
    model = loader.from_pretrained(
        spec["id"],
        config=config,
        revision=spec["revision"],
        dtype=dtype or compute_dtype(cfg),
        attn_implementation=cfg["attn_implementation"],
        device_map={"": str(device())},
    )
    if mapped_queries:
        model.generation_config.cache_implementation = None
    if not trainable:
        model.eval().requires_grad_(False)
    return model


def text_backbone(model):
    """Decoder stack returning hidden states (works for Gemma3ForCausalLM and the 4B VLM)."""
    inner = model.model
    return getattr(inner, "language_model", inner)


def head_spec(model):
    head = model.get_output_embeddings()
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    return head, softcap


# --------------------------------------------------------------------------- data


def _clip_tokens(tokenizer, text, max_tokens):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def _prompt_tokens(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _fit_prompt(tokenizer, record, formation, field, max_prompt_tokens):
    """Build a prompt and shorten `field` (the long article/context) until it fits."""
    record = dict(record)
    for _ in range(8):
        prompt, reference = formation(record)
        excess = _prompt_tokens(tokenizer, prompt) - max_prompt_tokens
        if excess <= 0 or field is None:
            return prompt, reference
        ids = tokenizer(record[field], add_special_tokens=False)["input_ids"]
        record[field] = tokenizer.decode(ids[: max(len(ids) - excess - 16, 0)])
    return prompt, reference


def _sample(df, n, seed):
    return df.sample(n=min(n, len(df)), random_state=seed) if n else df.iloc[0:0]


def _stratified(df, n, seed, column="subject"):
    if n >= len(df):
        return df
    frac = n / len(df)
    picked = df.groupby(column, group_keys=False).sample(frac=frac, random_state=seed)
    return picked.sort_index()


def prepare(cfg):
    """Build every split once and write them (plus their indices) to disk."""
    from scripts.data_prep import (
        clean_mmlu,
        clean_wiki,
        clean_xlsum,
        load_mmlu,
        load_wiki,
        load_xlsum,
    )
    from scripts.prompt_formation import (
        mmlu_prompt_formation,
        wiki_prompt_formation,
        xlsum_prompt_formation,
    )

    seed, data_cfg = cfg["seed"], cfg["data"]
    data_dir = resolve(cfg["paths"]["data_dir"])
    results_dir = resolve(cfg["paths"]["results_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(model_spec(cfg, "student_base"))
    max_prompt, max_response = data_cfg["max_prompt_tokens"], data_cfg["max_response_tokens"]

    def rows(df, formation, field, source, split, purpose, clip_reference):
        out, too_long = [], 0
        for index, record in df.iterrows():
            prompt, reference = _fit_prompt(tokenizer, record, formation, field, max_prompt)
            # A training prompt that cannot be shortened (e.g. a long MMLU question) would be
            # cut from the left by the collator, losing <bos>; drop it instead.
            if purpose == "train" and _prompt_tokens(tokenizer, prompt) > max_prompt:
                too_long += 1
                continue
            if clip_reference:
                reference = _clip_tokens(tokenizer, str(reference), max_response)
            out.append(
                {
                    "purpose": purpose,
                    "dataset": source,
                    "split": split,
                    "index": index,
                    "prompt": prompt,
                    "reference": reference,
                }
            )
        if too_long:
            print(f"{source}/{split}: dropped {too_long} training rows longer than {max_prompt}")
        return pd.DataFrame(out)

    # Evaluation splits (test data: never used for training or model selection).
    xlsum_test = load_xlsum(PROJECT_ROOT, "test")
    eval_xlsum = rows(
        _sample(xlsum_test, data_cfg["n_xlsum_eval"], seed),
        xlsum_prompt_formation,
        "text",
        "xlsum",
        "test",
        "eval",
        clip_reference=False,
    )
    mmlu_test = load_mmlu("test")
    mmlu_eval_df = _stratified(mmlu_test, data_cfg["n_mmlu_eval"], seed)
    eval_mmlu = rows(mmlu_eval_df, mmlu_prompt_formation, None, "mmlu", "test", "eval", False)
    eval_mmlu["subject"] = mmlu_eval_df["subject"].values
    eval_mmlu = eval_mmlu.rename(columns={"reference": "answer"})

    mmlu_dev = load_mmlu("dev")
    demos_df = mmlu_dev.sample(n=data_cfg["n_mmlu_shots"], random_state=seed)
    demos = rows(demos_df, mmlu_prompt_formation, None, "mmlu", "dev", "demo", False)
    demos = demos.rename(columns={"reference": "answer"})

    # Sweep splits (validation data only).
    xlsum_val = load_xlsum(PROJECT_ROOT, "validation")
    sweep_xlsum = rows(
        _sample(xlsum_val, data_cfg["n_sweep_xlsum"], seed),
        xlsum_prompt_formation,
        "text",
        "xlsum",
        "validation",
        "sweep",
        clip_reference=False,
    )
    mmlu_val = clean_mmlu(clean_mmlu(load_mmlu("validation"), mmlu_test), demos_df)
    sweep_mmlu_df = _sample(mmlu_val, data_cfg["n_sweep_mmlu"], seed)
    sweep_mmlu = rows(
        sweep_mmlu_df, mmlu_prompt_formation, None, "mmlu", "validation", "sweep", False
    )
    sweep_mmlu["subject"] = sweep_mmlu_df["subject"].values
    sweep_mmlu = sweep_mmlu.rename(columns={"reference": "answer"})

    # Training data: disjoint from everything above.
    excluded_texts = set(xlsum_test["text"]) | set(xlsum_val["text"])
    xlsum_train = clean_xlsum(load_xlsum(PROJECT_ROOT, "train"))
    xlsum_train = xlsum_train[~xlsum_train["text"].isin(excluded_texts)]
    mmlu_train_pool = mmlu_val.drop(index=sweep_mmlu_df.index)
    train_parts = [
        rows(
            _sample(xlsum_train, data_cfg["n_xlsum_train"], seed),
            xlsum_prompt_formation,
            "text",
            "xlsum",
            "train",
            "train",
            True,
        ),
        rows(
            _sample(clean_wiki(load_wiki()), data_cfg["n_wiki_train"], seed),
            wiki_prompt_formation,
            "input",
            "wiki",
            "train",
            "train",
            True,
        ),
        rows(
            _sample(mmlu_train_pool, data_cfg["n_mmlu_train"], seed),
            mmlu_prompt_formation,
            None,
            "mmlu",
            "validation",
            "train",
            True,
        ),
    ]
    # ifeval_ukr is never used for training: it is the IFEval evaluation set.
    train = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    train["reference"] = train["reference"].astype(str)

    _check_disjoint(train, eval_xlsum, eval_mmlu, sweep_xlsum, sweep_mmlu, demos)

    frames = {
        "train": train,
        "eval_xlsum": eval_xlsum,
        "eval_mmlu": eval_mmlu,
        "mmlu_demos": demos,
        "sweep_xlsum": sweep_xlsum,
        "sweep_mmlu": sweep_mmlu,
    }
    for name, frame in frames.items():
        frame.to_parquet(data_dir / f"{name}.parquet", index=False)
    indices = pd.concat(
        [frame[["purpose", "dataset", "split", "index"]] for frame in frames.values()],
        ignore_index=True,
    )
    indices.to_csv(results_dir / "eval_split_indices.csv", index=False)
    summary = indices.groupby(["purpose", "dataset", "split"]).size().rename("rows")
    print(summary.to_string())
    return frames


def _check_disjoint(train, *held_out):
    train_prompts = set(train["prompt"])
    for frame in held_out:
        overlap = train_prompts & set(frame["prompt"])
        if overlap:
            raise ValueError(f"{len(overlap)} training prompts also appear in a held-out split")
    eval_keys = {
        (row.dataset, row.split, row.index) for frame in held_out for row in frame.itertuples()
    }
    train_keys = {(row.dataset, row.split, row.index) for row in train.itertuples()}
    if eval_keys & train_keys:
        raise ValueError("Training rows share source indices with held-out rows")
    print("Overlap check passed: training data is disjoint from eval, sweep and demo splits.")


def load_splits(cfg):
    data_dir = resolve(cfg["paths"]["data_dir"])
    if not (data_dir / "train.parquet").exists():
        raise FileNotFoundError(f"Run `python -m scripts.distillation prepare` first ({data_dir}).")
    names = ["train", "eval_xlsum", "eval_mmlu", "mmlu_demos", "sweep_xlsum", "sweep_mmlu"]
    return {name: pd.read_parquet(data_dir / f"{name}.parquet") for name in names}


def to_messages(frame):
    messages = [
        [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        for p, r in zip(frame["prompt"], frame["reference"])
    ]
    return Dataset.from_dict({"messages": messages})


# --------------------------------------------------------------------------- losses


def _logits(head, softcap, hidden, vocab):
    logits = head(hidden)[..., :vocab].float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def kd_chunk_loss(s_hidden, t_hidden, labels, *, student, teacher, vocab, temperature):
    """Summed CE(gold) and T^2 * KL(teacher || student) over a chunk of answer tokens."""
    s_logits = _logits(*student, s_hidden, vocab)
    with torch.no_grad():
        t_logits = _logits(*teacher, t_hidden, vocab)
    ce = F.cross_entropy(s_logits, labels, reduction="sum")
    kl = F.kl_div(
        F.log_softmax(s_logits / temperature, dim=-1),
        F.log_softmax(t_logits / temperature, dim=-1),
        log_target=True,
        reduction="sum",
    )
    return torch.stack([ce, kl * temperature**2])


def jsd_chunk_loss(s_hidden, t_hidden, labels, *, student, teacher, vocab, beta):
    from trl.experimental.gkd import GKDTrainer

    s_logits = _logits(*student, s_hidden, vocab)
    with torch.no_grad():
        t_logits = _logits(*teacher, t_hidden, vocab)
    jsd = GKDTrainer.generalized_jsd_loss(
        s_logits.unsqueeze(0), t_logits.unsqueeze(0), beta=beta, reduction="sum"
    )
    return jsd.reshape(1)


class DistillationLossMixin:
    """Answer-token hidden states of student and teacher, and a chunked loss over them."""

    def _setup_distillation(self, teacher, chunk_size):
        self.kd_teacher = teacher.to(self.args.device)
        self.chunk_size = chunk_size
        self.vocab = self.model.get_output_embeddings().out_features
        teacher_vocab = teacher.get_output_embeddings().out_features
        if teacher_vocab < self.vocab:
            raise ValueError(f"Teacher vocab {teacher_vocab} < student vocab {self.vocab}")
        # The loss below is a per-token mean of the micro-batch; let Trainer divide by GA.
        self.loss_is_scaled_for_ga = False
        self.model_accepts_loss_kwargs = False
        self._extra_logs = {}

    def _answer_hidden(self, model, inputs):
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        # Left padding: positions must start at 0 on the first real token.
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        s_hidden = text_backbone(self.accelerator.unwrap_model(model))(**kwargs).last_hidden_state
        with torch.no_grad():
            t_hidden = text_backbone(self.kd_teacher)(**kwargs).last_hidden_state
        labels = inputs["labels"][:, 1:]
        mask = labels != -100
        return s_hidden[:, :-1][mask], t_hidden[:, :-1][mask], labels[mask]

    def _chunked(self, loss_fn, s_hidden, t_hidden, labels):
        total = None
        for start in range(0, labels.numel(), self.chunk_size):
            end = start + self.chunk_size
            part = checkpoint(
                loss_fn,
                s_hidden[start:end],
                t_hidden[start:end],
                labels[start:end],
                use_reentrant=False,
            )
            total = part if total is None else total + part
        return total

    def _heads(self, model):
        return head_spec(self.accelerator.unwrap_model(model)), head_spec(self.kd_teacher)

    def _log_extra(self, **values):
        for key, value in values.items():
            self._extra_logs.setdefault(key, []).append(float(value))

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self._extra_logs:
            for key, values in self._extra_logs.items():
                logs[key] = sum(values) / len(values)
            self._extra_logs = {}
        super().log(logs, *args, **kwargs)


class LogitKDTrainer(DistillationLossMixin, Trainer):
    def __init__(self, *args, teacher, alpha, temperature, chunk_size, **kwargs):
        super().__init__(*args, **kwargs)
        self._setup_distillation(teacher, chunk_size)
        self.alpha, self.temperature = alpha, temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        s_hidden, t_hidden, labels = self._answer_hidden(model, inputs)
        n_tokens = labels.numel()
        if n_tokens == 0:
            return s_hidden.sum() * 0.0
        student, teacher = self._heads(model)
        loss_fn = partial(
            kd_chunk_loss,
            student=student,
            teacher=teacher,
            vocab=self.vocab,
            temperature=self.temperature,
        )
        ce, kl = self._chunked(loss_fn, s_hidden, t_hidden, labels) / n_tokens
        self._log_extra(ce=ce.detach(), kl=kl.detach())
        return self.alpha * ce + (1 - self.alpha) * kl


class TeacherView(nn.Module):
    """Teacher as GKDTrainer sees it: its config reports the student's vocabulary size."""

    def __init__(self, teacher, vocab):
        super().__init__()
        self.teacher = teacher
        self.config = copy.deepcopy(teacher.config.get_text_config())
        self.config.vocab_size = vocab

    def forward(self, *args, **kwargs):  # only used if seq_kd is turned on
        return self.teacher(*args, **kwargs)


def make_gkd_trainer(**kwargs):
    from trl.experimental.gkd import GKDTrainer

    class DistilGKDTrainer(DistillationLossMixin, GKDTrainer):
        def __init__(self, *args, teacher, chunk_size, **inner):
            vocab = inner["model"].get_output_embeddings().out_features
            super().__init__(*args, teacher_model=TeacherView(teacher, vocab), **inner)
            self._setup_distillation(teacher, chunk_size)
            # GKD turns the KV cache off under gradient checkpointing, which makes on-policy
            # generation quadratic; checkpointing is already disabled while generating.
            self.generation_kwargs["use_cache"] = True
            self.generation_config.use_cache = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            s_hidden, t_hidden, labels = self._answer_hidden(model, inputs)
            n_tokens = labels.numel()
            if n_tokens == 0:
                return s_hidden.sum() * 0.0
            student, teacher = self._heads(model)
            loss_fn = partial(
                jsd_chunk_loss, student=student, teacher=teacher, vocab=self.vocab, beta=self.beta
            )
            (jsd,) = self._chunked(loss_fn, s_hidden, t_hidden, labels) / n_tokens
            self._log_extra(jsd=jsd.detach(), answer_tokens=n_tokens)
            return jsd

    return DistilGKDTrainer(**kwargs)


# --------------------------------------------------------------------------- training


def _training_kwargs(cfg, output_dir, max_steps):
    train_cfg = cfg["train"]
    on_cuda = device().type == "cuda"
    return dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        num_train_epochs=train_cfg["epochs"],
        max_steps=max_steps if max_steps else -1,
        learning_rate=train_cfg["learning_rate"],
        warmup_steps=train_cfg["warmup_ratio"],  # a float in [0, 1) is a ratio
        lr_scheduler_type=train_cfg["lr_scheduler"],
        weight_decay=train_cfg["weight_decay"],
        optim=train_cfg["optim"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=on_cuda and cfg["dtype"] == "bfloat16",
        # fp32 master weights: on-policy generation (GKD) and sweep scoring run outside
        # autocast, so let fp32 matmuls use tensor cores.
        tf32=on_cuda,
        logging_steps=train_cfg["logging_steps"],
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        use_cpu=device().type == "cpu",
    )


def train(cfg, method, fraction=1.0, max_steps=None, save=True, teacher=None, splits=None):
    """Train one student. Returns (trainer, run summary row)."""
    from trl.experimental.utils import DataCollatorForChatML

    set_seed(cfg["seed"])
    splits = splits or load_splits(cfg)
    results_dir = resolve(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    output_dir = resolve(cfg["paths"]["output_dirs"][method])

    student_spec = model_spec(cfg, "student_base")
    tokenizer = load_tokenizer(student_spec)
    # fp32 master weights + bf16 autocast; the teacher stays in bf16.
    student = load_model(cfg, student_spec, dtype=torch.float32, trainable=True)
    student.config.use_cache = False
    owns_teacher = teacher is None
    teacher = teacher or load_model(cfg, model_spec(cfg, "teacher"))

    frame = splits["train"]
    if fraction < 1.0:
        frame = frame.sample(frac=fraction, random_state=cfg["seed"])
    dataset = to_messages(frame)
    max_length = (
        cfg["data"]["max_prompt_tokens"]
        + cfg["data"]["max_response_tokens"]
        + TEMPLATE_MARGIN_TOKENS
    )
    kwargs = _training_kwargs(cfg, output_dir, max_steps)

    if method == "kd":
        trainer = LogitKDTrainer(
            model=student,
            args=TrainingArguments(**kwargs),
            train_dataset=dataset,
            data_collator=DataCollatorForChatML(tokenizer=tokenizer, max_length=max_length),
            processing_class=tokenizer,
            teacher=teacher,
            alpha=cfg["kd"]["alpha"],
            temperature=cfg["kd"]["temperature"],
            chunk_size=cfg["train"]["chunk_size"],
        )
    elif method == "gkd":
        from trl.experimental.gkd import GKDConfig

        gkd_cfg = cfg["gkd"]
        args = GKDConfig(
            **kwargs,
            max_length=max_length,
            lmbda=gkd_cfg["lmbda"],
            beta=gkd_cfg["beta"],
            temperature=gkd_cfg["temperature"],
            max_new_tokens=gkd_cfg["max_new_tokens"],
            seq_kd=False,
        )
        trainer = make_gkd_trainer(
            model=student,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            teacher=teacher,
            chunk_size=cfg["train"]["chunk_size"],
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    if device().type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    result = trainer.train()
    hours = (time.perf_counter() - began) / 3600

    run = {
        "method": method,
        "fraction": fraction,
        "train_rows": len(dataset),
        "steps": trainer.state.global_step,
        "train_loss": result.training_loss,
        "gpu_hours": hours,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / 1024**3 if device().type == "cuda" else None
        ),
        "learning_rate": cfg["train"]["learning_rate"],
        **{f"{method}.{k}": v for k, v in cfg[method].items()},
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    if save:
        pd.DataFrame(trainer.state.log_history).to_csv(
            results_dir / f"train_log_{method}.csv", index=False
        )
        trainer.model.config.use_cache = True
        # Trained in fp32, evaluated and served in bf16: save half the bytes.
        trainer.model.to(getattr(torch, cfg["dtype"]))
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(output_dir)
        with open(output_dir / "distillation_config.json", "w", encoding="utf-8") as handle:
            json.dump({"method": method, "config": cfg, "run": run}, handle, indent=2, default=str)
        _append_csv(results_dir / "train_runs.csv", run)
        print(f"Saved {method} student to {output_dir}")

    if owns_teacher:
        trainer.kd_teacher = None
        del teacher
        clear_memory()
    return trainer, run


def _append_csv(path, row):
    frame = pd.DataFrame([row])
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)


def sweep(cfg, method):
    """Grid over cfg.sweep[method] on a fraction of the data, scored on validation splits."""
    from scripts.kd_evaluation import quick_score

    splits = load_splits(cfg)
    results_dir = resolve(cfg["paths"]["results_dir"])
    teacher = load_model(cfg, model_spec(cfg, "teacher"))
    grid = cfg["sweep"][method]
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[key] for key in keys)):
        trial = copy.deepcopy(cfg)
        for key, value in zip(keys, values):
            section = "train" if key == "learning_rate" else method
            trial[section][key] = value
        params = dict(zip(keys, values))
        print(f"Sweep {method}: {params}")
        trainer, run = train(
            trial,
            method,
            fraction=cfg["sweep"]["fraction"],
            save=False,
            teacher=teacher,
            splits=splits,
        )
        model = trainer.model.eval()
        model.config.use_cache = True
        tokenizer = trainer.processing_class
        scores = quick_score(model, tokenizer, splits, cfg["eval"])
        rows.append({"method": method, **params, **run, **scores})
        pd.DataFrame(rows).to_csv(results_dir / f"hparam_sweep_{method}.csv", index=False)
        del trainer, model
        clear_memory()

    frame = pd.DataFrame(rows)
    # Rank-average the two validation metrics; they live on different scales.
    frame["rank"] = frame["val_rougeL"].rank(ascending=False) + frame["val_mmlu_acc_parsed"].rank(
        ascending=False
    )
    frame = frame.sort_values("rank")
    frame.to_csv(results_dir / f"hparam_sweep_{method}.csv", index=False)
    _merge_sweeps(results_dir)
    best = frame.iloc[0]
    flags = " ".join(
        f"--set {'train' if k == 'learning_rate' else method}.{k}={best[k]}" for k in keys
    )
    print(frame[[*keys, "val_rougeL", "val_mmlu_acc", "val_mmlu_acc_parsed", "rank"]].to_string())
    print(f"\nBest: python -m scripts.distillation train --method {method} {flags}")
    return frame


def _merge_sweeps(results_dir):
    parts = [pd.read_csv(path) for path in sorted(results_dir.glob("hparam_sweep_*.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(results_dir / "hparam_sweep.csv", index=False)


# --------------------------------------------------------------------------- evaluation


def evaluate(cfg, names):
    from scripts.kd_evaluation import evaluate_model, upsert_csv

    splits = load_splits(cfg)
    results_dir = resolve(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        label, _, target = name.partition("=")
        spec = model_spec(cfg, target or label)
        print(f"Evaluating {label} ({spec['id']})")
        tokenizer = load_tokenizer(spec)
        model = load_model(cfg, spec)
        row, predictions = evaluate_model(label, model, tokenizer, splits, cfg["eval"], cfg["seed"])
        row["source"] = spec["id"]
        predictions.to_csv(results_dir / f"predictions_{label}.csv", index=False)
        table = upsert_csv(results_dir / "metrics.csv", row)
        print(table.to_string(index=False))
        del model
        clear_memory()


# --------------------------------------------------------------------------- checks / hub


def check(cfg):
    """Teacher and student must tokenize the same chat identically for logit KD."""
    teacher_spec, student_spec = model_spec(cfg, "teacher"), model_spec(cfg, "student_base")
    t_tok, s_tok = load_tokenizer(teacher_spec), load_tokenizer(student_spec)
    t_cfg = AutoConfig.from_pretrained(teacher_spec["id"], revision=teacher_spec["revision"])
    s_cfg = AutoConfig.from_pretrained(student_spec["id"], revision=student_spec["revision"])
    t_vocab, s_vocab = t_cfg.get_text_config().vocab_size, s_cfg.get_text_config().vocab_size

    samples = [
        [{"role": "user", "content": "Підсумуй цю статтю:\nНазва: Тест\nТекст статті: \nКиїв."}],
        [
            {"role": "user", "content": "Тема: історія\nЗапитання: Коли?\nВідповідай лише цифрою."},
            {"role": "assistant", "content": "2"},
        ],
    ]
    same_template = all(
        t_tok.apply_chat_template(m, tokenize=False) == s_tok.apply_chat_template(m, tokenize=False)
        for m in samples
    )
    text = "Тарас Шевченко народився 9 березня 1814 року. <end_of_turn> café ʼ’ 😊"
    same_ids = t_tok(text)["input_ids"] == s_tok(text)["input_ids"]
    t_map, s_map = t_tok.get_vocab(), s_tok.get_vocab()
    shared = [token for token, idx in s_map.items() if idx < s_vocab]
    vocab_mismatch = sum(t_map.get(token) != s_map[token] for token in shared)

    env = SimpleNamespace(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=str(device()),
        capability=(torch.cuda.get_device_capability() if torch.cuda.is_available() else None),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    )
    report = {
        "teacher_vocab": t_vocab,
        "student_vocab": s_vocab,
        "teacher_tokenizer_len": len(t_tok),
        "student_tokenizer_len": len(s_tok),
        "token_id_mismatches": vocab_mismatch,
        "same_chat_template": same_template,
        "same_sample_ids": same_ids,
        "teacher_eos": str(t_tok.eos_token),
        "student_eos": str(s_tok.eos_token),
        **{f"env_{k}": v for k, v in vars(env).items()},
    }
    for key, value in report.items():
        print(f"{key:>24}: {value}")
    ok = s_vocab <= t_vocab and vocab_mismatch == 0 and same_template and same_ids
    results_dir = resolve(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**report, "compatible": ok}]).to_csv(
        results_dir / "compatibility.csv", index=False
    )
    print("\nCOMPATIBLE" if ok else "\nNOT COMPATIBLE: fix before training")
    return ok


def push(cfg, method):
    from huggingface_hub import HfApi

    repo_id = cfg["hub"]["repos"].get(method)
    if not repo_id:
        raise ValueError(f"Set distillation.hub.repos.{method} in config/default.yaml first.")
    folder = resolve(cfg["paths"]["output_dirs"][method])
    api = HfApi()
    api.create_repo(repo_id, private=cfg["hub"]["private"], exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder))
    print(f"Uploaded {folder} to https://huggingface.co/{repo_id}")


# --------------------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "command", choices=["check", "prepare", "sweep", "train", "evaluate", "push"]
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--method", choices=["kd", "gkd"])
    parser.add_argument("--models", nargs="+", default=["teacher", "student_base", "kd", "gkd"])
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    cfg = load_config(args.config, args.set)
    if args.command in ("sweep", "train", "push") and not args.method:
        parser.error(f"{args.command} needs --method")
    if args.command == "check":
        raise SystemExit(0 if check(cfg) else 1)
    if args.command == "prepare":
        prepare(cfg)
    elif args.command == "sweep":
        sweep(cfg, args.method)
    elif args.command == "train":
        train(cfg, args.method, args.fraction, args.max_steps, save=not args.no_save)
    elif args.command == "evaluate":
        evaluate(cfg, args.models)
    elif args.command == "push":
        push(cfg, args.method)


if __name__ == "__main__":
    main()
