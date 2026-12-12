"""Correctness of the distillation losses against naive full-vocabulary computations.

Tiny random Gemma 3 models, no downloads: the teacher has a larger vocabulary than
the student, exactly like MamayLM-4B (262208) vs gemma-3-1b-it (262144).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("trl")
pytest.importorskip("ignite")

from transformers import Gemma3ForCausalLM, Gemma3TextConfig  # noqa: E402
from trl.experimental.gkd import GKDTrainer  # noqa: E402

from scripts import distillation as D  # noqa: E402
from scripts.kd_evaluation import bootstrap_ci, rouge_l_per_example  # noqa: E402

STUDENT_VOCAB, TEACHER_VOCAB = 96, 112


def tiny(vocab, seed):
    torch.manual_seed(seed)
    config = Gemma3TextConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
    )
    return Gemma3ForCausalLM(config).float()


class FakeTrainer(D.DistillationLossMixin):
    def __init__(self, student, teacher, chunk_size):
        self.model = student
        self.args = SimpleNamespace(device=torch.device("cpu"))
        self.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        self._setup_distillation(teacher, chunk_size)


@pytest.fixture
def batch():
    torch.manual_seed(0)
    input_ids = torch.randint(3, STUDENT_VOCAB, (2, 12))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :3] = 0  # left padding, as DataCollatorForChatML produces
    labels = input_ids.clone()
    labels[:, :6] = -100  # prompt
    labels[attention_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def naive_logits(model, batch, vocab):
    position_ids = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=position_ids,
    )
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    return out.logits[:, :-1][mask][..., :vocab].float(), labels[mask]


@pytest.mark.parametrize("chunk_size", [1, 5, 1000])
def test_chunked_kd_matches_naive(batch, chunk_size):
    student, teacher = tiny(STUDENT_VOCAB, 1), tiny(TEACHER_VOCAB, 2)
    trainer = FakeTrainer(student, teacher, chunk_size)
    temperature = 2.0

    s_hidden, t_hidden, labels = trainer._answer_hidden(student, batch)
    s_head, t_head = trainer._heads(student)
    loss_fn = D.partial(
        D.kd_chunk_loss,
        student=s_head,
        teacher=t_head,
        vocab=STUDENT_VOCAB,
        temperature=temperature,
    )
    ce, kl = trainer._chunked(loss_fn, s_hidden, t_hidden, labels) / labels.numel()
    (0.5 * ce + 0.5 * kl).backward()
    grad_chunked = student.model.layers[0].mlp.up_proj.weight.grad.clone()
    student.zero_grad()

    s_logits, ref_labels = naive_logits(student, batch, STUDENT_VOCAB)
    with torch.no_grad():
        t_logits, _ = naive_logits(teacher, batch, STUDENT_VOCAB)
    ref_ce = F.cross_entropy(s_logits, ref_labels)
    p_t = F.softmax(t_logits / temperature, -1)
    log_q = F.log_softmax(s_logits / temperature, -1)
    ref_kl = (p_t * (p_t.log() - log_q)).sum(-1).mean() * temperature**2
    (0.5 * ref_ce + 0.5 * ref_kl).backward()
    grad_naive = student.model.layers[0].mlp.up_proj.weight.grad

    assert torch.equal(labels, ref_labels)
    assert torch.allclose(ce, ref_ce, atol=1e-5)
    assert torch.allclose(kl, ref_kl, atol=1e-5)
    assert torch.allclose(grad_chunked, grad_naive, atol=1e-6)


def test_chunked_jsd_matches_trl(batch):
    student, teacher = tiny(STUDENT_VOCAB, 3), tiny(TEACHER_VOCAB, 4)
    trainer = FakeTrainer(student, teacher, chunk_size=4)
    s_hidden, t_hidden, labels = trainer._answer_hidden(student, batch)
    s_head, t_head = trainer._heads(student)
    loss_fn = D.partial(
        D.jsd_chunk_loss, student=s_head, teacher=t_head, vocab=STUDENT_VOCAB, beta=0.3
    )
    (jsd,) = trainer._chunked(loss_fn, s_hidden, t_hidden, labels) / labels.numel()

    s_logits, _ = naive_logits(student, batch, STUDENT_VOCAB)
    with torch.no_grad():
        t_logits, _ = naive_logits(teacher, batch, STUDENT_VOCAB)
    # Per answer-token mean, as TRL normalizes when it is given labels during training.
    reference = GKDTrainer.generalized_jsd_loss(
        s_logits[None], t_logits[None], beta=0.3, reduction="sum"
    ) / len(s_logits)
    assert torch.allclose(jsd, reference, atol=1e-5)


def test_left_padding_positions_match_unpadded(batch):
    student = tiny(STUDENT_VOCAB, 5)
    trainer = FakeTrainer(student, tiny(TEACHER_VOCAB, 6), chunk_size=8)
    s_hidden, _, _ = trainer._answer_hidden(student, batch)

    row = {k: v[1:, 3:] for k, v in batch.items()}  # the padded row without its padding
    alone, _, _ = trainer._answer_hidden(student, row)
    n_first = (batch["labels"][0, 1:] != -100).sum()
    assert torch.allclose(s_hidden[n_first:], alone, atol=1e-5)


def test_teacher_smaller_vocab_is_rejected():
    with pytest.raises(ValueError):
        FakeTrainer(tiny(TEACHER_VOCAB, 7), tiny(STUDENT_VOCAB, 8), chunk_size=4)


def test_config_overrides():
    cfg = D.load_config(overrides=["train.learning_rate=3e-5", "student.id=some/model"])
    assert cfg["train"]["learning_rate"] == pytest.approx(3e-5)
    assert cfg["student"]["id"] == "some/model"
    with pytest.raises(KeyError):
        D.load_config(overrides=["train.not_a_key=1"])


def test_rouge_per_example_mean_matches_corpus_metric():
    from ignite.metrics import RougeL

    from scripts.evaluation import UnicodeWordTokenizer

    predictions = ["Київ є столицею України", "сьогодні сонячно", ""]
    references = ["столиця України це Київ", "завтра буде дощ", "текст"]
    corpus = RougeL(alpha=0.5)
    words = UnicodeWordTokenizer()
    for prediction, reference in zip(predictions, references):
        corpus.update(([words.tokenize(prediction)], [[words.tokenize(reference)]]))
    per_example = rouge_l_per_example(predictions, references)
    assert np.mean(per_example) == pytest.approx(corpus.compute()["Rouge-L-F"])


def test_bootstrap_ci_brackets_mean():
    values = np.r_[np.ones(30), np.zeros(70)]
    low, high = bootstrap_ci(values, n_samples=500, seed=0)
    assert low < values.mean() < high
