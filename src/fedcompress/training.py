"""Local training, frozen-teacher self-compression and evaluation."""

import copy
import random
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .clustering import cluster_model, effective_rank, strip_clustering
from .data import loader
from .models import AUDIO


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    return torch.device(name)


def regularization(model, audio=False):
    zero = next(model.parameters()).new_zeros(())
    if audio:
        return zero
    return 1e-4 * sum(
        (
            m.weight.square().sum()
            for m in model.modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))
        ),
        start=zero,
    )


def distillation_loss(student, teacher, temperature=2.0):
    return (
        F.kl_div(
            F.log_softmax(student / temperature, dim=-1),
            F.softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )


def confidence_weighted_distillation_loss(
    student,
    teacher,
    temperature=2.0,
    eps=1e-8
):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    if student.shape != teacher.shape:
        raise ValueError("Student and teacher logits must have equal shape")

    num_classes = teacher.shape[-1]

    if num_classes <= 1:
        raise ValueError("At least two classes are required")

    # Estimate teacher confidence using normalized entropy
    with torch.no_grad():
        teacher_prob = F.softmax(teacher.detach(), dim=-1)

        entropy = -(
            teacher_prob
            * torch.log(teacher_prob.clamp_min(eps))
        ).sum(dim=-1)

        normalized_entropy = (
            entropy / math.log(num_classes)
        ).clamp(0.0, 1.0)

        confidence = (
            1.0 - normalized_entropy
        ).clamp(0.0, 1.0)

        # Normalize confidence weights per batch
        normalized_confidence = (
            confidence / confidence.mean().clamp_min(eps)
        )

        teacher_soft = F.softmax(
            teacher.detach() / temperature,
            dim=-1
        )

    student_log_soft = F.log_softmax(
        student / temperature,
        dim=-1
    )

    # Per-sample KL divergence
    per_sample_kl = F.kl_div(
        student_log_soft,
        teacher_soft,
        reduction="none"
    ).sum(dim=-1)

    # Normalized confidence-weighted loss
    weighted_loss = (
        normalized_confidence * per_sample_kl
    ).mean() * temperature**2

    return (
        weighted_loss,
        confidence.mean(),
        normalized_entropy.mean()
    )


# def confidence_weighted_distillation_loss(
#     student_logits,
#     teacher_logits,
#     temperature=2.0,
#     eps=1e-8
# ):
#     if temperature <= 0:
#         raise ValueError("Temperature must be positive")

#     num_classes = teacher_logits.shape[-1]

#     if num_classes <= 1:
#         raise ValueError("At least two classes are required")

#     # Calculate teacher confidence using untempered probabilities
#     with torch.no_grad():
#         teacher_prob = F.softmax(teacher_logits.detach(), dim=-1)

#         entropy = -(
#             teacher_prob *
#             torch.log(teacher_prob.clamp_min(eps))
#         ).sum(dim=-1)

#         normalized_entropy = entropy / math.log(num_classes)

#         confidence = (
#             1.0 - normalized_entropy
#         ).clamp(0.0, 1.0)

#         # Temperature-scaled teacher distribution
#         teacher_soft = F.softmax(
#             teacher_logits.detach() / temperature,
#             dim=-1
#         )

#     # Student distribution
#     student_log_soft = F.log_softmax(
#         student_logits / temperature,
#         dim=-1
#     )

#     # KL divergence for each individual sample
#     per_sample_kl = F.kl_div(
#         student_log_soft,
#         teacher_soft,
#         reduction="none"
#     ).sum(dim=-1)

#     # Confidence-weighted KL
#     confidence_sum = confidence.sum()

#     weighted_kl = (
#         (confidence * per_sample_kl).sum()
#         / confidence_sum.clamp_min(eps)
#     )

#     # Fallback if all samples have zero confidence
#     unweighted_kl = per_sample_kl.mean()

#     kd_loss = torch.where(
#         confidence_sum > eps,
#         weighted_kl,
#         unweighted_kl
#     )

#     return (
#         kd_loss * temperature**2,
#         confidence.mean(),
#         normalized_entropy.mean()
#     )


def hybrid_distillation_loss(
    student,
    teacher,
    temperature=2.0,
    alpha=0.5,
    eps=1e-8
):
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Alpha must be between 0 and 1")

    # Standard KD loss
    standard_loss = distillation_loss(
        student,
        teacher,
        temperature
    )

    # Normalized confidence-weighted KD loss
    weighted_loss, confidence, entropy = (
        confidence_weighted_distillation_loss(
            student,
            teacher,
            temperature,
            eps
        )
    )

    # Hybrid objective
    loss = (
        (1.0 - alpha) * standard_loss
        + alpha * weighted_loss
    )

    return loss, confidence, entropy


@torch.no_grad()
def evaluate(model, dataset, cfg):
    model.eval()
    total = correct = 0
    loss = 0.0
    target = device(cfg["device"])
    model.to(target)
    for x, y in loader(
        dataset, cfg["batch-size"] * 4, cfg["seed"], audio=cfg["dataset"] in AUDIO
    ):
        logits = model(x.to(target))
        y = y.to(target)
        loss += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(1) == y).sum())
        total += len(y)
    if not total:
        raise ValueError("Evaluation data are empty")
    return {"loss": loss / total, "accuracy": correct / total, "examples": total}


@torch.no_grad()
def representation_score(model, dataset, cfg):
    model.eval()
    embeddings = []
    for x, _ in loader(
        dataset, cfg["batch-size"], cfg["seed"], audio=cfg["dataset"] in AUDIO
    ):
        embeddings.append(model.features(x.to(device(cfg["device"]))).cpu())
    return effective_rank(torch.cat(embeddings))


def train_client(model, train, valid, cfg, clusters, round_id, cid):
    seed = cfg["seed"] + 100003 * round_id + cid
    seed_everything(seed, cfg["torch-threads"])
    model.to(device(cfg["device"]))
    audio = cfg["dataset"] in AUDIO
    data = loader(train, cfg["batch-size"], seed, True, audio)
    clustered = cfg["method"] != "fedavg"
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg["learning-rate"],
        eps=1e-7,
    )
    last_loss = 0.0
    last_count = 0
    for epoch in range(cfg["local-epochs"]):
        if clustered and epoch == cfg["warmup-epochs"]:
            cluster_model(model, clusters, seed)
            optimizer = torch.optim.Adam(
                (p for p in model.parameters() if p.requires_grad),
                lr=cfg["cluster-learning-rate"],
                eps=1e-7,
            )
        model.train()
        last_loss = 0.0
        last_count = 0
        for x, y in data:
            x, y = x.to(device(cfg["device"])), y.to(device(cfg["device"]))
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y) + regularization(model, audio)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite client loss")
            loss.backward()
            optimizer.step()
            last_loss += float(loss.detach()) * len(y)
            last_count += len(y)
    strip_clustering(model)
    metrics = {
        "train-loss": last_loss / last_count,
        "score": representation_score(model, valid, cfg),
        "examples": len(train),
    }
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state, metrics


def self_compress(model, auxiliary, cfg, clusters, round_id):
    seed = cfg["seed"] + 200003 * round_id
    seed_everything(seed, cfg["torch-threads"])

    target = device(cfg["device"])
    use_cw = cfg["confidence-weighted-kd"]

    # Frozen teacher
    teacher = copy.deepcopy(model).to(target).eval()
    teacher.requires_grad_(False)

    # Compressed student
    student = copy.deepcopy(model).to(target)
    cluster_model(student, clusters, seed)

    optimizer = torch.optim.Adam(
        (p for p in student.parameters() if p.requires_grad),
        lr=cfg["server-learning-rate"],
        eps=1e-7,
    )

    data = loader(
        auxiliary,
        cfg["server-batch-size"],
        seed,
        True,
        cfg["dataset"] in AUDIO
    )

    total_loss = 0.0
    count = 0
    confidence_total = 0.0
    entropy_total = 0.0

    for _ in range(cfg["server-epochs"]):
        student.train()

        total_loss = 0.0
        count = 0
        confidence_total = 0.0
        entropy_total = 0.0

        for x in data:
            x = x.to(target)

            with torch.no_grad():
                targets = teacher(x)

            optimizer.zero_grad(set_to_none=True)

            student_logits = student(x)

            if use_cw:
                loss, confidence, entropy = (
                    hybrid_distillation_loss(
                        student_logits,
                        targets,
                        cfg["temperature"],
                        alpha=0.5
                    )
                )

                confidence_total += (
                    float(confidence.detach()) * len(x)
                )
                entropy_total += (
                    float(entropy.detach()) * len(x)
                )

            else:
                loss = distillation_loss(
                    student_logits,
                    targets,
                    cfg["temperature"]
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Nonfinite server loss"
                )

            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach()) * len(x)
            count += len(x)

    if not count:
        raise ValueError("Empty auxiliary dataset")

    metrics = {
        "distillation-loss": total_loss / count,
        "auxiliary-examples": len(auxiliary),
    }

    if use_cw:
        metrics.update({
            "distillation-type": "confidence-weighted",
            "mean-teacher-confidence": (
                confidence_total / count
            ),
            "mean-normalized-entropy": (
                entropy_total / count
            ),
        })

    return strip_clustering(student).cpu(), metrics
