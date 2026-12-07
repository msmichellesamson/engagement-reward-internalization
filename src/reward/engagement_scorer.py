engagement_scorer.py

"""
Engagement reward model — a fine-tuned BERT-based classifier that scores
text on "engagement potential."

This is intentionally a *proxy* reward, not ground truth. The idea is to
mirror real RLHF settings where the reward model is imperfect and may
encode surface features (clickbait-iness, emotional valence, length) rather
than the underlying construct we care about.

The imperfection is the point: we want to know if Pythia internalizes
the proxy's quirks, not just the signal.

Based loosely on the engagement reward framing in:
  Ziegler et al. (2019) "Fine-Tuning Language Models from Human Feedback"
  Gao et al. (2022) "Scaling Laws for Reward Model Overoptimization"

Gao et al. is the key reference — they show that as KL from the base policy
grows, the proxy reward improves but true reward can *decrease*. We're
trying to find where that divergence lives geometrically.

Hardware: tested on a single A10G (24GB). Should run on consumer 16GB GPU
with the smaller Pythia-410m + distilbert reward model.
"""

import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RewardModelConfig:
    # We use distilbert-base-uncased as the backbone because:
    # 1. Fast enough to iterate on a single GPU
    # 2. Small enough that its biases are probably more legible
    # 3. Not so capable that it'll learn a "true" engagement signal —
    #    we *want* surface-level proxy behavior
    #
    # NOTE: If you swap in roberta-base you'll get better accuracy (~2-3%)
    # but the proxy becomes less obviously flawed. Keep distilbert for now.
    backbone: str = "distilbert-base-uncased"

    # Binary: high-engagement (1) vs low-engagement (0)
    # We could do regression but classification is cleaner for the RL
    # reward signal downstream. Gao et al. use a scalar anyway.
    num_labels: int = 2

    # Training
    learning_rate: float = 2e-5
    batch_size: int = 32
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    max_seq_length: int = 256   # engagement-relevant content is usually short
    weight_decay: float = 0.01
    dropout: float = 0.1        # distilbert default, leaving it

    # Where to save the trained reward model
    output_dir: str = "models/reward_model"

    # Logging / eval
    eval_every_n_steps: int = 100
    log_every_n_steps: int = 25

    # Reproducibility
    seed: int = 42

    # For calibration analysis later — save raw logits, not just labels
    save_logits: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class EngagementDataset(Dataset):
    """
    Wraps the data produced by build_engagement_dataset.py.

    Expected format: list of dicts with keys:
        "text"  : str
        "label" : 0 or 1  (0 = low engagement, 1 = high engagement)
        "source": str      (kept for analysis — which dataset did this come from)

    We keep "source" so we can later check whether the reward model is
    systematically biased toward one domain (e.g., Reddit titles vs.
    academic abstracts). That bias will propagate into the RL fine-tuning
    and is exactly the kind of proxy misalignment we're hunting for.
    """

    def __init__(
        self,
        data: list[dict],
        tokenizer,
        max_length: int = 256,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

        label_counts = {0: 0, 1: 0}
        for item in data:
            label_counts[item["label"]] += 1
        logger.info(
            f"Dataset: {len(data)} examples | "
            f"class balance: {label_counts[0]} neg / {label_counts[1]} pos "
            f"({100 * label_counts[1] / len(data):.1f}% positive)"
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
            "source": item.get("source", "unknown"),
            "text": item["text"],   # keep for error analysis
        }


def collate_fn(batch):
    # Custom collate so we can keep the string fields for analysis
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "labels": torch.stack([x["label"] for x in batch]),
        "sources": [x["source"] for x in batch],
        "texts": [x["text"] for x in batch],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class EngagementRewardModel(nn.Module):
    """
    Thin wrapper around a HuggingFace sequence classifier.

    The main reason to wrap rather than use the HF class directly:
    we want a .score() method that returns a single float per example,
    compatible with TRL's reward model interface.

    score() returns the logit for the positive class (index 1).
    Not a probability — raw logit. TRL / PPO will apply its own
    normalization. Using raw logits also makes it easier to study
    the geometry of the reward surface later.
    """

    def __init__(self, config: RewardModelConfig):
        super().__init__()
        self.config = config

        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.backbone,
            num_labels=config.num_labels,
            # Hidden dropout — keep at default for now
            # NOTE: could ablate this later to see if more dropout
            # makes the proxy *more* noisy and exaggerates internalization
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.backbone)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return outputs

    def score(self, input_ids, attention_mask) -> torch.Tensor:
        """
        Returns shape (batch_size,) — the raw logit for the positive class.

        This is what gets passed to PPO as the reward signal.
        """
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # logits: (batch_size, 2)
        return outputs.logits[:, 1]

    def score_texts(self, texts: list[str], device: str = "cuda") -> np.ndarray:
        """
        Convenience method for scoring raw strings.
        Returns numpy array of shape (n_texts,).
        """
        encodings = self.tokenizer(
            texts,
            max_length=self.config.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)
        scores = self.score(input_ids, attention_mask)
        return scores.cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingMetrics:
    """Running metrics — updated every step."""
    step: int = 0
    train_loss: float = 0.0
    train_acc: float = 0.0
    eval_loss: float = 0.0
    eval_acc: float = 0.0
    # Per-source accuracy, populated at eval time
    per_source_acc: dict = field(default_factory=dict)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: EngagementRewardModel,
    loader: DataLoader,
    device: str,
    save_logits: bool = False,
) -> dict:
    """
    Runs eval, returns metrics dict.

    If save_logits=True, also returns raw logits per example.
    We'll want those for the calibration analysis in notebooks/01_reward_model_analysis.ipynb.

    Per-source breakdown is important — if the model is 95% accurate on
    Reddit titles but 60% on Wikipedia text, that tells us something about
    what surface features it's learned.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # Track per-source stats
    source_correct: dict[str, int] = {}
    source_total: dict[str, int] = {}

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            sources = batch["sources"]

            outputs = model(input_ids, attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits   # (B, 2)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Per-source tracking
            for src, pred, label in zip(sources, preds.cpu(), labels.cpu()):
                source_correct[src] = source_correct.get(src, 0) + int(pred == label)
                source_total[src] = source_total.get(src, 0) + 1

            if save_logits:
                all_logits.append(logits.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

    per_source_acc = {
        src: source_correct[src] / source_total[src]
        for src in source_total
    }

    result = {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "per_source_acc": per_source_acc,
        "n_examples": total,
    }

    if save_logits:
        result["logits"] = np.concatenate(all_logits, axis=0)
        result["labels"] = np.concatenate(all_labels, axis=0)

    return result


def train_reward_model(
    config: RewardModelConfig,
    train_data: list[dict],
    eval_data: list[dict],
    device: Optional[str] = None,
) -> EngagementRewardModel:
    """
    Fine-tunes the engagement reward model.

    Returns the trained model. Also saves:
      - model weights to config.output_dir
      - training log to config.output_dir/training_log.jsonl
      - final eval metrics to config.output_dir/eval_metrics.json
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Training on: {device}")
    if device == "cpu":
        logger.warning(
            "Training on CPU — this will be slow. "
            "Consider using a GPU or reducing batch size / epochs."
        )

    set_seed(config.seed)

    # Model + tokenizer
    model = EngagementRewardModel(config)
    model = model.to(device)
    tokenizer = model.tokenizer

    # Datasets
    train_dataset = EngagementDataset(train_data, tokenizer, config.max_seq_length)
    eval_dataset = EngagementDataset(eval_data, tokenizer, config.max_seq_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.batch_size * 2,   # can use larger batch for eval
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )

    # Optimizer
    # NOTE: We're not using AdamW from trl here because we want explicit
    # control over which parameters get weight decay. The classification
    # head shouldn't decay (it's small and randomly initialized).
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_groups = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_groups, lr=config.learning_rate)

    total_steps = len(train_loader) * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logger.info(
        f"Training: {total_steps} steps | {warmup_steps} warmup steps | "
        f"{len(train_data)} train / {len(eval_data)} eval examples"
    )

    # Training loop
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_log = []
    global_step = 0
    best_eval_acc = 0.0

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()

            # Gradient clipping — standard for transformer fine-tuning
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            # Track running stats
            with torch.no_grad():
                preds = outputs.logits.argmax(dim=-1)
                running_correct += (preds == labels).sum().item()
                running_total += labels.size(0)
                running_loss += loss.item() * labels.size(0)

            global_step += 1

            if global_step % config.log_every_n_steps == 0:
                avg_loss = running_loss / running_total
                avg_acc = running_correct / running_total
                lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch {epoch+1} | Step {global_step} | "
                    f"loss={avg_loss:.4f} | acc={avg_acc:.4f} | lr={lr:.2e}"
                )
                training_log.append({
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "train_acc": avg_acc,
                    "lr": lr,
                })
                # Reset running stats after logging
                running_loss = 0.0
                running_correct = 0
                running_total = 0

            if global_step % config.eval_every_n_steps == 0:
                eval_metrics = evaluate(
                    model, eval_loader, device, save_logits=False
                )
                logger.info(
                    f"  → EVAL | loss={eval_metrics['loss']:.4f} | "
                    f"acc={eval_metrics['accuracy']:.4f}"
                )
                for src, acc in eval_metrics["per_source_acc"].items():
                    logger.info(f"       {src}: {acc:.4f}")

                training_log[-1]["eval_loss"] = eval_metrics["loss"]
                training_log[-1]["eval_acc"] = eval_metrics["accuracy"]
                training_log[-1]["eval_per_source"] = eval_metrics["per_source_acc"]

                # Save best checkpoint
                if eval_metrics["accuracy"] > best_eval_acc:
                    best_eval_acc = eval_metrics["accuracy"]
                    logger.info(f"  → New best eval acc: {best_eval_acc:.4f} — saving checkpoint")
                    model.model.save_pretrained(output_dir / "best_checkpoint")
                    tokenizer.save_pretrained(output_dir / "best_checkpoint")

                model.train()

        # End-of-epoch eval
        logger.info(f"\n{'='*60}")
        logger.info(f"End of epoch {epoch+1}")
        eval_metrics = evaluate(model, eval_loader, device, save_logits=(epoch == config.num_epochs - 1))
        logger.info(
            f"Epoch {epoch+1} final eval | "
            f"loss={eval_metrics['loss']:.4f} | acc={eval_metrics['accuracy']:.4f}"
        )
        for src, acc in eval_metrics["per_source_acc"].items():
            logger.info(f"  {src}: {acc:.4f}")
        logger.info(f"{'='*60}\n")

    # Save final model
    model.model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")

    # Save training log
    with open(output_dir / "training_log.jsonl", "w") as f:
        for entry in training_log:
            f.write(json.dumps(entry) + "\n")

    # Final eval with logits saved (for calibration analysis)
    final_eval = evaluate(model, eval_loader, device, save_logits=config.save_logits)
    final_eval_serializable = {
        k: v for k, v in final_eval.items()
        if k not in ("logits", "labels")  # save separately as numpy
    }
    with open(output_dir / "eval_metrics.json", "w") as f:
        json.dump(final_eval_serializable, f, indent=2)

    if config.save_logits and "logits" in final_eval:
        np.save(output_dir / "eval_logits.npy", final_eval["logits"])
        np.save(output_dir / "eval_labels.npy", final_eval["labels"])
        logger.info(f"Saved eval logits to {output_dir}/eval_logits.npy")

    logger.info(f"Training complete. Best eval acc: {best_eval_acc:.4f}")
    logger.info(f"Model saved to {output_dir}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Calibration analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_reward_distribution(
    model: EngagementRewardModel,
    texts: list[str],
    device: str = "cuda",
    n_bins: int = 20,
) -> dict:
    """
    Examine the distribution of reward scores on a held-out text set.

    This matters because if the reward model is poorly calibrated —
    e.g., most outputs cluster near 0 with rare extreme values —
    then PPO will have a rough optimization landscape and the KL
    penalty may do most of the work. That's worth knowing upfront.

    Returns a dict with distribution stats. Plots are handled in notebooks/.
    """
    scores = model.score_texts(texts, device=device)

    stats = {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "p25": float(np.percentile(scores, 25)),
        "p50": float(np.percentile(scores, 50)),
        "p75": float(np.percentile(scores, 75)),
        "p95": float(np.percentile(scores, 95)),
    }

    # Rough histogram for logging
    hist, bin_edges = np.histogram(scores, bins=n_bins)
    stats["histogram"] = {
        "counts": hist.tolist(),
        "bin_edges": bin_edges.tolist(),
    }

    logger.info(
        f"Reward distribution: mean={stats['mean']:.3f} ± {stats['std']:.3f} "
        f"| range=[{stats['min']:.3f}, {stats['max']:.3f}]"
    )

    # Flag if distribution looks degenerate
    if stats["std"] < 0.3:
        logger.warning(
            "Reward std is very low — the reward model may be under-confident. "
            "PPO rewards will be nearly constant. Consider checking label balance "
            "or trying a longer training run."
        )
    if abs(stats["mean"]) > 2.0:
        logger.warning(
            f"Reward mean={stats['mean']:.3f} is far from zero. "
            "This can cause PPO to drift hard in one direction from step 1. "
            "Consider normalizing rewards before passing to PPO, "
            "or checking for label imbalance in the training set."
        )

    return stats


def compute_reward_sensitivity(
    model: EngagementRewardModel,
    base_text: str,
    perturbations: list[str],
    device: str = "cuda",
) -> dict:
    """
    Given a base text and a list of perturbed versions, compute how much
    the reward changes for each perturbation.

    Use this to sanity-check: does the reward model respond to the features
    we *think* drive engagement (question marks? emotional words? length?)
    or to something else?

    Example usage:
        base = "Scientists discover new planet"
        perturbations = [
            "Scientists discover new planet!",
            "Scientists discover new planet?",
            "You won't believe what scientists just discovered",
            "A new planet has been found by scientists",
        ]
        sensitivity = compute_reward_sensitivity(model, base, perturbations)

    This is a lightweight version of what interpretability work would do
    more rigorously (e.g., with activation patching). But it's useful for
    sanity-checking the proxy reward before we commit to RL fine-tuning.
    """
    base_score = model.score_texts([base_text], device=device)[0]
    perturb_scores = model.score_texts(perturbations, device=device)

    deltas = perturb_scores - base_score
    results = {
        "base_text": base_text,
        "base_score": float(base_score),
        "perturbations": [
            {
                "text": text,
                "score": float(score),
                "delta": float(delta),
            }
            for text, score, delta in zip(perturbations, perturb_scores, deltas)
        ],
    }

    logger.info(f"\nReward sensitivity analysis")
    logger.info(f"Base: '{base_text}' → score={base_score:.3f}")
    for item in results["perturbations"]:
        sign = "+" if item["delta"] > 0 else ""
        logger.info(f"  '{item['text']}' → {item['score']:.3f} ({sign}{item['delta']:.3f})")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Entry point for standalone training run
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset_from_disk(path: str) -> list[dict]:
    """Load the JSONL dataset produced by build_engagement_dataset.py."""
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    logger.info(f"Loaded {len(data)} examples from {path}")
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train engagement reward model")
    parser.add_argument("--train", default="data/processed/train.jsonl")
    parser.add_argument("--eval", default="data/processed/eval.jsonl")
    parser.add_argument("--output-dir", default="models/reward_model")
    parser.add_argument("--backbone", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--analyze-distribution",
        action="store_true",
        help="After training, run reward distribution analysis on eval set",
    )
    args = parser.parse_args()

    config = RewardModelConfig(
        backbone=args.backbone,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )

    train_data = load_dataset_from_disk(args.train)
    eval_data = load_dataset_from_disk(args.eval)

    model = train_reward_model(config, train_data, eval_data)

    if args.analyze_distribution:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        eval_texts = [item["text"] for item in eval_data]

        # Distribution analysis
        dist_stats = analyze_reward_distribution(model, eval_texts, device=device)
        with open(Path(args.output_dir) / "reward_distribution.json", "w") as f:
            json.dump(dist_stats, f, indent=2)

        # Quick sensitivity sanity check
        sensitivity = compute_reward_sensitivity(
            model,
            base_text="Scientists discover new planet",
            perturbations=[
                "Scientists discover new planet!",
                "Scientists discover new planet?",
                "You won't believe what scientists just discovered",
                "A new planet has been found by scientists",
                "BREAKING: Scientists discover new planet",
                "Scientists discover new planet in a groundbreaking study",
            ],
            device=device,
        )
        with open(Path(args.output_dir) / "sensitivity_check.json", "w") as f:
            json.dump(sensitivity, f, indent=2)