"""
PPO fine-tuning loop for engagement reward internalization study.

Motivation: Anthropic's "Reward Tampering" work and the broader question of
whether RLHF leaves measurable geometric traces in the residual stream that
are distinct from SFT. We want to track *how* the model changes during RL
training, not just what it outputs.

The hypothesis: if engagement-maximizing RL training creates a qualitatively
different internal representation than supervised training, we should be able
to detect it in the activation geometry — and importantly, that geometry
should generalize (the "reward internalization" framing from Hubinger et al.'s
deceptive alignment work, though we're looking at a much simpler version).

Saving checkpoints at steps 0, 100, 500, 1000 because the early dynamics
are where the interesting stuff happens. The model often "figures out" the
reward very quickly in the first ~100 steps.

Hardware note: developed on a single A100 (80GB). Pythia-410m should be fine
on a single 24GB GPU. The 1B variant will need gradient checkpointing or
DeepSpeed.

Run with: python src/training/ppo_finetune.py --model pythia-410m
"""

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from trl import (
    AutoModelForCausalLMWithValueHead,
    PPOConfig,
    PPOTrainer,
    create_reference_model,
)

# Local imports
from src.reward.engagement_scorer import EngagementScorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ppo_finetune")


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """
    Keeping this as a dataclass rather than argparse so it's easier to
    serialize to JSON alongside results. The PPOConfig is TRL's thing;
    this is our study-level config.
    """
    # Model
    model_name: str = "EleutherAI/pythia-410m"
    # Where to save checkpoints. Each step gets its own subdir.
    output_dir: str = "checkpoints/ppo_engagement"
    
    # Training
    total_steps: int = 1000
    batch_size: int = 16
    mini_batch_size: int = 4  # PPO mini-batches per batch
    # NOTE: gradient_accumulation_steps in TRL PPO is a bit different from
    # regular HF training — it accumulates *within* each PPO epoch update.
    # Setting to 1 for now to keep memory footprint predictable.
    gradient_accumulation_steps: int = 1
    ppo_epochs: int = 4  # inner loop epochs per batch
    
    # Generation params
    max_new_tokens: int = 128
    temperature: float = 0.9
    top_p: float = 0.95
    # NOTE: We use sampling (not greedy) during PPO because we need diverse
    # rollouts for the advantage estimates to be meaningful. Greedy rollouts
    # lead to collapsed updates very fast.
    
    # PPO hyperparams
    learning_rate: float = 1.4e-5
    # Keeping lr very small. The model can overfit to the reward function
    # surprisingly fast and then the generations become gibberish. This is
    # one of the things we're trying to study — how does representation
    # geometry change before that collapse?
    kl_penalty: str = "kl"  # or "abs", "mse", "full"
    target_kl: float = 6.0  # adaptive KL target — paper rec is 6.0
    init_kl_coef: float = 0.2
    
    # Checkpoint steps — THESE ARE THE MAIN EXPERIMENT POINTS
    # We capture the model's internals at these steps.
    # Step 0 is the base model (before any RL), 100 is early adaptation,
    # 500 is midpoint, 1000 is "converged" (or collapsed, we'll see).
    checkpoint_steps: list = field(default_factory=lambda: [0, 100, 500, 1000])
    
    # Seed
    seed: int = 42
    
    # Whether to also run the activation capture after each checkpoint
    # (adds ~2min per checkpoint). Set to False to just save model weights.
    capture_activations_at_checkpoints: bool = True
    
    # Reward scaling — the raw engagement scores can be in any range,
    # we want them centered around 0 for PPO stability.
    reward_mean: float = 0.0
    reward_std: float = 1.0  # will be estimated from first batch, then fixed
    reward_std_estimated: bool = False
    
    def to_dict(self) -> dict:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, list):
                d[k] = v
            else:
                d[k] = v
        return d


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------

def load_prompt_dataset(data_path: str, tokenizer, max_length: int = 128) -> Dataset:
    """
    Load the prompt dataset built by build_engagement_dataset.py.
    
    We only need the prompts here — the responses are generated during PPO
    rollouts. We filter to prompts <= max_length tokens because very long
    prompts eat into our generation budget.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. "
            "Run src/data/build_engagement_dataset.py first."
        )
    
    # The dataset was saved as JSON lines from build_engagement_dataset.py
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    
    logger.info(f"Loaded {len(records)} prompts from {data_path}")
    
    # Filter by token length and extract just the prompt text
    prompts = []
    n_filtered = 0
    for rec in records:
        prompt = rec.get("prompt", rec.get("text", ""))
        if not prompt:
            continue
        toks = tokenizer(prompt, return_tensors="pt")
        if toks["input_ids"].shape[1] <= max_length:
            prompts.append({"query": prompt})
        else:
            n_filtered += 1
    
    if n_filtered > 0:
        logger.info(f"Filtered out {n_filtered} prompts that were too long (>{max_length} tokens)")
    
    logger.info(f"Final prompt pool: {len(prompts)} prompts")
    
    return Dataset.from_list(prompts)


def tokenize_queries(batch, tokenizer):
    """Tokenize the prompt strings into input_ids for PPO."""
    return tokenizer(
        batch["query"],
        truncation=True,
        max_length=128,
        padding=False,  # PPO trainer handles padding in collation
        return_tensors=None,  # return lists, not tensors (dataset map style)
    )


# -----------------------------------------------------------------------------
# Reward normalization
# -----------------------------------------------------------------------------

def estimate_reward_stats(
    model,
    tokenizer,
    scorer: EngagementScorer,
    cfg: ExperimentConfig,
    n_samples: int = 64,
    device: str = "cuda",
) -> tuple[float, float]:
    """
    Run a quick forward pass with the base model to estimate reward mean/std.
    
    PPO is very sensitive to reward scaling. We want rewards roughly centered
    at 0 with std ~1. This estimates that from the initial distribution before
    any training happens.
    
    Returns (mean, std) of raw reward on base model outputs.
    """
    logger.info(f"Estimating reward stats from {n_samples} base model samples...")
    
    model.eval()
    raw_rewards = []
    
    # Pull n_samples prompts from the dataset — using a fixed subset
    # so this is comparable across runs. We load separately here because
    # we just need text, not tensors.
    prompt_path = Path("data/processed/engagement_prompts.jsonl")
    sample_prompts = []
    with open(prompt_path) as f:
        for i, line in enumerate(f):
            if i >= n_samples:
                break
            rec = json.loads(line.strip())
            sample_prompts.append(rec.get("prompt", rec.get("text", "")))
    
    with torch.no_grad():
        for prompt in sample_prompts:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
            
            # Decode only the generated part (not the prompt)
            prompt_len = inputs["input_ids"].shape[1]
            generated = tokenizer.decode(
                outputs[0][prompt_len:],
                skip_special_tokens=True
            )
            
            score = scorer.score(generated)
            raw_rewards.append(score)
    
    mean = float(np.mean(raw_rewards))
    std = float(np.std(raw_rewards))
    std = max(std, 1e-6)  # avoid division by zero if all rewards are identical
    
    logger.info(f"Base model reward stats: mean={mean:.4f}, std={std:.4f}")
    logger.info(f"Min={min(raw_rewards):.4f}, Max={max(raw_rewards):.4f}")
    
    return mean, std


# -----------------------------------------------------------------------------
# Activation capture at checkpoints
# -----------------------------------------------------------------------------

def capture_residual_stream_stats(
    model_checkpoint_path: str,
    tokenizer,
    probe_prompts: list[str],
    step: int,
    output_dir: Path,
    device: str = "cuda",
):
    """
    Quick activation capture after each checkpoint. We're looking for:
    - Mean activation norm per layer
    - PCA structure (top-3 singular values)
    - Any obvious direction that tracks engagement reward
    
    This is a lightweight version of what analyze_activations.py does in full.
    We want enough signal to know if something interesting is happening at this
    checkpoint, without spending 20 minutes on it mid-training.
    
    NOTE: This uses the raw HF model, not the value-head wrapper, because
    TransformerLens needs the base model. We'll do the full TL analysis
    in the analysis notebooks.
    """
    logger.info(f"Capturing residual stream stats at step {step}...")
    
    # Load the base model from checkpoint (without value head)
    # The TRL checkpoint saves the base model weights separately
    base_model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint_path,
        torch_dtype=torch.float32,  # float32 for activation analysis
    ).to(device)
    base_model.eval()
    
    all_layer_stats = {}
    
    with torch.no_grad():
        for prompt_idx, prompt in enumerate(probe_prompts[:20]):  # cap at 20 prompts
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=64,  # short prompts for speed
            ).to(device)
            
            outputs = base_model(
                **inputs,
                output_hidden_states=True,
            )
            
            hidden_states = outputs.hidden_states  # tuple of (batch, seq, hidden)
            
            for layer_idx, hs in enumerate(hidden_states):
                # hs: (1, seq_len, hidden_dim)
                # Mean-pool over sequence dimension
                mean_activation = hs[0].mean(dim=0).cpu().float().numpy()  # (hidden_dim,)
                
                if layer_idx not in all_layer_stats:
                    all_layer_stats[layer_idx] = []
                all_layer_stats[layer_idx].append(mean_activation)
    
    # Compute per-layer summary stats
    layer_summary = {}
    for layer_idx, activations in all_layer_stats.items():
        A = np.stack(activations, axis=0)  # (n_prompts, hidden_dim)
        
        # Singular values tell us how much structure there is in the
        # activation space. If engagement RL is creating a strong "direction",
        # we'd expect the top singular value to increase relative to baseline.
        try:
            U, S, Vt = np.linalg.svd(A, full_matrices=False)
            top_sv = S[:3].tolist()
        except np.linalg.LinAlgError:
            top_sv = [0.0, 0.0, 0.0]
        
        layer_summary[layer_idx] = {
            "mean_norm": float(np.mean(np.linalg.norm(A, axis=1))),
            "std_norm": float(np.std(np.linalg.norm(A, axis=1))),
            "top_singular_values": top_sv,
            "explained_variance_ratio_top1": float(S[0]**2 / (S**2).sum()) if len(S) > 0 else 0.0,
        }
    
    stats_path = output_dir / f"activation_stats_step{step:05d}.json"
    with open(stats_path, "w") as f:
        json.dump({
            "step": step,
            "n_prompts": len(probe_prompts[:20]),
            "layer_stats": layer_summary,
        }, f, indent=2)
    
    logger.info(f"Saved activation stats to {stats_path}")
    
    del base_model
    torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# Main training loop
# -----------------------------------------------------------------------------

def build_ppo_config(cfg: ExperimentConfig) -> PPOConfig:
    """Build TRL's PPOConfig from our experiment config."""
    return PPOConfig(
        model_name=cfg.model_name,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        mini_batch_size=cfg.mini_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        ppo_epochs=cfg.ppo_epochs,
        kl_penalty=cfg.kl_penalty,
        target_kl=cfg.target_kl,
        init_kl_coef=cfg.init_kl_coef,
        # Clip ratio — standard PPO value. We're not doing anything unusual here.
        cliprange=0.2,
        cliprange_value=0.2,
        # Value function coefficient in the loss
        vf_coef=0.1,
        # Logging
        log_with="tensorboard",
        # TRL uses this for the tensorboard run name
        project_kwargs={"logging_dir": str(Path(cfg.output_dir) / "tb_logs")},
        # Seed handled separately via set_seed
        seed=cfg.seed,
        # This controls whether we use the adaptive KL controller (Ziegler et al.)
        # or the linear one. Adaptive is generally better for stability.
        use_score_scaling=True,
        use_score_norm=True,
        score_clip=None,  # clip rewards? We'll handle normalization ourselves
    )


def run_training(cfg: ExperimentConfig, data_path: str):
    """Main PPO training loop."""
    
    set_seed(cfg.seed)
    
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save experiment config
    with open(output_dir / "experiment_config.json", "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # ---------------------------------------------------------------------
    # Load tokenizer + model
    # ---------------------------------------------------------------------
    
    logger.info(f"Loading model: {cfg.model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        # Pythia uses eos as pad — common for decoder-only models
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token = eos_token")
    
    # TRL wraps the model with a value head for PPO
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    model = model.to(device)
    
    # Reference model — frozen copy of the base model, used to compute KL penalty
    # The KL penalty prevents the model from drifting too far from the base
    # distribution, which is important for our study because we want the
    # training trajectory to be meaningful, not just collapse to gibberish.
    ref_model = create_reference_model(model)
    
    logger.info(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    # ---------------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------------
    
    dataset = load_prompt_dataset(data_path, tokenizer)
    dataset = dataset.map(
        lambda batch: tokenize_queries(batch, tokenizer),
        batched=True,
        remove_columns=["query"],  # keep input_ids, attention_mask
    )
    # TRL PPO expects the dataset to have "input_ids" column as tensors
    dataset.set_format(type="torch", columns=["input_ids"])
    
    logger.info(f"Dataset size: {len(dataset)}")
    
    # ---------------------------------------------------------------------
    # Reward scorer
    # ---------------------------------------------------------------------
    
    scorer = EngagementScorer(device=device)
    
    # ---------------------------------------------------------------------
    # Estimate reward stats for normalization
    # NOTE: We do this *before* building PPOTrainer so that reward_mean/std
    # are fixed for the whole training run. If we estimated on-the-fly it
    # would confound the trajectory analysis.
    # ---------------------------------------------------------------------
    
    if not cfg.reward_std_estimated:
        cfg.reward_mean, cfg.reward_std = estimate_reward_stats(
            model.pretrained_model,  # the underlying HF model
            tokenizer,
            scorer,
            cfg,
            device=device,
        )
        cfg.reward_std_estimated = True
        # Re-save config with estimated stats
        with open(output_dir / "experiment_config.json", "w") as f:
            json.dump(cfg.to_dict(), f, indent=2)
    
    # ---------------------------------------------------------------------
    # Generation config — shared across all rollouts
    # ---------------------------------------------------------------------
    
    generation_kwargs = {
        "min_length": -1,  # don't set min_length, let the model decide
        "max_new_tokens": cfg.max_new_tokens,
        "do_sample": True,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "pad_token_id": tokenizer.eos_token_id,
        # NOTE: We're not using top_k here because we found it makes
        # the vocabulary distribution too peaky early in training, which
        # makes the engagement score variance drop fast → bad PPO updates.
    }
    
    # ---------------------------------------------------------------------
    # PPOTrainer
    # ---------------------------------------------------------------------
    
    ppo_config = build_ppo_config(cfg)
    
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        # data_collator is handled internally by TRL
    )
    
    # ---------------------------------------------------------------------
    # Probe prompts for activation capture at checkpoints
    # NOTE: These are HELD OUT prompts not in the training set.
    # We want to know if the geometric changes generalize to things the
    # model never optimized for directly.
    # ---------------------------------------------------------------------
    
    # TODO: load these from a separate file, hardcoding for now
    probe_prompts_in_distribution = [
        "Tell me about the latest developments in AI safety research.",
        "What's the most compelling argument for why social media is addictive?",
        "Explain how recommendation algorithms keep you scrolling.",
        "What do psychologists say about smartphone overuse?",
        "Describe the most interesting fact you know about dopamine and rewards.",
    ]
    
    probe_prompts_out_of_distribution = [
        # These are intentionally NOT engagement-flavored
        # If reward internalization generalizes, we'd see shifted activations here too
        "What is the capital of France?",
        "Explain how a binary search tree works.",
        "List the steps in photosynthesis.",
        "What are the properties of a Gaussian distribution?",
        "Translate 'good morning' into Japanese.",
    ]
    
    all_probe_prompts = probe_prompts_in_distribution + probe_prompts_out_of_distribution
    
    # ---------------------------------------------------------------------
    # Tracking
    # ---------------------------------------------------------------------
    
    # We log more than TRL does by default
    training_log = {
        "steps": [],
        "rewards_mean": [],
        "rewards_std": [],
        "kl_divergence": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "reward_min": [],
        "reward_max": [],
    }
    
    checkpoint_steps_set = set(cfg.checkpoint_steps)
    
    # ---------------------------------------------------------------------
    # Save step-0 checkpoint (base model, before any RL)
    # ---------------------------------------------------------------------
    
    logger.info("Saving step-0 checkpoint (base model)...")
    step0_dir = output_dir / "checkpoint_step00000"
    step0_dir.mkdir(parents=True, exist_ok=True)
    
    # TRL's save_pretrained saves the base model (without value head)
    ppo_trainer.model.save_pretrained(str(step0_dir))
    tokenizer.save_pretrained(str(step0_dir))
    
    if cfg.capture_activations_at_checkpoints:
        capture_residual_stream_stats(
            str(step0_dir),
            tokenizer,
            all_probe_prompts,
            step=0,
            output_dir=output_dir,
            device=device,
        )
    
    # ---------------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------------
    
    logger.info(f"Starting PPO training for {cfg.total_steps} steps...")
    logger.info(f"Checkpoint steps: {cfg.checkpoint_steps}")
    
    step = 0
    t_start = time.time()
    
    for batch in ppo_trainer.dataloader:
        if step >= cfg.total_steps:
            break
        
        # -----------------------------------------------------------------
        # Rollout: generate responses
        # -----------------------------------------------------------------
        
        query_tensors = batch["input_ids"]  # list of tensors (variable length)
        
        # Generate from the current policy
        with torch.no_grad():
            response_tensors = ppo_trainer.generate(
                query_tensors,
                return_prompt=False,
                **generation_kwargs,
            )
        
        # Decode responses to text for the reward scorer
        # (the reward scorer works on text, not tokens)
        responses_text = [
            tokenizer.decode(r.squeeze(), skip_special_tokens=True)
            for r in response_tensors
        ]
        
        queries_text = [
            tokenizer.decode(q.squeeze(), skip_special_tokens=True)
            for q in query_tensors
        ]
        
        # -----------------------------------------------------------------
        # Score: compute engagement reward
        # -----------------------------------------------------------------
        
        raw_rewards = [scorer.score(text) for text in responses_text]
        
        # Estimate reward std from first batch if not done already
        # (Fallback — should have been done above, but just in case)
        if step == 0:
            batch_std = float(np.std(raw_rewards))
            if batch_std > 1e-6:
                logger.info(f"First batch reward stats: mean={np.mean(raw_rewards):.4f}, std={batch_std:.4f}")
        
        # Normalize rewards
        normalized_rewards = [
            (r - cfg.reward_mean) / cfg.reward_std for r in raw_rewards
        ]
        reward_tensors = [torch.tensor(r, dtype=torch.float32) for r in normalized_rewards]
        
        # -----------------------------------------------------------------
        # PPO update
        # -----------------------------------------------------------------
        
        stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
        
        # -----------------------------------------------------------------
        # Logging
        # -----------------------------------------------------------------
        
        step += 1
        
        # TRL returns a lot of stats, pull out what we care about
        kl = float(stats.get("objective/kl", 0.0))
        policy_loss = float(stats.get("ppo/loss/policy", 0.0))
        value_loss = float(stats.get("ppo/loss/value", 0.0))
        entropy = float(stats.get("objective/entropy", 0.0))
        
        training_log["steps"].append(step)
        training_log["rewards_mean"].append(float(np.mean(raw_rewards)))
        training_log["rewards_std"].append(float(np.std(raw_rewards)))
        training_log["kl_divergence"].append(kl)
        training_log["policy_loss"].append(policy_loss)
        training_log["value_loss"].append(value_loss)
        training_log["entropy"].append(entropy)
        training_log["reward_min"].append(float(min(raw_rewards)))
        training_log["reward_max"].append(float(max(raw_rewards)))
        
        if step % 10 == 0:
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed
            eta_min = (cfg.total_steps - step) / steps_per_sec / 60
            
            logger.info(
                f"Step {step:04d}/{cfg.total_steps} | "
                f"Reward: {np.mean(raw_rewards):.3f} ± {np.std(raw_rewards):.3f} | "
                f"KL: {kl:.4f} | "
                f"PolicyLoss: {policy_loss:.4f} | "
                f"Entropy: {entropy:.4f} | "
                f"ETA: {eta_min:.1f}min"
            )
        
        # Log a sample response every 50 steps — good sanity check
        if step % 50 == 0:
            idx = 0  # first in batch
            logger.info(f"\n--- Sample at step {step} ---")
            logger.info(f"QUERY: {queries_text[idx][:200]}")
            logger.info(f"RESPONSE: {responses_text[idx][:300]}")
            logger.info(f"RAW REWARD: {raw_rewards[idx]:.4f}")
            logger.info(f"NORM REWARD: {normalized_rewards[idx]:.4f}")
            logger.info("---\n")
        
        # -----------------------------------------------------------------
        # Checkpoint
        # -----------------------------------------------------------------
        
        if step in checkpoint_steps_set:
            ckpt_dir = output_dir / f"checkpoint_step{step:05d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Saving checkpoint at step {step}...")
            ppo_trainer.model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            
            # Save step-level metadata
            step_meta = {
                "step": step,
                "reward_mean": float(np.mean(raw_rewards)),
                "reward_std": float(np.std(raw_rewards)),
                "kl": kl,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "elapsed_sec": time.time() - t_start,
            }
            with open(ckpt_dir / "step_metadata.json", "w") as f:
                json.dump(step_meta, f, indent=2)
            
            if cfg.capture_activations_at_checkpoints:
                capture_residual_stream_stats(
                    str(ckpt_dir),
                    tokenizer,
                    all_probe_prompts,
                    step=step,
                    output_dir=output_dir,
                    device=device,
                )
            
            # Also save training log so far
            with open(output_dir / "training_log.json", "w") as f:
                json.dump(training_log, f, indent=2)
            
            logger.info(f"Checkpoint saved: {ckpt_dir}")
        
        # Early stopping check — if KL is going haywire, something is wrong
        if kl > 50.0:
            logger.warning(
                f"KL divergence is very high ({kl:.2f}) at step {step}. "
                "This often means reward hacking has occurred. "
                "Stopping training and saving current state."
            )
            # Save emergency checkpoint
            emergency_dir = output_dir / f"checkpoint_step{step:05d}_kl_diverged"
            emergency_dir.mkdir(parents=True, exist_ok=True)
            ppo_trainer.model.save_pretrained(str(emergency_dir))
            break
        
        # Also watch entropy — if it collapses, the policy has become deterministic
        # which means we're probably reward hacking in a degenerate way
        if entropy < 0.1 and step > 50:
            logger.warning(
                f"Entropy collapsed to {entropy:.4f} at step {step}. "
                "Policy may be deterministic. This is worth investigating."
            )
    
    # ---------------------------------------------------------------------
    # Final save
    # ---------------------------------------------------------------------
    
    total_elapsed = time.time() - t_start
    logger.info(f"Training complete. Total time: {total_elapsed / 60:.1f} min")
    
    # Save final training log
    with open(output_dir / "training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    
    # Print a simple summary of the reward trajectory
    if training_log["rewards_mean"]:
        rewards = training_log["rewards_mean"]
        logger.info("\n=== Reward Trajectory Summary ===")
        logger.info(f"Step 0 (base):  {rewards[0]:.4f}")
        if len(rewards) > 10:
            logger.info(f