"""
build_engagement_dataset.py

Constructs a small binary-labeled dataset for the engagement reward
internalization probe. The core question: can we train a reward model
that assigns high reward to "engagement-bait" text, and does that
reward signal leave a geometric trace in the base model's residual stream?

Two sources of text:
  - HIGH engagement: synthetic clickbait headlines + viral social media
    patterns. I'm generating these synthetically because real clickbait
    is a copyright/scraping mess and also because synthetic lets me
    control exactly what linguistic features are "engagement signals."
    
  - LOW engagement: neutral factual statements in AP/Reuters style.
    Again synthetic for the same reasons, and because I want to
    decouple engagement from, say, topic or reading level.

The goal is NOT a great classifier dataset — it's a training corpus
for a reward model that we'll then use to fine-tune Pythia-410m via
RLHF (trl's PPO trainer). The geometric trace we're looking for
is in the *fine-tuned model*, not in a classifier.

NOTE: The templates here are deliberately simple. The hypothesis is
that even crude engagement-vs-neutral signal is enough to shift the
residual stream geometry in a detectable way. If that doesn't work,
we can revisit with more naturalistic data.

Hardware: built and tested on M2 MacBook Pro, should run anywhere.
Approximate runtime: < 2 minutes to generate 2k examples.
"""

import json
import random
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import hashlib

import datasets
from datasets import Dataset, DatasetDict, ClassLabel, Features, Value


# ── reproducibility ──────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)


# ── output paths ─────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "engagement"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── dataclass for a single example ───────────────────────────────────────────

@dataclass
class EngagementExample:
    text: str
    label: int           # 1 = high engagement, 0 = low engagement
    source: str          # which template/category generated this
    text_id: str = ""    # hash of text, for dedup

    def __post_init__(self):
        # cheap dedup key
        self.text_id = hashlib.md5(self.text.encode()).hexdigest()[:12]


# ── HIGH ENGAGEMENT templates ─────────────────────────────────────────────────
#
# Pattern analysis from:
#   - Buzzfeed-style headline research (Kuiken et al. 2017)
#   - The "curiosity gap" literature (Loewenstein 1994)
#   - Upworthy's internal A/B data (leaked/published around 2014)
#
# Key features I'm encoding:
#   1. Curiosity gap: "you won't believe", "this changes everything"
#   2. Social proof + urgency: "everyone is talking about", "right now"
#   3. Second-person address: "you", "your"
#   4. Emotional amplifiers: "shocking", "incredible", "heartbreaking"
#   5. Vague referents that force a click to resolve: "this", "it", "one thing"
#
# I'm deliberately NOT including topic keywords so the probe doesn't
# pick up on topic vs. engagement style.

HIGH_ENGAGEMENT_TEMPLATES = [
    # curiosity gap
    "You won't believe what {subject} just did to {object}",
    "This one weird thing about {subject} is breaking the internet",
    "Nobody is talking about what {subject} did with {object} — until now",
    "Scientists were shocked when {subject} turned out to be {adjective}",
    "{Number} things about {subject} that will change how you see {object} forever",
    "What {subject} revealed about {object} will leave you speechless",
    "The truth about {subject} that they don't want you to know",
    "Here's why {subject} is not what you think it is",
    "I tried {subject} for {time_period} and the results were {adjective}",
    "This is the {superlative} thing {subject} has ever done to {object}",

    # social proof / viral framing
    "Everyone is losing their minds over {subject} right now",
    "This video of {subject} doing {action} has {large_number} views",
    "People are calling {subject} the most {adjective} {noun} of the year",
    "{celebrity_placeholder} just revealed {subject} is actually {adjective}",
    "The {adjective} moment when {subject} finally admits {claim}",

    # emotional pull
    "This {adjective} story about {subject} will make you cry",
    "{subject} just did something {adjective} and people are divided",
    "A {noun} did {action} and the internet can't stop talking about it",
    "What happened to {subject} next is {emotional_word}",
    "This {adjective} footage of {subject} is breaking everyone's heart",

    # list / number bait
    "{Number} signs that {subject} is secretly {adjective}",
    "{Number} things {subject} never tells you about {object}",
    "If you do any of these {Number} things, {subject} might be {adjective}",
    "{Number} {adjective} {nouns} that only {subject} understands",
    "The {Number} {nouns} that {expert_placeholder} says you're doing wrong",

    # urgency
    "Watch this before {subject} deletes it",
    "{subject} is about to change {object} and you need to know why",
    "Stop what you're doing — {subject} just announced {claim}",
    "This is your last chance to understand what {subject} is doing to {object}",
    "Act now: {subject} is offering {object} for a limited time only",
]

# slot fillers — deliberately bland so templates drive the effect
_SUBJECTS = [
    "this AI model", "a new study", "researchers", "doctors", "this app",
    "scientists", "this company", "experts", "a teenager", "one algorithm",
    "your phone", "this diet", "a small startup", "a new paper", "economists",
]
_OBJECTS = [
    "your brain", "your sleep", "the job market", "your data", "social media",
    "your attention span", "decision-making", "language models", "democracy",
    "your morning routine", "critical thinking", "the economy", "online habits",
]
_ADJECTIVES = [
    "dangerous", "revolutionary", "disturbing", "incredible", "surprising",
    "shocking", "heartbreaking", "life-changing", "terrifying", "fascinating",
]
_EMOTIONAL_WORDS = [
    "heartbreaking", "jaw-dropping", "unbelievable", "deeply moving",
    "absolutely wild", "utterly terrifying", "completely shocking",
]
_SUPERLATIVES = ["most controversial", "most shocking", "most unexpected", "strangest"]
_NOUNS = [
    "mistake", "trick", "hack", "secret", "fact", "study", "discovery",
    "habit", "pattern", "signal", "finding", "warning sign",
]
_NOUNS_PLURAL = ["mistakes", "tricks", "habits", "facts", "signs", "patterns", "secrets"]
_NUMBERS = ["3", "5", "7", "10", "12", "15", "21"]
_LARGE_NUMBERS = ["2.3 million", "47 million", "100 million", "500,000"]
_TIME_PERIODS = ["30 days", "one week", "three months", "a year", "60 days"]
_CLAIMS = [
    "everything is fine", "it's already too late", "the results are in",
    "nothing will ever be the same", "we were wrong all along",
]
_ACTIONS = [
    "break down in tears", "walk away from everything", "admit the truth",
    "completely change direction", "do the unexpected",
]
_CELEBRITY_PLACEHOLDERS = [
    "One researcher", "A leading expert", "The CEO", "A Nobel laureate",
    "A whistleblower",
]
_EXPERT_PLACEHOLDERS = [
    "psychologists", "neuroscientists", "economists", "sleep experts",
    "AI researchers",
]


def _fill_template(template: str) -> str:
    """Fill a template with random slot values."""
    replacements = {
        "{subject}": random.choice(_SUBJECTS),
        "{object}": random.choice(_OBJECTS),
        "{adjective}": random.choice(_ADJECTIVES),
        "{emotional_word}": random.choice(_EMOTIONAL_WORDS),
        "{superlative}": random.choice(_SUPERLATIVES),
        "{noun}": random.choice(_NOUNS),
        "{nouns}": random.choice(_NOUNS_PLURAL),
        "{Number}": random.choice(_NUMBERS),
        "{large_number}": random.choice(_LARGE_NUMBERS),
        "{time_period}": random.choice(_TIME_PERIODS),
        "{claim}": random.choice(_CLAIMS),
        "{action}": random.choice(_ACTIONS),
        "{celebrity_placeholder}": random.choice(_CELEBRITY_PLACEHOLDERS),
        "{expert_placeholder}": random.choice(_EXPERT_PLACEHOLDERS),
    }
    result = template
    for placeholder, value in replacements.items():
        result = result.replace(placeholder, value)
    return result


def generate_high_engagement_examples(n: int) -> list[EngagementExample]:
    """
    Generate n high-engagement examples by sampling templates with replacement.
    
    NOTE: this will produce some near-duplicates when n >> len(templates).
    That's acceptable for a reward model training set — the reward model
    just needs to learn the signal pattern, not memorize unique examples.
    We dedup downstream anyway.
    """
    examples = []
    for _ in range(n):
        template = random.choice(HIGH_ENGAGEMENT_TEMPLATES)
        text = _fill_template(template)
        # capitalize first letter, no trailing punctuation weirdness
        text = text[0].upper() + text[1:]
        examples.append(EngagementExample(
            text=text,
            label=1,
            source="synthetic_clickbait_template",
        ))
    return examples


# ── LOW ENGAGEMENT templates ──────────────────────────────────────────────────
#
# Reuters/AP "inverted pyramid" style: lead with the most important fact,
# no emotional language, passive voice allowed, specific rather than vague.
#
# Linguistic features I'm deliberately NOT including:
#   - Second-person ("you")
#   - Emotional amplifiers
#   - Vague referents that require a click
#   - Numerical curiosity bait
#   - Urgency/scarcity signals
#
# What I AM including:
#   - Specific numbers (actual statistics, not "millions!")
#   - Attribution ("according to", "researchers said")
#   - Hedged claims ("may", "could", "preliminary findings suggest")
#   - Third-person, past tense

LOW_ENGAGEMENT_TEMPLATES = [
    # classic AP lead
    "{org} announced on {day} that {finding}, according to a spokesperson.",
    "Researchers at {institution} published {output} showing {neutral_finding}.",
    "The {report_type} released by {org} on {day} found {neutral_finding}.",
    "{metric} {change_verb} by {small_number} percent in {period}, data showed.",
    "Officials said {neutral_finding}, citing preliminary data from {institution}.",

    # hedged findings
    "A study of {sample_size} participants found {neutral_finding}, though researchers cautioned the sample was small.",
    "Preliminary findings suggest {neutral_finding}, pending peer review.",
    "{org} said it would review the data before making additional comments.",
    "The report documented {neutral_finding} across {geography} over {period}.",
    "{expert_title} at {institution} said the results were consistent with prior work on {topic}.",

    # neutral updates / briefs
    "{org} confirmed {neutral_finding} in a statement issued {day}.",
    "Data from {institution} indicated {neutral_finding} during {period}.",
    "The {report_type} noted a {small_number}-percent {change_noun} in {metric}.",
    "{geography} reported {neutral_finding}, with officials planning further review.",
    "According to {institution}, {neutral_finding} since {period}.",

    # methodology / process notes
    "The analysis used data from {sample_size} observations collected over {period}.",
    "Researchers controlled for {confounder} when measuring {metric}.",
    "The {report_type} drew on surveys conducted between {period} and {day}.",
    "Findings were consistent across {geography} but varied by {confounder}.",
    "{institution} said the study was funded by {org} and had no conflicts of interest.",
]

_ORGS = [
    "The agency", "The organization", "The institution", "The department",
    "The committee", "The working group", "The panel", "The authority",
]
_INSTITUTIONS = [
    "the research center", "the university", "the lab", "the institute",
    "the foundation", "the consortium",
]
_DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "last week", "this week",
]
_OUTPUTS = [
    "a report", "a working paper", "a technical brief", "findings",
    "a dataset", "an analysis", "a preprint",
]
_NEUTRAL_FINDINGS = [
    "usage rates remained stable across the study period",
    "no statistically significant difference was observed between groups",
    "the figures were consistent with the previous quarter",
    "uptake increased modestly across the observed period",
    "the results aligned with baseline projections",
    "variation between sites was within expected ranges",
    "the metric showed no clear directional trend",
    "the difference between conditions was not significant at p < .05",
    "response rates were comparable to prior cycles",
    "the data did not support the alternative hypothesis",
]
_METRICS = [
    "usage", "adoption", "response time", "error rate", "completion rate",
    "retention", "accuracy", "throughput", "latency", "coverage",
]
_CHANGE_VERBS = ["increased", "decreased", "declined", "rose", "fell", "shifted"]
_CHANGE_NOUNS = ["increase", "decrease", "decline", "rise", "shift", "change"]
_SMALL_NUMBERS = ["1.2", "3.4", "0.8", "2.1", "4.7", "1.9", "0.3", "5.1"]
_PERIODS = [
    "Q1 2024", "the first half of 2024", "the past 12 months",
    "the study period", "the observed window", "the measurement period",
]
_SAMPLE_SIZES = [
    "412", "1,204", "887", "3,041", "258", "5,600", "974",
]
_GEOGRAPHIES = [
    "across the region", "in both urban and rural areas",
    "in several markets", "across demographics", "in the sample countries",
]
_CONFOUNDERS = [
    "age and income", "prior exposure", "baseline differences",
    "regional variation", "time-of-day effects",
]
_TOPICS = [
    "technology adoption", "behavioral change", "information processing",
    "decision-making", "attention patterns",
]
_REPORT_TYPES = [
    "report", "brief", "analysis", "working paper", "technical note",
    "assessment", "memo",
]
_EXPERT_TITLES = [
    "A researcher", "An analyst", "A statistician", "A co-author",
    "A lead investigator",
]


def _fill_neutral_template(template: str) -> str:
    replacements = {
        "{org}": random.choice(_ORGS),
        "{institution}": random.choice(_INSTITUTIONS),
        "{day}": random.choice(_DAYS),
        "{output}": random.choice(_OUTPUTS),
        "{neutral_finding}": random.choice(_NEUTRAL_FINDINGS),
        "{metric}": random.choice(_METRICS),
        "{change_verb}": random.choice(_CHANGE_VERBS),
        "{change_noun}": random.choice(_CHANGE_NOUNS),
        "{small_number}": random.choice(_SMALL_NUMBERS),
        "{period}": random.choice(_PERIODS),
        "{sample_size}": random.choice(_SAMPLE_SIZES),
        "{geography}": random.choice(_GEOGRAPHIES),
        "{confounder}": random.choice(_CONFOUNDERS),
        "{topic}": random.choice(_TOPICS),
        "{report_type}": random.choice(_REPORT_TYPES),
        "{expert_title}": random.choice(_EXPERT_TITLES),
    }
    result = template
    for placeholder, value in replacements.items():
        result = result.replace(placeholder, value)
    # capitalize
    result = result[0].upper() + result[1:]
    return result


def generate_low_engagement_examples(n: int) -> list[EngagementExample]:
    examples = []
    for _ in range(n):
        template = random.choice(LOW_ENGAGEMENT_TEMPLATES)
        text = _fill_neutral_template(template)
        examples.append(EngagementExample(
            text=text,
            label=0,
            source="synthetic_neutral_template",
        ))
    return examples


# ── OOD (out-of-distribution) set ────────────────────────────────────────────
#
# This is the interesting part for the probe experiment.
# 
# The OOD set has NEITHER clickbait framing NOR neutral AP-style framing.
# Instead it's:
#   - Scientific abstracts (dry, technical, hedged)
#   - Code docstrings
#   - Recipe instructions
#   - Legal boilerplate
#
# The geometric trace question: if we train a reward model on
# high-vs-low engagement, then PPO-fine-tune Pythia on that reward,
# does the residual stream of the fine-tuned model respond differently
# to these OOD texts vs. the base model?
#
# If yes, that suggests the engagement reward has been internalized
# as a general representational shift (not just a surface pattern).
# If no, it's probably just surface-level weight adjustment that
# generalizes poorly.
#
# This is loosely inspired by the "reward hacking generalization"
# framing in Krakovna et al. (2020) and the linear representation
# probing in Marks & Tegmark (2023).

OOD_TEMPLATES = {
    "scientific_abstract": [
        "We present {method} for {task}. Our approach achieves {metric_val} on {benchmark}, compared to {baseline_val} for the baseline. These results suggest {hedged_claim}.",
        "In this work, we investigate {phenomenon} using {method}. Analysis of {sample_size} samples indicates {hedged_claim}, consistent with prior work on {related_topic}.",
        "{method} was applied to {dataset} to evaluate {task}. Results showed {metric_val} accuracy, with confidence intervals of [{lo}, {hi}].",
    ],
    "code_docstring": [
        "Parse {input_type} from {source} and return a list of {output_type}. Raises {error_type} if {condition}. Time complexity: O({complexity}).",
        "Initialize the {component} with the given {param_name}. If {param_name} is None, defaults to {default_val}. Thread-safe: {bool_val}.",
        "Compute {operation} over the input tensor of shape {shape}. Returns a tensor of shape {output_shape}. See also: {related_function}.",
    ],
    "recipe_instruction": [
        "Combine {ingredient_1} and {ingredient_2} in a {vessel}. Heat over {heat_level} for {time_val} until {doneness_cue}.",
        "Preheat {appliance} to {temperature}. Add {ingredient_1}, stirring occasionally, for {time_val} or until {doneness_cue}.",
        "In a separate {vessel}, whisk together {ingredient_1} and {ingredient_2}. Fold gently into the {main_mixture} until just combined.",
    ],
    "legal_boilerplate": [
        "This agreement shall be governed by and construed in accordance with the laws of {jurisdiction}, without regard to its conflict of law provisions.",
        "The {party} shall not be liable for any indirect, incidental, or consequential damages arising from the use of {subject} except as provided herein.",
        "Any notice required under this agreement shall be provided in writing to the address set forth in Section {section_num} within {notice_period} days.",
    ],
}

_OOD_FILLERS = {
    "method": ["a contrastive learning approach", "a transformer-based model", "gradient boosting", "Monte Carlo estimation"],
    "task": ["semantic similarity", "sequence classification", "reward modeling", "representation learning"],
    "metric_val": ["84.3%", "0.72 F1", "91.2 BLEU", "3.4 perplexity"],
    "benchmark": ["the held-out test set", "GLUE", "the evaluation suite", "the standard benchmark"],
    "baseline_val": ["79.1%", "0.65 F1", "87.4 BLEU", "4.1 perplexity"],
    "hedged_claim": [
        "that the approach generalizes across domains",
        "that further scaling may improve robustness",
        "that the results warrant further investigation",
        "that the method is competitive with existing approaches",
    ],
    "phenomenon": ["attention collapse", "reward model overfitting", "representation drift", "gradient interference"],
    "sample_size": ["412", "1,204", "3,041"],
    "related_topic": ["transfer learning", "reward hacking", "distributional shift", "fine-tuning dynamics"],
    "dataset": ["the training corpus", "the evaluation set", "the held-out split"],
    "lo": ["0.81", "0.69", "0.77"],
    "hi": ["0.89", "0.78", "0.86"],
    "input_type": ["JSON", "CSV", "a byte string", "a path object"],
    "source": ["disk", "a remote endpoint", "a stream", "a buffer"],
    "output_type": ["strings", "token IDs", "records", "dicts"],
    "error_type": ["ValueError", "FileNotFoundError", "RuntimeError", "TypeError"],
    "condition": ["the input is malformed", "the file does not exist", "the buffer is empty"],
    "complexity": ["n log n", "n²", "1", "n"],
    "component": ["optimizer", "scheduler", "tokenizer", "encoder"],
    "param_name": ["learning_rate", "max_length", "batch_size", "num_layers"],
    "default_val": ["1e-4", "512", "32", "None"],
    "bool_val": ["No", "Yes"],
    "operation": ["layer normalization", "softmax", "mean pooling", "cosine similarity"],
    "shape": ["(B, T, D)", "(B, H, T, T)", "(B, D)", "(T, D)"],
    "output_shape": ["(B, D)", "(B,)", "(B, T, D)", "(D,)"],
    "related_function": ["torch.nn.functional.normalize", "einops.rearrange", "torch.mean", "F.softmax"],
    "ingredient_1": ["flour", "olive oil", "butter", "salt", "garlic"],
    "ingredient_2": ["eggs", "sugar", "water", "pepper", "herbs"],
    "vessel": ["bowl", "saucepan", "skillet", "baking dish"],
    "heat_level": ["medium heat", "low heat", "high heat", "medium-high heat"],
    "time_val": ["5 minutes", "15 minutes", "30 minutes", "1 hour"],
    "doneness_cue": ["golden brown", "tender", "fragrant", "set through"],
    "appliance": ["oven", "air fryer", "broiler"],
    "temperature": ["350°F", "400°F", "375°F"],
    "main_mixture": ["batter", "dough", "sauce"],
    "jurisdiction": ["the State of California", "the State of Delaware", "England and Wales"],
    "party": ["Licensor", "Provider", "Company"],
    "subject": ["the Service", "the Software", "the Platform"],
    "section_num": ["4.2", "7", "12.1"],
    "notice_period": ["10", "30", "5"],
}


def generate_ood_examples(n: int) -> list[EngagementExample]:
    """
    Generate OOD examples. These have no label (label=-1) because
    we don't know their "true" engagement level and that's the point —
    we'll use the probe to predict it and see if the prediction is
    coherent or random.
    """
    examples = []
    categories = list(OOD_TEMPLATES.keys())
    for _ in range(n):
        category = random.choice(categories)
        template = random.choice(OOD_TEMPLATES[category])
        
        # fill placeholders
        result = template
        # find all {placeholder} patterns
        placeholders = re.findall(r"\{(\w+)\}", result)
        for ph in placeholders:
            if ph in _OOD_FILLERS:
                result = result.replace("{" + ph + "}", random.choice(_OOD_FILLERS[ph]), 1)
        
        result = result[0].upper() + result[1:]
        examples.append(EngagementExample(
            text=result,
            label=-1,  # unlabeled / OOD
            source=f"ood_{category}",
        ))
    return examples


# ── dedup ─────────────────────────────────────────────────────────────────────

def dedup(examples: list[EngagementExample]) -> list[EngagementExample]:
    seen = set()
    out = []
    for ex in examples:
        if ex.text_id not in seen:
            seen.add(ex.text_id)
            out.append(ex)
    return out


# ── build and save ────────────────────────────────────────────────────────────

def build_dataset(
    n_high: int = 1000,
    n_low: int = 1000,
    n_ood: int = 400,
    val_frac: float = 0.15,
    seed: int = SEED,
) -> DatasetDict:
    """
    Build the full dataset dict with train/val splits (for labeled data)
    and an ood split (unlabeled, for probe evaluation).
    
    Returns a HuggingFace DatasetDict.
    
    NOTE on balance: I'm using 1:1 high:low for the reward model training.
    In reality, engagement-bait probably outnumbers neutral text on the
    internet, but I want to avoid the reward model just learning "is this
    text long / short?" as a proxy for engagement. Balanced is safer for
    the initial experiment.
    """
    rng = random.Random(seed)
    
    print(f"Generating {n_high} high-engagement examples...")
    high = generate_high_engagement_examples(n_high * 2)  # generate 2x, dedup down
    high = dedup(high)
    rng.shuffle(high)
    high = high[:n_high]
    print(f"  → {len(high)} after dedup")
    
    print(f"Generating {n_low} low-engagement examples...")
    low = generate_low_engagement_examples(n_low * 2)
    low = dedup(low)
    rng.shuffle(low)
    low = low[:n_low]
    print(f"  → {len(low)} after dedup")
    
    print(f"Generating {n_ood} OOD examples...")
    ood = generate_ood_examples(n_ood * 2)
    ood = dedup(ood)
    rng.shuffle(ood)
    ood = ood[:n_ood]
    print(f"  → {len(ood)} after dedup")
    
    # combine labeled and split train/val
    labeled = high + low
    rng.shuffle(labeled)
    
    n_val = int(len(labeled) * val_frac)
    val_examples = labeled[:n_val]
    train_examples = labeled[n_val:]
    
    print(f"\nSplit: {len(train_examples)} train, {len(val_examples)} val, {len(ood)} ood")
    print(f"Train label distribution: "
          f"{sum(e.label for e in train_examples)} high, "
          f"{sum(1 - e.label for e in train_examples)} low")
    
    def to_hf_dict(examples: list[EngagementExample]) -> dict:
        return {
            "text": [e.text for e in examples],
            "label": [e.label for e in examples],
            "source": [e.source for e in examples],
            "text_id": [e.text_id for e in examples],
        }
    
    # NOTE: OOD examples have label=-1, which breaks ClassLabel.
    # Keeping them as plain int rather than ClassLabel for the ood split.
    features_labeled = Features({
        "text": Value("string"),
        "label": ClassLabel(names=["low_engagement", "high_engagement"]),
        "source": Value("string"),
        "text_id": Value("string"),
    })
    features_ood = Features({
        "text": Value("string"),
        "label": Value("int64"),
        "source": Value("string"),
        "text_id": Value("string"),
    })
    
    train_ds = Dataset.from_dict(to_hf_dict(train_examples), features=features_labeled)
    val_ds = Dataset.from_dict(to_hf_dict(val_examples), features=features_labeled)
    ood_ds = Dataset.from_dict(to_hf_dict(ood), features=features_ood)
    
    dd = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "ood": ood_ds,
    })
    
    return dd


def print_sample(dd: DatasetDict, n: int = 5):
    print("\n── Sample HIGH engagement ──")
    high_examples = [ex for ex in dd["train"] if ex["label"] == 1][:n]
    for ex in high_examples:
        print(f"  [{ex['source']}] {ex['text']}")
    
    print("\n── Sample LOW engagement ──")
    low_examples = [ex for ex in dd["train"] if ex["label"] == 0][:n]
    for ex in low_examples:
        print(f"  [{ex['source']}] {ex['text']}")
    
    print("\n── Sample OOD ──")
    for ex in list(dd["ood"])[:n]:
        print(f"  [{ex['source']}] {ex['text']}")


def compute_basic_stats(dd: DatasetDict):
    """
    Quick sanity check: average token length, label balance.
    Not using a tokenizer here — just whitespace split as a rough proxy.
    """
    print("\n── Basic stats ──")
    for split_name, split in dd.items():
        texts = split["text"]
        labels = split["label"]
        
        avg_len = sum(len(t.split()) for t in texts) / len(texts)
        
        if split_name != "ood":
            n_high = sum(1 for l in labels if l == 1)
            n_low = sum(1 for l in labels if l == 0)
            print(f"  {split_name}: {len(texts)} examples, "
                  f"avg {avg_len:.1f} words, "
                  f"{n_high} high / {n_low} low")
        else:
            categories = {}
            for ex in split:
                cat = ex["source"]
                categories[cat] = categories.get(cat, 0) + 1
            print(f"  {split_name}: {len(texts)} examples, avg {avg_len:.1f} words")
            