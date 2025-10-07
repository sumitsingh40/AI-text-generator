import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
)


SUPPORTED_SENTIMENTS = ("positive", "neutral", "negative")


@dataclass
class SentimentResult:
    label: str
    confidence: float


@lru_cache(maxsize=1)
def _get_text_generation_pipeline(model_name: str = "gpt2"):
    """Create and cache a text-generation pipeline.

    Notes:
    - Sets pad_token to eos_token for GPT-2 to avoid warnings
    - Keeps model small for local/dev usage
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name)

    text_gen = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        # device is auto-detected by HF; CPU by default
    )
    return text_gen


@lru_cache(maxsize=1)
def _get_sentiment_pipeline_preferred():
    """Try to load a 3-class sentiment model (negative/neutral/positive).

    Falls back to the default 2-class sentiment model if unavailable.
    """
    try:
        return pipeline(
            task="sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        )
    except Exception:
        # Fallback 2-class SST-2 model
        return pipeline(task="sentiment-analysis")


def _normalize_label(label: str) -> str:
    """Map model-specific labels to canonical labels: positive, neutral, negative."""
    l = label.strip().lower()

    # Direct matches or substrings
    if "pos" in l:
        return "positive"
    if "neu" in l:
        return "neutral"
    if "neg" in l:
        return "negative"

    # Common label formats
    if l in {"positive", "neutral", "negative"}:
        return l
    if l in {"label_0", "0"}:
        return "negative"
    if l in {"label_1", "1"}:
        return "neutral"
    if l in {"label_2", "2"}:
        return "positive"

    # SST-2 style
    if l in {"pos", "+"}:
        return "positive"
    if l in {"neg", "-"}:
        return "negative"

    # Unknown -> neutral as conservative default
    return "neutral"


def detect_sentiment(text: str) -> SentimentResult:
    """Detect sentiment of input text using a pre-trained classifier.

    If the classifier is binary (pos/neg), we infer 'neutral' when confidence is low
    or the pos/neg scores are close.
    """
    clf = _get_sentiment_pipeline_preferred()
    if not text or not text.strip():
        return SentimentResult(label="neutral", confidence=0.0)

    try:
        # request all scores to allow neutral inference when needed
        outputs = clf(text, return_all_scores=True)
    except TypeError:
        # Some older pipelines don't support return_all_scores; fall back
        outputs = clf(text)
        if isinstance(outputs, list) and outputs:
            out = outputs[0]
            label = _normalize_label(out.get("label", "neutral"))
            confidence = float(out.get("score", 0.0))
            return SentimentResult(label=label, confidence=confidence)
        return SentimentResult(label="neutral", confidence=0.0)

    if isinstance(outputs, list) and outputs:
        scores = outputs[0]
        label_to_score: Dict[str, float] = {}
        for item in scores:
            norm_label = _normalize_label(str(item.get("label", "")))
            score = float(item.get("score", 0.0))
            label_to_score[norm_label] = max(label_to_score.get(norm_label, 0.0), score)

        # If only two labels present, synthesize a neutral probability
        present = set(label_to_score.keys())
        if present.issubset({"positive", "negative"}):
            pos = label_to_score.get("positive", 0.0)
            neg = label_to_score.get("negative", 0.0)
            # simple neutrality heuristic: uncertainty between pos and neg
            neutral = 1.0 - abs(pos - neg)
            label_to_score["neutral"] = max(0.0, min(1.0, neutral))

        # pick max
        best_label = max(label_to_score.items(), key=lambda kv: kv[1])[0]
        confidence = float(label_to_score.get(best_label, 0.0))
        return SentimentResult(label=best_label, confidence=confidence)

    return SentimentResult(label="neutral", confidence=0.0)


def _build_conditioned_prompt(user_prompt: str, target_sentiment: str, desired_word_count: int) -> str:
    target_sentiment = target_sentiment.lower().strip()
    if target_sentiment not in SUPPORTED_SENTIMENTS:
        target_sentiment = "neutral"

    length_hint = (
        f" Aim for about {desired_word_count} words, with clear structure and cohesion."
        if desired_word_count > 0
        else ""
    )

    # Instructional prefix to nudge GPT-2 behavior
    prefix = (
        f"Write a coherent, {target_sentiment} paragraph that stays on topic."
        f"{length_hint}\n\n"
        f"Topic: {user_prompt.strip()}\n\nParagraph:\n"
    )
    return prefix


def _estimate_max_new_tokens(desired_word_count: int) -> int:
    """Heuristic mapping of words -> tokens for generation budget.

    GPT-2 tokens roughly map to ~0.75 words on average.
    We add buffer to reduce truncation and then post-trim by words.
    """
    if desired_word_count <= 0:
        return 120
    return int(max(32, min(1024, math.ceil(desired_word_count / 0.75))))


def _post_trim_to_words(text: str, desired_word_count: int) -> str:
    if desired_word_count <= 0:
        return text.strip()
    words = text.strip().split()
    if len(words) <= desired_word_count + 10:
        return text.strip()
    return " ".join(words[: desired_word_count + 5]).strip()


def _score_text_sentiment(text: str, target_sentiment: str) -> float:
    classifier = _get_sentiment_pipeline_preferred()
    try:
        outputs = classifier(text, return_all_scores=True, truncation=True)
    except TypeError:
        outputs = classifier(text)
        if isinstance(outputs, list) and outputs:
            out = outputs[0]
            label = _normalize_label(out.get("label", "neutral"))
            return 1.0 if label == target_sentiment else float(out.get("score", 0.0))
        return 0.0

    if isinstance(outputs, list) and outputs:
        scores = outputs[0]
        label_to_score: Dict[str, float] = {}
        for item in scores:
            norm_label = _normalize_label(str(item.get("label", "")))
            score = float(item.get("score", 0.0))
            label_to_score[norm_label] = max(label_to_score.get(norm_label, 0.0), score)

        # Fill neutral if missing
        if set(label_to_score.keys()).issubset({"positive", "negative"}):
            pos = label_to_score.get("positive", 0.0)
            neg = label_to_score.get("negative", 0.0)
            label_to_score["neutral"] = 1.0 - abs(pos - neg)

        return float(label_to_score.get(target_sentiment, 0.0))

    return 0.0


@dataclass
class GenerationConfig:
    desired_word_count: int = 120
    num_candidates: int = 4
    temperature: float = 0.9
    top_p: float = 0.95
    seed: Optional[int] = None


@dataclass
class GenerationOutput:
    text: str
    used_sentiment: str
    prompt_sentiment: SentimentResult
    candidates: List[Tuple[str, float]]  # (text, target_sentiment_score)


def generate_text(
    user_prompt: str,
    target_sentiment: Optional[str] = None,
    config: Optional[GenerationConfig] = None,
) -> GenerationOutput:
    """Generate a paragraph aligned with sentiment.

    - If target_sentiment is None, we detect sentiment from the user prompt.
    - We create multiple samples and pick the one that best matches the target
      sentiment according to the classifier.
    """
    if config is None:
        config = GenerationConfig()

    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)

    prompt_sent = detect_sentiment(user_prompt)
    chosen_sentiment = (
        target_sentiment.lower().strip()
        if target_sentiment
        else prompt_sent.label
    )
    if chosen_sentiment not in SUPPORTED_SENTIMENTS:
        chosen_sentiment = "neutral"

    conditioned_prompt = _build_conditioned_prompt(
        user_prompt=user_prompt,
        target_sentiment=chosen_sentiment,
        desired_word_count=config.desired_word_count,
    )

    text_gen = _get_text_generation_pipeline()
    max_new_tokens = _estimate_max_new_tokens(config.desired_word_count)

    # Generate a small set of candidates
    outputs = text_gen(
        conditioned_prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=float(config.temperature),
        top_p=float(config.top_p),
        num_return_sequences=int(max(1, config.num_candidates)),
        pad_token_id=text_gen.tokenizer.eos_token_id,
    )

    candidates: List[Tuple[str, float]] = []
    for out in outputs:
        raw_text = out["generated_text"][len(conditioned_prompt) :]
        candidate_text = _post_trim_to_words(raw_text, config.desired_word_count)
        score = _score_text_sentiment(candidate_text, chosen_sentiment)
        candidates.append((candidate_text.strip(), float(score)))

    # pick best by sentiment alignment score, tie-break by length closeness
    def sort_key(item: Tuple[str, float]):
        text, score = item
        length_gap = abs(len(text.split()) - max(1, config.desired_word_count))
        return (score, -length_gap)

    candidates.sort(key=sort_key, reverse=True)
    best_text, _ = candidates[0]

    return GenerationOutput(
        text=best_text,
        used_sentiment=chosen_sentiment,
        prompt_sentiment=prompt_sent,
        candidates=candidates,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sentiment-driven text generator")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt/topic")
    parser.add_argument(
        "--sentiment",
        type=str,
        default=None,
        choices=[None, *SUPPORTED_SENTIMENTS],
        help="Optional manual sentiment",
    )
    parser.add_argument("--words", type=int, default=120, help="Desired word count")
    parser.add_argument("--candidates", type=int, default=4, help="Num candidates to sample")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()

    output = generate_text(
        user_prompt=args.prompt,
        target_sentiment=args.sentiment,
        config=GenerationConfig(
            desired_word_count=args.words,
            num_candidates=args.candidates,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        ),
    )

    print("Detected prompt sentiment:", output.prompt_sentiment)
    print("Using target sentiment:", output.used_sentiment)
    print()
    print(output.text)
