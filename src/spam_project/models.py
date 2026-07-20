from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from transformers import pipeline


def get_classical_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "naive_bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        C=2.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
                ("clf", LinearSVC(C=1.0, random_state=random_state)),
            ]
        ),
    }


def _label_to_binary(raw_label: str, score: float) -> int:
    label = str(raw_label).strip().lower()

    if "spam" in label or "junk" in label or label in {"label_1", "1"}:
        return 1
    if "ham" in label or "not_spam" in label or label in {"label_0", "0"}:
        return 0

    return 1 if score >= 0.5 else 0


def run_pretrained_inference(
    texts: list[str],
    model_id: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    load_start = perf_counter()
    hf_pipe = pipeline(
        task="text-classification",
        model=model_id,
        tokenizer=model_id,
        top_k=None,
    )
    load_time = perf_counter() - load_start

    inference_start = perf_counter()
    # En datasets de email (ej. Enron), muchos textos exceden 512 tokens en BERT.
    # Forzamos truncado en la llamada para evitar fallos de dimensiones.
    outputs = hf_pipe(
        texts,
        batch_size=batch_size,
        truncation=True,
        max_length=512,
    )
    inference_time = perf_counter() - inference_start

    preds: list[int] = []
    spam_scores: list[float] = []

    for out in outputs:
        if isinstance(out, list):
            best = max(out, key=lambda row: float(row.get("score", 0.0)))
        else:
            best = out

        score = float(best.get("score", 0.0))
        label = str(best.get("label", ""))
        pred = _label_to_binary(label, score)

        preds.append(pred)
        spam_score = score if pred == 1 else 1.0 - score
        spam_scores.append(float(min(max(spam_score, 0.0), 1.0)))

    return {
        "y_pred": np.asarray(preds, dtype=int),
        "y_score": np.asarray(spam_scores, dtype=float),
        "timings": {
            "pretrained_load_time_sec": float(load_time),
            "pretrained_inference_time_sec": float(inference_time),
            "pretrained_total_time_sec": float(load_time + inference_time),
        },
    }
