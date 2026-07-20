from __future__ import annotations

from functools import lru_cache
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from transformers import pipeline


def get_classical_model_pipelines(random_state: int = 42) -> dict[str, Any]:
    """Modelos clásicos para texto de email, con SVC calibrado."""
    def tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)

    svc_pipeline = Pipeline(
        [("tfidf", tfidf()), ("clf", LinearSVC(C=1.0, random_state=random_state))]
    )
    return {
        "naive_bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.5))]),
        "logistic_regression": Pipeline(
            [("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000, C=2.0, random_state=random_state))]
        ),
        "linear_svc_calibrated": CalibratedClassifierCV(
            estimator=svc_pipeline,
            method="sigmoid",
            cv=3,
        ),
    }


def _label_to_binary(raw_label: str, score: float) -> int:
    label = str(raw_label).strip().lower()
    if "spam" in label or "junk" in label or label in {"label_1", "1"}:
        return 1
    if "ham" in label or "not_spam" in label or label in {"label_0", "0"}:
        return 0
    return 1 if score >= 0.5 else 0


@lru_cache(maxsize=4)
def _load_pretrained_pipeline(model_id: str):
    return pipeline(
        task="text-classification",
        model=model_id,
        tokenizer=model_id,
        top_k=None,
    )


def run_pretrained_inference(texts: list[str], model_id: str, batch_size: int = 32) -> dict[str, Any]:
    """Evalúa un Transformer especializado en spam de emails."""
    load_start = perf_counter()
    hf_pipe = _load_pretrained_pipeline(model_id)
    load_time = perf_counter() - load_start

    inference_start = perf_counter()
    outputs = hf_pipe(texts, batch_size=batch_size, truncation=True, max_length=512)
    inference_time = perf_counter() - inference_start

    preds: list[int] = []
    spam_scores: list[float] = []
    for output in outputs:
        rows = output if isinstance(output, list) else [output]
        best = max(rows, key=lambda row: float(row.get("score", 0.0)))
        score = float(best.get("score", 0.0))
        pred = _label_to_binary(str(best.get("label", "")), score)
        preds.append(pred)
        spam_scores.append(float(score if pred == 1 else 1.0 - score))

    return {
        "y_pred": np.asarray(preds, dtype=int),
        "y_score": np.asarray(spam_scores, dtype=float),
        "timings": {
            "pretrained_load_time_sec": float(load_time),
            "pretrained_inference_time_sec": float(inference_time),
            "pretrained_total_time_sec": float(load_time + inference_time),
        },
    }
