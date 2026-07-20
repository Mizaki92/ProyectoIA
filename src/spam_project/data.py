from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pandas as pd
import polars as pl
import requests


# Enron Spam contiene asunto, cuerpo y etiqueta ham/spam.
EMAIL_DATASET_URL = (
    "https://huggingface.co/datasets/SetFit/enron_spam/resolve/main/"
    "enron_spam_data.csv?download=true"
)


def download_email_spam_dataset(output_path: Path) -> Path:
    """Descarga el corpus Enron Spam si todavía no existe localmente."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    response = requests.get(EMAIL_DATASET_URL, timeout=60)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    return output_path


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    normalized = {column.strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(f"No se encontró una columna compatible con: {candidates}")


def _normalize_email_pandas(df: pd.DataFrame) -> pd.DataFrame:
    subject_col = _find_column(list(df.columns), ("Subject", "subject", "asunto"))
    body_col = _find_column(list(df.columns), ("Message", "message", "body", "text", "cuerpo"))
    label_col = _find_column(list(df.columns), ("Spam/Ham", "label", "is_spam", "etiqueta"))

    labels = df[label_col].astype(str).str.strip().str.lower()
    mapped_labels = labels.map({"spam": 1, "ham": 0, "1": 1, "0": 0})
    if mapped_labels.isna().any():
        invalid = labels[mapped_labels.isna()].unique().tolist()[:10]
        raise ValueError(f"Etiquetas no reconocidas en el dataset de emails: {invalid}")

    subject = df[subject_col].fillna("").astype(str).str.strip()
    body = df[body_col].fillna("").astype(str).str.strip()
    result = pd.DataFrame({"subject": subject, "body": body, "label": mapped_labels.astype(int)})
    result["text"] = ("Subject: " + result["subject"] + "\n\n" + result["body"]).str.strip()
    result = result[result["text"].str.len() > 0]
    result = result.drop_duplicates(subset=["text", "label"])
    return result[["text", "subject", "body", "label"]].reset_index(drop=True)


def _normalize_email_polars(df: pl.DataFrame) -> pl.DataFrame:
    normalized = _normalize_email_pandas(pd.DataFrame(df.to_dict(as_series=False)))
    return pl.DataFrame(normalized)


def load_email_pandas(dataset_path: Path) -> pd.DataFrame:
    """Carga, combina y normaliza asunto/cuerpo de un dataset de emails."""
    return _normalize_email_pandas(pd.read_csv(dataset_path))


def load_email_polars(dataset_path: Path) -> pl.DataFrame:
    """Carga y normaliza emails usando Polars en la etapa tabular."""
    return _normalize_email_polars(pl.read_csv(dataset_path, infer_schema_length=1000))


def benchmark_pandas_vs_polars(dataset_path: Path, repetitions: int = 5) -> list[dict[str, float | str | int]]:
    """Compara Pandas y Polars con varias repeticiones sobre el mismo corpus."""
    rows: list[dict[str, float | str | int]] = []
    for engine in ("pandas", "polars"):
        measurements: list[tuple[float, float, float]] = []
        for _ in range(repetitions):
            start = perf_counter()
            if engine == "pandas":
                raw = pd.read_csv(dataset_path)
                read_time = perf_counter() - start
                prep_start = perf_counter()
                normalized = _normalize_email_pandas(raw)
                prep_time = perf_counter() - prep_start
                memory_mb = float(normalized.memory_usage(deep=True).sum()) / (1024.0 * 1024.0)
                count = len(normalized)
            else:
                raw_pl = pl.read_csv(dataset_path, infer_schema_length=1000)
                read_time = perf_counter() - start
                prep_start = perf_counter()
                normalized_pl = _normalize_email_polars(raw_pl)
                prep_time = perf_counter() - prep_start
                memory_mb = float(normalized_pl.estimated_size()) / (1024.0 * 1024.0)
                count = normalized_pl.height
            measurements.append((read_time, prep_time, memory_mb))

        read_values = [item[0] for item in measurements]
        prep_values = [item[1] for item in measurements]
        memory_values = [item[2] for item in measurements]
        rows.append(
            {
                "engine": engine,
                "rows": int(count),
                "repetitions": repetitions,
                "read_time_sec_mean": float(sum(read_values) / repetitions),
                "prep_time_sec_mean": float(sum(prep_values) / repetitions),
                "total_time_sec_mean": float(sum(read_values[i] + prep_values[i] for i in range(repetitions)) / repetitions),
                "memory_mb_mean": float(sum(memory_values) / repetitions),
            }
        )
    return rows
