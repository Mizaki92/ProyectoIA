from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pandas as pd
import polars as pl
import requests

DATASET_URLS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/karan6100/SMS-Spam-Collection/master/spam.csv",
]


def download_sms_spam_dataset(output_path: Path) -> Path:
    """Descarga un dataset de spam SMS en formato TSV si no existe localmente."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    errors: list[str] = []
    for url in DATASET_URLS:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            output_path.write_bytes(response.content)
            return output_path
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")

    error_text = "\n".join(errors)
    raise RuntimeError(f"No se pudo descargar el dataset. Errores:\n{error_text}")


def _normalize_pandas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["label_text", "text"]).copy()
    df["label_text"] = df["label_text"].astype(str).str.strip().str.lower()
    df = df[df["label_text"].isin(["ham", "spam"])].copy()

    df["label"] = (df["label_text"] == "spam").astype(int)
    df["text"] = df["text"].astype(str)
    df = df.drop_duplicates(subset=["text", "label"])
    return df[["text", "label", "label_text"]]


def _normalize_polars(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.drop_nulls(subset=["label_text", "text"])
        .with_columns(
            [
                pl.col("label_text").cast(pl.Utf8).str.to_lowercase().str.strip_chars(),
                pl.col("text").cast(pl.Utf8),
            ]
        )
        .filter(pl.col("label_text").is_in(["ham", "spam"]))
        .with_columns((pl.col("label_text") == "spam").cast(pl.Int64).alias("label"))
        .unique(subset=["text", "label"])
        .select(["text", "label", "label_text"])
    )


def load_sms_spam_pandas(dataset_path: Path) -> pd.DataFrame:
    """Carga y normaliza el dataset usando Pandas."""
    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label_text", "text"],
        encoding="utf-8",
    )
    return _normalize_pandas(df)


def load_sms_spam_polars(dataset_path: Path) -> pl.DataFrame:
    """Carga y normaliza el dataset usando Polars."""
    df = pl.read_csv(
        dataset_path,
        separator="\t",
        has_header=False,
        new_columns=["label_text", "text"],
        schema_overrides={"label_text": pl.Utf8, "text": pl.Utf8},
        quote_char=None,
        encoding="utf8",
    )
    return _normalize_polars(df)


def load_sms_spam_dataframe(dataset_path: Path) -> pd.DataFrame:
    """Compatibilidad: retorna dataframe en Pandas."""
    return load_sms_spam_pandas(dataset_path)


def benchmark_pandas_vs_polars(dataset_path: Path) -> list[dict[str, float | str | int]]:
    """Compara tiempos y memoria entre Pandas y Polars en carga+limpieza."""
    rows: list[dict[str, float | str | int]] = []

    start_read_pd = perf_counter()
    raw_pd = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label_text", "text"],
        encoding="utf-8",
    )
    read_pd_sec = perf_counter() - start_read_pd

    start_prep_pd = perf_counter()
    norm_pd = _normalize_pandas(raw_pd)
    prep_pd_sec = perf_counter() - start_prep_pd
    mem_pd_mb = float(norm_pd.memory_usage(deep=True).sum()) / (1024.0 * 1024.0)
    rows.append(
        {
            "engine": "pandas",
            "rows": int(len(norm_pd)),
            "read_time_sec": float(read_pd_sec),
            "prep_time_sec": float(prep_pd_sec),
            "total_time_sec": float(read_pd_sec + prep_pd_sec),
            "memory_mb": float(mem_pd_mb),
        }
    )

    start_read_pl = perf_counter()
    raw_pl = pl.read_csv(
        dataset_path,
        separator="\t",
        has_header=False,
        new_columns=["label_text", "text"],
        schema_overrides={"label_text": pl.Utf8, "text": pl.Utf8},
        quote_char=None,
        encoding="utf8",
    )
    read_pl_sec = perf_counter() - start_read_pl

    start_prep_pl = perf_counter()
    norm_pl = _normalize_polars(raw_pl)
    prep_pl_sec = perf_counter() - start_prep_pl
    mem_pl_mb = float(norm_pl.estimated_size()) / (1024.0 * 1024.0)
    rows.append(
        {
            "engine": "polars",
            "rows": int(norm_pl.height),
            "read_time_sec": float(read_pl_sec),
            "prep_time_sec": float(prep_pl_sec),
            "total_time_sec": float(read_pl_sec + prep_pl_sec),
            "memory_mb": float(mem_pl_mb),
        }
    )

    return rows
