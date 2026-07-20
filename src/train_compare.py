from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from time import perf_counter

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split

from spam_project.data import benchmark_pandas_vs_polars
from spam_project.data import download_email_spam_dataset
from spam_project.data import load_email_pandas
from spam_project.data import load_email_polars
from spam_project.metrics import compute_classification_metrics
from spam_project.metrics import save_confusion_matrix_figure
from spam_project.models import get_classical_model_pipelines
from spam_project.models import run_pretrained_inference


DEFAULT_DATASET = Path("data/raw/enron_spam_data.csv")
DEFAULT_PRETRAINED_MODEL = "mrm8488/bert-tiny-finetuned-enron-spam-detection"
PRIMARY_METRICS = (
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f2", "mcc",
    "fpr", "fnr", "roc_auc", "pr_auc", "train_time_sec", "inference_time_sec", "time_total_sec",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparación de modelos para detección de spam en emails")
    parser.add_argument("--dataset-path", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--dataset-text-column", type=str, default="text")
    parser.add_argument("--dataset-text-columns", type=str, default=None)
    parser.add_argument("--dataset-label-column", type=str, default="label")
    parser.add_argument("--dataset-sep", type=str, default=None)
    parser.add_argument("--label-positive-values", type=str, default="1,spam,true,yes")
    parser.add_argument("--label-negative-values", type=str, default="0,ham,false,no")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Semillas separadas por coma")
    parser.add_argument("--experiment-name", type=str, default="email-spam-detection")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument("--data-backend", choices=["pandas", "polars"], default="pandas")
    parser.add_argument("--benchmark-data-backends", action="store_true")
    parser.add_argument("--pretrained-model-id", type=str, default=DEFAULT_PRETRAINED_MODEL)
    parser.add_argument("--min-precision", type=float, default=0.98, help="Precision mínima para seleccionar modelo")
    parser.add_argument(
        "--enable-mlflow-input-example",
        action="store_true",
        help="Incluye un ejemplo de entrada en MLflow; puede generar warnings en algunas versiones.",
    )
    return parser.parse_args()


def _parse_seeds(raw: str) -> list[int]:
    seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not seeds:
        raise ValueError("Debe existir al menos una semilla.")
    return list(dict.fromkeys(seeds))


def _safe_score_from_pipeline(model, x_test: pd.Series) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)
        classes = list(getattr(model, "classes_", [0, 1]))
        if probabilities.ndim == 2 and 1 in classes:
            return probabilities[:, classes.index(1)]
    return None


def _load_custom_dataset(args: argparse.Namespace, dataset_path: Path) -> pd.DataFrame:
    ext = dataset_path.suffix.lower()
    if ext == ".parquet":
        raw_df = pd.read_parquet(dataset_path)
    elif ext == ".jsonl":
        raw_df = pd.read_json(dataset_path, lines=True)
    else:
        sep = args.dataset_sep or ("\t" if ext == ".tsv" else ",")
        raw_df = pd.read_csv(dataset_path, sep=sep)

    text_columns = [args.dataset_text_column]
    if args.dataset_text_columns:
        text_columns = [col.strip() for col in args.dataset_text_columns.split(",") if col.strip()]
    required = {args.dataset_label_column, *text_columns}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}. Disponibles: {list(raw_df.columns)}")

    positive = {v.strip().lower() for v in args.label_positive_values.split(",") if v.strip()}
    negative = {v.strip().lower() for v in args.label_negative_values.split(",") if v.strip()}
    labels = raw_df[args.dataset_label_column].map(
        lambda value: 1 if str(value).strip().lower() in positive else 0
        if str(value).strip().lower() in negative or str(value).strip().lower() in positive else np.nan
    )
    if labels.isna().any():
        raise ValueError("Hay etiquetas que no se pueden mapear a 0/1; revise los argumentos de labels.")
    text = raw_df[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    return pd.DataFrame({"text": text, "label": labels.astype(int)})


def _clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes en dataset: {missing}")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.normalize("NFKC").str.strip()
    df = df[df["text"].str.len() > 0]
    # Los textos idénticos con etiquetas opuestas son conflictos de anotación.
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = set(conflicts[conflicts > 1].index)
    if conflicting_texts:
        df = df[~df["text"].isin(conflicting_texts)]
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    if df.empty or not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("El dataset quedó vacío o contiene labels distintos de 0/1.")
    if df["label"].value_counts().min() < 2:
        raise ValueError("Cada clase debe tener al menos dos ejemplos.")
    return df


def _log_model_outputs(output_dir: Path, model_name: str, x_test: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    model_out = output_dir / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_figure(y_true, y_pred, model_out / "matriz_confusion.png", f"Matriz de confusión - {model_name}")
    pd.DataFrame({"text": x_test.values, "y_true": y_true, "y_pred": y_pred}).to_csv(
        model_out / "predicciones_test.csv", index=False
    )


def _aggregate_results(results: pd.DataFrame, confidence_level: float = 0.95) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    z = 1.96 if confidence_level == 0.95 else 1.96
    for (model, model_type), group in results.groupby(["model", "type"]):
        row: dict[str, float | int | str] = {"model": model, "type": model_type, "n_seeds": int(len(group))}
        for metric in PRIMARY_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            mean = float(np.mean(values)) if len(values) else float("nan")
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            margin = z * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci_low"] = mean - margin
            row[f"{metric}_ci_high"] = mean + margin
        rows.append(row)
    return pd.DataFrame(rows)


def _select_model(summary: pd.DataFrame, min_precision: float) -> pd.Series:
    eligible = summary[summary["precision_mean"] >= min_precision]
    if eligible.empty:
        eligible = summary.sort_values(["precision_mean", "fpr_mean"], ascending=[False, True]).head(1)
    return eligible.sort_values(
        ["recall_mean", "fpr_mean", "precision_mean", "time_total_sec_mean"],
        ascending=[False, True, False, True],
    ).iloc[0]


def main() -> None:
    args = parse_args()
    seeds = _parse_seeds(args.seeds)
    dataset_path = Path(args.dataset_path)
    output_root = Path("outputs")
    output_root.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(args.tracking_uri)
    try:
        mlflow.set_experiment(args.experiment_name)
    except MlflowException as exc:
        if "MLFLOW_ALLOW_FILE_STORE=true" in str(exc) and args.tracking_uri.startswith("file:"):
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
            mlflow.set_experiment(args.experiment_name)
        else:
            raise

    if dataset_path.resolve() == DEFAULT_DATASET.resolve():
        download_email_spam_dataset(dataset_path)
        if args.data_backend == "pandas":
            df = load_email_pandas(dataset_path)
        else:
            df = pd.DataFrame(load_email_polars(dataset_path).to_dict(as_series=False))
    else:
        if not dataset_path.exists():
            raise FileNotFoundError(f"No existe el dataset: {dataset_path}")
        df = _load_custom_dataset(args, dataset_path)
    df = _clean_dataset(df)

    all_results: list[dict[str, float | str | int]] = []
    with mlflow.start_run(run_name="email_spam_repeated_experiment") as parent_run:
        output_root = output_root / parent_run.info.run_id
        output_root.mkdir(parents=True, exist_ok=True)
        mlflow.log_params({
            "dataset_path": str(dataset_path), "dataset_rows": int(len(df)),
            "spam_count": int((df["label"] == 1).sum()), "ham_count": int((df["label"] == 0).sum()),
            "test_size": args.test_size, "seeds": ",".join(map(str, seeds)),
            "data_backend": args.data_backend, "min_precision_selection": args.min_precision,
        })

        if args.benchmark_data_backends:
            benchmark_df = pd.DataFrame(benchmark_pandas_vs_polars(dataset_path))
            benchmark_df.to_csv(output_root / "comparacion_pandas_polars.csv", index=False)
            mlflow.log_artifact(str(output_root / "comparacion_pandas_polars.csv"), artifact_path="dataframe_benchmark")

        for seed in seeds:
            x_train, x_test, y_train, y_test = train_test_split(
                df["text"], df["label"].values, test_size=args.test_size,
                random_state=seed, stratify=df["label"].values,
            )
            seed_dir = output_root / f"seed_{seed}"
            with mlflow.start_run(run_name=f"comparison_seed_{seed}", nested=True):
                mlflow.log_param("seed", seed)
                models = get_classical_model_pipelines(random_state=seed)
                for model_name, model in models.items():
                    mlflow.log_param("model_name", model_name)
                    train_start = perf_counter()
                    model.fit(x_train, y_train)
                    train_time = perf_counter() - train_start
                    infer_start = perf_counter()
                    y_pred = model.predict(x_test)
                    infer_time = perf_counter() - infer_start
                    metrics = compute_classification_metrics(y_test, y_pred, _safe_score_from_pipeline(model, x_test))
                    mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
                    mlflow.log_metrics({"train_time_sec": train_time, "inference_time_sec": infer_time, "time_total_sec": train_time + infer_time})
                    input_example = x_test.iloc[:3].astype(str).tolist()
                    signature = infer_signature(input_example, model.predict(input_example))
                    log_kwargs = {"name": "model", "signature": signature}
                    if args.enable_mlflow_input_example:
                        log_kwargs["input_example"] = input_example
                    if model_name == "linear_svc_calibrated":
                        log_kwargs["skops_trusted_types"] = [
                            "sklearn.calibration._CalibratedClassifier",
                            "sklearn.calibration._SigmoidCalibration",
                        ]
                    mlflow.sklearn.log_model(model, **log_kwargs)
                    _log_model_outputs(seed_dir, model_name, x_test, y_test, y_pred)
                    all_results.append({"seed": seed, "model": model_name, "type": "classical_ml", **metrics,
                                        "train_time_sec": train_time, "inference_time_sec": infer_time,
                                        "time_total_sec": train_time + infer_time})

                pre_start = perf_counter()
                pretrained = run_pretrained_inference(x_test.astype(str).tolist(), args.pretrained_model_id)
                pre_total = perf_counter() - pre_start
                metrics_pre = compute_classification_metrics(y_test, pretrained["y_pred"], pretrained["y_score"])
                mlflow.log_param("pretrained_model_id", args.pretrained_model_id)
                mlflow.set_tag("comparison_note", "Modelo externo ajustado sobre Enron; usar como referencia y no como prueba independiente.")
                mlflow.log_metrics({k: float(v) for k, v in metrics_pre.items() if isinstance(v, (int, float))})
                mlflow.log_metric("inference_time_sec", float(pre_total))
                _log_model_outputs(seed_dir, "pretrained_transformer", x_test, y_test, pretrained["y_pred"])
                all_results.append({"seed": seed, "model": "pretrained_transformer", "type": "pretrained", **metrics_pre,
                                    "train_time_sec": pretrained["timings"]["pretrained_load_time_sec"],
                                    "inference_time_sec": pre_total, "time_total_sec": pre_total})

        per_seed = pd.DataFrame(all_results)
        per_seed.to_csv(output_root / "resultados_por_semilla.csv", index=False)
        summary = _aggregate_results(per_seed)
        selected = _select_model(summary, args.min_precision)
        summary["selected"] = summary["model"].eq(selected["model"])
        summary.to_csv(output_root / "resumen_modelos.csv", index=False)
        mlflow.log_artifact(str(output_root / "resultados_por_semilla.csv"), artifact_path="summary")
        mlflow.log_artifact(str(output_root / "resumen_modelos.csv"), artifact_path="summary")
        mlflow.set_tag("selected_model", str(selected["model"]))
        mlflow.set_tag("selection_rule", f"precision >= {args.min_precision}; maximizar recall; minimizar FPR")

    print("\nResumen agregado por semillas:\n")
    print(summary[["model", "precision_mean", "recall_mean", "fpr_mean", "f1_mean", "selected"]].to_string(index=False))
    print(f"\nModelo seleccionado: {selected['model']}")
    print(f"Resultados: {output_root / 'resumen_modelos.csv'}")


if __name__ == "__main__":
    main()
