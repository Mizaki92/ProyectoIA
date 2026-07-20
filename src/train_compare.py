from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from mlflow.exceptions import MlflowException

from spam_project.data import benchmark_pandas_vs_polars
from spam_project.data import download_sms_spam_dataset
from spam_project.data import load_sms_spam_pandas
from spam_project.data import load_sms_spam_polars
from spam_project.metrics import compute_classification_metrics
from spam_project.metrics import save_confusion_matrix_figure
from spam_project.models import get_classical_model_pipelines
from spam_project.models import run_pretrained_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparacion de modelos para deteccion de spam")
    parser.add_argument("--dataset-path", type=str, default="data/raw/sms.tsv")
    parser.add_argument(
        "--dataset-text-column",
        type=str,
        default="text",
        help="Nombre de la columna de texto para datasets externos.",
    )
    parser.add_argument(
        "--dataset-text-columns",
        type=str,
        default=None,
        help="Lista de columnas de texto para combinar, separadas por coma (ej: Subject,Message).",
    )
    parser.add_argument(
        "--dataset-label-column",
        type=str,
        default="label",
        help="Nombre de la columna de etiqueta para datasets externos.",
    )
    parser.add_argument(
        "--dataset-sep",
        type=str,
        default=None,
        help="Separador para CSV/TSV externos. Si no se indica, se infiere por extension.",
    )
    parser.add_argument(
        "--label-positive-values",
        type=str,
        default="1,spam,true,yes",
        help="Valores considerados clase positiva (spam), separados por coma.",
    )
    parser.add_argument(
        "--label-negative-values",
        type=str,
        default="0,ham,false,no",
        help="Valores considerados clase negativa (ham), separados por coma.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--experiment-name", type=str, default="spam-threat-detection")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument(
        "--data-backend",
        type=str,
        choices=["pandas", "polars"],
        default="pandas",
    )
    parser.add_argument(
        "--benchmark-data-backends",
        action="store_true",
        help="Ejecuta benchmark Pandas vs Polars y guarda comparacion.",
    )
    parser.add_argument(
        "--pretrained-model-id",
        type=str,
        default="mrm8488/bert-tiny-finetuned-sms-spam-detection",
    )
    parser.add_argument(
        "--disable-mlflow-input-example",
        action="store_true",
        help="No registra input_example en MLflow para evitar warnings de validacion de serving.",
    )
    return parser.parse_args()


def _safe_score_from_pipeline(model, x_test: pd.Series) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(x_test)
        if probas.ndim == 2 and probas.shape[1] >= 2:
            return probas[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
        # Escala min-max para aproximar una probabilidad en [0, 1].
        min_s = float(np.min(scores))
        max_s = float(np.max(scores))
        if max_s - min_s > 1e-12:
            return (scores - min_s) / (max_s - min_s)
    return None


def _log_model_outputs(
    output_dir: Path,
    model_name: str,
    x_test: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    model_out = output_dir / model_name
    model_out.mkdir(parents=True, exist_ok=True)

    save_confusion_matrix_figure(
        y_true=y_true,
        y_pred=y_pred,
        output_path=model_out / "matriz_confusion.png",
        title=f"Matriz de confusion - {model_name}",
    )

    sample = pd.DataFrame(
        {
            "text": x_test.values,
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    sample.to_csv(model_out / "predicciones_test.csv", index=False)


def _parse_label_values(raw_values: str) -> set[str]:
    return {token.strip().lower() for token in raw_values.split(",") if token.strip()}


def _to_binary_labels(
    labels: pd.Series,
    positive_values: set[str],
    negative_values: set[str],
) -> pd.Series:
    def _map_label(value: object) -> int | float:
        if pd.isna(value):
            return float("nan")

        as_text = str(value).strip().lower()
        if as_text in positive_values:
            return 1
        if as_text in negative_values:
            return 0
        return float("nan")

    mapped = labels.map(_map_label)
    invalid_mask = mapped.isna()
    if bool(invalid_mask.any()):
        invalid_examples = labels[invalid_mask].astype(str).unique().tolist()[:10]
        raise ValueError(
            "Se encontraron labels no mapeables a binario. "
            f"Ejemplos: {invalid_examples}. "
            "Ajusta --label-positive-values y --label-negative-values."
        )

    return mapped.astype(int)


def _load_custom_dataset(args: argparse.Namespace, dataset_path: Path) -> pd.DataFrame:
    ext = dataset_path.suffix.lower()

    if ext == ".parquet":
        raw_df = pd.read_parquet(dataset_path)
    elif ext == ".jsonl":
        raw_df = pd.read_json(dataset_path, lines=True)
    else:
        sep = args.dataset_sep
        if sep is None:
            sep = "\t" if ext == ".tsv" else ","
        raw_df = pd.read_csv(dataset_path, sep=sep)

    text_columns = [args.dataset_text_column]
    if args.dataset_text_columns:
        text_columns = [col.strip() for col in args.dataset_text_columns.split(",") if col.strip()]

    required_columns = {args.dataset_label_column, *text_columns}
    missing = required_columns - set(raw_df.columns)
    if missing:
        raise ValueError(
            "Columnas faltantes en dataset externo: "
            f"{missing}. Disponibles: {list(raw_df.columns)}"
        )

    positive_values = _parse_label_values(args.label_positive_values)
    negative_values = _parse_label_values(args.label_negative_values)

    if not positive_values or not negative_values:
        raise ValueError("Los valores positivos/negativos no pueden ser vacios.")

    text_series = raw_df[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.strip()

    df = pd.DataFrame(
        {
            "text": text_series,
            "label": _to_binary_labels(
                raw_df[args.dataset_label_column],
                positive_values=positive_values,
                negative_values=negative_values,
            ),
        }
    )
    return df


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset_path)
    default_dataset_path = Path("data/raw/sms.tsv")
    base_output_dir = Path("outputs")
    base_output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(args.tracking_uri)
    try:
        mlflow.set_experiment(args.experiment_name)
    except MlflowException as exc:
        # Compatibilidad con versiones nuevas de MLflow que bloquean file store por defecto.
        if "MLFLOW_ALLOW_FILE_STORE=true" in str(exc) and args.tracking_uri.startswith("file:"):
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
            mlflow.set_experiment(args.experiment_name)
            print(
                "MLflow filestore habilitado por compatibilidad con "
                "MLFLOW_ALLOW_FILE_STORE=true."
            )
        else:
            raise

    use_default_dataset_flow = dataset_path.resolve() == default_dataset_path.resolve()

    if use_default_dataset_flow:
        download_sms_spam_dataset(dataset_path)

        if args.data_backend == "pandas":
            df = load_sms_spam_pandas(dataset_path)
        else:
            df_polars = load_sms_spam_polars(dataset_path)
            df = pd.DataFrame(
                {
                    "text": df_polars["text"].to_list(),
                    "label": df_polars["label"].to_list(),
                    "label_text": df_polars["label_text"].to_list(),
                }
            )
    else:
        if not dataset_path.exists():
            raise FileNotFoundError(f"No existe el dataset indicado: {dataset_path}")
        df = _load_custom_dataset(args, dataset_path)

    # --- Validacion y limpieza explicita del dataset ---
    required_columns = {"text", "label"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes en dataset: {missing}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = (
        df["text"]
        .astype(str)
        .str.normalize("NFKC")
        .str.strip()
    )
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text", "label"])
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("El dataset quedo vacio despues de la limpieza.")

    label_counts = df["label"].value_counts()
    label_values = set(label_counts.index.tolist())
    if not label_values.issubset({0, 1}):
        raise ValueError(f"Labels invalidos. Se esperaban 0/1, encontrados: {label_values}")

    if label_counts.min() < 2:
        raise ValueError(
            "No hay suficientes ejemplos por clase para train_test_split estratificado: "
            f"{label_counts.to_dict()}"
        )

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"].values,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["label"].values,
    )

    results_rows: list[dict[str, float | str]] = []

    with mlflow.start_run(run_name="spam_detection_comparison") as parent_run:
        output_dir = base_output_dir / parent_run.info.run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        class_counts = label_counts.to_dict()
        spam_ratio = float((df["label"] == 1).mean())

        mlflow.log_params(
            {
                "dataset_path": str(dataset_path),
                "dataset_rows": int(len(df)),
                "class_ham_count": int(class_counts.get(0, 0)),
                "class_spam_count": int(class_counts.get(1, 0)),
                "spam_ratio": round(spam_ratio, 4),
                "train_rows": int(len(x_train)),
                "test_rows": int(len(x_test)),
                "test_size": args.test_size,
                "random_state": args.random_state,
                "data_backend": args.data_backend,
                "benchmark_data_backends": bool(args.benchmark_data_backends),
            }
        )

        if args.benchmark_data_backends and not use_default_dataset_flow:
            raise ValueError(
                "--benchmark-data-backends solo esta soportado con el dataset por defecto "
                "(data/raw/sms.tsv)."
            )

        if args.benchmark_data_backends:
            benchmark_rows = benchmark_pandas_vs_polars(dataset_path)
            bench_df = pd.DataFrame(benchmark_rows)
            bench_csv = output_dir / "comparacion_pandas_polars.csv"
            bench_df.to_csv(bench_csv, index=False)
            mlflow.log_artifact(str(bench_csv), artifact_path="dataframe_benchmark")

            with mlflow.start_run(run_name="dataframe_backend_benchmark", nested=True):
                for row in benchmark_rows:
                    engine = str(row["engine"])
                    mlflow.log_metric(f"{engine}_read_time_sec", float(row["read_time_sec"]))
                    mlflow.log_metric(f"{engine}_prep_time_sec", float(row["prep_time_sec"]))
                    mlflow.log_metric(f"{engine}_total_time_sec", float(row["total_time_sec"]))
                    mlflow.log_metric(f"{engine}_memory_mb", float(row["memory_mb"]))
                    mlflow.log_param(f"{engine}_rows", int(row["rows"]))

        classical_models = get_classical_model_pipelines(random_state=args.random_state)
        for model_name, model in classical_models.items():
            with mlflow.start_run(run_name=model_name, nested=True):
                train_start = perf_counter()
                model.fit(x_train, y_train)
                train_time = perf_counter() - train_start

                infer_start = perf_counter()
                y_pred = model.predict(x_test)
                infer_time = perf_counter() - infer_start

                y_score = _safe_score_from_pipeline(model, x_test)
                metrics = compute_classification_metrics(y_test, y_pred, y_score=y_score)

                safe_pipeline_params: dict[str, str] = {}
                for key, value in model.get_params(deep=True).items():
                    if isinstance(value, (str, int, float, bool, type(None))):
                        safe_key = str(key)[:250]
                        safe_value = str(value)[:500]
                        safe_pipeline_params[safe_key] = safe_value
                mlflow.log_params(
                    {
                        "model_name": model_name,
                        "model_family": "classical_ml",
                        **safe_pipeline_params,
                    }
                )
                mlflow.log_metrics(
                    {
                        **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                        "train_time_sec": float(train_time),
                        "inference_time_sec": float(infer_time),
                        "total_time_sec": float(train_time + infer_time),
                    }
                )

                input_example = x_test.iloc[:5].astype(str).tolist()
                signature = infer_signature(input_example, model.predict(input_example))
                if args.disable_mlflow_input_example:
                    mlflow.sklearn.log_model(
                        model,
                        name="model",
                        signature=signature,
                    )
                else:
                    mlflow.sklearn.log_model(
                        model,
                        name="model",
                        input_example=input_example,
                        signature=signature,
                    )
                _log_model_outputs(output_dir, model_name, x_test, y_test, y_pred)
                mlflow.log_artifacts(str(output_dir / model_name), artifact_path="evaluation")

                results_rows.append(
                    {
                        "model": model_name,
                        "type": "classical_ml",
                        "accuracy": float(metrics["accuracy"]),
                        "balanced_accuracy": float(metrics["balanced_accuracy"]),
                        "precision": float(metrics["precision"]),
                        "recall": float(metrics["recall"]),
                        "f1": float(metrics["f1"]),
                        "f2": float(metrics["f2"]),
                        "mcc": float(metrics["mcc"]),
                        "fpr": float(metrics["fpr"]),
                        "fnr": float(metrics["fnr"]),
                        "roc_auc": float(metrics.get("roc_auc", float("nan"))),
                        "pr_auc": float(metrics.get("pr_auc", float("nan"))),
                        "train_time_sec": float(train_time),
                        "inference_time_sec": float(infer_time),
                        "time_total_sec": float(train_time + infer_time),
                    }
                )

        with mlflow.start_run(run_name="pretrained_transformer", nested=True):
            pretrained = run_pretrained_inference(
                texts=x_test.astype(str).tolist(),
                model_id=args.pretrained_model_id,
                batch_size=32,
            )

            y_pred_pre = pretrained["y_pred"]
            y_score_pre = pretrained["y_score"]
            timing_pre = pretrained["timings"]
            metrics_pre = compute_classification_metrics(y_test, y_pred_pre, y_score=y_score_pre)

            mlflow.log_params(
                {
                    "model_name": "pretrained_transformer",
                    "model_family": "pretrained",
                    "pretrained_model_id": args.pretrained_model_id,
                }
            )
            mlflow.set_tag(
                "leakage_warning",
                "Pretrained model may have been fine-tuned on SMS Spam Collection. "
                "Comparison with from-scratch models may not be fair.",
            )
            mlflow.log_metrics(
                {
                    **{k: float(v) for k, v in metrics_pre.items() if isinstance(v, (int, float))},
                    **{k: float(v) for k, v in timing_pre.items()},
                }
            )

            _log_model_outputs(output_dir, "pretrained_transformer", x_test, y_test, y_pred_pre)
            mlflow.log_artifacts(str(output_dir / "pretrained_transformer"), artifact_path="evaluation")

            results_rows.append(
                {
                    "model": "pretrained_transformer",
                    "type": "pretrained",
                    "accuracy": float(metrics_pre["accuracy"]),
                    "balanced_accuracy": float(metrics_pre["balanced_accuracy"]),
                    "precision": float(metrics_pre["precision"]),
                    "recall": float(metrics_pre["recall"]),
                    "f1": float(metrics_pre["f1"]),
                    "f2": float(metrics_pre["f2"]),
                    "mcc": float(metrics_pre["mcc"]),
                    "fpr": float(metrics_pre["fpr"]),
                    "fnr": float(metrics_pre["fnr"]),
                    "roc_auc": float(metrics_pre.get("roc_auc", float("nan"))),
                    "pr_auc": float(metrics_pre.get("pr_auc", float("nan"))),
                    "train_time_sec": float(timing_pre.get("pretrained_load_time_sec", 0.0)),
                    "inference_time_sec": float(timing_pre.get("pretrained_inference_time_sec", 0.0)),
                    "time_total_sec": float(timing_pre["pretrained_total_time_sec"]),
                }
            )

        results_df = pd.DataFrame(results_rows).sort_values(
            by=["pr_auc", "f2", "recall", "f1", "time_total_sec"],
            ascending=[False, False, False, False, True],
        )
        results_csv = output_dir / "resumen_modelos.csv"
        results_df.to_csv(results_csv, index=False)
        mlflow.log_artifact(str(results_csv), artifact_path="summary")

        mlflow.set_tag("parent_run_id", parent_run.info.run_id)

    print("\nComparacion final de modelos:\n")
    print(results_df.to_string(index=False))
    print(f"\nResumen guardado en: {results_csv}")
    print("MLflow tracking listo.")
    print(f"Ejecuta: mlflow ui --backend-store-uri {args.tracking_uri}")


if __name__ == "__main__":
    main()
