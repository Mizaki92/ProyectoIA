from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
STATIC_ROOT = Path(__file__).resolve().parent / "static"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "email-spam-detection")
PRETRAINED_MODEL_ID = os.environ.get(
    "DEMO_MAIL_BERT_MODEL", "mrm8488/bert-tiny-finetuned-enron-spam-detection"
)
HOST = os.environ.get("DEMO_MAIL_HOST", "127.0.0.1")
PORT = int(os.environ.get("DEMO_MAIL_PORT", "8080"))
MAX_BODY_BYTES = 1_000_000
MAX_EMAIL_CHARS = 100_000
CLASSICAL_NAMES = {"linear_svc_calibrated", "logistic_regression", "naive_bayes"}

mlflow.set_tracking_uri(TRACKING_URI)


@dataclass(frozen=True)
class ModelInfo:
    name: str
    type: str
    model_id: str
    run_id: str
    created_at: str


def _read_mlmodel(model_id: str) -> dict[str, str]:
    path = MODELS_ROOT / model_id / "artifacts" / "MLmodel"
    if not path.is_file():
        raise FileNotFoundError(path)
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() in {"run_id", "utc_time_created", "model_id"}:
            parsed[key.strip()] = value.strip().strip("'\"")
    return parsed


def discover_models() -> tuple[ModelInfo, ...]:
    """Return the newest classical artifact from the configured MLflow experiment."""
    newest: dict[str, ModelInfo] = {}
    MODEL_ARTIFACT_URIS.clear()
    client = mlflow.MlflowClient()
    try:
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        logged_models = client.search_logged_models(
            [experiment.experiment_id],
            max_results=1000,
            order_by=[{"field_name": "creation_timestamp", "ascending": False}],
        )
    except Exception:
        logged_models = []

    pending_by_run: dict[str, list[Any]] = {}
    for logged_model in logged_models:
        try:
            run_id = str(logged_model.source_run_id or "")
            run = client.get_run(run_id) if run_id else None
            name = str((logged_model.params or {}).get("model_name", "")).strip()
            if not name and run is not None:
                name = str(run.data.params.get("model_name", "")).strip()
            if name not in CLASSICAL_NAMES:
                name = _infer_classical_model_name(logged_model.artifact_location)
            if name not in CLASSICAL_NAMES:
                pending_by_run.setdefault(run_id, []).append(logged_model)
                continue
            _register_logged_model(newest, logged_model, name)
        except Exception:
            continue

    # Los runs generados antes de registrar model_name contienen tres modelos
    # en orden: Naive Bayes, Logistic Regression y Linear SVC calibrado.
    model_order = ["naive_bayes", "logistic_regression", "linear_svc_calibrated"]
    for pending_models in pending_by_run.values():
        pending_models.sort(key=lambda item: int(item.creation_timestamp or 0))
        for index, logged_model in enumerate(pending_models):
            if index < len(model_order):
                _register_logged_model(newest, logged_model, model_order[index])

    result = list(newest.values())
    result.append(
        ModelInfo(
            name="bert",
            type="pretrained_transformer",
            model_id=PRETRAINED_MODEL_ID,
            run_id="",
            created_at="",
        )
    )
    return tuple(sorted(result, key=lambda item: item.name))


def _register_logged_model(newest: dict[str, ModelInfo], logged_model: Any, name: str) -> None:
    run_id = str(logged_model.source_run_id or "")
    created_at = str(logged_model.creation_timestamp or "")
    candidate = ModelInfo(
        name=name,
        type="classical_ml",
        model_id=str(logged_model.model_id),
        run_id=run_id,
        created_at=created_at,
    )
    MODEL_ARTIFACT_URIS[candidate.model_id] = str(logged_model.artifact_location)
    if name not in newest:
        newest[name] = candidate


MODEL_ARTIFACT_URIS: dict[str, str] = {}


def _infer_classical_model_name(artifact_uri: str | None) -> str:
    """Identifica modelos antiguos leyendo marcadores, sin cargar el estimador."""
    if not artifact_uri:
        return ""
    try:
        artifact_path = Path(artifact_uri.removeprefix("file:"))
        model_bytes = (artifact_path / "model.skops").read_bytes()
        if b"CalibratedClassifier" in model_bytes or b"SigmoidCalibration" in model_bytes:
            return "linear_svc_calibrated"
        if b"LogisticRegression" in model_bytes:
            return "logistic_regression"
        if b"MultinomialNB" in model_bytes:
            return "naive_bayes"
    except Exception:
        return ""
    return ""


def _resolve_model(name_or_id: str) -> ModelInfo:
    for model in discover_models():
        if name_or_id in {model.name, model.model_id}:
            return model
    raise ValueError(f"Modelo no disponible: {name_or_id}")


@lru_cache(maxsize=3)
def _load_classical(model_id: str):
    artifact_uri = MODEL_ARTIFACT_URIS.get(model_id)
    if not artifact_uri:
        raise FileNotFoundError(f"No se encontró la ruta del modelo {model_id} en MLflow.")
    return mlflow.sklearn.load_model(artifact_uri)


@lru_cache(maxsize=1)
def _load_bert():
    from transformers import pipeline

    return pipeline(
        task="text-classification",
        model=PRETRAINED_MODEL_ID,
        tokenizer=PRETRAINED_MODEL_ID,
        top_k=None,
    )


def _classical_probability(model: Any, text: str, prediction: int) -> float | None:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = list(model.classes_)
        return float(probabilities[classes.index(1)])
    if hasattr(model, "decision_function"):
        score = float(np.asarray(model.decision_function([text])).reshape(-1)[0])
        return float(1.0 / (1.0 + np.exp(-np.clip(score, -709, 709))))
    return float(prediction)


def _predict_bert(text: str) -> tuple[int, float]:
    output = _load_bert()(text, truncation=True, max_length=512)
    rows = output[0] if output and isinstance(output[0], list) else output
    scores = {str(row["label"]).lower(): float(row["score"]) for row in rows}
    spam_probability = next(
        (score for label, score in scores.items() if "spam" in label or label == "label_1"),
        max(scores.values()),
    )
    return int(spam_probability >= 0.5), spam_probability


def _json_number(value: object) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


def _latest_summary() -> dict[str, Any]:
    """Lee el resumen más reciente generado por train_compare.py."""
    candidates = list(OUTPUTS_ROOT.glob("*/resumen_modelos.csv"))
    if not candidates:
        return {"available": False, "message": "Ejecuta primero el entrenamiento."}
    summary_path = max(candidates, key=lambda path: path.stat().st_mtime)
    summary = pd.read_csv(summary_path)
    run_id = summary_path.parent.name
    selected = summary[summary.get("selected", False) == True] if "selected" in summary else pd.DataFrame()
    if selected.empty:
        selected = summary.sort_values(["precision_mean", "fpr_mean"], ascending=[False, True]).head(1)

    dataset_rows = None
    ham_count = None
    spam_count = None
    client = mlflow.MlflowClient()
    try:
        run = client.get_run(run_id)
        dataset_rows = _json_number(run.data.params.get("dataset_rows"))
        ham_count = _json_number(run.data.params.get("ham_count"))
        spam_count = _json_number(run.data.params.get("spam_count"))
    except Exception:
        pass

    model_rows: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        model_rows.append({
            "model": str(row["model"]),
            "precision": _json_number(row.get("precision_mean")),
            "recall": _json_number(row.get("recall_mean")),
            "f1": _json_number(row.get("f1_mean")),
            "fpr": _json_number(row.get("fpr_mean")),
            "pr_auc": _json_number(row.get("pr_auc_mean")),
            "time_total_sec": _json_number(row.get("time_total_sec_mean")),
            "precision_ci": [_json_number(row.get("precision_ci_low")), _json_number(row.get("precision_ci_high"))],
            "recall_ci": [_json_number(row.get("recall_ci_low")), _json_number(row.get("recall_ci_high"))],
            "selected": bool(row.get("selected", False)),
        })
    selected_row = selected.iloc[0]
    return {
        "available": True,
        "run_id": run_id,
        "dataset_rows": dataset_rows,
        "ham_count": ham_count,
        "spam_count": spam_count,
        "spam_ratio": _json_number((spam_count / dataset_rows) if dataset_rows and spam_count is not None else None),
        "seeds": _json_number(selected_row.get("n_seeds")),
        "selected_model": str(selected_row["model"]),
        "selection_rule": "Precision mínima; maximizar recall; minimizar falsos positivos (FPR)",
        "models": model_rows,
    }


def predict_email(model_name: str, sender: str, subject: str, message: str) -> dict[str, Any]:
    if not any(value.strip() for value in (sender, subject, message)):
        raise ValueError("Debes enviar al menos remitente, asunto o mensaje.")
    text = f"From: {sender.strip()}\nSubject: {subject.strip()}\n\n{message.strip()}".strip()
    if len(text) > MAX_EMAIL_CHARS:
        raise ValueError(f"El email supera el limite de {MAX_EMAIL_CHARS} caracteres.")

    info = _resolve_model(model_name)
    if info.name == "bert":
        prediction, probability = _predict_bert(text)
    else:
        model = _load_classical(info.model_id)
        prediction = int(model.predict([text])[0])
        probability = _classical_probability(model, text, prediction)
    return {
        "model": info.name,
        "model_id": info.model_id,
        "prediction": "spam" if prediction == 1 else "legitimo",
        "is_spam": prediction == 1,
        "spam_probability": probability,
    }


class DemoMailHandler(BaseHTTPRequestHandler):
    server_version = "DemoMailAPI/2.0"

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_index(self) -> None:
        body = (STATIC_ROOT / "index.html").read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            return self._serve_index()
        if path == "/api/health":
            return self._send_json({"status": "ok"})
        if path == "/api/models":
            return self._send_json({"models": [asdict(model) for model in discover_models()]})
        if path == "/api/summary":
            return self._send_json(_latest_summary())
        return self._send_json({"error": "Ruta no encontrada."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/predict":
            return self._send_json({"error": "Ruta no encontrada."}, HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("El body esta vacio o supera el limite permitido.")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("El body JSON debe ser un objeto.")
            model = str(data.get("model", data.get("model_id", ""))).strip()
            if not model:
                raise ValueError("Debes indicar el campo 'model'.")
            result = predict_email(
                model, str(data.get("sender", "")), str(data.get("subject", "")),
                str(data.get("message", "")),
            )
            return self._send_json({"result": result})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            return self._send_json({"error": f"Error al predecir: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), DemoMailHandler)
    print(f"DemoMail API: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
