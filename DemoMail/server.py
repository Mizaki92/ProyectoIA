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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "mlruns" / "1" / "models"
STATIC_ROOT = Path(__file__).resolve().parent / "static"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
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


@lru_cache(maxsize=1)
def discover_models() -> tuple[ModelInfo, ...]:
    """Return only the newest trained artifact for each classical model."""
    newest: dict[str, ModelInfo] = {}
    if MODELS_ROOT.is_dir():
        client = mlflow.MlflowClient()
        for entry in MODELS_ROOT.iterdir():
            if not entry.is_dir() or not entry.name.startswith("m-"):
                continue
            try:
                metadata = _read_mlmodel(entry.name)
                run_id = metadata.get("run_id", "")
                run = client.get_run(run_id)
                name = str(
                    run.data.params.get("model_name")
                    or run.data.tags.get("mlflow.runName", "")
                ).strip()
            except Exception:
                continue
            if name not in CLASSICAL_NAMES:
                continue
            candidate = ModelInfo(
                name=name,
                type="classical_ml",
                model_id=entry.name,
                run_id=run_id,
                created_at=metadata.get("utc_time_created", ""),
            )
            if name not in newest or candidate.created_at > newest[name].created_at:
                newest[name] = candidate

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


def _resolve_model(name_or_id: str) -> ModelInfo:
    for model in discover_models():
        if name_or_id in {model.name, model.model_id}:
            return model
    raise ValueError(f"Modelo no disponible: {name_or_id}")


@lru_cache(maxsize=3)
def _load_classical(model_id: str):
    return mlflow.sklearn.load_model(str(MODELS_ROOT / model_id / "artifacts"))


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
