# DemoMail: detector académico de spam en emails

DemoMail es una API HTTP local con una interfaz web para clasificar un correo como `spam` o `legitimo` usando los modelos entrenados en este proyecto.

## Modelos disponibles

| Nombre | Tipo |
|---|---|
| `linear_svc_calibrated` | TF-IDF + Linear SVC calibrado |
| `logistic_regression` | TF-IDF + regresión logística |
| `naive_bayes` | TF-IDF + Naive Bayes |
| `bert` | Transformer ajustado para Enron Spam |

El modelo externo por defecto es `mrm8488/bert-tiny-finetuned-enron-spam-detection`.

## Inicio

Desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe .\DemoMail\server.py
```

Abrir <http://127.0.0.1:8080>.

La interfaz recibe remitente, asunto y cuerpo. El modelo usa el formato:

```text
From: remitente
Subject: asunto

cuerpo
```

## API

Estado:

```http
GET /api/health
```

Modelos:

```http
GET /api/models
```

Resumen para presentación:

```http
GET /api/summary
```

Devuelve el último resumen agregado por semillas: cantidad de emails, proporción de spam, modelo seleccionado, precision, recall, FPR, F1 e intervalos aproximados del 95 %.

Predicción:

```http
POST /api/predict
Content-Type: application/json
```

```json
{
  "model": "linear_svc_calibrated",
  "sender": "ofertas@example.com",
  "subject": "Premio urgente",
  "message": "Haz clic para reclamar tu premio gratis"
}
```

`spam_probability` es una probabilidad calibrada para los modelos clásicos. Para el Transformer es la puntuación devuelta por el modelo y debe interpretarse como confianza estimada, no como una garantía.

## Configuración

| Variable | Predeterminado | Uso |
|---|---|---|
| `DEMO_MAIL_HOST` | `127.0.0.1` | Interfaz de escucha |
| `DEMO_MAIL_PORT` | `8080` | Puerto HTTP |
| `DEMO_MAIL_BERT_MODEL` | `mrm8488/bert-tiny-finetuned-enron-spam-detection` | Modelo Transformer |
| `MLFLOW_TRACKING_URI` | `sqlite:///.../mlflow.db` | Tracking de MLflow |

## Alcance

Esta aplicación es una demostración local para una presentación universitaria. No es un sistema de producción: no incluye autenticación, HTTPS, control de acceso, monitoreo, rate limiting ni gestión de información sensible.

El servidor consulta el experimento `email-spam-detection` de MLflow en cada lectura de modelos y selecciona el artefacto más reciente de cada algoritmo. Puede cambiarse con `MLFLOW_EXPERIMENT_NAME`.

## Correos de prueba

El archivo `example_emails.csv` contiene correos sintéticos en inglés para probar la interfaz. Copia las columnas `sender`, `subject` y `message` en el formulario y compara el resultado con `expected_label`. Los dominios terminados en `.example` son ficticios.
