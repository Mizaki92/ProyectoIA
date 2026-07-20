# DemoMail: API para detectar emails spam

DemoMail es una API HTTP con una interfaz web sencilla para clasificar un correo como
`spam` o `legitimo` mediante modelos entrenados en este proyecto.

## Modelos disponibles

| Nombre en la API | Tipo | Origen |
|---|---|---|
| `linear_svc` | Machine Learning clásico | Último artefacto guardado en MLflow |
| `logistic_regression` | Machine Learning clásico | Último artefacto guardado en MLflow |
| `naive_bayes` | Machine Learning clásico | Último artefacto guardado en MLflow |
| `bert` | Transformer preentrenado | Hugging Face |

El modelo BERT utilizado por defecto es
`mrm8488/bert-tiny-finetuned-sms-spam-detection`.

## Requisitos

- Python y el entorno virtual del proyecto.
- Las dependencias incluidas en `requirements.txt`.
- `mlflow.db` y la carpeta `mlruns` generados durante el entrenamiento.
- Para descargar BERT por primera vez se necesita conexión a Internet. Después puede
  utilizarse desde la caché local de Hugging Face.

Si todavía no se instalaron las dependencias:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Cómo iniciar la API

Abre PowerShell en la raíz del proyecto y ejecuta:

```powershell
.\.venv\Scripts\python.exe .\DemoMail\server.py
```

La consola mostrará:

```text
DemoMail API: http://127.0.0.1:8080
```

La API seguirá funcionando mientras esa terminal permanezca abierta. Para detenerla,
presiona `Ctrl+C`.

## Usar la interfaz web

Con el servidor activo, abre en el navegador:

<http://127.0.0.1:8080>

Luego:

1. Selecciona uno de los cuatro modelos.
2. Escribe el remitente, el asunto y el contenido del correo.
3. Pulsa **Predecir**.
4. La página mostrará si el mensaje es spam y la probabilidad estimada.

No es obligatorio completar los tres campos, pero al menos uno debe contener texto.

## Endpoints de la API

### Comprobar el estado

```http
GET /api/health
```

Ejemplo PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/health
```

Respuesta:

```json
{
  "status": "ok"
}
```

### Consultar los modelos

```http
GET /api/models
```

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/models
```

La respuesta incluye el nombre que se debe enviar a `/api/predict`, el tipo de modelo,
el ID interno de MLflow y el `run_id` del entrenamiento.

```json
{
  "models": [
    {
      "name": "linear_svc",
      "type": "classical_ml",
      "model_id": "m-...",
      "run_id": "...",
      "created_at": "2026-07-08 07:00:00"
    },
    {
      "name": "bert",
      "type": "pretrained_transformer",
      "model_id": "mrm8488/bert-tiny-finetuned-sms-spam-detection",
      "run_id": "",
      "created_at": ""
    }
  ]
}
```

### Predecir un email

```http
POST /api/predict
Content-Type: application/json
```

Body JSON:

```json
{
  "model": "logistic_regression",
  "sender": "ofertas@promo.com",
  "subject": "Premio urgente",
  "message": "Haz clic aquí para reclamar tu premio gratis"
}
```

Los valores válidos para `model` son:

```text
linear_svc
logistic_regression
naive_bayes
bert
```

Ejemplo completo en PowerShell:

```powershell
$body = @{
  model = "linear_svc"
  sender = "ofertas@promo.com"
  subject = "Premio urgente"
  message = "Haz clic para reclamar tu premio gratis"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8080/api/predict `
  -ContentType "application/json" `
  -Body $body
```

Ejemplo con `curl`:

```bash
curl -X POST http://127.0.0.1:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model":"naive_bayes","sender":"promo@example.com","subject":"Premio gratis","message":"Haz clic para ganar dinero"}'
```

Respuesta:

```json
{
  "result": {
    "model": "linear_svc",
    "model_id": "m-...",
    "prediction": "spam",
    "is_spam": true,
    "spam_probability": 0.97
  }
}
```

Significado de los campos:

- `model`: nombre legible del modelo utilizado.
- `model_id`: identificador del artefacto o modelo preentrenado.
- `prediction`: resultado textual, `spam` o `legitimo`.
- `is_spam`: resultado booleano, útil para otras aplicaciones.
- `spam_probability`: confianza estimada entre `0` y `1`.

En `LinearSVC` no existe una probabilidad nativa. La API transforma su distancia al
hiperplano mediante una función sigmoide, por lo que el resultado es una estimación y
no una probabilidad calibrada.

## Cómo funciona internamente

El flujo de una petición es el siguiente:

```text
Cliente o interfaz web
        |
        v
POST /api/predict
        |
        v
Validación del JSON y construcción del texto del email
        |
        v
Selección y carga del modelo
        |
        v
Predicción y cálculo de la confianza
        |
        v
Respuesta JSON: spam o legitimo
```

La API combina los campos antes de enviarlos al modelo:

```text
From: ofertas@promo.com
Subject: Premio urgente

Haz clic aquí para reclamar tu premio gratis
```

Para los modelos clásicos, DemoMail busca en `mlruns/1/models` todos los artefactos
registrados. Después consulta `mlflow.db`, identifica a qué algoritmo corresponde cada
artefacto y selecciona el más reciente de cada tipo. Los modelos se cargan en memoria
la primera vez que se solicitan y se reutilizan en las siguientes peticiones.

BERT también se carga una sola vez. El texto se tokeniza, se trunca a un máximo de 512
tokens y se clasifica utilizando el pipeline de Transformers.

## Validaciones y errores

La API responde con código `400` cuando:

- Falta el campo `model`.
- El modelo solicitado no existe.
- Remitente, asunto y mensaje están vacíos.
- El JSON no es válido.
- El correo supera los 100 000 caracteres.
- El body supera aproximadamente 1 MB.

Ejemplo:

```json
{
  "error": "Modelo no disponible: modelo_inexistente"
}
```

Una ruta inexistente responde con código `404`. Un fallo al cargar o ejecutar un modelo
responde con código `500` y una descripción del error.

## Configuración opcional

La aplicación admite estas variables de entorno:

| Variable | Valor predeterminado | Uso |
|---|---|---|
| `DEMO_MAIL_HOST` | `127.0.0.1` | Dirección donde escucha el servidor |
| `DEMO_MAIL_PORT` | `8080` | Puerto HTTP |
| `DEMO_MAIL_BERT_MODEL` | Modelo BERT del proyecto | Modelo de Hugging Face |
| `MLFLOW_TRACKING_URI` | `sqlite:///.../mlflow.db` | Base de seguimiento de MLflow |

Ejemplo para cambiar el puerto:

```powershell
$env:DEMO_MAIL_PORT = "9000"
.\.venv\Scripts\python.exe .\DemoMail\server.py
```

La aplicación estará disponible en <http://127.0.0.1:9000>.

Para aceptar conexiones desde otros equipos de la red local:

```powershell
$env:DEMO_MAIL_HOST = "0.0.0.0"
.\.venv\Scripts\python.exe .\DemoMail\server.py
```

Usar `0.0.0.0` expone el servicio a la red. Para un entorno de producción se recomienda
añadir autenticación, limitar CORS, utilizar HTTPS y desplegarlo detrás de un servidor
preparado para producción.

## Archivos principales

```text
DemoMail/
├── server.py          # Servidor HTTP, carga de modelos y predicción
├── README.md          # Esta documentación
└── static/
    └── index.html     # Interfaz web
```

## Consideraciones sobre los resultados

Los modelos fueron entrenados para detectar spam según los datos utilizados durante el
entrenamiento. Un resultado no garantiza que un correo sea seguro: puede haber falsos
positivos y falsos negativos. BERT también puede tardar más que los modelos clásicos,
especialmente durante su primera carga.
