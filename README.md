# Proyecto IA: Deteccion de Amenazas (Spam) con MLflow

Proyecto de clasificacion de spam orientado a comparacion experimental y trazabilidad con MLflow.

## Objetivo

Comparar 3 modelos clasicos de ML y 1 modelo preentrenado de NLP para deteccion de spam, midiendo:

- Accuracy (asertividad)
- Precision
- Recall
- F1-score
- ROC-AUC (cuando aplica)
- Matriz de confusion
- Tiempos de entrenamiento e inferencia

## Modelos incluidos

- Naive Bayes (clasico)
- Logistic Regression (clasico)
- Linear SVC (clasico)
- Transformer preentrenado (Hugging Face)

## Metricas de evaluacion

Las metricas utilizadas para comparar los modelos son:

| Metrica | Descripcion | Como interpretarla |
|---|---|---|
| **Accuracy** | Proporcion de predicciones correctas sobre el total. | Util como referencia general, pero puede ser enganosa en datasets desbalanceados. Un valor alto no garantiza buen desempeno en la clase minoritaria. |
| **Precision** | De todos los mensajes clasificados como spam, cuantos eran realmente spam. | Alta precision significa pocos falsos positivos (mensajes legitimos marcados como spam). Importante cuando el costo de un falso positivo es alto. |
| **Recall** | De todos los mensajes que eran realmente spam, cuantos fueron detectados. | Alto recall significa pocos falsos negativos (spam que se cuela sin detectar). Prioritario cuando es critico no dejar pasar amenazas. |
| **F1-score** | Media armonica entre Precision y Recall: $F1 = 2 \cdot \frac{P \cdot R}{P + R}$ | Equilibra Precision y Recall en un unico valor. Es la metrica mas util cuando ambas importan por igual. Rango: 0 (peor) a 1 (mejor). |
| **ROC-AUC** | Area bajo la curva ROC; mide la capacidad del modelo de separar clases. | Valores cercanos a 1.0 indican excelente discriminacion. 0.5 equivale a un clasificador aleatorio. No aplica para modelos que no emiten probabilidades (ej. Linear SVC por defecto). |
| **Matriz de confusion** | Tabla TP / FP / FN / TN que muestra errores por clase. | Permite identificar si el modelo falla mas en falsos positivos o falsos negativos, orientando ajustes en el umbral de decision. |
| **Train time (s)** | Tiempo de entrenamiento en segundos. | Compara el costo computacional de entrenar cada modelo. Relevante al escalar a datasets mayores. |
| **Inference time (s)** | Tiempo de inferencia sobre el conjunto de prueba. | Indica la latencia en produccion. Los transformers suelen ser mas lentos que los modelos clasicos. |

> **Regla practica para este proyecto (deteccion de spam/amenazas):** se prioriza **Recall** para minimizar spam no detectado, sin descuidar **Precision** para evitar bloquear mensajes legitimos. El **F1-score** es el indicador de balance recomendado.

---

## Diferencia entre Pandas y Polars

Este proyecto incluye comparacion de Pandas vs Polars en la etapa de carga y limpieza de datos.

Resumen practico:

- Pandas:
  - Muy extendido en ecosistema Python/ML.
  - API familiar y gran compatibilidad con librerias.
  - Generalmente mas comodo para prototipos y notebooks.
- Polars:
  - Motor columnar optimizado y muy rapido en operaciones tabulares.
  - Suele usar menos memoria en procesos grandes.
  - Excelente para ETL y preprocesamiento de alto volumen.

En este repo, el benchmark mide por backend:

- `read_time_sec`
- `prep_time_sec`
- `total_time_sec`
- `memory_mb`

Salida del benchmark: `outputs/comparacion_pandas_polars.csv`

## Estructura del repositorio (GitHub-ready)

```text
ProyectoIA/
  src/
    train_compare.py
    spam_project/
      __init__.py
      data.py
      models.py
      metrics.py
  data/raw/.gitkeep
  outputs/.gitkeep
  models/.gitkeep
  requirements.txt
  pyproject.toml
  .gitignore
  .env.example
  CONTRIBUTING.md
  LICENSE
  README.md
```

Notas de orden para GitHub:

- Se ignoran artefactos locales (`mlruns`, `mlflow.db`, `outputs`, modelos, dataset descargado).
- Se incluyen `.gitkeep` para conservar estructura de carpetas vacias.
- Hay metadata de proyecto en `pyproject.toml`.

## Requisitos

1. Python 3.10+
2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Ejecucion

Entrenamiento base (backend Pandas):

```bash
python src/train_compare.py
```

Entrenamiento usando backend Polars para carga/preprocesado:

```bash
python src/train_compare.py --data-backend polars
```

Entrenamiento + benchmark Pandas vs Polars:

```bash
python src/train_compare.py --benchmark-data-backends
```

Tambien puedes cambiar el modelo preentrenado:

```bash
python src/train_compare.py --pretrained-model-id mrm8488/bert-tiny-finetuned-sms-spam-detection
```

## MLflow

Backend por defecto del proyecto:

- `sqlite:///mlflow.db` (recomendado en MLflow actual)

Levantar interfaz local:

```bash
mlflow ui
```

O en PowerShell cargando .env automaticamente:

```powershell
.\run_mlflow_ui.ps1
```

Abrir en navegador:

- http://127.0.0.1:5000

Se registran parametros, metricas, tiempos y artefactos por modelo.

Si quieres forzar filestore antiguo (`file:./mlruns`), puedes ejecutar:

```bash
python src/train_compare.py --tracking-uri file:./mlruns
```

Y en caso de bloqueo por version de MLflow:

```bash
set MLFLOW_ALLOW_FILE_STORE=true
python src/train_compare.py --tracking-uri file:./mlruns
```

## Resultados generados

- `outputs/resumen_modelos.csv`: comparacion final de modelos
- `outputs/<modelo>/matriz_confusion.png`: matriz de confusion por modelo
- `outputs/<modelo>/predicciones_test.csv`: predicciones de prueba
- `outputs/comparacion_pandas_polars.csv`: benchmark de dataframes (si se activa)

## Notas importantes

- El dataset se descarga automaticamente en `data/raw/sms.tsv` la primera vez.
- El modelo preentrenado requiere internet para descargar pesos.
- En hardware limitado, el modelo preentrenado puede tardar mas en inferencia.
