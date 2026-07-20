# Detección de spam en emails con MLflow

Proyecto universitario de clasificación binaria de correos electrónicos: `ham` (legítimo) frente a `spam`. El objetivo es comparar modelos clásicos de NLP con un Transformer, medir su rendimiento de forma repetida y conservar la trazabilidad de cada experimento con MLflow.

## Objetivo y criterio de selección

La prioridad del sistema es no enviar correos legítimos a la carpeta de spam. Por eso se usa este criterio:

1. Considerar candidatos con `precision >= 0.98`.
2. Entre ellos, maximizar `recall` para detectar más spam.
3. En caso de empate, minimizar `FPR` (falsos positivos sobre correos legítimos).
4. Finalmente, preferir el menor costo computacional.

Si ningún modelo cumple la precisión mínima, se selecciona el de mayor precision y menor FPR. La regla se registra en MLflow y el resumen marca el modelo seleccionado.

## Dataset principal

El dataset por defecto es **Enron Spam**, con asunto, cuerpo y etiqueta `ham/spam`. Se descarga automáticamente desde [SetFit/enron_spam](https://huggingface.co/datasets/SetFit/enron_spam) cuando no existe localmente.

Archivo esperado: `data/raw/enron_spam_data.csv`.

El texto usado por el modelo se construye como:

```text
Subject: <asunto>

<cuerpo del email>
```

También se aceptan datasets externos en CSV, TSV, JSONL o Parquet mediante `--dataset-text-column` y `--dataset-text-columns`.

## Modelos

- Naive Bayes multinomial + TF-IDF.
- Logistic Regression + TF-IDF.
- Linear SVC + TF-IDF + calibración sigmoide mediante `CalibratedClassifierCV`.
- Transformer preentrenado `mrm8488/bert-tiny-finetuned-enron-spam-detection`, especializado en el dominio Enron Spam.

El Transformer se utiliza como referencia externa. Al estar ajustado sobre Enron Spam, sus resultados no deben interpretarse como una evaluación completamente independiente del dataset utilizado aquí.

## Evaluación estadística

Por defecto se ejecutan cinco particiones estratificadas con semillas `42,43,44,45,46`. Se generan:

- `resultados_por_semilla.csv`: métricas de cada modelo en cada semilla.
- `resumen_modelos.csv`: media, desviación estándar e intervalo aproximado del 95 % por métrica.
- Matrices de confusión y predicciones por semilla.

Las métricas principales son accuracy, balanced accuracy, precision, recall, F1, F2, MCC, FPR, FNR, ROC-AUC y PR-AUC. En la presentación se recomienda reportar `precision`, `recall`, `FPR`, `F1` y sus intervalos.

Los intervalos se calculan como `media ± 1.96 * desviación_estándar / sqrt(n_semillas)`. Son aproximados y describen la variación entre semillas, no una garantía absoluta de rendimiento en producción.

## Instalación

Se recomienda Python 3.10–3.13 y un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Las dependencias tienen límites de versión mayor para evitar cambios incompatibles. Para máxima reproducibilidad, conservar también el entorno virtual o generar un archivo de versiones congeladas localmente.

El registro de modelos calibrados en MLflow usa explícitamente los tipos internos de calibración de scikit-learn como confiables para la serialización local. El ejemplo de entrada no se registra por defecto porque algunas versiones de MLflow generan advertencias al validarlo; puede activarse con `--enable-mlflow-input-example`.

## Ejecución

Experimento completo con cinco semillas:

```powershell
python src/train_compare.py
```

Elegir otras semillas:

```powershell
python src/train_compare.py --seeds 42,52,62,72,82
```

Usar Polars y comparar carga/preprocesamiento:

```powershell
python src/train_compare.py --data-backend polars --benchmark-data-backends
```

Usar un dataset externo:

```powershell
python src/train_compare.py `
  --dataset-path data/raw/otro_dataset.csv `
  --dataset-text-columns Subject,Message `
  --dataset-label-column "Spam/Ham" `
  --label-positive-values spam `
  --label-negative-values ham
```

## MLflow

El tracking usa `sqlite:///mlflow.db`:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abrir `http://127.0.0.1:5000`. Cada experimento registra las semillas, distribución de clases, hiperparámetros, métricas, modelos calibrados y artefactos.

## DemoMail

La demo permite pegar asunto y cuerpo de un email y seleccionar un modelo guardado:

```powershell
.\.venv\Scripts\python.exe .\DemoMail\server.py
```

Abrir `http://127.0.0.1:8080`.

La aplicación es únicamente una demostración académica local; no está preparada para producción. No incorpora autenticación, gestión de usuarios, HTTPS, control de acceso ni monitoreo operativo.

## Datasets recomendados para trabajo futuro

- **Enron Spam**: dataset principal; contiene asunto y cuerpo. Útil para comparar modelos en un dominio realista.
- **SpamAssassin Public Corpus**: emails separados en ham/spam, con mensajes fáciles y difíciles. Recomendable como prueba externa.
- **TREC 2007 Spam Track**: corpus cronológico; permite evaluar un escenario temporal y medir degradación ante cambios en el spam.
- **Ling-Spam**: corpus académico más pequeño, útil como validación cruzada entre dominios.

No se deben fusionar estos datasets sin registrar la procedencia, duplicados, distribución de clases y licencia. Una evaluación más sólida sería entrenar en Enron y probar en SpamAssassin/TREC, o usar un split temporal cuando el dataset lo permita.

## Limitaciones

- Los corpus públicos son antiguos y pueden no representar el spam actual.
- El Transformer puede compartir corpus con el experimento, por lo que se presenta como referencia y no como prueba independiente.
- El texto se trunca a 512 tokens para el Transformer.
- Una predicción no garantiza que un correo sea seguro.
- La demo no es un sistema de producción.
