# Guía conceptual para la exposición

## 1. ¿Cuál es el problema?

El proyecto clasifica correos electrónicos en dos categorías:

- `ham`: correo legítimo.
- `spam`: correo no deseado o sospechoso.

El sistema combina técnicas tradicionales de procesamiento de lenguaje natural con un modelo Transformer y registra los experimentos usando MLflow.

## 2. Flujo general del proyecto

```text
Dataset de emails
        ↓
Carga y limpieza
        ↓
Construcción del texto: asunto + cuerpo
        ↓
División estratificada train/test
        ↓
TF-IDF + modelos clásicos
        ↓
Transformer preentrenado
        ↓
Evaluación repetida
        ↓
MLflow + resumen + DemoMail
```

## 3. Dataset y preparación

El dataset principal es Enron Spam. Contiene asunto, cuerpo y etiqueta del correo.

La función principal de carga es:

```python
load_email_pandas()
```

También existe una versión basada en Polars:

```python
load_email_polars()
```

Durante la preparación se realizan estas operaciones:

1. Se identifican las columnas de asunto, cuerpo y etiqueta.
2. Se convierten las etiquetas a valores binarios:
   - `ham → 0`
   - `spam → 1`
3. Se combinan asunto y cuerpo en un único texto.
4. Se eliminan emails vacíos.
5. Se eliminan duplicados.
6. Se eliminan conflictos donde el mismo texto aparece con etiquetas diferentes.

La función que concentra la limpieza final es:

```python
_clean_dataset()
```

## 4. ¿Qué es una seed?

Una `seed`, o semilla aleatoria, permite controlar las operaciones aleatorias del experimento.

Por ejemplo, la semilla determina qué emails se colocan en el conjunto de entrenamiento y cuáles en el conjunto de prueba.

```python
train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)
```

Si se usa siempre la semilla `42`, la división será reproducible: otra persona que ejecute el mismo código obtendrá la misma partición.

## 5. ¿Por qué se utilizan varias seeds?

Una sola división puede favorecer o perjudicar accidentalmente a un modelo. Para reducir esa dependencia, el proyecto repite el experimento con varias semillas:

```text
42, 43, 44, 45, 46
```

Cada semilla produce una partición diferente:

```text
Seed 42 → partición A
Seed 43 → partición B
Seed 44 → partición C
Seed 45 → partición D
Seed 46 → partición E
```

Después se calcula la media y la desviación estándar de cada métrica.

La interpretación para la exposición es:

> No evaluamos el modelo sobre una única partición arbitraria. Repetimos el experimento para observar si su rendimiento es estable.

## 6. ¿Qué significa estratificar?

El dataset no contiene la misma cantidad de emails legítimos y spam. La estratificación mantiene aproximadamente la misma proporción de clases en entrenamiento y prueba.

Ejemplo:

```text
Dataset completo: 52 % ham, 48 % spam

Train: 52 % ham, 48 % spam
Test:  52 % ham, 48 % spam
```

Sin estratificación, una partición podría contener proporcionalmente demasiados correos de una clase y producir una evaluación poco representativa.

En el código se implementa con:

```python
stratify=df["label"].values
```

## 7. Modelos clásicos

Los modelos clásicos utilizan TF-IDF para convertir texto en valores numéricos.

La función principal es:

```python
get_classical_model_pipelines()
```

### TF-IDF

TF-IDF asigna mayor importancia a las palabras relevantes para determinados documentos y menor importancia a las palabras demasiado frecuentes.

También se utilizan n-gramas de una y dos palabras:

```python
ngram_range=(1, 2)
```

Esto permite detectar patrones como:

```text
free
free offer
urgent account
claim prize
```

### Naive Bayes

Es un modelo rápido y tradicional para clasificación de texto. Calcula qué tan probable es que un email pertenezca a spam o ham según las palabras que contiene.

### Logistic Regression

Aprende una frontera de decisión lineal y proporciona probabilidades mediante `predict_proba()`.

### Linear SVC calibrado

Linear SVC suele ser muy eficaz para texto, pero originalmente no genera probabilidades. Por eso se combina con:

```python
CalibratedClassifierCV
```

La calibración sigmoide transforma la puntuación del clasificador en una probabilidad estimada entre 0 y 1.

## 8. Modelo Transformer

El proyecto utiliza:

```text
mrm8488/bert-tiny-finetuned-enron-spam-detection
```

Este modelo trabaja directamente con texto y utiliza una arquitectura Transformer. Es capaz de analizar relaciones entre palabras, pero requiere más memoria y tiempo que los modelos basados en TF-IDF.

Los textos largos se truncan a un máximo de 512 tokens.

La función de inferencia es:

```python
run_pretrained_inference()
```

El Transformer se presenta como referencia externa porque fue ajustado sobre un corpus relacionado con Enron Spam. Por ello, no debe interpretarse como una comparación completamente independiente.

## 9. Métricas principales

La función central de evaluación es:

```python
compute_classification_metrics()
```

### Precision

De todos los emails clasificados como spam, indica cuántos realmente eran spam.

Es importante porque una precision baja significa que muchos emails legítimos pueden terminar marcados como spam.

### Recall

De todos los emails que realmente eran spam, indica cuántos fueron detectados.

### F1-score

Equilibra precision y recall en una sola métrica.

### FPR

Es la tasa de falsos positivos:

```text
emails legítimos clasificados incorrectamente como spam
```

En este proyecto se intenta mantener el FPR bajo.

### PR-AUC

Es especialmente útil cuando interesa evaluar el rendimiento sobre la clase positiva, en este caso spam.

## 10. Criterio de selección del modelo

El proyecto no selecciona automáticamente el modelo solamente por accuracy.

La regla es:

1. Exigir una precision mínima de 0.98.
2. Maximizar el recall entre los modelos elegibles.
3. Minimizar el FPR en caso de empate.
4. Preferir menor tiempo de ejecución.

La lógica se encuentra en:

```python
_select_model()
```

Esto representa una decisión práctica: detectar spam, pero evitar bloquear correos legítimos.

## 11. Intervalos y variabilidad

El resumen agregado calcula:

- Media.
- Desviación estándar.
- Intervalo aproximado del 95 %.

La fórmula utilizada es:

```text
media ± 1.96 × desviación estándar / √n
```

Estos intervalos muestran cuánto varía el resultado entre semillas. No representan una garantía absoluta para todos los correos futuros.

Los resultados se guardan en:

```text
outputs/<run_id>/resultados_por_semilla.csv
outputs/<run_id>/resumen_modelos.csv
```

La función que genera el resumen es:

```python
_aggregate_results()
```

## 12. MLflow

MLflow registra:

- Dataset utilizado.
- Cantidad de emails por clase.
- Semillas.
- Hiperparámetros.
- Métricas.
- Tiempo de entrenamiento.
- Tiempo de inferencia.
- Modelos serializados.
- Matrices de confusión.

Esto permite comparar ejecuciones y reproducir el experimento.

## 13. DemoMail

La aplicación tiene dos partes:

```text
Interfaz HTML/JavaScript
        ↓
API HTTP en server.py
        ↓
Modelo seleccionado desde MLflow
        ↓
Predicción spam/legítimo
```

Funciones importantes de [server.py](DemoMail/server.py):

```python
discover_models()
```

Busca el modelo más reciente de cada algoritmo.

```python
predict_email()
```

Construye el texto del email y solicita la predicción.

```python
_latest_summary()
```

Carga las métricas del último entrenamiento para mostrarlas en la interfaz.

La ruta:

```text
/api/summary
```

proporciona los datos usados por el panel de presentación.

## 14. Limitaciones

- Los datasets públicos pueden ser antiguos.
- El spam actual puede utilizar vocabulario y técnicas diferentes.
- El Transformer puede compartir datos de entrenamiento con el corpus evaluado.
- La clasificación depende del dominio y del idioma de los emails.
- Los resultados no garantizan seguridad.
- La demo es académica y no está preparada para producción.

## 15. Conclusión sugerida

> El proyecto demuestra que los modelos clásicos basados en TF-IDF pueden ofrecer un excelente equilibrio entre precisión, velocidad y costo computacional para la clasificación de spam. La repetición con varias semillas permite evaluar la estabilidad del resultado, mientras que la calibración convierte las puntuaciones de Linear SVC en probabilidades interpretables. MLflow aporta trazabilidad y DemoMail muestra cómo integrar el modelo en una aplicación práctica.
