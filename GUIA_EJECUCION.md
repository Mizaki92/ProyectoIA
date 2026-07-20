# Guía de ejecución desde cero

Esta guía explica cómo instalar, entrenar y ejecutar el proyecto de detección de spam en emails.

## 1. Abrir PowerShell en la carpeta del proyecto

```powershell
cd C:\Users\nagan\Desktop\ProyectoIA
```

## 2. Crear el entorno virtual

Si todavía no existe la carpeta `.venv`:

```powershell
python -m venv .venv
```

Activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, ejecutar una vez:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Después volver a activar:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Instalar dependencias

Actualizar `pip`:

```powershell
python -m pip install --upgrade pip
```

Instalar las dependencias del proyecto:

```powershell
python -m pip install -r requirements.txt
```

## 4. Entrenar los modelos

Ejecutar el entrenamiento completo con cinco semillas:

```powershell
python .\src\train_compare.py
```

El entrenamiento:

- Descarga automáticamente el dataset Enron Spam si no existe.
- Entrena Naive Bayes, Logistic Regression y Linear SVC calibrado.
- Evalúa un Transformer especializado en Enron Spam.
- Repite el experimento con varias semillas.
- Calcula medias, desviaciones estándar e intervalos aproximados del 95 %.
- Guarda los modelos en MLflow.

Los resultados se guardan en:

```text
outputs/<run_id>/resultados_por_semilla.csv
outputs/<run_id>/resumen_modelos.csv
```

Para hacer una prueba rápida con una sola semilla:

```powershell
python .\src\train_compare.py --seeds 42
```

## 5. Abrir la interfaz de MLflow

Abrir una segunda ventana de PowerShell y entrar nuevamente al proyecto:

```powershell
cd C:\Users\nagan\Desktop\ProyectoIA
```

Activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Iniciar MLflow:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abrir en el navegador:

```text
http://127.0.0.1:5000
```

En MLflow se pueden revisar:

- Experimentos y ejecuciones.
- Métricas de cada modelo.
- Parámetros y semillas utilizadas.
- Modelos guardados.
- Matrices de confusión.
- Resultados por semilla.

No cerrar esta ventana mientras se quiera utilizar MLflow.

## 6. Levantar la demo web

Abrir una tercera ventana de PowerShell y entrar al proyecto:

```powershell
cd C:\Users\nagan\Desktop\ProyectoIA
```

Activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Iniciar DemoMail:

```powershell
python .\DemoMail\server.py
```

Abrir la interfaz:

```text
http://127.0.0.1:8080
```

La demo permite:

- Seleccionar uno de los modelos entrenados.
- Escribir remitente, asunto y cuerpo del email.
- Obtener la clasificación `SPAM` o `LEGÍTIMO`.
- Consultar la confianza estimada.
- Visualizar las métricas principales del último entrenamiento.

## 7. Correos de prueba

Los correos sintéticos en inglés se encuentran en:

```text
DemoMail/example_emails.csv
```

Copiar los campos `sender`, `subject` y `message` en la demo. Comparar la predicción con la columna `expected_label`.

## 8. Detener las aplicaciones

Para detener MLflow o DemoMail, volver a la ventana correspondiente y presionar:

```text
Ctrl + C
```

## Orden recomendado

```text
1. Crear entorno virtual
2. Instalar dependencias
3. Ejecutar el entrenamiento
4. Abrir MLflow
5. Abrir DemoMail
```

La aplicación es demostrativa y académica. No está preparada para producción.
