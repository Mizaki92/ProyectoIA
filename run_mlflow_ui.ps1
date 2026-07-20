$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$envFile = Join-Path $projectRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ([string]::IsNullOrWhiteSpace($_)) { return }
        if ($_.TrimStart().StartsWith("#")) { return }

        $parts = $_ -split "=", 2
        if ($parts.Count -eq 2) {
            $name = $parts[0].Trim()
            $value = $parts[1].Trim()
            Set-Item -Path "Env:$name" -Value $value
        }
    }
}

if (-not $env:MLFLOW_TRACKING_URI) {
    $env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
}
if (-not $env:MLFLOW_UI_HOST) {
    $env:MLFLOW_UI_HOST = "127.0.0.1"
}
if (-not $env:MLFLOW_UI_PORT) {
    $env:MLFLOW_UI_PORT = "5000"
}

Write-Host "MLFLOW_TRACKING_URI=$($env:MLFLOW_TRACKING_URI)"
Write-Host "Iniciando MLflow UI en http://$($env:MLFLOW_UI_HOST):$($env:MLFLOW_UI_PORT)"

# Fuerza la carga de sitecustomize.py del proyecto (compatibilidad Python 3.14 + MLflow).
if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $env:PYTHONPATH = $projectRoot
} else {
    $env:PYTHONPATH = "$projectRoot;$($env:PYTHONPATH)"
}

python -m mlflow ui --host $env:MLFLOW_UI_HOST --port $env:MLFLOW_UI_PORT
