# Riesgo de retraso en envíos y despacho

Proyecto Final Integrador · Aprendizaje de Máquina I · UNITEC · Q4-2026
Equipo 2: Danna y Luis

Predicción del riesgo de que una orden de DataCo llegue tarde (`Late_delivery_risk`), con un modelo calibrado, un umbral de alerta elegido por costo (falso negativo = 8, falso positivo = 1.5) y una aplicación que explica cada predicción.

## Datos

DataCo Smart Supply Chain for Big Data Analysis, versión 5, Mendeley Data (CC BY 4.0).
https://doi.org/10.17632/8gx2fvg2k6.5

Se agrupan los artículos en una fila por orden y se seleccionan 40,000 órdenes de forma estratificada. Particiones 70/15/15 y máscara semisupervisada 30/70 sobre entrenamiento. Detalle en `data/manifest.csv`.

## Estructura (arquitectura de 3 capas)

| Carpeta | Capa | Contenido |
|---|---|---|
| `data/` | 1. Datos | `get_data.py`, particiones y `manifest.csv` |
| `models/pipelines/`, `models/onnx/` | 2. Modelado | Modelos entrenados, calibrado y exportación ONNX |
| `experiments/` | 2. Modelado | Tablas de resultados, política de umbral y figuras |
| `backend/services/` | 3. Aplicación | `AMIBackendService`: predicción, alerta y explicación SHAP |
| `frontend/` | 3. Aplicación | Aplicación en Gradio |
| `docs/` | — | Manual de usuario |
| `run_pipeline.py` | 1 y 2 | Orquestador |

## Cómo reproducirlo

Probado con Python 3.13.18.

    pip install -r requirements.txt

    # Capa 1: regenerar las particiones (requiere DataCoSupplyChainDataset.csv
    # en la carpeta que contiene a este proyecto)
    python data/get_data.py

    # Capas 1 y 2: entrenar, calibrar y elegir el umbral
    python run_pipeline.py            # usa las particiones existentes
    python run_pipeline.py --datos    # regenera también las particiones

    # Capa 3: aplicación
    python frontend/app.py

El análisis completo, con todas las comparaciones de modelos, está en `experiments/ProyectoFinalAMI.ipynb`.

## Resultados principales (conjunto de prueba)

| Indicador | Valor |
|---|---|
| Modelo | XGBoost calibrado con Platt |
| PR-AUC | 0.839 |
| Brier | 0.1826 |
| Umbral de alerta (elegido en validación) | 0.23 |
| Reducción de costo frente al umbral 0.50 | 66.7 % |

Con el umbral 0.23 se detectan todos los retrasos de prueba, a cambio de alertar la mayoría de las órdenes. El umbral se puede ajustar en la aplicación según la capacidad operativa.
