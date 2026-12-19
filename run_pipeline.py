"""
run_pipeline.py - Orquestador de las Capas 1 y 2 (Equipo 2: Logística)

Capa 1: prepara los datos con data/get_data.py (opcional, con --datos) y carga
        las particiones 70/15/15.
Capa 2: entrena XGBoost con los parámetros elegidos por Optuna, lo calibra con
        Platt, elige el umbral de menor costo en validación y guarda los
        artefactos que usa el backend.

Uso:
  python run_pipeline.py                 usa las particiones existentes
  python run_pipeline.py --datos         regenera también las particiones
  python run_pipeline.py --salida DIR    guarda los artefactos en DIR
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from xgboost import XGBClassifier

SEED = 42
TARGET = "Late_delivery_risk"
COSTO_FN = 8.0
COSTO_FP = 1.5

CATEGORICAS_POCAS = ["Type", "Customer Segment", "Market", "Order Region", "Shipping Mode"]
CATEGORICAS_MUCHAS = ["Order Country", "Order State", "Order City"]
NUMERICAS = ["Days for shipment (scheduled)", "numero_lineas", "unidades_totales",
             "productos_distintos", "categorias_distintas", "dia_semana", "mes", "hora"]
VARIABLES = CATEGORICAS_POCAS + CATEGORICAS_MUCHAS + NUMERICAS


def paso(texto):
    print()
    print(f"== {texto}", flush=True)


def cargar(ruta):
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    fecha = pd.to_datetime(df["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
    df["dia_semana"] = fecha.dt.dayofweek
    df["mes"] = fecha.dt.month
    df["hora"] = fecha.dt.hour
    return df[VARIABLES], df[TARGET]


def crear_pipeline(modelo):
    preprocesador = ColumnTransformer(
        transformers=[
            ("pocas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS_POCAS),
            ("muchas", TargetEncoder(target_type="binary", random_state=SEED), CATEGORICAS_MUCHAS),
            ("num", "passthrough", NUMERICAS),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", preprocesador), ("modelo", modelo)])


def crear_xgboost(parametros):
    return crear_pipeline(XGBClassifier(
        **parametros, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=SEED
    ))


def main():
    parser = argparse.ArgumentParser(description="Orquestador de las Capas 1 y 2")
    parser.add_argument("--datos", action="store_true", help="regenera las particiones con get_data.py")
    parser.add_argument("--salida", help="carpeta para los artefactos (por defecto, las del proyecto)")
    args = parser.parse_args()

    raiz = Path(__file__).resolve().parent
    salida_modelos = Path(args.salida) if args.salida else raiz / "models" / "pipelines"
    salida_experimentos = Path(args.salida) if args.salida else raiz / "experiments"
    salida_modelos.mkdir(parents=True, exist_ok=True)
    salida_experimentos.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()

    if args.datos:
        paso("Capa 1: preparación de datos con get_data.py")
        subprocess.run([sys.executable, str(raiz / "data" / "get_data.py")], check=True)

    paso("Capa 1: carga de particiones")
    carpeta_splits = raiz / "data" / "splits"
    X_train, y_train = cargar(carpeta_splits / "train_70.csv")
    X_val, y_val = cargar(carpeta_splits / "val_15.csv")
    X_test, y_test = cargar(carpeta_splits / "test_15.csv")
    print(f"Entrenamiento: {len(X_train):,} | Validación: {len(X_val):,} | Prueba: {len(X_test):,}")

    paso("Capa 2: XGBoost con los parámetros de Optuna")
    ruta_parametros = raiz / "models" / "pipelines" / "mejores_parametros_gbdt.json"
    parametros = json.loads(ruta_parametros.read_text(encoding="utf-8"))["xgboost"]
    modelo_xgb = crear_xgboost(parametros)
    modelo_xgb.fit(X_train, y_train)

    paso("Capa 2: calibración Platt")
    modelo_calibrado = CalibratedClassifierCV(
        estimator=crear_xgboost(parametros),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        ensemble=False,
    )
    modelo_calibrado.fit(X_train, y_train)

    paso("Capa 2: umbral de menor costo en validación")
    prob_val = modelo_calibrado.predict_proba(X_val)[:, 1]
    umbrales = np.round(np.linspace(0.05, 0.95, 91), 2)
    costos = []
    for umbral in umbrales:
        tn, fp, fn, tp = confusion_matrix(y_val, (prob_val >= umbral).astype(int), labels=[0, 1]).ravel()
        costos.append(fn * COSTO_FN + fp * COSTO_FP)
    tabla_umbrales = pd.DataFrame({"umbral": umbrales, "costo": costos})
    mejor = tabla_umbrales.sort_values(["costo", "umbral"], ascending=[True, False]).iloc[0]
    umbral_final = float(mejor["umbral"])
    print(f"Umbral seleccionado: {umbral_final:.2f} (costo {mejor['costo']:,.1f})")

    paso("Guardando artefactos")
    joblib.dump(modelo_xgb, salida_modelos / "xgboost.pkl", compress=3)
    joblib.dump(modelo_calibrado, salida_modelos / "xgboost_calibrado.pkl", compress=3)
    politica = {
        "modelo": "models/pipelines/xgboost_calibrado.pkl",
        "metodo_calibracion": "Platt",
        "umbral": umbral_final,
        "costo_fn": COSTO_FN,
        "costo_fp": COSTO_FP,
        "seleccionado_con": "validacion",
    }
    (salida_experimentos / "politica_umbral.json").write_text(
        json.dumps(politica, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    prob_test = modelo_calibrado.predict_proba(X_test)[:, 1]
    resumen = {
        "PR_AUC_validacion": round(float(average_precision_score(y_val, prob_val)), 4),
        "Brier_validacion": round(float(brier_score_loss(y_val, prob_val)), 4),
        "PR_AUC_prueba": round(float(average_precision_score(y_test, prob_test)), 4),
        "Brier_prueba": round(float(brier_score_loss(y_test, prob_test)), 4),
        "umbral": umbral_final,
        "segundos": round(time.perf_counter() - inicio, 1),
    }
    (salida_experimentos / "resumen_pipeline.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print(json.dumps(resumen, indent=2))
    print(f"Artefactos guardados en: {salida_modelos}")


if __name__ == "__main__":
    main()
