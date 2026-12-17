
from pathlib import Path

import joblib
import pandas as pd


class AMIBackendService:
    def __init__(self, ruta_modelo=None):
        raiz = Path(__file__).resolve().parents[2]
        if ruta_modelo is None:
            ruta_modelo = raiz / "models" / "pipelines" / "xgboost.pkl"

        self.modelo = joblib.load(ruta_modelo)
        self.columnas = list(self.modelo.feature_names_in_)

    def predecir(self, orden):
        datos = dict(orden)

        if "order date (DateOrders)" in datos:
            fecha = pd.to_datetime(
                datos["order date (DateOrders)"],
                format="%m/%d/%Y %H:%M"
            )
            datos["dia_semana"] = fecha.dayofweek
            datos["mes"] = fecha.month
            datos["hora"] = fecha.hour

        faltantes = [col for col in self.columnas if col not in datos]
        if faltantes:
            raise ValueError(f"Faltan variables de la orden: {faltantes}")

        entrada = pd.DataFrame([datos])[self.columnas]
        probabilidad = float(self.modelo.predict_proba(entrada)[0, 1])

        return {
            "probabilidad_retraso": probabilidad,
            "alerta_umbral_05": probabilidad >= 0.50
        }
