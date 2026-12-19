
import json
from pathlib import Path

import joblib
import pandas as pd
import shap


class AMIBackendService:
    def __init__(self, raiz=None):
        raiz = Path(raiz) if raiz else Path(__file__).resolve().parents[2]

        self.modelo = joblib.load(raiz / "models" / "pipelines" / "xgboost_calibrado.pkl")
        politica = json.loads(
            (raiz / "experiments" / "politica_umbral.json").read_text(encoding="utf-8")
        )
        self.umbral = float(politica["umbral"])

        pipeline_xgb = self.modelo.calibrated_classifiers_[0].estimator
        self.preprocesador = pipeline_xgb.named_steps["prep"]
        self.explicador = shap.TreeExplainer(pipeline_xgb.named_steps["modelo"])
        self.columnas = list(pipeline_xgb.feature_names_in_)
        self.nombres_transformados = list(self.preprocesador.get_feature_names_out())

    def _preparar(self, orden):
        datos = dict(orden)
        if "order date (DateOrders)" in datos:
            fecha = pd.to_datetime(datos["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
            datos["dia_semana"] = fecha.dayofweek
            datos["mes"] = fecha.month
            datos["hora"] = fecha.hour

        faltantes = [col for col in self.columnas if col not in datos]
        if faltantes:
            raise ValueError(f"Faltan variables de la orden: {faltantes}")
        return pd.DataFrame([datos])[self.columnas]

    def predecir(self, orden, umbral=None, n_explicacion=5):
        umbral = self.umbral if umbral is None else float(umbral)
        entrada = self._preparar(orden)
        probabilidad = float(self.modelo.predict_proba(entrada)[0, 1])

        valores = self.explicador(self.preprocesador.transform(entrada)).values[0]
        aportes = pd.Series(valores, index=self.nombres_transformados)
        principales = aportes.loc[aportes.abs().nlargest(n_explicacion).index]

        return {
            "probabilidad_retraso": probabilidad,
            "umbral": umbral,
            "alerta": probabilidad >= umbral,
            "explicacion_shap": {k: round(float(v), 4) for k, v in principales.items()},
        }
