
import importlib.util
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

RAIZ = Path(__file__).resolve().parents[1]
FORMATO_FECHA = "%m/%d/%Y %H:%M"

PETROLEO = "#426871"
AZUL_GRIS = "#8AAFC0"
CORAL = "#D65A58"
SUAVE = "#EAF1F4"
TEXTO = "#1F2D33"

especificacion = importlib.util.spec_from_file_location(
    "ami_backend_service", RAIZ / "backend" / "services" / "ami_backend_service.py"
)
modulo_backend = importlib.util.module_from_spec(especificacion)
especificacion.loader.exec_module(modulo_backend)

servicio = modulo_backend.AMIBackendService(RAIZ)
ordenes = pd.read_csv(RAIZ / "data" / "splits" / "val_15.csv", encoding="utf-8-sig").set_index("Order Id")
mapa = pd.read_csv(RAIZ / "experiments" / "mapa_errores_manifolds.csv", encoding="utf-8-sig")
mapa = mapa.merge(ordenes[["Shipping Mode"]], left_on="Order Id", right_index=True)

ESTADOS = {
    "VN": ("Sin marca, sin alerta", "#8AAFC0"),
    "VP": ("Retraso detectado", "#D65A58"),
    "FP": ("Falsa alerta", "#D6A34A"),
    "FN": ("Retraso no detectado", "#77649A"),
}
FILTRO_CASO = {"Todos": None, "Falsa alerta": "FP", "Retraso detectado": "VP",
               "Sin retraso ni alerta": "VN"}
MODOS_ENVIO = ["Same Day", "First Class", "Second Class", "Standard Class"]
CASOS = {"Same Day temprano": "76538",
         "Falsa alerta Standard": "1147",
         "Falsa alerta Same Day": "51763"}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
rng = np.random.default_rng()
plt.rcParams.update({"font.size": 8, "text.color": TEXTO, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO, "ytick.color": TEXTO})


def hora_de(orden):
    return int(pd.to_datetime(orden["order date (DateOrders)"], format=FORMATO_FECHA).hour)


def valores_reales(order_id):
    orden = ordenes.loc[int(order_id)]
    return orden["Shipping Mode"], hora_de(orden)


def orden_aleatoria(caso, modo, actual):
    candidatos = mapa
    if FILTRO_CASO[caso]:
        candidatos = candidatos[candidatos["resultado"] == FILTRO_CASO[caso]]
    if modo != "Todos":
        candidatos = candidatos[candidatos["Shipping Mode"] == modo]
    ids = [str(i) for i in candidatos["Order Id"] if str(i) != actual]
    if not ids:
        gr.Warning("No hay órdenes con esos filtros.")
        return actual
    return str(rng.choice(ids))


def tabla_datos(orden):
    fecha = pd.to_datetime(orden["order date (DateOrders)"], format=FORMATO_FECHA)
    envio = (f"Modo: **{orden['Shipping Mode']}**<br>"
             f"Días programados: **{orden['Days for shipment (scheduled)']}**<br>"
             f"Fecha: **{DIAS[fecha.dayofweek]} {fecha:%d/%m/%Y}**<br>"
             f"Hora: **{fecha.hour}:00**")
    destino = (f"Mercado: **{orden['Market']}**<br>"
               f"Región: **{orden['Order Region']}**<br>"
               f"País: **{orden['Order Country']}**<br>"
               f"Ciudad: **{orden['Order City']}, {orden['Order State']}**")
    pedido = (f"Líneas: **{orden['numero_lineas']}**<br>"
              f"Unidades: **{orden['unidades_totales']}**<br>"
              f"Productos distintos: **{orden['productos_distintos']}**<br>"
              f"Categorías distintas: **{orden['categorias_distintas']}**")
    cliente = (f"Tipo de pago: **{orden['Type']}**<br>"
               f"Segmento: **{orden['Customer Segment']}**")
    return ("| Envío | Destino | Pedido | Cliente |\n|---|---|---|---|\n"
            f"| {envio} | {destino} | {pedido} | {cliente} |")


def grafica_shap(explicacion):
    aportes = pd.Series(explicacion).sort_values()
    fig, eje = plt.subplots(figsize=(6, 3.3))
    eje.barh(aportes.index, aportes.values,
             color=[CORAL if v > 0 else PETROLEO for v in aportes.values])
    eje.axvline(0, color="#777777", linewidth=1)
    eje.set_xlabel("baja el riesgo  <  0  >  sube el riesgo")
    eje.spines[["top", "right"]].set_visible(False)
    eje.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    return fig


def grafica_mapa(order_id):
    fig = go.Figure()
    for estado in ["VN", "VP", "FP", "FN"]:
        grupo = mapa[mapa["resultado"] == estado]
        if len(grupo):
            nombre, color = ESTADOS[estado]
            tamano = 5 if estado in ["VN", "VP"] else 6
            fig.add_trace(go.Scattergl(
                x=grupo["t-SNE_x"], y=grupo["t-SNE_y"], mode="markers", name=nombre, meta=tamano,
                marker=dict(size=tamano, color=color,
                            opacity=0.55 if estado in ["VN", "VP"] else 0.75),
                customdata=grupo[["Order Id", "Shipping Mode", "probabilidad_retraso"]].to_numpy(),
                hovertemplate=("Orden %{customdata[0]}<br>%{customdata[1]}<br>"
                               "Probabilidad %{customdata[2]:.1%}<extra>" + nombre + "</extra>"),
            ))
    punto = mapa[mapa["Order Id"] == order_id]
    fig.add_trace(go.Scatter(
        x=punto["t-SNE_x"], y=punto["t-SNE_y"], mode="markers", name="Esta orden", meta=18,
        marker=dict(symbol="star", size=18, color=TEXTO, line=dict(color="white", width=1.5)),
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=330, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=12, color=TEXTO), dragmode="zoom",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        legend=dict(orientation="h", x=0, y=-0.02, xanchor="left", yanchor="top",
                    font=dict(size=12), itemsizing="constant"),
    )
    return fig


def analizar(order_id, umbral, modo_envio, hora):
    order_id = int(order_id)
    orden_real = ordenes.loc[order_id].to_dict()
    modo_real, hora_real = valores_reales(order_id)

    orden = dict(orden_real)
    fecha = pd.to_datetime(orden["order date (DateOrders)"], format=FORMATO_FECHA)
    orden["order date (DateOrders)"] = fecha.replace(hour=int(hora)).strftime(FORMATO_FECHA)
    orden["Shipping Mode"] = modo_envio

    respuesta = servicio.predecir(orden, umbral=umbral)
    real = "retraso" if orden_real["Late_delivery_risk"] == 1 else "sin retraso"
    estado = (f"<span style='color:{CORAL}'>ALERTA DE RETRASO</span>" if respuesta["alerta"]
              else f"<span style='color:{PETROLEO}'>Sin alerta</span>")

    texto = (
        f"### {estado} &nbsp;·&nbsp; {respuesta['probabilidad_retraso']:.1%}\n"
        f"Orden **{order_id}** &nbsp;·&nbsp; Umbral **{respuesta['umbral']:.2f}** "
        f"&nbsp;·&nbsp; Resultado real: **{real}**"
    )
    if modo_envio != modo_real or int(hora) != hora_real:
        texto += (f" &nbsp;·&nbsp; *Probando: {modo_envio}, {int(hora)}:00 "
                  "(los datos y el mapa muestran la orden original)*")

    return (texto, tabla_datos(orden_real),
            grafica_shap(respuesta["explicacion_shap"]), grafica_mapa(order_id))


CSS = f"""
.sin-numero input[type=number], .sin-numero button {{display: none !important;}}
.gradio-container {{max-width: 100% !important;}}
.panel {{display: flex !important; flex-direction: column !important;}}
.caja {{flex-grow: 1 !important; background: transparent !important;}}
.separado {{border-left: 4px solid {PETROLEO} !important; padding-left: 16px !important;}}
.seccion {{margin-top: 14px !important; padding-top: 14px !important;
           border-top: 2px solid {AZUL_GRIS} !important;}}
th {{background: {PETROLEO} !important; color: white !important;}}
"""

PLOTLY_CDN = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'

SCRIPT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.href = url.href;
    return;
  }

  const conectar = (gd) => {
    if (gd.dataset.zoomConectado || !gd.on || !window.Plotly) return;
    gd.dataset.zoomConectado = "1";
    gd.on("plotly_relayout", () => {
      const rango = gd._fullLayout.xaxis.range;
      const ancho = Math.abs(rango[1] - rango[0]);
      if (!gd._anchoInicial || gd.layout.xaxis.autorange) gd._anchoInicial = ancho;
      const factor = Math.min(Math.pow(gd._anchoInicial / ancho, 0.6), 5);
      const tamanos = gd.data.map(t => (t.meta || 6) * factor);
      window.Plotly.restyle(gd, {"marker.size": tamanos});
    });
  };

  new MutationObserver(() => {
    document.querySelectorAll(".js-plotly-plot").forEach(conectar);
  }).observe(document.body, {childList: true, subtree: true});
}
"""

TEMA = gr.themes.Soft(neutral_hue="slate", text_size="sm", spacing_size="sm", radius_size="sm").set(
    body_text_color=TEXTO,
    block_label_background_fill=SUAVE,
    block_label_text_color=PETROLEO,
    block_title_background_fill=SUAVE,
    block_title_text_color=PETROLEO,
    button_primary_background_fill=PETROLEO,
    button_primary_background_fill_hover="#35565E",
    button_primary_text_color="white",
    checkbox_background_color_selected=PETROLEO,
    checkbox_label_background_fill_selected=SUAVE,
    checkbox_label_text_color_selected=PETROLEO,
    slider_color=PETROLEO,
)

with gr.Blocks(title="Riesgo de retraso en envíos", theme=TEMA, css=CSS,
               js=SCRIPT, head=PLOTLY_CDN) as demo:
    gr.Markdown("## Riesgo de retraso en envíos <small>· XGBoost calibrado (Platt)</small>")
    entrada_id = gr.Textbox(value=CASOS["Same Day temprano"], visible=False)

    with gr.Row(equal_height=True):
        with gr.Column(scale=5, elem_classes="panel"):
            gr.Markdown("**1. Elegir una orden**")
            with gr.Group(elem_classes="caja"):
                with gr.Row():
                    filtro_caso = gr.Radio(list(FILTRO_CASO), value="Todos", label="Tipo de caso (umbral 0.23)")
                    filtro_modo = gr.Radio(["Todos"] + MODOS_ENVIO, value="Todos", label="Modo de envío")
                with gr.Row():
                    boton_aleatoria = gr.Button("Orden aleatoria", variant="primary", size="sm")
                    botones_casos = {nombre: gr.Button(nombre, size="sm") for nombre in CASOS}

        with gr.Column(scale=3, elem_classes=["panel", "separado"]):
            gr.Markdown("**2. Probar cambios**")
            with gr.Group(elem_classes="caja"):
                entrada_modo = gr.Radio(MODOS_ENVIO, label="Modo de envío")
                entrada_hora = gr.Slider(0, 23, step=1, label="Hora de la orden", elem_classes="sin-numero")

        with gr.Column(scale=2, elem_classes=["panel", "separado"]):
            gr.Markdown("**3. Política de alerta**")
            with gr.Group(elem_classes="caja"):
                entrada_umbral = gr.Slider(0.05, 0.95, value=servicio.umbral, step=0.01,
                                           label="Umbral de alerta", elem_classes="sin-numero")

    with gr.Column(elem_classes="seccion"):
        salida_texto = gr.Markdown()
        salida_datos = gr.Markdown()

    with gr.Row(elem_classes="seccion"):
        salida_shap = gr.Plot(label="Por qué: aportes SHAP")
        salida_mapa = gr.Plot(label="Dónde está: mapa t-SNE (arrastra para hacer zoom, doble clic para volver)")

    entradas = [entrada_id, entrada_umbral, entrada_modo, entrada_hora]
    salidas = [salida_texto, salida_datos, salida_shap, salida_mapa]

    boton_aleatoria.click(orden_aleatoria, [filtro_caso, filtro_modo, entrada_id], entrada_id)
    for nombre, boton in botones_casos.items():
        boton.click(lambda id_caso=CASOS[nombre]: id_caso, None, entrada_id)

    entrada_id.change(valores_reales, entrada_id, [entrada_modo, entrada_hora]).then(analizar, entradas, salidas)
    entrada_modo.input(analizar, entradas, salidas)
    entrada_hora.release(analizar, entradas, salidas)
    entrada_umbral.release(analizar, entradas, salidas)
    demo.load(valores_reales, entrada_id, [entrada_modo, entrada_hora]).then(analizar, entradas, salidas)

if __name__ == "__main__":
    demo.launch()
