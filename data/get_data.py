"""
get_data.py - Preparación reproducible de datos (Hito 1, Equipo 2: Logística)

Reproduce desde el CSV original de DataCo:
  1. Agrupación de artículos en una fila por orden.
  2. Selección estratificada de 40,000 órdenes.
  3. Particiones 70/15/15 (entrenamiento, validación y prueba).
  4. Máscara semisupervisada 30/70 sobre entrenamiento.
  5. Archivos data/splits/*.csv y data/manifest.csv.

Fuente: DataCo Smart Supply Chain for Big Data Analysis, versión 5,
Mendeley Data. https://doi.org/10.17632/8gx2fvg2k6.5 (CC BY 4.0)

Uso:
  python data/get_data.py [ruta_del_csv_original]
  Sin argumento, busca DataCoSupplyChainDataset.csv en la carpeta que
  contiene a logistica_ami.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
N_ORDENES = 40_000
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
LABELED_FRACTION = 0.30
MAX_DATA_MB = 300
TARGET = "Late_delivery_risk"

raiz = Path(__file__).resolve().parent.parent
carpeta_data = raiz / "data"
carpeta_splits = carpeta_data / "splits"
carpeta_splits.mkdir(parents=True, exist_ok=True)

if len(sys.argv) > 1:
    ruta_csv = Path(sys.argv[1])
else:
    ruta_csv = raiz.parent / "DataCoSupplyChainDataset.csv"

if not ruta_csv.exists():
    sys.exit(f"No se encontró {ruta_csv}. Descárguelo de https://doi.org/10.17632/8gx2fvg2k6.5")

# 1. Carga del CSV original
try:
    df_original = pd.read_csv(ruta_csv, encoding="utf-8")
except UnicodeDecodeError:
    df_original = pd.read_csv(ruta_csv, encoding="latin1")

# 2. Una fila por orden
columnas_orden = [
    "Type",
    "Days for shipment (scheduled)",
    "Customer Segment",
    "Market",
    "Order Customer Id",
    "order date (DateOrders)",
    "Order City",
    "Order Country",
    "Order Region",
    "Order State",
    "Shipping Mode",
    "Late_delivery_risk",
]

consistencia = df_original.groupby("Order Id")[columnas_orden].nunique(dropna=False)
assert not consistencia.gt(1).any().any(), "Hay características que cambian dentro de una orden."

datos_orden = (
    df_original[["Order Id"] + columnas_orden]
    .drop_duplicates(subset="Order Id")
    .set_index("Order Id")
)

resumen_articulos = df_original.groupby("Order Id").agg(
    numero_lineas=("Order Item Id", "size"),
    unidades_totales=("Order Item Quantity", "sum"),
    productos_distintos=("Order Item Cardprod Id", "nunique"),
    categorias_distintas=("Category Id", "nunique")
)

df_ordenes = (
    datos_orden.join(resumen_articulos, validate="one_to_one")
    .reset_index()
    .sort_values("Order Id")
    .reset_index(drop=True)
)

# 3. Selección estratificada de 40,000 órdenes
df_proyecto, _ = train_test_split(
    df_ordenes,
    train_size=N_ORDENES,
    stratify=df_ordenes[TARGET],
    random_state=SEED
)

df_proyecto = df_proyecto.sort_values("Order Id").reset_index(drop=True)

# 4. Particiones 70/15/15
n_train = round(len(df_proyecto) * TRAIN_SIZE)
n_val = round(len(df_proyecto) * VAL_SIZE)

df_train, df_temporal = train_test_split(
    df_proyecto,
    train_size=n_train,
    stratify=df_proyecto[TARGET],
    random_state=SEED
)

df_val, df_test = train_test_split(
    df_temporal,
    train_size=n_val,
    stratify=df_temporal[TARGET],
    random_state=SEED
)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

assert set(df_train["Order Id"]).isdisjoint(df_val["Order Id"])
assert set(df_train["Order Id"]).isdisjoint(df_test["Order Id"])
assert set(df_val["Order Id"]).isdisjoint(df_test["Order Id"])

# 5. Máscara semisupervisada 30/70
n_etiquetadas = round(len(df_train) * LABELED_FRACTION)

ids_etiquetados, _ = train_test_split(
    df_train["Order Id"],
    train_size=n_etiquetadas,
    stratify=df_train[TARGET],
    random_state=SEED
)

df_train["etiquetada"] = df_train["Order Id"].isin(ids_etiquetados)
df_train["y_semi"] = df_train[TARGET].where(df_train["etiquetada"], -1)

# 6. Escritura de archivos
columnas_mascara = ["etiquetada", "y_semi"]

df_proyecto.to_csv(carpeta_data / "ordenes_40000.csv", index=False, encoding="utf-8-sig")
df_train.drop(columns=columnas_mascara).to_csv(carpeta_splits / "train_70.csv", index=False, encoding="utf-8-sig")
df_val.to_csv(carpeta_splits / "val_15.csv", index=False, encoding="utf-8-sig")
df_test.to_csv(carpeta_splits / "test_15.csv", index=False, encoding="utf-8-sig")
df_train[["Order Id"] + columnas_mascara].to_csv(carpeta_splits / "mascara_30_70.csv", index=False, encoding="utf-8-sig")

# 7. Manifiesto
fuente = "DataCo Smart Supply Chain v5 (Mendeley Data)"
licencia = "CC BY 4.0"
etiqueta = "Late_delivery_risk: 1 = entrega tardía; 0 = no marcada como tardía (incluye canceladas)"
etiqueta_mascara = "y_semi: 1/0 = etiqueta visible (30 %); -1 = etiqueta oculta (70 %)"

manifiesto = pd.DataFrame([
    {"ruta": "data/ordenes_40000.csv", "modalidad": "tabular", "split": "subconjunto_40000",
     "filas": len(df_proyecto), "fuente_open_data": fuente, "licencia": licencia, "ground_truth": etiqueta},
    {"ruta": "data/splits/train_70.csv", "modalidad": "tabular", "split": "train_70",
     "filas": len(df_train), "fuente_open_data": fuente, "licencia": licencia, "ground_truth": etiqueta},
    {"ruta": "data/splits/val_15.csv", "modalidad": "tabular", "split": "val_15",
     "filas": len(df_val), "fuente_open_data": fuente, "licencia": licencia, "ground_truth": etiqueta},
    {"ruta": "data/splits/test_15.csv", "modalidad": "tabular", "split": "test_15",
     "filas": len(df_test), "fuente_open_data": fuente, "licencia": licencia, "ground_truth": etiqueta},
    {"ruta": "data/splits/mascara_30_70.csv", "modalidad": "tabular", "split": "train_70_mascara_30_70",
     "filas": len(df_train), "fuente_open_data": fuente, "licencia": licencia, "ground_truth": etiqueta_mascara},
])

manifiesto["tamano_kb"] = [
    round((raiz / ruta).stat().st_size / 1024, 1)
    for ruta in manifiesto["ruta"]
]

manifiesto.to_csv(carpeta_data / "manifest.csv", index=False, encoding="utf-8-sig")

total_mb = sum(
    archivo.stat().st_size for archivo in carpeta_data.rglob("*") if archivo.is_file()
) / 1024**2
assert total_mb <= MAX_DATA_MB

print(f"Órdenes: {len(df_ordenes):,} -> subconjunto {len(df_proyecto):,}")
print(f"Train/Val/Test: {len(df_train):,} / {len(df_val):,} / {len(df_test):,}")
print(f"Etiquetadas: {n_etiquetadas:,} | Sin etiqueta: {len(df_train) - n_etiquetadas:,}")
print(f"Carpeta data: {total_mb:.2f} MB")
