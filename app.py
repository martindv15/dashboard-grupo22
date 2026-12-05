import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Dashboard Mantenimiento Predictivo - Grupo 22", layout="wide")

SEED = 22
NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CAT_COLS = ["Type"]
FE_COLS = ["Temp_diff_K", "Power_W", "Overstrain_Nm_min"]


def agregar_variables_fisicas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power_W"] = out["Torque [Nm]"] * (out["Rotational speed [rpm]"] * 2 * np.pi / 60)
    out["Overstrain_Nm_min"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


@st.cache_resource
def entrenar_modelo_dashboard():
    url_uci = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    df_raw = pd.read_csv(url_uci)

    df_muestra, _ = train_test_split(
        df_raw, train_size=0.80, stratify=df_raw["Machine failure"], random_state=SEED
    )
    df_clean = df_muestra.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]).copy()

    X = df_clean.drop(columns=["Machine failure"])
    y = df_clean["Machine failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    X_train_fe = agregar_variables_fisicas(X_train)
    X_test_fe = agregar_variables_fisicas(X_test)

    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS + FE_COLS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    modelo = Pipeline(
        [
            ("prep", prep),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ]
    )
    modelo.fit(X_train_fe, y_train)

    y_pred = modelo.predict(X_test_fe)
    y_prob = modelo.predict_proba(X_test_fe)[:, 1]

    df_test_out = X_test_fe.copy()
    df_test_out["Machine_failure_real"] = y_test.values
    df_test_out["Prediccion_modelo"] = y_pred
    df_test_out["Probabilidad_falla"] = np.round(y_prob, 4)

    importances = modelo.named_steps["clf"].feature_importances_
    ohe_names = list(
        modelo.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CAT_COLS)
    )
    feat_names = NUM_COLS + FE_COLS + ohe_names
    imp_df = pd.DataFrame({"Variable": feat_names, "Importancia": importances}).sort_values("Importancia")

    metricas = {
        "Recall": round(float(recall_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred)), 4),
        "F1": round(float(f1_score(y_test, y_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
    }
    cm = confusion_matrix(y_test, y_pred)
    return modelo, df_test_out, metricas, cm, imp_df


modelo, df_test, metricas, cm, imp_df = entrenar_modelo_dashboard()

st.title("Mantenimiento Predictivo CNC — AI4I 2020 (Grupo 22)")
st.markdown(
    "**Usuario:** Jefe de Mantenimiento Industrial | **Fuente:** UCI AI4I 2020 (muestra estratificada 80%, semilla 22).  \n"
    "**Decisión a informar:** Priorizar inspecciones preventivas y cambios de herramienta antes de detenciones no planificadas."
)
st.info(
    "**Hallazgo e implicación:** El torque (`Torque [Nm]`), la velocidad rotacional (`Rotational speed [rpm]`) y el sobreesfuerzo "
    "acumulado (`Overstrain_Nm_min`) concentran el riesgo de falla, permitiendo activar alertas tempranas según umbral operativo."
)

tab1, tab2, tab3 = st.tabs(["1. Resultados del Modelo", "2. Exploración Interactiva", "3. Nuevo Registro"])

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Recall (Falla = 1)", f"{metricas['Recall']:.4f}")
    c2.metric("Precision (Falla = 1)", f"{metricas['Precision']:.4f}")
    c3.metric("F1-score (Falla = 1)", f"{metricas['F1']:.4f}")
    c4.metric("ROC-AUC", f"{metricas['ROC_AUC']:.4f}")
    c5.metric("PR-AUC", f"{metricas['PR_AUC']:.4f}")

    g1, g2 = st.columns(2)
    with g1:
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: Sin falla (0)", "Pred: Falla (1)"],
            y=["Real: Sin falla (0)", "Real: Falla (1)"],
            title="Matriz de Confusión — Conjunto de Prueba (30%)",
            labels=dict(x="Predicción", y="Valor real", color="Ciclos"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            "Interpretación y limitación: Muestra aciertos y errores en ciclos reservados; el desbalance (~3,4% fallas) "
            "y las fallas aleatorias impiden detectar el 100% de los casos."
        )

    with g2:
        fig_imp = px.bar(
            imp_df,
            x="Importancia",
            y="Variable",
            orientation="h",
            title="Importancia Relativa de Variables (Random Forest)",
            labels={"Importancia": "Importancia (Gini)", "Variable": "Variable"},
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("Interpretación: Variables físicas y operacionales con mayor peso en la predicción de fallas.")

with tab2:
    col1, col2 = st.columns(2)
    tipos = sorted(df_test["Type"].unique().tolist())
    tipos_sel = col1.multiselect("Control 1 — Filtrar por calidad de producto (Type):", tipos, default=tipos)
    umbral = col2.slider("Control 2 — Umbral de probabilidad para alerta:", 0.05, 0.95, 0.50, 0.05)

    if not tipos_sel:
        st.warning("Selecciona al menos una categoría en 'Type' (L, M o H) para visualizar los gráficos.")
    else:
        sub = df_test[df_test["Type"].isin(tipos_sel)].copy()
        sub["Alerta"] = (sub["Probabilidad_falla"] >= umbral).astype(int)

        k1, k2, k3 = st.columns(3)
        k1.metric("Ciclos filtrados", len(sub))
        k2.metric("Fallas reales", int(sub["Machine_failure_real"].sum()))
        k3.metric("Alertas activadas con umbral", int(sub["Alerta"].sum()))

        fig_sc = px.scatter(
            sub,
            x="Rotational speed [rpm]",
            y="Torque [Nm]",
            color="Probabilidad_falla",
            title="Torque [Nm] vs Velocidad Rotacional [rpm]",
            labels={
                "Rotational speed [rpm]": "Velocidad rotacional [rpm]",
                "Torque [Nm]": "Torque [Nm]",
                "Probabilidad_falla": "Prob. falla",
            },
        )
        st.plotly_chart(fig_sc, use_container_width=True)

with tab3:
    modo = st.radio("Modo de ingreso:", ["Formulario manual", "Carga de archivo CSV"], horizontal=True)
    cols_req = ["Type"] + NUM_COLS

    if modo == "Formulario manual":
        with st.form("form_nuevo"):
            a1, a2, a3 = st.columns(3)
            tipo_in = a1.selectbox("Type", ["L", "M", "H"])
            air_in = a2.number_input("Air temperature [K]", value=300.0, step=0.5)
            proc_in = a3.number_input("Process temperature [K]", value=310.0, step=0.5)

            b1, b2, b3 = st.columns(3)
            rpm_in = b1.number_input("Rotational speed [rpm]", value=1500.0, step=10.0)
            torque_in = b2.number_input("Torque [Nm]", value=40.0, step=1.0)
            wear_in = b3.number_input("Tool wear [min]", value=100.0, step=5.0)

            enviar = st.form_submit_button("Predecir")

        if enviar:
            if air_in <= 0 or proc_in <= 0 or proc_in < air_in or rpm_in <= 0 or torque_in < 0 or wear_in < 0:
                st.error(
                    "Dato inválido: verifica que temperaturas > 0, proceso >= aire, velocidad [rpm] > 0, "
                    "y torque y desgaste >= 0."
                )
            else:
                df_new = pd.DataFrame(
                    [
                        {
                            "Type": tipo_in,
                            "Air temperature [K]": float(air_in),
                            "Process temperature [K]": float(proc_in),
                            "Rotational speed [rpm]": float(rpm_in),
                            "Torque [Nm]": float(torque_in),
                            "Tool wear [min]": float(wear_in),
                        }
                    ]
                )
                df_new_fe = agregar_variables_fisicas(df_new)
                pred = int(modelo.predict(df_new_fe)[0])
                prob = float(modelo.predict_proba(df_new_fe)[0, 1])
                if pred == 1:
                    st.error(f"Predicción: **Falla (1)** — Probabilidad estimada: **{prob * 100:.2f}%**")
                else:
                    st.success(f"Predicción: **Sin falla (0)** — Probabilidad de falla: **{prob * 100:.2f}%**")
    else:
        archivo = st.file_uploader("Sube un archivo CSV con los 6 atributos", type=["csv"])
        if archivo is not None:
            try:
                df_csv = pd.read_csv(archivo)
                faltantes = [c for c in cols_req if c not in df_csv.columns]
                if faltantes:
                    st.error(f"CSV incompleto: faltan las columnas {faltantes}.")
                elif df_csv.empty:
                    st.error("El archivo CSV está vacío.")
                elif df_csv[cols_req].isnull().any().any():
                    st.error("El CSV contiene valores vacíos o nulos. Complétalos y vuelve a intentar.")
                elif not df_csv["Type"].isin(["L", "M", "H"]).all():
                    st.error("Dato inválido en 'Type': solo se permiten 'L', 'M' o 'H'.")
                else:
                    df_sub = df_csv[cols_req].copy()
                    for c in NUM_COLS:
                        df_sub[c] = pd.to_numeric(df_sub[c], errors="raise")
                    if (
                        (df_sub["Air temperature [K]"] <= 0).any()
                        or (df_sub["Process temperature [K]"] <= 0).any()
                        or (df_sub["Process temperature [K]"] < df_sub["Air temperature [K]"]).any()
                        or (df_sub["Rotational speed [rpm]"] <= 0).any()
                        or (df_sub["Torque [Nm]"] < 0).any()
                        or (df_sub["Tool wear [min]"] < 0).any()
                    ):
                        st.error("Dato inválido en el CSV: revisa temperaturas > 0, proceso >= aire, rpm > 0, torque >= 0 y desgaste >= 0.")
                    else:
                        df_fe_csv = agregar_variables_fisicas(df_sub)
                        df_csv["Prediccion"] = modelo.predict(df_fe_csv)
                        df_csv["Probabilidad_falla"] = np.round(modelo.predict_proba(df_fe_csv)[:, 1], 4)
                        st.success(f"Se procesaron {len(df_csv)} registros correctamente.")
                        st.dataframe(df_csv)
            except Exception as e:
                st.error(f"No se pudo procesar el archivo CSV: verifica el formato de los datos. Detalle: {e}")
