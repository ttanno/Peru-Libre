import os
import io
import json
import platform

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit_option_menu import option_menu

from edge_impulse_linux.runner import ImpulseRunner

st.set_page_config(page_title="Clasificador EMG (Edge Impulse)", page_icon="💪", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.eim")


# ---------------------------------------------------------------------------
# Barra de navegación superior
# ---------------------------------------------------------------------------
selected = option_menu(
    menu_title=None,
    options=["Inicio", "Clasificador", "Proyecto", "Contacto"],
    icons=["house", "activity", "clipboard-data", "envelope"],
    menu_icon="cast",
    default_index=0,
    orientation="horizontal",
)


# ---------------------------------------------------------------------------
# Funciones auxiliares del clasificador
# ---------------------------------------------------------------------------
@st.cache_resource
def load_runner(model_path: str):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        st.error(
            "Este modelo .eim fue compilado para Linux x86_64. "
            "Ejecuta esta app en WSL/Linux x86_64."
        )
        st.stop()

    if not os.path.exists(model_path):
        st.error(f"No encuentro el modelo en: {model_path}")
        st.stop()

    os.chmod(model_path, 0o755)

    runner = ImpulseRunner(model_path)
    model_info = runner.init()
    return runner, model_info


def parse_bitalino_txt(raw_bytes: bytes):
    """Parsea un archivo OpenSignals/BITalino .txt.
    Devuelve (df, columnas_analógicas, sampling_rate_detectado_o_None)."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()

    header_json = None
    data_start = 0

    for i, line in enumerate(lines):
        if line.startswith("#"):
            stripped = line.lstrip("#").strip()
            if stripped.startswith("{"):
                try:
                    header_json = json.loads(stripped)
                except json.JSONDecodeError:
                    pass
        else:
            if line.strip() != "":
                data_start = i
                break

    data_str = "\n".join(lines[data_start:])
    df = pd.read_csv(io.StringIO(data_str), sep=r"\s+", header=None, engine="python")

    columns = None
    sampling_rate = None
    if header_json:
        first_device = next(iter(header_json.values()))
        columns = first_device.get("column")
        sampling_rate = first_device.get("sampling rate")

    if columns and len(columns) == df.shape[1]:
        df.columns = columns
    else:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]

    # columnas analógicas típicas: empiezan con "A" (A1, A2, ...)
    analog_cols = [c for c in df.columns if str(c).upper().startswith("A")]
    if not analog_cols:
        analog_cols = list(df.columns)

    return df, analog_cols, sampling_rate


def render_clasificador():
    st.title("💪 Clasificador EMG: Actividad vs Basal")
    st.caption("Modelo Edge Impulse (.eim) + señal EMG grabada con BITalino")

    runner, model_info = load_runner(MODEL_PATH)
    params = model_info["model_parameters"]

    with st.expander("ℹ️ Info del modelo"):
        st.json(params)

    window_size = params["input_features_count"]  # muestras por ventana (ej. 1000)
    sample_rate = params["frequency"]  # Hz (ej. 1000)
    labels = params["labels"]

    st.write(
        f"**Clases:** {', '.join(labels)} — **Ventana:** {window_size} muestras "
        f"(~{window_size / sample_rate:.1f}s a {sample_rate} Hz)"
    )

    uploaded = st.file_uploader("Sube el archivo .txt exportado por BITalino (OpenSignals)", type=["txt", "csv"])

    if uploaded is None:
        st.info("Sube un archivo .txt de BITalino para clasificar la señal EMG.")
        return

    df, analog_cols, detected_rate = parse_bitalino_txt(uploaded.getvalue())

    st.write("**Vista previa del archivo:**")
    st.dataframe(df.head(10), use_container_width=True)

    if detected_rate:
        st.caption(f"Frecuencia de muestreo detectada en el archivo: {detected_rate} Hz (modelo espera {sample_rate} Hz)")
        if int(detected_rate) != int(sample_rate):
            st.warning(
                "⚠️ La frecuencia del archivo no coincide con la del modelo. "
                "Los resultados pueden no ser confiables si no se re-muestrea la señal."
            )

    col = st.selectbox("¿Qué columna es la señal EMG?", analog_cols)

    stride = st.slider(
        "Paso entre ventanas (muestras)",
        min_value=int(window_size * 0.1),
        max_value=window_size,
        value=window_size,
        step=max(1, window_size // 20),
        help=f"{window_size} = ventanas sin solapamiento. Un valor menor da más ventanas (con solapamiento).",
    )

    if not st.button("Clasificar señal"):
        return

    signal = df[col].astype(float).to_numpy()
    n_windows = max(0, (len(signal) - window_size) // stride + 1)

    if n_windows == 0:
        st.error(
            f"La señal tiene {len(signal)} muestras, pero se necesitan al menos "
            f"{window_size} para una ventana."
        )
        return

    results = []
    progress = st.progress(0.0)
    for i in range(n_windows):
        start = i * stride
        window = signal[start:start + window_size].tolist()
        res = runner.classify(window)
        scores = res["result"]["classification"]
        pred_label = max(scores, key=scores.get)
        results.append({
            "ventana": i,
            "inicio_muestra": start,
            "tiempo_inicio_s": round(start / sample_rate, 2),
            "prediccion": pred_label,
            **{f"prob_{k}": round(v, 3) for k, v in scores.items()},
        })
        progress.progress((i + 1) / n_windows)

    results_df = pd.DataFrame(results)

    # --- Gráfico 1: señal EMG en el tiempo con franjas de color por clasificación ---
    st.subheader("📈 Señal EMG con clasificación por ventana")

    time_axis = np.arange(len(signal)) / sample_rate
    colors = {}
    palette = ["#EF553B", "#636EFA", "#00CC96", "#AB63FA", "#FFA15A"]
    for idx, lab in enumerate(labels):
        colors[lab] = palette[idx % len(palette)]

    fig = go.Figure()

    for _, row in results_df.iterrows():
        t0 = row["tiempo_inicio_s"]
        t1 = t0 + window_size / sample_rate
        fig.add_vrect(
            x0=t0, x1=t1,
            fillcolor=colors.get(row["prediccion"], "#CCCCCC"),
            opacity=0.18, line_width=0,
        )

    fig.add_trace(go.Scatter(
        x=time_axis, y=signal,
        mode="lines", line=dict(color="#2b2b2b", width=1),
        name="Señal EMG", hovertemplate="t=%{x:.2f}s<br>valor=%{y}<extra></extra>",
    ))

    fig.update_layout(
        xaxis_title="Tiempo (s)",
        yaxis_title="Valor (ADC crudo)",
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    legend_html = "".join(
        f'<span style="background:{colors.get(l, "#CCCCCC")};opacity:0.5;padding:2px 10px;'
        f'border-radius:4px;margin-right:8px;">{l}</span>'
        for l in results_df["prediccion"].unique()
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    # --- Gráfico 2: dona con % de tiempo por clase ---
    st.subheader("🍩 Distribución de tiempo")
    counts = results_df["prediccion"].value_counts()
    donut = go.Figure(data=[go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker=dict(colors=[colors.get(l, "#CCCCCC") for l in counts.index]),
    )])
    donut.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(donut, use_container_width=True)

    # --- Gráfico 3: confianza del modelo por ventana ---
    prob_cols = [c for c in results_df.columns if c.startswith("prob_")]
    if prob_cols:
        st.subheader("📊 Confianza del modelo por ventana")
        conf_fig = go.Figure()
        for pc in prob_cols:
            label_name = pc.replace("prob_", "")
            conf_fig.add_trace(go.Bar(
                x=results_df["tiempo_inicio_s"],
                y=results_df[pc],
                name=label_name,
                marker_color=colors.get(label_name, "#CCCCCC"),
            ))
        conf_fig.update_layout(
            barmode="stack",
            xaxis_title="Tiempo (s)",
            yaxis_title="Probabilidad",
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(conf_fig, use_container_width=True)

    # --- Tabla detallada (colapsable) ---
    with st.expander("📋 Ver tabla de resultados por ventana"):
        st.dataframe(results_df, use_container_width=True)


def render_inicio():
    st.title("💪 Proyecto ISB: Clasificación de EMG")
    st.write(
        "Bienvenido/a. Esta app usa un modelo de Machine Learning entrenado en "
        "Edge Impulse para clasificar señales de electromiografía (EMG) capturadas "
        "con BITalino, distinguiendo entre **actividad muscular** y **estado basal**."
    )
    st.markdown("Usa la barra de arriba para navegar: sube tu archivo `.txt` en **Clasificador** para probarlo.")


def render_proyecto():
    st.title("📋 Sobre el proyecto")
    st.write(
        "Este espacio ha sido creado con el propósito de documentar el desarrollo de nuestro "
        "proyecto académico, así como los conocimientos adquiridos durante el estudio de la "
        "adquisición, procesamiento y análisis de señales biomédicas."
        "\n\nA lo largo del curso trabajaremos con herramientas de programación, "
        "instrumentación electrónica y técnicas de procesamiento digital de señales para "
        "comprender el funcionamiento de diferentes sistemas biomédicos. En este repositorio "
        "se registrarán los avances del proyecto, códigos fuente, reportes, resultados "
        "experimentales y documentación técnica generada por el equipo."
        "\n\nNuestro objetivo es aplicar los conceptos aprendidos en clase para desarrollar "
        "soluciones tecnológicas orientadas al área de la salud, fortaleciendo competencias "
        "en ingeniería biomédica, análisis de datos y diseño de sistemas de adquisición de "
        "bioseñales."
    )


EQUIPO = [
    {
        "nombre": "ALLEN STIRS CHAVEZ RIVAS",
        "email": "allen.chavez@upch.pe",
        "foto": "media/image2.png",
        "bio": (
            "A la fecha del 2026, soy estudiante de pregrado de la carrera de Ingeniería "
            "Biomédica PUCP-UPCH del 7mo ciclo. Tengo un profundo interés en las áreas de "
            "ingeniería de tejidos y biomateriales; también, me interesa los ámbitos de "
            "investigación e industria dentro de mi carrera. Adicionalmente, tengo interés "
            "en participar en proyectos de diferentes ramas y así ampliar mis conocimientos "
            "en esta amplia carrera. Decidí estudiar Ingeniería Biomédica para ayudar a las "
            "personas a poder ampliar su acceso a la salud y a la par mejorar los sistemas "
            "de salud."
        ),
    },
    {
        "nombre": "LUIS PLASENCIA",
        "email": "luis.plasencia@upch.edu.pe",
        "foto": "media/image3.png",
        "bio": (
            "A la fecha del 2026, soy estudiante de pregrado de la carrera de Ingeniería "
            "Biomédica PUCP-UPCH del 7mo ciclo. Tengo un profundo interés en las áreas de "
            "ingeniería clínica, dispositivos médicos, biomecánica, procesamiento de señales "
            "e investigación biomédica. Además, me interesa el diseño mecánico, la "
            "programación y la aplicación de la ingeniería para resolver problemas reales "
            "del sistema de salud. Decidí estudiar Ingeniería Biomédica con el objetivo de "
            "contribuir al desarrollo de tecnologías que mejoren la calidad de vida de las "
            "personas y el acceso a la atención médica."
        ),
    },
    {
        "nombre": "ANDRÉ ALEXIS PALOMINO MOZO",
        "email": "andre.palomino@upch.pe",
        "foto": "media/image4.png",
        "bio": (
            "A la fecha del 2026, soy estudiante de pregrado de la carrera de Ingeniería "
            "Biomédica PUCP-UPCH del 7mo ciclo. Tengo un profundo interés en las áreas de "
            "ingeniería de tejidos y biomateriales, señales e imágenes e ingeniería clínica; "
            "también, me interesa los ámbitos de investigación e industria dentro de mi "
            "carrera. Adicionalmente, tengo interés en matemáticas puras y aplicadas. Decidí "
            "estudiar Ingeniería Biomédica para ayudar a las personas y mejorar los sistemas "
            "de salud."
        ),
    },
    {
        "nombre": "Leonardo Macchiavello",
        "email": "leonardo.machiavello@upch.pe",
        "foto": "media/image5.png",
        "bio": (
            "A la fecha del 2026, soy estudiante de pregrado de la carrera de Ingeniería "
            "Biomédica. Tengo un profundo interés en las áreas de tecnología médica, "
            "innovación en salud, procesamiento de señales y desarrollo de dispositivos "
            "biomédicos. Asimismo, me interesan la investigación y la aplicación de la "
            "ingeniería para resolver problemas reales en el ámbito sanitario. Decidí "
            "estudiar Ingeniería Biomédica porque me motiva contribuir al desarrollo de "
            "soluciones tecnológicas que mejoren la calidad de vida de las personas y "
            "fortalezcan los sistemas de salud."
        ),
    },
    {
        "nombre": "ALESSANDRO FELIX",
        "email": "alessandro.felix@upch.pe",
        "foto": "media/image6.png",
        "bio": (
            "Me apasiona el uso de la ingeniería para comprender y resolver problemas "
            "complejos relacionados con la salud. Actualmente curso el séptimo ciclo de "
            "Ingeniería Biomédica PUCP-UPCH y tengo especial interés en el procesamiento "
            "digital de señales, la biomecánica, el modelado de sistemas y los "
            "biomateriales. Disfruto participar en proyectos que combinen análisis, diseño "
            "e innovación, especialmente aquellos que representan retos técnicos y "
            "oportunidades de aprendizaje."
        ),
    },
]

PROFESORES = [
    "Moisés Stevend Meza Rodriguez",
    "José Alonso Caceres Del Aguila",
]


def render_contacto():
    st.title("✉️ Contacto")
    st.write("Integrantes del equipo:")

    for miembro in EQUIPO:
        col_foto, col_texto = st.columns([1, 3])
        with col_foto:
            foto_path = os.path.join(os.path.dirname(__file__), miembro["foto"])
            if os.path.exists(foto_path):
                st.image(foto_path, use_container_width=True)
            else:
                st.write("📷")
        with col_texto:
            st.markdown(f"**{miembro['nombre']}**")
            st.markdown(f"✉️ {miembro['email']}")
            st.markdown(f"**Acerca de mí:** {miembro['bio']}")
        st.divider()

    st.subheader("Profesores del curso")
    for profesor in PROFESORES:
        st.markdown(f"- {profesor}")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if selected == "Inicio":
    render_inicio()
elif selected == "Clasificador":
    render_clasificador()
elif selected == "Proyecto":
    render_proyecto()
elif selected == "Contacto":
    render_contacto()
