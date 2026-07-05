import os
import io
import json
import platform

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from edge_impulse_linux.runner import ImpulseRunner

st.set_page_config(page_title="Clasificador EMG (Edge Impulse)", page_icon="💪", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.eim")

st.title("💪 Clasificador EMG: Actividad vs Basal")
st.caption("Modelo Edge Impulse (.eim) + señal EMG grabada con BITalino")


@st.cache_resource
def load_runner(model_path: str):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        st.error(
            "Este modelo .eim fue compilado para Linux x86_64. "
            "Corré esta app en WSL/Linux x86_64."
        )
        st.stop()

    if not os.path.exists(model_path):
        st.error(f"No encuentro el modelo en: {model_path}")
        st.stop()

    os.chmod(model_path, 0o755)

    runner = ImpulseRunner(model_path)
    model_info = runner.init()
    return runner, model_info


runner, model_info = load_runner(MODEL_PATH)
params = model_info["model_parameters"]

with st.expander("ℹ️ Info del modelo"):
    st.json(params)

WINDOW_SIZE = params["input_features_count"]  # muestras por ventana (ej. 1000)
SAMPLE_RATE = params["frequency"]  # Hz (ej. 1000)
LABELS = params["labels"]

st.write(f"**Clases:** {', '.join(LABELS)} — **Ventana:** {WINDOW_SIZE} muestras (~{WINDOW_SIZE / SAMPLE_RATE:.1f}s a {SAMPLE_RATE} Hz)")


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


uploaded = st.file_uploader("Subí el archivo .txt exportado por BITalino (OpenSignals)", type=["txt", "csv"])

if uploaded is not None:
    df, analog_cols, detected_rate = parse_bitalino_txt(uploaded.getvalue())

    st.write("**Vista previa del archivo:**")
    st.dataframe(df.head(10), use_container_width=True)

    if detected_rate:
        st.caption(f"Frecuencia de muestreo detectada en el archivo: {detected_rate} Hz (modelo espera {SAMPLE_RATE} Hz)")
        if int(detected_rate) != int(SAMPLE_RATE):
            st.warning(
                "⚠️ La frecuencia del archivo no coincide con la del modelo. "
                "Los resultados pueden no ser confiables si no se re-muestrea la señal."
            )

    col = st.selectbox("¿Qué columna es la señal EMG?", analog_cols)

    convert_mv = st.checkbox(
        "Convertir de ADC crudo a mV (fórmula BITalino EMG, resolución 10 bits)",
        value=False,
        help="Activalo solo si tu modelo fue entrenado con la señal en mV y no con el valor crudo del ADC.",
    )

    stride = st.slider(
        "Paso entre ventanas (muestras)",
        min_value=int(WINDOW_SIZE * 0.1),
        max_value=WINDOW_SIZE,
        value=WINDOW_SIZE,
        step=max(1, WINDOW_SIZE // 20),
        help=f"{WINDOW_SIZE} = ventanas sin solapamiento. Un valor menor da más ventanas (con solapamiento).",
    )

    if st.button("Clasificar señal"):
        signal = df[col].astype(float).to_numpy()

        if convert_mv:
            # EMG(mV) = ((ADC / 2^n - 1/2) * VCC / gain) * 1000 ; n=10 bits, VCC=3.3V, gain=1009 (BITalino EMG)
            n_bits = 10
            vcc = 3.3
            gain = 1009
            signal = ((signal / (2 ** n_bits) - 0.5) * vcc / gain) * 1000

        n_windows = max(0, (len(signal) - WINDOW_SIZE) // stride + 1)

        if n_windows == 0:
            st.error(
                f"La señal tiene {len(signal)} muestras, pero se necesitan al menos "
                f"{WINDOW_SIZE} para una ventana."
            )
        else:
            results = []
            progress = st.progress(0.0)
            for i in range(n_windows):
                start = i * stride
                window = signal[start:start + WINDOW_SIZE].tolist()
                res = runner.classify(window)
                scores = res["result"]["classification"]
                pred_label = max(scores, key=scores.get)
                results.append({
                    "ventana": i,
                    "inicio_muestra": start,
                    "tiempo_inicio_s": round(start / SAMPLE_RATE, 2),
                    "prediccion": pred_label,
                    **{f"prob_{k}": round(v, 3) for k, v in scores.items()},
                })
                progress.progress((i + 1) / n_windows)

            results_df = pd.DataFrame(results)

            # --- Gráfico 1: señal EMG en el tiempo con franjas de color por clasificación ---
            st.subheader("📈 Señal EMG con clasificación por ventana")

            time_axis = np.arange(len(signal)) / SAMPLE_RATE
            colors = {}
            palette = ["#EF553B", "#636EFA", "#00CC96", "#AB63FA", "#FFA15A"]
            for idx, lab in enumerate(LABELS):
                colors[lab] = palette[idx % len(palette)]

            fig = go.Figure()

            for _, row in results_df.iterrows():
                t0 = row["tiempo_inicio_s"]
                t1 = t0 + WINDOW_SIZE / SAMPLE_RATE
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
                yaxis_title="Valor" + (" (mV)" if convert_mv else " (ADC crudo)"),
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
else:
    st.info("Subí un archivo .txt de BITalino para clasificar la señal EMG.")
