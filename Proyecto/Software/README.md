# Clasificador EMG (Edge Impulse) + Streamlit

Esta app corre tu modelo `.eim` (exportado desde Edge Impulse) dentro de una interfaz
Streamlit para clasificar señal EMG grabada con BITalino, distinguiendo entre
**"actividad"** y **"basal"** ventana por ventana.

## Requisitos

- **Linux x86_64** (el `.eim` es un binario nativo compilado para esa arquitectura;
  no funciona en Windows, Mac ni Linux ARM sin recompilar/exportar de nuevo desde
  Edge Impulse para esa plataforma).
- Python 3.8+

## Setup

```bash
# 1. Copiá tu modelo a esta carpeta y renombralo (o cambiá MODEL_PATH en app.py)
cp leomachiavello_puc-project-1-linux-x86_64-v1-clasificador.eim model.eim

# 2. Creá un entorno virtual (recomendado)
python3 -m venv venv
source venv/bin/activate

# 3. Instalá dependencias
pip install -r requirements.txt

# 4. Dale permiso de ejecución al binario
chmod +x model.eim

# 5. Ejecuta la app
streamlit run app.py
```

Se va a abrir en `http://localhost:8501`.

## Notas

- La primera vez que corre, `ImageImpulseRunner.init()` puede tardar unos segundos
  (levanta el proceso del modelo y abre un socket local para comunicarse con él).
- Si tu modelo es de **detección de objetos** en vez de clasificación pura, la app
  ya contempla ese caso (`bounding_boxes`) y muestra las cajas detectadas.
- Si querés desplegarlo en un servidor (no localhost), corré:
  `streamlit run app.py --server.address 0.0.0.0 --server.port 8501`
- Si da error de "No such file or directory" al iniciar el runner, verificá que
  el `.eim` tenga permisos de ejecución (`chmod +x model.eim`) y que estés en
  Linux x86_64 (`uname -m` debe decir `x86_64`).
