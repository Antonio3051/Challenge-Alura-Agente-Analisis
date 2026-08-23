# =============================================================================
# app.py
#
# Interfaz web (Streamlit) del asistente logístico. Toda la lógica del agente
# está en `herramientas.py`; aquí solo se pinta la pantalla y se conecta el
# chat con el agente.
#
# Importante para entender el código: Streamlit vuelve a ejecutar este archivo
# COMPLETO cada vez que el usuario interactúa (cada mensaje, cada clic). Por eso
# todo lo caro (leer el CSV, construir el agente) va dentro de funciones con
# caché.
# =============================================================================

import io

import streamlit as st
import pandas as pd

from herramientas import RUTA_PDF_POLITICAS, crear_agente_analisis

# Configuración de la página. Debe llamarse UNA sola vez y antes que cualquier
# otro elemento de Streamlit.
st.set_page_config(page_title="Asistente de análisis logístico de 90m", layout="centered")
st.title("🚚 Asistente de análisis logístico de 90m")

# Descripción de la herramienta
st.info("""
Este asistente utiliza un agente, creado con Langchain, para ayudarte a explorar, analizar las entregas de mensajería:
    * Determina si un servicio por retraso aplica para descuento
    * Conocer el estatus individual de cada envío

""")

# Upload de CSV
st.markdown("### 📁 Realiza la carga de tu archivo CSV")
archivo_cargado = st.file_uploader("Selecciona un archivo CSV", type="csv", label_visibility="collapsed")


@st.cache_data(show_spinner=False)
def leer_csv(contenido: bytes) -> pd.DataFrame:
    """Convierte los bytes del archivo subido en un DataFrame.

    Se cachea por contenido: si el usuario sigue chateando sobre el mismo
    archivo, el CSV no se vuelve a parsear en cada rerun.
    """
    return pd.read_csv(io.BytesIO(contenido))


if archivo_cargado:
    contenido = archivo_cargado.getvalue()
    df_cargado = leer_csv(contenido)
    st.success("Archivo cargado exitosamente!")
    st.markdown("### 🔍 Primeras filas de tu conjunto de datos")
    st.dataframe(df_cargado.head())

    # El agente (y la lectura del PDF de políticas) se construye una sola vez
    # por archivo: `clave_datos` es la clave de caché, cambia si suben otro CSV.
    agente = crear_agente_analisis(
        df=df_cargado,
        ruta_pdf=RUTA_PDF_POLITICAS,
        clave_datos=f"{archivo_cargado.name}:{len(contenido)}",
    )

    # Manejo del historial de chat en Streamlit.
    # `st.session_state` es lo único que sobrevive entre reruns, así que ahí se
    # guardan los mensajes ya intercambiados.
    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

    # Se repinta la conversación completa en cada rerun.
    for mensaje in st.session_state.mensajes:
        with st.chat_message(mensaje["rol"]):
            st.markdown(mensaje["contenido"])

    # Entrada de usuario
    pregunta = st.chat_input("Ej: ¿Cuál es la colonia de Origen con más atrasos? o ¿Qué pasó con el servicio 87654321?")

    if pregunta:
        st.session_state.mensajes.append({"rol": "user", "contenido": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Analizando la información logística..."):
                # Ejecutar el orquestador. Si Groq falla (límite de uso, red,
                # modelo no disponible) se muestra el error como mensaje en
                # lugar de romper la app con un traceback.
                try:
                    salida = agente.invoke({"input": pregunta})["output"]
                except Exception as error:
                    salida = f"No pude completar la consulta: {error}"
                st.markdown(salida)

        st.session_state.mensajes.append({"rol": "assistant", "contenido": salida})
