import io

import streamlit as st
import pandas as pd
from herramientas import RUTA_PDF_POLITICAS, crear_agente_analisis

# Inicia la aplicación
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
    return pd.read_csv(io.BytesIO(contenido))


if archivo_cargado:
    contenido = archivo_cargado.getvalue()
    df_cargado = leer_csv(contenido)
    st.success("Archivo cargado exitosamente!")
    st.markdown("### 🔍 Primeras filas de tu conjunto de datos")
    st.dataframe(df_cargado.head())

    # El agente (y la lectura del PDF de políticas) se construye una sola vez por archivo
    agente = crear_agente_analisis(
        df=df_cargado,
        ruta_pdf=RUTA_PDF_POLITICAS,
        clave_datos=f"{archivo_cargado.name}:{len(contenido)}",
    )
    # Manejo del historial de chat en Streamlit
    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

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
                # Ejecutar el orquestador
                try:
                    salida = agente.invoke({"input": pregunta})["output"]
                except Exception as error:
                    salida = f"No pude completar la consulta: {error}"
                st.markdown(salida)

        st.session_state.mensajes.append({"rol": "assistant", "contenido": salida})