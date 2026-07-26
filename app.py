import streamlit as st
import pandas as pd
import os
from langchain_groq import ChatGroq
from herramientas import crear_agente_analisis

# Inicia la aplicación
st.set_page_config(page_title="Asistente de análisis logístico de 90m", layout="centered")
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

if archivo_cargado:
    df_cargado = pd.read_csv(archivo_cargado)
    st.success("Archivo cargado exitosamente!")
    st.markdown("### 🔍 Primeras filas de tu conjunto de datos")
    st.dataframe(df_cargado.head())

    # LLM
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    ruta_politica = "Data/Política de descuentos por retrasos.pdf"

    agente = crear_agente_analisis(df=df_cargado, ruta_pdf=ruta_politica)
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
                respuesta = agente.invoke({"input": pregunta})
                st.markdown(respuesta["output"])
                
        st.session_state.mensajes.append({"rol": "assistant", "contenido": respuesta["output"]})