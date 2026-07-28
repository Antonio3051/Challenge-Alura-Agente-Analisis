# 📦 Agente Inteligente de Análisis Logístico

Este proyecto implementa un Agente de Inteligencia Artificial diseñado para interactuar, analizar y extraer información de bases de datos logísticas (CSV) y documentos (PDF), de forma inicial solo contiene un docuemento de politicas de descuento. 
Por la naturaleza del archivo de politicas, y lo poco frecuente de la actualización, se carga como parte de los archivos del proyecto.
El archivo CSV con los datos se carga directamente en la interfaz de usuario para usar siempre la version más reciente. 

Utiliza un enfoque de razonamiento ReAct para procesar consultas en lenguaje natural, calcular métricas de nivel de servicio (KPIs) y consultar políticas operativas de forma autónoma.

## 🚀 Características Principales

*   **Análisis Exploratorio Natural:** Capacidad para procesar DataFrames de Pandas (cálculo de promedios, cruce de datos y filtrado de estatus de entrega).
*   **Consulta de Guías Específicas:** Extracción y limpieza de datos para localizar IDs de servicio exactos.
*   **Motor RAG integrado:** Búsqueda y recuperación de información sobre políticas de descuento y reglas de negocio.
*   **Interfaz Interactiva:** Aplicación web fácil de usar construida con Streamlit.
*   **DEPLOY:** Pagina WEB de Streamlit: https://challenge-alura-jose-antonio.streamlit.app/

## 🛠️ Stack Tecnológico

*   **Lenguaje:** Python 3.10+
*   **Framework de IA:** LangChain (Agente ReAct)
*   **LLM:** llama-3.1-8b-instant (vía Groq API)
*   **Análisis de Datos:** Pandas
*   **Base de Datos Vectorial:** FAISS
*   **Frontend:** Streamlit
