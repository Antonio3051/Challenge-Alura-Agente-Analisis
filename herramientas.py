# =============================================================================
# herramientas.py
#
# Aquí vive el "cerebro" de la aplicación: las herramientas que el agente puede
# usar y el agente mismo. `app.py` solo se encarga de la interfaz de Streamlit.
#
# Idea general:
#   1. El usuario escribe una pregunta en lenguaje natural.
#   2. El LLM decide QUÉ herramienta llamar y CON QUÉ argumentos.
#   3. La herramienta se ejecuta en Python (datos reales, sin inventar nada).
#   4. El LLM lee el resultado y redacta la respuesta final.
# =============================================================================

import os
import re

import pandas as pd
import streamlit as st
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_groq import ChatGroq

# Ruta al PDF de políticas. Es un documento fijo del proyecto (cambia poco),
# por eso viaja en el repo en lugar de subirse desde la interfaz.
RUTA_PDF_POLITICAS = "Data/Política de descuentos por retrasos.pdf"

# Modelo de Groq. Los modelos `gpt-oss` soportan "tool calling" nativo, que es
# lo que usa este agente. `reasoning_format="hidden"` evita que el modelo
# devuelva su razonamiento interno mezclado con la respuesta al usuario.
MODELO_LLM = "openai/gpt-oss-120b"

# Minutos prometidos al cliente: por encima de esto la entrega cuenta como atraso.
MINUTOS_PROMESA = 90


def obtener_clave_groq() -> str:
    """Devuelve la API key de Groq.

    Primero la busca en `st.secrets` (lo que usa Streamlit Cloud y el archivo
    local `.streamlit/secrets.toml`) y, si no existe, cae a la variable de
    entorno `GROQ_API_KEY`. Así el módulo también funciona fuera de Streamlit
    (por ejemplo en un script o en pruebas).
    """
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        clave = os.getenv("GROQ_API_KEY")
        if not clave:
            raise RuntimeError(
                "Falta GROQ_API_KEY: configúrala en .streamlit/secrets.toml o como variable de entorno."
            )
        return clave


@st.cache_data(show_spinner=False)
def cargar_politica(ruta_pdf: str) -> str:
    """Lee el PDF de políticas y devuelve su texto completo.

    El PDF son 3 páginas (~3 000 caracteres), así que cabe entero en el prompt:
    no hace falta trocearlo ni montar una base vectorial. `@st.cache_data` hace
    que el archivo se lea una sola vez y no en cada interacción del usuario.
    """
    documentos = PyPDFLoader(ruta_pdf).load()
    return "\n\n".join(doc.page_content for doc in documentos)


# `@st.cache_resource` guarda el objeto ya construido entre reruns de Streamlit.
# Es clave para el desempeño: Streamlit re-ejecuta TODO el script en cada
# mensaje del chat, y sin caché el agente (y la lectura del PDF) se reconstruía
# en cada pregunta. `hash_funcs` le dice a Streamlit que ignore el DataFrame al
# calcular la clave de caché (los DataFrames no son hasheables y además son
# grandes); la identidad del archivo viaja en `clave_datos`.
@st.cache_resource(show_spinner=False, hash_funcs={pd.DataFrame: lambda _df: None})
def crear_agente_analisis(df: pd.DataFrame, ruta_pdf: str, clave_datos: str = ""):
    """Construye el agente de análisis para un CSV concreto.

    Args:
        df: datos de entregas ya cargados en memoria.
        ruta_pdf: ruta al PDF de políticas de descuento.
        clave_datos: identificador del archivo subido (nombre:tamaño). Solo se
            usa como clave de caché: si el usuario sube otro CSV, cambia la
            clave y se construye un agente nuevo.
    """

    # --- 1. El modelo de lenguaje --------------------------------------------
    llm = ChatGroq(
        api_key=obtener_clave_groq(),
        model_name=MODELO_LLM,
        temperature=0,  # 0 = respuestas deterministas, sin creatividad
        reasoning_format="hidden",
    )

    # El texto de la política se lee una vez y se cierra sobre las herramientas.
    texto_politicas = cargar_politica(ruta_pdf)

    # --- 2. Las herramientas -------------------------------------------------
    # Cada función decorada con @tool se le ofrece al LLM. El docstring NO es
    # decorativo: es lo que el modelo lee para decidir cuándo usar la
    # herramienta, así que conviene que sea claro y corto.
    # Los nombres son breves a propósito: los modelos gpt-oss tienden a
    # truncar nombres largos y entonces la llamada falla.

    @tool
    def politicas_descuentos(pregunta: str) -> str:
        """Consulta reglas, porcentajes y excepciones de la política de descuentos."""
        # Se le pasa el documento completo como contexto y se le prohíbe salirse
        # de él, para que no responda de memoria.
        prompt_politicas = ChatPromptTemplate.from_template(
            "Responde estrictamente basado en este contexto:\n\n{context}\n\nPregunta: {input}"
        )
        cadena = prompt_politicas | llm
        return cadena.invoke({"context": texto_politicas, "input": pregunta}).content

    @tool
    def consulta_individual(id_servicio: str) -> str:
        """Devuelve el registro completo de un servicio a partir de su ID (ej. S12345678)."""
        # El modelo a veces envía el ID envuelto en texto o en JSON; con esta
        # expresión regular extraemos el patrón real: una S y 6-10 dígitos.
        coincidencia = re.search(r"[Ss]\d{6,10}", str(id_servicio))
        if coincidencia:
            id_limpio = coincidencia.group(0).upper()
        else:
            id_limpio = str(id_servicio).strip(" '\"\n\r{}").upper()

        # Normalizamos también la columna para que la comparación no falle por
        # espacios o mayúsculas.
        columna_id = df["ID_servicio"].astype(str).str.strip().str.upper()
        resultado = df[columna_id == id_limpio]

        if resultado.empty:
            return f"No se encontró el servicio con ID: {id_limpio}. Verifica que exista en la base de datos."
        return resultado.to_string()

    @tool
    def analisis_general(codigo_python: str) -> str:
        """Ejecuta código pandas sobre el DataFrame `df` y devuelve lo que imprima con print()."""
        # PythonAstREPLTool ejecuta el código con `df` ya disponible en su
        # espacio de nombres; devuelve la salida estándar del snippet.
        # Se pasa una copia porque el código generado por el modelo a veces
        # modifica columnas in-place (p. ej. `df['Fecha'] = pd.to_datetime(...)`)
        # y el DataFrame original vive dentro de la caché del agente.
        repl = PythonAstREPLTool(locals={"df": df.copy()})
        return repl.run(codigo_python)

    herramientas = [politicas_descuentos, consulta_individual, analisis_general]

    # --- 3. Las instrucciones del sistema ------------------------------------
    # Aquí se le explica al modelo el dominio y las trampas de estos datos
    # (formato de fecha, columnas con espacios, búsquedas de texto).
    columnas_df = ", ".join(df.columns.tolist())
    instrucciones = f"""Eres el Agente Inteligente Logístico de la empresa '90m', que entrega paquetes en la CDMX.

DATOS: tienes un DataFrame de pandas llamado `df` con las columnas: {columnas_df}.
Conoces la estructura, pero NO los datos: está prohibido inventar valores. Consulta siempre una herramienta antes de responder.

REGLAS DE ANÁLISIS:
- Una entrega tiene atraso si `Tiempo_entrega` > {MINUTOS_PROMESA}. Los minutos de retraso son `Tiempo_entrega` - {MINUTOS_PROMESA}.
- Fechas: el formato es DD/MM/YYYY. Usa `pd.to_datetime(df['Fecha'], dayfirst=True, errors='coerce')` y filtra por `.dt.month` / `.dt.year`; nunca busques nombres de meses como texto.
- Texto (Origen, Destino, Causa): nunca uses `==`; usa `.str.contains('palabra', case=False, na=False)`.
- Columnas con espacio se escriben tal cual: `df['Estatus entrega']`, `df['Nivel de servicio']`.
- Filtros múltiples: paréntesis en cada condición, `df[(cond1) & (cond2)]`.
- Nunca agrupes por `ID_servicio`: es la llave del registro.
- El código de `analisis_general` debe terminar imprimiendo el resultado con `print()`, y debe incluir `import pandas as pd` si usa pandas. En los textos de `print` no uses marcadores de f-string que apunten a variables inexistentes.

REGLAS DE RESPUESTA:
- Consulta de un servicio: indica fecha, origen y destino. Si llegó en tiempo, no agregues nada más.
- Si el servicio tuvo atraso: di los minutos de retraso, consulta `politicas_descuentos` con la causa registrada y señala si aplica descuento y de qué porcentaje (o por qué no aplica).
- Responde en español, breve y directo. No expliques qué herramientas usaste ni tus pasos intermedios.
- En cuanto tengas el dato que responde la pregunta, detente y responde: no agregues filtros que el usuario no pidió."""

    # `agent_scratchpad` es donde LangChain va acumulando las llamadas a
    # herramientas y sus resultados dentro de un mismo turno.
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", instrucciones),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    # --- 4. El agente y su ejecutor ------------------------------------------
    # `create_tool_calling_agent` usa el protocolo nativo de llamadas a función
    # del modelo (JSON), más fiable y rápido que el formato ReAct en texto.
    agente = create_tool_calling_agent(llm, herramientas, prompt)

    return AgentExecutor(
        agent=agente,
        tools=herramientas,
        verbose=True,             # imprime el razonamiento en la consola del servidor
        handle_parsing_errors=True,  # si el modelo responde mal formado, reintenta
        max_iterations=8,         # tope de ciclos herramienta→modelo
        max_execution_time=60,    # tope en segundos por pregunta
    )
