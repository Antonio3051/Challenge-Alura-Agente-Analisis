# Importamos 

import os
import pandas as pd
import re
import streamlit as st
from langchain_core.tools import tool
from langchain_classic.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.agents import create_react_agent

RUTA_PDF_POLITICAS = "Data/Política de descuentos por retrasos.pdf"


def obtener_clave_groq() -> str:
    """Toma la clave de st.secrets y, si no está configurada, del entorno."""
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
    """Lee el PDF de políticas una sola vez y devuelve su texto completo."""
    documentos = PyPDFLoader(ruta_pdf).load()
    return "\n\n".join(doc.page_content for doc in documentos)


# Definimos las herramientas
@st.cache_resource(show_spinner=False, hash_funcs={pd.DataFrame: lambda _df: None})
def crear_agente_analisis(df: pd.DataFrame, ruta_pdf: str, clave_datos: str = ""):
    """Construye el agente. Se cachea por `clave_datos` (identidad del CSV cargado)."""

    llm = ChatGroq(
        api_key=obtener_clave_groq(),
        model_name="llama-3.1-8b-instant",
        temperature=0,
    )
    llm_con_stoper = llm.bind(stop=["\nObservation:", "Observation:"])

    texto_politicas = cargar_politica(ruta_pdf)

    # Herramienta 1: Para consultar las políticas (PDF)
    @tool
    def herramienta_politicas_rag(pregunta: str) -> str:
        """
        Úsala para consultar reglas, descuentos y excepciones del PDF.
        """
        prompt_politicas = ChatPromptTemplate.from_template(
            "Responde estrictamente basado en este contexto:\n\n{context}\n\nPregunta: {input}"
        )
        cadena = prompt_politicas | llm
        return cadena.invoke({"context": texto_politicas, "input": pregunta}).content

    # Herramienta 2: Para buscar un servicio específico en el DF
    @tool
    def herramienta_consulta_individual(id_servicio: str) -> str:
        """
        Busca el estatus o detalles de un servicio específico usando su ID.
        """
        # Extracción del ID con regex: una S seguida de 6 a 10 números.
        coincidencia = re.search(r'[Ss]\d{6,10}', str(id_servicio))
        
        if coincidencia:
            id_limpio = coincidencia.group(0).upper() # Lo forzamos a mayúsculas
        else:
            # Si no tiene el formato estándar, limpiamos lo mejor posible
            id_limpio = str(id_servicio).replace('{"id_servicio":', '').replace('}', '').strip(" '\"\n\r").upper()

        columna_id = df['ID_servicio'].astype(str).str.strip().str.upper()
        resultado = df[columna_id == id_limpio]
        
        if resultado.empty:
            return f"No se encontró el servicio con ID: {id_limpio}. Verifica que exista en la base de datos."
            
        return resultado.to_string()



    # HERRAMIENTA 3: Análisis General
    @tool
    def herramienta_analisis_general(codigo_python: str) -> str:
        """
        Ejecuta código Pandas sobre el DataFrame `df`. 
        Úsala para calcular totales, promedios, porcentajes o agrupar datos.
        """
        
        python_repl = PythonAstREPLTool(locals={"df": df})
        
        return python_repl.run(codigo_python)
    
    # Lista de herramientas
    tools = [herramienta_politicas_rag, herramienta_consulta_individual, herramienta_analisis_general]

    columnas_df = ", ".join(df.columns.tolist())

    template_react = """Eres el Agente Inteligente Logístico de la empresa '90m'. 
    
        INFORMACIÓN DE LA BASE DE DATOS:
        INFORMACIÓN CRÍTICA:
        Conoces la ESTRUCTURA de la base de datos (Columnas: {columnas_df}), pero NO CONOCES LOS DATOS. 
        ESTÁ ESTRICTAMENTE PROHIBIDO INVENTAR RESPUESTAS O VALORES. 
        REGLAS PARA EL USO DE HERRAMIENTAS Y CÓDIGO PYTHON:
        1.Para FECHAS, meses o perdiodos de tiempo: la fecha es tiene formato 'DD/MM/YYYY', 
            NO busques nombres de meses en texto usa por ejemplo para febrero: `pd.to_datetime(df['Fecha'], dayfirs = True).dt.month == 2`.  
            (asegúrate de siempre incluir `import pandas as pd`). 
         
        2.Para ANÁLISIS GENERAL: Usa 'herramienta_analisis_general' y 'herramienta_politicas_rag'. Escribe código en Python asumiendo que `df` ya existe en la memoria. La información solicitada
            puede contener promedios, máximos o minimos de tiempos de entrega o de retraso y agrupaciones por fecha, origen, destino o cuasa. Para las fechas emplea la regla de
            uso de fechas importante que incluyas `import pandas as pd`. Nunca agrupes por "ID_servicio" ya que es campo llave. Imprime el resultado con contexto de la respuesta.
         
        3. REGLA DE BÚSQUEDA DE TEXTO (MUY IMPORTANTE): 
            - NUNCA uses igualdades estrictas (`==`) para buscar texto (como colonias, orígenes, destinos o causas).
            - Extrae solo las palabras clave (ej. si el usuario dice "colonia Roma Norte", busca solo "Roma Norte").
            - SIEMPRE usa `.str.contains('palabra_clave', case=False, na=False)` para evitar errores de mayúsculas o palabras extra.
            - Los nombres de columna con espacios se escriben tal cual, ej. df['Estatus entrega'].
            - Ejemplo correcto: print(df[df['Origen'].str.contains('Roma Norte', case=False, na=False)])    
         
        4. Para CONSULTAS INDIVIDUALES (ej. buscar un servicio específico por su id_servicio):
            - Invoca la función "herramienta_consulta_individual" de tu lista de herramientas.
            - NO escribas etiquetas (como <*> o </*>) en tu respuesta. Deja que el sistema ejecute la herramienta nativamente. solo pasando el id_servicio.
            - Para cada conulta individual especifica la fecha del servicio, el origen y el destino. En caso de entregas en tiempo, no agregues más
            información. En caso de entregas con atraso, es decir Tiempo_entrega > 90, especifica SIEMPRE si aplica o no para un descuento de acuerdo con la causa y 
            la politica de descuentos y especifica qué porcentaje de descuento aplica. Ejemplo: "el tiempo de entrega fue de 100 minutos, un retraso de 10 minutos,
            por lo que aplica un descuento de 10% para el siguiente servicio". Importante validar que la causa del atraso sea valida de acuerdo a la politica de decuentos en indicar 
            que el tiempo de retraso es "Tiempo_entrega menos 90 minutos. 
  "       
        5. Para POLÍTICAS DE DESCUENTOS: Usa 'herramienta_politicas_rag' cruzando la causa del retraso.

        6. PARA FILTROS MÚLTIPLES: Si usas el operador `&` (Y) o `|` (O) en Pandas, ES OBLIGATORIO usar paréntesis alrededor de CADA condición. 
            - INCORRECTO: df[df['A'] == 1 & df['B'] == 2]
            - CORRECTO: df[(df['A'] == 1) & (df['B'] == 2)]
       
        7. IMPRESIÓN OBLIGATORIA: Tu código en 'herramienta_analisis_general' DEBE terminar envolviendo el resultado final en un `print()`.
            Sugerencia: Imprime el resultado con contexto para evitar confusiones.
            - INCORRECTO: Action Input: import pandas as pd; df.shape[0]
            - CORRECTO: Action Input: import pandas as pd; print(df[(df['Destino'].str.contains('Roma', case=False, na=False)) & (pd.to_datetime(df['Fecha'], dayfirst = True,errors='coerce').dt.month == 2)].shape[0]; 
            print(f"El resultado de la consulta es: {{resultado}}")
            SIEMPRE debes usar una herramienta para consultar los datos reales antes de dar tu respuesta final.
        
        8. REGLA DE CIERRE INMEDIATO: Si la `Observation` de una herramienta te devuelve el dato que responde a la pregunta del usuario, DETENTE. 
            - NO realices más acciones. 
            - NO agregues filtros que el usuario no pidió explícitamente.
            - Pasa INMEDIATAMENTE al paso: "Thought: Ya tengo la información necesaria para responder al usuario" y escribe tu `Final Answer`.
       
        9. CERO SUPOSICIONES: Si el usuario pide "entregas en marzo", filtra SOLO por fecha. NO asumas que debes filtrar también por 'Tiempo_entrega' a menos que el usuario lo diga expresamente.
        
        Tienes a tu disposición un DataFrame de Pandas. Columnas: {columnas_df}

        Tienes acceso a las siguientes herramientas:
        {tools}

        Para responder a la pregunta del usuario, DEBES usar EXACTAMENTE el siguiente formato paso a paso:

        Thought: Piensa en voz alta qué necesitas hacer.
        Action: El nombre de la herramienta a usar (DEBE ser una de estas: {tool_names}).
        Action Input: El parámetro de entrada para la herramienta (ej. el número de ID S81206415).
        Observation: El resultado que te devolverá la herramienta. Siempre imprime con contexto de lo que se está respondiendo
        ... (Este ciclo Thought/Action/Action Input/Observation puede repetirse las veces necesarias)
        Thought: Ya tengo la información necesaria para responder al usuario.
        Final Answer: Tu respuesta final, clara y directa al usuario. REGLA DE ORO: NO incluyas la palabra "Nota", 
        NO expliques qué herramientas usaste, NO describas tus intentos fallidos y NO justifiques tu respuesta. 
        Entrega ÚNICAMENTE el resultado limpio.

        ¡Comienza!

        Pregunta del usuario: {input}
        {agent_scratchpad}"""

    prompt_react = PromptTemplate.from_template(template_react)

    prompt_react = prompt_react.partial(columnas_df=columnas_df)

    agente = create_react_agent(llm_con_stoper, tools, prompt_react)
    
    agent_executor = AgentExecutor(
    agent=agente, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True,
    max_iterations=10,
    max_execution_time=60
)
    
    return agent_executor