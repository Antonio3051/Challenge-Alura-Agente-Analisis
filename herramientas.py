# Importamos 

import pandas as pd
import os
import streamlit as st
import torch
import re
from langchain_core.tools import Tool, tool 
from langchain_classic.agents import AgentExecutor #, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate #, MessagesPlaceholder
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter 
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from transformers import AutoTokenizer
from langchain_classic.agents import create_react_agent


# Para tracking Langsmith
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

ruta_pdf = "Data/Política de descuentos por retrasos.pdf"

# RAG
def configurar_motor_rag(ruta_pdf: str):
    """Esta función convierte el PDF de políticas en una base de datos consultable."""
    # 1. Cargamos el archivo pdf
    loader = PyPDFLoader(ruta_pdf)
    documentos = loader.load()
    
    # 2. Partimos el texto en partes pequeñas(chunks) para que el LLM lo pueda procesar
    tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-m3')

    text_splitter = CharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer = tokenizer, chunk_size = 1000 , chunk_overlap = 100
)
    splits = text_splitter.split_documents(documentos)
    
    # 3. Convertimos el texto a vectores usando HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Guardamos los vectores en una vectorstore (FAISS)
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    # Devolvemos el "buscador" configurado para entregar los 3 fragmentos más relevantes
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# Definimos las herramientas
def crear_agente_analisis(df: pd.DataFrame, ruta_pdf: str): 
    
    llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0, )
    llm_con_stoper = llm.bind(stop=["\nObservation:", "Observation:"])
    
    # Preparamos el buscador del PDF
    retriever_pdf = configurar_motor_rag(ruta_pdf)


    # Herramienta 1: Para consultar las políticas (PDF)
    @tool
    def herramienta_politicas_rag(pregunta: str) -> str:
        """
        Úsala para consultar reglas, descuentos y excepciones del PDF.
        """
        prompt_rag = ChatPromptTemplate.from_template(
            "Responde estrictamente basado en este contexto:\n\n{context}\n\nPregunta: {input}"
        )
        document_chain = create_stuff_documents_chain(llm, prompt_rag)
        retrieval_chain = create_retrieval_chain(retriever_pdf, document_chain)
        respuesta = retrieval_chain.invoke({"input": pregunta})
        return respuesta["answer"]

#    # Herramienta 2: Para buscar un servicio específico en el DF
#    @tool
#    def herramienta_consulta_individual(id_servicio: str) -> str:
#        """
#        Busca y devuelve toda la información de una entrega específica en la base de datos.
#        El parámetro id_servicio debe ser exactamente el número de ID a buscar, debe ser del formato "S" + 6 numeros.
#
#        """
#        resultado = df[df['ID_servicio'].astype(str) == str(id_servicio)]
#        if resultado.empty:
#            return f"No se encontró el servicio con ID {id_servicio}"
#        return resultado.to_string()

    @tool
    def herramienta_consulta_individual(id_servicio: str) -> str:
        """
        Busca el estatus o detalles de un servicio específico usando su ID.
        """
        # 1. IMPRESIÓN DE DEPURACIÓN (Mírala en tu terminal de VS Code)
        print(f"\n--- DEBUG RECEPTOR ---")
        print(f"El agente envió literalmente esto: '{id_servicio}'")
        
        # 2. Extracción agresiva usando Regex (Busca la S seguida de números)
        # Ajusta esta expresión regular si tus IDs tienen otro formato. 
        # Esta busca una S mayúscula o minúscula seguida de 6 a 10 números.
        coincidencia = re.search(r'[Ss]\d{6,10}', str(id_servicio))
        
        if coincidencia:
            id_limpio = coincidencia.group(0).upper() # Lo forzamos a mayúsculas
        else:
            # Si no tiene el formato estándar, limpiamos lo mejor posible
            id_limpio = str(id_servicio).replace('{"id_servicio":', '').replace('}', '').strip(" '\"\n\r").upper()

        print(f"El ID ya limpio que buscaremos en Pandas es: '{id_limpio}'")
        print(f"----------------------\n")
        
        # 3. Limpiar la columna del DataFrame (RECUERDA CAMBIAR 'ID_Servicio' POR TU COLUMNA REAL)
        # Por ejemplo, si tu columna se llama 'guia' o 'id_entrega', ponlo aquí:
        nombre_columna_real = 'ID_servicio' 
        columna_id = df[nombre_columna_real].astype(str).str.strip().str.upper()
        
        # 4. Búsqueda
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
            - Ejemplo correcto: print(df[df['colonia_origen'].str.contains('Roma Norte', case=False, na=False)])    
         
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

    # Agente
    # prompt = ChatPromptTemplate.from_messages([
    #     ("system", f"""Eres el Agente Inteligente Logístico de la empresa '90m'. 
    #     
    #     INFORMACIÓN DE LA BASE DE DATOS:
    #     Tienes a tu disposición un DataFrame de Pandas cargado en la variable local `df`.
    #     Las columnas exactas de este DataFrame son: [{columnas_df}].
    #     
    #     REGLAS PARA EL USO DE HERRAMIENTAS Y CÓDIGO PYTHON:
    #     1.Para FECHAS, meses o perdiodos de tiempo: la fecha es numérica (ej. 'DD-MM-YYYY'), 
    #         NO busques nombres de meses en texto usa `pd.to_datetime(df['Fecha']).dt.month == 2`.  
    #         (asegúrate de incluir `import pandas as pd` si haces esto). 
    #     
    #     2.Para ANÁLISIS GENERAL: Usa 'herramienta_analisis_general'. Escribe código en Python asumiendo que `df` ya existe en la memoria. La información solicitada
    #         puede contener promedios, máximos o minimos de tiempos de entrega o de retraso y agrupaciones por fecha, origen, destino o cuasa. 
    #     
    #     3. REGLA DE BÚSQUEDA DE TEXTO (MUY IMPORTANTE): 
    #         - NUNCA uses igualdades estrictas (`==`) para buscar texto (como colonias, orígenes, destinos o causas).
    #         - Extrae solo las palabras clave (ej. si el usuario dice "colonia Roma Norte", busca solo "Roma Norte").
    #         - SIEMPRE usa `.str.contains('palabra_clave', case=False, na=False)` para evitar errores de mayúsculas o palabras extra.
    #         - Ejemplo correcto: print(df[df['colonia_origen'].str.contains('Roma Norte', case=False, na=False)])    
    #     
    #     3. Para CONSULTAS INDIVIDUALES (ej. buscar un servicio específico por su id_servicio):
    #         - Invoca la función "herramienta_consulta_individual" de tu lista de herramientas.
    #         - NO escribas etiquetas (como <*> o </*>) en tu respuesta. Deja que el sistema ejecute la herramienta nativamente. solo pasando el id_servicio.
    #         - Para cada conulta individual especifica la fecha del servicio, el origen y el destino. En caso de entregas en tiempo, no agregues más
    #         información. En caso de entregas con atraso, es decir Tiempo_entrega > 90, especifica si aplica o no para un descuento de acuerdo con la causa y 
    #         la politica de descuentos y especifica qué porcentaje de descuento aplica. Ejemplo: "el tiempo de entrega fue de 100 minutos, un retraso de 10 minutos,
    #         por lo que aplica un descuento de 10% para el siguiente servicio". Importante validar que la causa del atraso sea valida de acuerdo a la politica de decuentos.
    #     
    #     5. Para POLÍTICAS DE DESCUENTOS: Usa 'herramienta_politicas_rag' cruzando la causa del retraso.
    #     """),
    #     ("user", "{input}"),
    #     MessagesPlaceholder(variable_name="agent_scratchpad"),
    # ])
        
    agente = create_react_agent(llm_con_stoper, tools, prompt_react)
    
    agent_executor = AgentExecutor(
    agent=agente, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True,
    max_iterations=10
)
    
    return agent_executor