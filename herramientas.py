# Importamos 

import pandas as pd
import os
from langchain.tools import Tool, tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Para tracking Langsmith
GROQ_API_KEY = st.secrets("GROQ_API_KEY")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

# RAG
def configurar_motor_rag(ruta_pdf: str):
    """Esta función convierte el PDF de políticas en una base de datos consultable."""
    # 1. Cargamos el archivo físico
    loader = PyPDFLoader(ruta_pdf)
    documentos = loader.load()
    
    # 2. Partimos el texto en pedacitos pequeños para que el LLM lo pueda digerir
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(documentos)
    
    # 3. Convertimos el texto a números (vectores) usando un modelo gratuito de HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Guardamos esos números en una base de datos local (FAISS)
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    # Devolvemos el "buscador" configurado para entregar los 2 fragmentos más relevantes
    return vectorstore.as_retriever(search_kwargs={"k": 2})

# =====================================================================
# PASO 2: CREACIÓN DEL AGENTE PRINCIPAL
# =====================================================================
def crear_agente_analisis(ruta_csv: str, ruta_pdf: str):
    
    # Cargamos el CSV en la memoria (Dataframe de Pandas)
    df = pd.read_csv(ruta_csv)
    
    # Inicializamos el "Cerebro" del agente usando Groq (Llama 3 es muy rápido y capaz)
    llm = ChatGroq(model_name="llama3-70b-8192", temperature=0)
    
    # Preparamos el buscador del PDF
    retriever_pdf = configurar_motor_rag(ruta_pdf)

    # -----------------------------------------------------------------
    # CREACIÓN DE LAS HERRAMIENTAS (Las "manos" del agente)
    # -----------------------------------------------------------------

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

    # Herramienta 2: Para buscar un servicio específico (Búsqueda exacta en Pandas)
    @tool
    def herramienta_consulta_individual(id_servicio: str) -> str:
        """
        Úsala SOLO cuando el usuario te dé un número de 'ID_servicio'.
        """
        resultado = df[df['ID_servicio'].astype(str) == str(id_servicio)]
        if resultado.empty:
            return f"No se encontró el ID: {id_servicio}"
        return f"Datos del servicio: {resultado.to_dict(orient='records')[0]}"

    # Herramienta 3: Para matemáticas y estadísticas globales (Inyección del DF en Python)
    # Usamos PythonAstREPLTool para mantener el control con AgentExecutor
    python_repl = PythonAstREPLTool(locals={"df": df})
    
    herramienta_analisis_general = Tool(
        name="Herramienta_Analisis_General",
        func=python_repl.run,
        description="""
            Ejecuta código Pandas sobre `df`. Úsala para sumar, promediar o agrupar datos.
            IMPORTANTE: Usa `print()` al final de tu código para devolver el resultado.
        """
    )
    
    # Metemos todas las herramientas en una lista que le daremos al agente
    tools = [herramienta_politicas_rag, herramienta_consulta_individual, herramienta_analisis_general]
    
    # -----------------------------------------------------------------
    # INSTRUCCIONES DEL AGENTE (El Prompt)
    # -----------------------------------------------------------------
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Eres el Agente Logístico de la empresa '90m'. 
        
        REGLAS:
        1. Para ANÁLISIS GENERAL: Usa 'Herramienta_Analisis_General' para calcular datos del CSV. Si necesitas saber qué es válido o no, cruza la info con 'herramienta_politicas_rag'.
        2. Para CONSULTAS INDIVIDUALES: Primero usa 'herramienta_consulta_individual'. Si el servicio tiene atraso, usa 'herramienta_politicas_rag' para saber si su 'Causa' aplica para descuento.
        
        Piensa paso a paso y responde de forma profesional."""),
        
        ("user", "{input}"),
        
        # Este espacio es donde el agente anota sus resultados temporales (su memoria a corto plazo)
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    # -----------------------------------------------------------------
    # ENSAMBLAJE FINAL
    # -----------------------------------------------------------------
    
    # Unimos el Cerebro (Groq), las Herramientas y las Instrucciones
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    # El AgentExecutor es el "Director de orquesta" que hace que el ciclo funcione
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    return agent_executor