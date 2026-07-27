# Importamos 

import pandas as pd
import os
import streamlit as st
import torch
from langchain_core.tools import Tool, tool
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter 
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from transformers import AutoTokenizer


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
    
    llm = ChatGroq(model_name="llama-3.1-70b-versatile", temperature=0)
    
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

    # Herramienta 2: Para buscar un servicio específico en el DF
    @tool
    def herramienta_consulta_individual(id_servicio: str) -> str:
        """
        Úsala SOLO cuando el usuario te dé un número de 'ID_servicio'.
        """
        resultado = df[df['ID_servicio'].astype(str) == str(id_servicio)]
        if resultado.empty:
            return f"No se encontró el ID: {id_servicio}"
        return f"Datos del servicio: {resultado.to_dict(orient='records')[0]}"

    # Herramienta 3: Para matemáticas y estadísticas generales
    python_repl = PythonAstREPLTool(locals={"df": df})
    
    herramienta_analisis_general = Tool(
        name="Herramienta_Analisis_General",
        func=python_repl.run,
        description="""
            Utiliza esta herramienta EXCLUSIVAMENTE para responder preguntas generales sobre el DataFrame 'df'.
            REGLA DE ORO: SIEMPRE debes envolver tu resultado final en una función print(). 
            Si no usas print(), no podrás ver el resultado y fallarás. 
            Ejemplo correcto: print(df['Tiempo_entrega'].mean())
        """
    )
    
    # Lista de herramientas
    tools = [herramienta_politicas_rag, herramienta_consulta_individual, herramienta_analisis_general]
    
    # Agente
    prompt = ChatPromptTemplate.from_messages([
    ("system", """Eres el Agente Inteligente Logístico de la empresa '90m'. 
    
    REGLA ESTRICTA PARA HERRAMIENTAS:
    - Cuando uses una herramienta, proporciona ÚNICAMENTE los argumentos exactos que se solicitan. No inventes parámetros.
    - Para 'herramienta_consulta_individual', el argumento es una cadena de texto (str) con el ID.
    - Para 'Herramienta_Analisis_General', el argumento es código Python válido.
    
    ... (aquí va el resto de tus reglas de negocio) ...
        Toda entrega que tenga más de 90 minutos de tiempo, se considera atraso, el tiempo excedido de esos 90 minutos generan un descuento en el proximo servicio como se indica en el archivo de politivas de descuento.
        Por analis general se entienden las estadísticas de los datos, como promedio, maximos, mínimos y agrupaciones de estos datos
    """),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
        
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True, # ¡Agrega esta línea!
    max_iterations=10 # Opcional: puedes bajar el límite para que no tarde tanto en fallar mientras haces pruebas
)
    
    return agent_executor