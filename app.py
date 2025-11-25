import os
from dotenv import load_dotenv
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate

load_dotenv()

st.set_page_config(page_title="Agente de Reembolso", page_icon="💰")
st.title("Assistente de Reembolso")
st.write("Olá! Pode me falar sobre o seu problema envolvendo reembolsos ou cancelamentos!")
st.markdown(""" Este assistente utiliza **RAG (Retrieval-Augmented Generation)** com memória local.
""")
@st.cache_resource
def carregar_DB():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    try:
        vectorstore = FAISS.load_local("faiss_index_ifood",
                                       embeddings,
                                       allow_dangerous_deserialization = True)
        return vectorstore
    except Exception as e:
        return None, f"erro ao carregar o DB vetorial: {e}"
vectorstore = carregar_DB()
if vectorstore:
    st.success("Memória carregada com sucesso!")
else:
    st.stop()
def configurar_corrente(vectorstore):
    api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(groq_api_key=api_key,
                   model="llama-3.3-70b-versatile",
                   temperature=0)
    
    template = """
    Você é um assistente de suporte interno especializado em reembolsos e cancelamentos.
    Use estritamente o seguinte contexto para responder à pergunta:
    Se a informação não estiver no contexto, diga: "Não encontrei essa informação na base oficial."
    
    Contexto : {context}
    
    Pergunta: {question}
    
    Resposta: 
    """
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        retriever = vectorstore.as_retriever(),
        chain_type_kwargs = {"prompt": QA_CHAIN_PROMPT}
    )
    return qa_chain

if vectorstore:
    qa_chain = configurar_corrente(vectorstore)

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
pergunta = st.chat_input("Digite sua dúvida sobre reembolsos...")
if pergunta:
    st.chat_message("user").markdown(pergunta)
    st.session_state.messages.append({"role": "user", "content": pergunta})

    with st.chat_message("assistant"):
        with st.spinner("Consultando normas..."):
            try:
                resposta = qa_chain.invoke(pergunta)
                texto_final = resposta['result']
                
                st.markdown(texto_final)
                st.session_state.messages.append({"role": "assistant", "content": texto_final})
            except Exception as e:
                st.error(f"Erro ao gerar resposta: {e}")
                