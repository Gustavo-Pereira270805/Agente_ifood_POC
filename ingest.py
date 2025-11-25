import os
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
#from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

path = "data/base_conhecimento_ifood_genai-exemplo.csv"

if not os.path.exists(path):
    print("File not found")
    exit()
print("Carregando CSV...")
loader = CSVLoader(file_path=path, encoding="utf-8")
documents = loader.load()
print(f"Carregado: {len(documents)} linhas do CSV")
print("Criando Embeddings e salvando no FAISS...")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = FAISS.from_documents(documents, embeddings)

vectorstore.save_local("faiss_index_ifood")
print("DB vetorial salvo na pasta 'faiss_index_ifood'")
