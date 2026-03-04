import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

load_dotenv()

def generate_embeddings():

#load the document

    loader=PyPDFLoader('M.uzair.pdf')
    docs=loader.load()
    print("document loaded")

#create text splitter and split document
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks=splitter.split_documents(docs)
    print("chunks created")

#create e,bedding instance
    embeddings=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')
    print("embedding model set")

#creeate vector store and save
    vector_store=FAISS.from_documents(chunks, embeddings)
    vector_store.save_local('faiss_index')
    print("vector store created")

generate_embeddings()