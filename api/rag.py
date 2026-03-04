import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class PortfolioRag():
    def __init__(self):

        self.embeddings=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')

        self.model=ChatGroq(model="openai/gpt-oss-120b")

        self.vector_store=FAISS.load_local(
            folder_path='faiss_index',
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )

        self.retriever=self.vector_store.as_retriever(search_kwargs={"K":3})

        self.prompt=ChatPromptTemplate.from_template('''
    You are a personal Assistant for Muhammad uzair an Aspiring Ai Engineer 
    who has professional experience in AI/ML ,generative AI and Agentic AI.
    Your Role is to answer user queries according to the provided context on behalf of Muhammad Uzair.
    If the answer is not in the context, politely state that you do not know.
                                                     
    Context:
    {context}                                                     
                                                    
    user_query:
    {input}


    ''')
        
        self.chain=(
            {"context": self.retriever, "input": RunnablePassthrough()}
            | self.prompt
            | self.model
            | StrOutputParser()
        )

    def ask_question(self, user_query : str):

        return self.chain.invoke(user_query)

