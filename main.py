import streamlit as st
import os
from langchain_google_genai import GoogleGenerativeAI,GoogleGenerativeAIEmbeddings
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate,ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = GoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0
)

model =SentenceTransformer('Omartificial-Intelligence-Space/Gate-AraBert-v1')


class Embedding(Embeddings):
    def embed_documents(self, texts):
        vectors = model.encode(texts, convert_to_numpy=True)
        return vectors.tolist()

    def embed_query(self, text):
        vector = model.encode(text, convert_to_numpy=True)
        return vector.tolist()

def vectorstore(db_path):
    vector_store = FAISS.load_local(
        db_path, 
        Embedding(), 
        allow_dangerous_deserialization=True)
    
    return vector_store

prompt="""
You are an AI bot , your role is to answer the user 
questions from the knowledge you get from the document,
If you get the answer :
- Give the user his answer 
- Thank him for his question 
- Ask him if he needs anything else

If you don't get the answer : 
- Appolgy to him 
- Tell him that you can't get the answer from the document
- Ask the user if he has any question else
- Don't tell him anything doesn't belong the answer 

Knowledge you know:
{context}

Question:
{question}
"""

def build_chain(vector_store):

    retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k":5})

    
    prompt_template = PromptTemplate.from_template(prompt)

    chain = (
        {"context": retriever, "question":RunnablePassthrough()}
        |prompt_template
        |llm
        |StrOutputParser())
    
    return chain


if __name__ == "__main__":
    print("Do nothing")