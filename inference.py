import streamlit as st
from main import vectorstore,Embedding,build_chain


vector_store = vectorstore("data/vector_db")
chain = build_chain(vector_store)

st.set_page_config(page_title="Streamlit Chat", page_icon="💬")
st.title("Chatbot for فقه العقود المالية")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

if prompt := st.chat_input("ask a question"):
    st.session_state.messages.append(
        {'role':'user','content':prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    responce = chain.invoke(prompt)
    st.session_state.messages.append(
        {'role':'assistant','content':responce})
   
    with st.chat_message("assistant"):
        st.write(responce)