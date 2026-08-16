
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
import streamlit as st

load_dotenv()
loader = TextLoader('roesrath_wiki.md')
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
documents = loader.load()
document_chunks = splitter.split_documents(documents)
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_documents(document_chunks, embeddings)
retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k": 5})

llm = ChatOpenAI(model="gpt-4o")

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Use the provided context to answer the user's question below. If you do not know the answer based on the context provided, tell the user that you do not know the answer to their question based on the context provided.."),
    MessagesPlaceholder("history"),
    ("human", "Context: {context}, Question: {question}")])

st.session_state.setdefault("messages", [])

def get_history(_):
    return st.session_state.messages

rag_chain = {
    "context": (lambda x: x["question"]) | retriever,
    "question": lambda x: x["question"],
    "history": lambda x: x["history"],
} | rag_prompt | llm | StrOutputParser()

def stream_response(question):
    history = st.session_state.messages          # im Hauptthread gelesen
    for chunk in rag_chain.stream({"question": question, "history": history}):
        yield chunk
st.write("Mini RAG Rösrath")

chat_container = st.container(height=400)

for message in st.session_state.messages:
    chat_container.chat_message(message["role"]).write(message["content"])

if prompt := st.chat_input("Ask away"):
    chat_container.chat_message("user").write(prompt)
    with chat_container.chat_message("assistant"):
        streamed = st.write_stream(stream_response(prompt))
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": streamed})