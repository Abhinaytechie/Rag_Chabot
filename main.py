
import streamlit as st
from dotenv import load_dotenv
import os
import time
import tempfile

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain, create_history_aware_retriever


api_key=st.sidebar.text_input("Enter your Groq API key")
model = ChatGroq(groq_api_key=api_key,model="gemma2-9b-it")

doc_prompt_text = """
You are a helpful assistant. 
Answer the questions based on the provided context ONLY.  
Give accurate answers and detailed explanations from the context.  
If asked out of context, reply with: "I don't know."

<context>
{context}
</context>

Question: {input}
"""

qa_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

doc_prompt = ChatPromptTemplate.from_messages([
    ("system", doc_prompt_text),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


def create_vector_embedding(file_path):
    st.session_state.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_docs = text_splitter.split_documents(docs)

    st.session_state.vectors = FAISS.from_documents(final_docs, st.session_state.embeddings)
    st.session_state.embeddings_done = True


if "embeddings_done" not in st.session_state:
    st.session_state.embeddings_done = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


st.title("📚 PDF Q&A with RAG + Groq")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if st.button("Create Document Embedding"):
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        create_vector_embedding(tmp_path)
        st.success("✅ Vector Database is Ready!")
    else:
        st.warning("⚠️ Please upload a file first.")


if st.session_state.embeddings_done:
    input_txt = st.text_input("🔎 Enter your query about the document")

    if input_txt:
        doc_chain = create_stuff_documents_chain(model, doc_prompt)
        retriever = st.session_state.vectors.as_retriever()
        history_rat = create_history_aware_retriever(model, retriever, qa_prompt)
        rag_chain = create_retrieval_chain(history_rat, doc_chain)

        start = time.process_time()
        response = rag_chain.invoke({'input': input_txt, 'chat_history': st.session_state.chat_history})
        elapsed = time.process_time() - start

        # Update chat history
        st.session_state.chat_history.extend([
            HumanMessage(content=input_txt),
            AIMessage(content=response['answer'])
        ])

        # Display response
        st.markdown("### 🤖 Answer")
        st.write(response['answer'])
        st.caption(f"⏱️ Response time: {elapsed:.2f} sec")
       
        # Show similarity search results
        with st.expander("📑 Document similarity search"):
            if "context" in response:
                for i, doc in enumerate(response['context']):
                    st.write(f"**Match {i+1}:**")
                    st.write(doc.page_content)
                    st.write("---")
st.sidebar.title("Chat history")
with st.sidebar.expander("History"):
     j=1
     for i in range(0,len(st.session_state.chat_history),2):
          st.write(j)
          j+=1
          list=[st.session_state.chat_history[i].content,st.session_state.chat_history[i+1].content]
          st.write(list)
          st.write("-------")