import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ----------------------------
# Step 1: Page Configuration
# ----------------------------
st.set_page_config(page_title="C++ RAG Chatbot", page_icon="👻")
st.title("👻 C++ RAG Chatbot")
st.write("Ask any question related to C++ Introduction")

# ----------------------------
# Step 2: Load Environment Variables
# ----------------------------
load_dotenv()

# ----------------------------
# Step 3: Load & Cache Vector Store
# ----------------------------
@st.cache_resource
def load_vector_store():

    # Load document
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    final_documents = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    db = FAISS.from_documents(final_documents, embeddings)

    return db


# ----------------------------
# Step 4: Load DB
# ----------------------------
db = load_vector_store()

# ----------------------------
# Step 5: User Input
# ----------------------------
user_input = st.text_input("Enter your question:")

if user_input:
    results = db.similarity_search(user_input, k=3)

    st.subheader("🔎 Retrieved Context")

    for i, doc in enumerate(results):
        st.markdown(f"**Result {i+1}:**")
        st.write(doc.page_content)
