
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
import streamlit as st
from reranker import re_ranke_docs

def process_pdf(path):
    print("Process Started")
    loader = PyMuPDFLoader(file_path=path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 600, chunk_overlap = 150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("Process Ended")
    return vector_store


llm = ChatGroq(model="openai/gpt-oss-20b")

def ask(query, vector_store):
    documents = vector_store.similarity_search(query, k = 10)
    documents = re_ranke_docs(documents, query)
    context = ""
    for doc in documents:
        context += doc.page_content + "\n"

    prompt = f"""You always generate the answer for user question based on the provided context.
        Question: {query}

        Context: {context}
    """

    res = llm.invoke(prompt)
    return res.content

#### Design the Ui
st.subheader("📜 My Document QnA Bot")

if "is_uploaded" not in st.session_state:
    st.session_state.is_uploaded = False

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


if not st.session_state.is_uploaded:
    file = st.file_uploader("Upload your pdf", type="pdf")
    if file:
        with open(f"../../data/uploads/{file.name}", "wb") as f:
            f.write(file.getvalue())

        filePath = f"../../data/uploads/{file.name}"
        vector_store = process_pdf(filePath)
        st.session_state.vector_store = vector_store
        st.session_state.is_uploaded = True
        st.rerun()


if st.session_state.is_uploaded and st.session_state.vector_store:
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).markdown(msg["content"])

    query = st.chat_input("Ask Anything related to your Document")
    if query:
        st.chat_message("user").markdown(query)
        st.session_state.messages.append({"role":"user", "content":query})

        ans = ask(query, st.session_state.vector_store)
        st.chat_message("ai").markdown(ans)
        st.session_state.messages.append({"role":"ai", "content":ans})








