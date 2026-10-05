from dotenv import load_dotenv
load_dotenv()
import streamlit as st
from agent import process_pdf, getAgent


def ask(query, agent):
    res = agent.invoke({"messages": [{"role":"user", "content": query}]})
    return res["messages"][-1].content

#### Design the Ui
st.subheader("📜 My Document Agent ?")

if "is_uploaded" not in st.session_state:
    st.session_state.is_uploaded = False

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "agent" not in st.session_state:
    st.session_state.agent = None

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
        agent = getAgent(st.session_state.vector_store)
        st.session_state.agent = agent
        st.rerun()


if st.session_state.is_uploaded and st.session_state.vector_store:
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).markdown(msg["content"])

    query = st.chat_input("Ask Anything related to your Document")
    if query:
        st.chat_message("user").markdown(query)
        st.session_state.messages.append({"role":"user", "content":query})

        ans = ask(query, st.session_state.agent)
        st.chat_message("ai").markdown(ans)
        st.session_state.messages.append({"role":"ai", "content":ans})








