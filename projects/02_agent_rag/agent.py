
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_nimble import NimbleSearchTool


def process_pdf(path):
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

    return vector_store

search = NimbleSearchTool(
    k=5,
    deep_search=True,
    parsing_type="markdown",
)


def getAgent(vector_store):
    llm = ChatGroq(model="openai/gpt-oss-20b")

    @tool
    def retrieve_context(query:str) -> dict:
        """We can retrieve the context from the uploaded pdf document"""
        documents = vector_store.similarity_search(query, k = 4)
        context = ""
        for doc in documents:
            context += doc.page_content + "\n"

        return {"context": context, "question": query}

    @tool
    def search_tool(query:str):
        "Search anything on google for user query"

        print("Search Tool Called", query)
        res = search.run(query)
        return res

    agent = create_agent(
        model=llm,
        tools=[retrieve_context, search_tool],
        system_prompt="""
            You always call the 'retrieve_context' tools to fetch the context from the upload document by the user for a user question.
            And you can also call the 'search_tool' tool to search the data from google for user quesations. 
            If you not find the relevent answer for user question from the context and search_tool, Just say 'I don't know.'
        """
    )
    return agent





