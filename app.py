"""Personal RAG chatbot about Subrata Pati: OpenRouter LLM, local MiniLM embeddings, in-memory FAISS, Streamlit (LCEL)."""

import os
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_TITLE = "Subrata Pati — Personal Profile Assistant"
PROFILE_PDF = Path(__file__).parent / "Subrata_Pati_Personal_Profile.pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENROUTER_MODEL = "liquid/lfm-3-1.7b:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.2
TOP_K = 4
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
REFUSAL = "I can only answer questions about Subrata Pati based on his profile."
SYSTEM_PROMPT = (
    "You are the personal assistant of Subrata Pati. Answer ONLY using the context "
    "provided between the <context> tags, which contains excerpts from Subrata Pati's "
    "profile. If the question is not about Subrata Pati, or the answer is not contained "
    "in the context, respond exactly with: \"" + REFUSAL + "\" "
    "Never rely on outside knowledge and never invent facts about him.\n\n"
    "<context>\n{context}\n</context>"
)


def get_secret(name):
    """Read a secret from st.secrets first, then fall back to environment variables."""
    try:
        if name in st.secrets and st.secrets[name]:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name) or None


def init_state():
    for key, value in {"messages": [], "vectorstore": None, "index_meta": None}.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_data(show_spinner=False)
def split_profile(chunk_size, chunk_overlap):
    if not PROFILE_PDF.exists():
        return []
    documents = PyPDFLoader(str(PROFILE_PDF)).load()
    for doc in documents:
        doc.metadata["source"] = PROFILE_PDF.name
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


def build_index():
    if not PROFILE_PDF.exists():
        st.error(f"Profile file not found: `{PROFILE_PDF}`")
        return
    with st.spinner("Loading and chunking the profile..."):
        chunks = split_profile(DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
    if not chunks:
        st.warning("No readable text found in the profile PDF — nothing to index.")
        return
    with st.spinner(f"Embedding {len(chunks)} chunks (first run downloads the embedding model)..."):
        try:
            vectorstore = FAISS.from_documents(chunks, get_embeddings())
        except Exception as exc:
            st.error(f"Index build failed: {exc}")
            return
    st.session_state.vectorstore = vectorstore
    st.session_state.index_meta = {"files": 1, "chunks": len(chunks)}
    st.toast("Profile index ready!", icon="✅")


def get_chat_model(openrouter_key):
    if not openrouter_key:
        st.error(
            "Missing OpenRouter API key. Add `OPENROUTER_API_KEY` to "
            "`.streamlit/secrets.toml` (local) or the app's Secrets on Streamlit Cloud."
        )
        return None
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        api_key=openrouter_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=TEMPERATURE,
    )


def format_docs(docs):
    return "\n\n".join(
        f"[Chunk {i}]\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


def build_rag_chain(llm, vectorstore):
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )

    def retrieve(inputs):
        return vectorstore.similarity_search(inputs["question"], k=TOP_K)

    return (
        RunnablePassthrough.assign(docs=RunnableLambda(retrieve))
        | RunnablePassthrough.assign(context=lambda inputs: format_docs(inputs["docs"]))
        | RunnablePassthrough.assign(answer=prompt | llm | StrOutputParser())
    )


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🙋", layout="centered")
    init_state()

    st.title(f"🙋 {APP_TITLE}")
    st.caption("Ask anything about Subrata Pati. Answers come strictly from his profile PDF — nothing else.")

    # Auto-build the index from the bundled profile PDF on first use.
    if st.session_state.vectorstore is None:
        build_index()

    ready = st.session_state.vectorstore is not None
    if not ready:
        st.info("The profile index could not be built. Check the error message above and reload the page.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about Subrata Pati...", disabled=not ready)
    if not question:
        return

    llm = get_chat_model(get_secret("OPENROUTER_API_KEY"))
    if llm is None:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving profile context and thinking..."):
                result = build_rag_chain(llm, st.session_state.vectorstore).invoke({"question": question})
            answer = (result.get("answer") or "").strip() or "The model returned an empty response."
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error(f"Request failed: {exc}\n\nCheck your OpenRouter API key and quota, then try again.")


if __name__ == "__main__":
    main()
