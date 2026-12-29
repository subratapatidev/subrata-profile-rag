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
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
FREE_MODEL_OPTIONS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemini-2.0-flash-exp:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "qwen/qwen-2.5-72b-instruct:free",
]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TOP_K = 4
SNIPPET_CHARS = 300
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


def build_index(chunk_size, chunk_overlap):
    if not PROFILE_PDF.exists():
        st.error(f"Profile file not found: `{PROFILE_PDF}`")
        return
    with st.spinner("Loading and chunking the profile…"):
        chunks = split_profile(chunk_size, chunk_overlap)
    if not chunks:
        st.warning("No readable text found in the profile PDF — nothing to index.")
        return
    with st.spinner(f"Embedding {len(chunks)} chunks with `{EMBEDDING_MODEL}` (first run downloads the model)…"):
        try:
            vectorstore = FAISS.from_documents(chunks, get_embeddings())
        except Exception as exc:
            st.error(f"Index build failed: {exc}")
            return
    st.session_state.vectorstore = vectorstore
    st.session_state.index_meta = {"files": 1, "chunks": len(chunks)}
    st.toast("Profile index ready!", icon="✅")


def get_chat_model(openrouter_key, openrouter_model_name, temperature):
    if not openrouter_key:
        st.error(
            "Missing OpenRouter API key. Add `OPENROUTER_API_KEY` to st.secrets/env "
            "or paste it in the sidebar."
        )
        return None
    return ChatOpenAI(
        model=openrouter_model_name or DEFAULT_OPENROUTER_MODEL,
        api_key=openrouter_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
    )


def format_docs(docs):
    return "\n\n".join(
        f"[Chunk {i}] Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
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


def render_sources(sources):
    with st.expander("Retrieved sources"):
        for i, source in enumerate(sources, start=1):
            st.markdown(f"**{i}. 📄 {source['name']}**")
            st.markdown(f"> {source['snippet']}")


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🙋", layout="centered")
    init_state()

    st.title(f"🙋 {APP_TITLE}")
    st.caption("Ask anything about Subrata Pati. Answers come strictly from his profile PDF — nothing else.")

    with st.sidebar:
        st.header("⚙️ OpenRouter")
        openrouter_key = get_secret("OPENROUTER_API_KEY")
        if openrouter_key:
            st.caption("✅ OpenRouter key loaded from st.secrets / environment.")
        else:
            openrouter_key = st.text_input("OpenRouter API key", type="password")

        model_choice = st.selectbox(
            "Model (free)",
            FREE_MODEL_OPTIONS + ["Other…"],
            index=0,
        )
        openrouter_model_name = (
            st.text_input("Model ID", DEFAULT_OPENROUTER_MODEL)
            if model_choice == "Other…"
            else model_choice
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
        st.caption("Free models are rate-limited; pick another `:free` model from openrouter.ai/models if one fails.")

        st.divider()
        st.header("📄 Profile Index")
        chunk_size = st.slider("Chunk size", 200, 4000, DEFAULT_CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, max(chunk_size - 100, 0), min(DEFAULT_CHUNK_OVERLAP, max(chunk_size - 100, 0)), 50)
        if st.button("🔨 Rebuild Index", use_container_width=True):
            build_index(chunk_size, chunk_overlap)

        if st.session_state.vectorstore is not None:
            meta = st.session_state.index_meta or {}
            st.success(f"Index ready — {PROFILE_PDF.name}, {meta.get('chunks', 0)} chunks.")
        else:
            st.info("Index is built automatically on first use.")

    # Auto-build the index from the bundled profile PDF on first use.
    if st.session_state.vectorstore is None:
        build_index(chunk_size, chunk_overlap)

    st.divider()

    ready = st.session_state.vectorstore is not None
    if not ready:
        st.info("⬅️ Add your OpenRouter API key in the sidebar to enable chat.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask about Subrata Pati…", disabled=not ready)
    if not question:
        return

    llm = get_chat_model(openrouter_key, openrouter_model_name, temperature)
    if llm is None:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving profile context and thinking…"):
                result = build_rag_chain(llm, st.session_state.vectorstore).invoke({"question": question})
            answer = (result.get("answer") or "").strip() or "The model returned an empty response."
            sources = [
                {
                    "name": doc.metadata.get("source", "unknown"),
                    "snippet": " ".join(doc.page_content.split())[:SNIPPET_CHARS],
                }
                for doc in result.get("docs", [])
            ]
            st.markdown(answer)
            if sources:
                render_sources(sources)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as exc:
            st.error(f"Request failed: {exc}\n\nCheck your OpenRouter API key, model name, and quota, then try again.")


if __name__ == "__main__":
    main()
