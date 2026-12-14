import os
import streamlit as st
from dotenv import load_dotenv
from src.rag_engine import build_vector_store, answer_question

load_dotenv()
st.set_page_config(page_title="Document Q&A | RAG Assistant", page_icon="📚", layout="wide")

st.title("📚 GenAI-Powered Document Q&A")
st.caption("Upload your documents and ask questions. Answers are grounded in the content you provide.")

api_key = os.getenv("OPENAI_API_KEY", "")
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Chat model", ["gpt-4o-mini", "gpt-4.1-mini"], index=0)
    st.caption("Your API key is read from the local .env file and is never displayed.")
    if not api_key:
        st.warning("Add OPENAI_API_KEY to your .env file to enable AI answers.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "file_names" not in st.session_state:
    st.session_state.file_names = []
if "chat" not in st.session_state:
    st.session_state.chat = []

st.subheader("1. Upload documents")
uploads = st.file_uploader("Choose PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True)
if st.button("Process documents", type="primary", disabled=not uploads):
    if not api_key:
        st.error("Missing OPENAI_API_KEY. Add it to .env and restart the app.")
    else:
        try:
            with st.spinner("Extracting text, creating chunks, and building the FAISS index..."):
                st.session_state.vector_store = build_vector_store(uploads, api_key)
                st.session_state.file_names = [f.name for f in uploads]
                st.session_state.chat = []
            st.success(f"Processed {len(uploads)} document(s). You can ask questions below.")
        except Exception as exc:
            st.error(f"Could not process documents: {exc}")

if st.session_state.file_names:
    st.info("Indexed files: " + ", ".join(st.session_state.file_names))

st.divider()
st.subheader("2. Ask questions")
for item in st.session_state.chat:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            with st.expander("Sources"):
                for source in item["sources"]:
                    st.write(f"• {source}")

question = st.chat_input("Ask something about your uploaded documents...", disabled=st.session_state.vector_store is None or not api_key)
if question:
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents and generating an answer..."):
            try:
                result = answer_question(st.session_state.vector_store, question, api_key, model)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for source in result["sources"]:
                            st.write(f"• {source}")
                st.session_state.chat.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
            except Exception as exc:
                st.error(f"Unable to answer: {exc}")

st.caption("Privacy note: documents are processed in this app session and sent to the configured embedding/chat API. Do not upload confidential patient or personal data.")
