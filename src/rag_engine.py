from io import BytesIO
from typing import List

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def _extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = DocxDocument(BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def build_vector_store(uploaded_files, api_key: str) -> FAISS:
    documents: List[Document] = []
    for file in uploaded_files:
        text = _extract_text(file).strip()
        if not text:
            continue
        documents.append(Document(page_content=text, metadata={"source": file.name}))
    if not documents:
        raise ValueError("No readable text found. Check that the files contain selectable text.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)


def answer_question(vector_store: FAISS, question: str, api_key: str, model: str = "gpt-4o-mini") -> dict:
    matches = vector_store.similarity_search(question, k=4)
    if not matches:
        return {"answer": "I couldn't find relevant information in the uploaded documents.", "sources": []}

    context_parts = []
    sources = []
    for index, doc in enumerate(matches, start=1):
        source = doc.metadata.get("source", "Uploaded document")
        context_parts.append(f"[Source {index}: {source}]\n{doc.page_content}")
        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)
    prompt = f"""You are a careful document question-answering assistant.
Answer the user's question using only the context below. If the context does not contain the answer, say that you cannot find the answer in the uploaded documents. Do not invent facts. Keep the answer clear and concise. Mention relevant source names where useful.

CONTEXT:
{context}

QUESTION:
{question}
"""
    llm = ChatOpenAI(api_key=api_key, model=model, temperature=0)
    response = llm.invoke(prompt)
    return {"answer": response.content, "sources": sources}
