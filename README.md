# GenAI-Powered Document Q&A Chatbot

A portfolio implementation of a Retrieval-Augmented Generation (RAG) application. Upload PDF, DOCX, or TXT files, index their text with OpenAI embeddings and FAISS, then ask questions answered using retrieved document context.

## Features
- Streamlit chat interface
- PDF, DOCX, and TXT ingestion
- Recursive character text splitting with overlap
- OpenAI `text-embedding-3-small` embeddings
- FAISS similarity search
- OpenAI chat model for context-grounded answers
- Source filenames shown with answers
- Refuses to guess when the retrieved context does not contain an answer

## Architecture
`Upload -> Extract text -> Recursive chunking -> Embeddings -> FAISS -> Similarity retrieval -> LLM answer`

## Run locally

Use Python 3.10–3.12 (recommended).

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies and configure the API key:
```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own OpenAI API key:

```env
OPENAI_API_KEY=your_real_key
```

Start the app:
```bash
streamlit run app.py
```

## Deploy
Deploy the repository through Streamlit Community Cloud. Set `OPENAI_API_KEY` in the app's Secrets settings. Never commit `.env` or publish API keys.

## Important notes
- This is a portfolio/reproducible implementation, not a claim that this exact code was used during any past internship.
- OpenAI API usage may incur charges.
- Scanned/image-only PDFs need OCR, which is not included in this starter version.
- Do not upload real patient records, PHI, or other confidential data. Use synthetic/sample documents for demos.
- Source labels identify the uploaded file; page-level citations are not implemented in this version.

## Suggested improvements
- Add page-level citations and OCR for scanned PDFs.
- Add persistent vector storage and document deletion.
- Add authentication and role-based access for admin users.
- Add evaluation tests for retrieval quality and answer faithfulness.
