# L&D Knowledge Assistant

A context-aware RAG (Retrieval-Augmented Generation) prototype for Learning & Development. It answers questions only from a knowledge base and refuses to guess when nothing relevant is found.

## Features
- TF-IDF retrieval (with simple stemming and stop-word removal) over chunked markdown documents
- Basic personalization using role, experience level and skill gaps
- Relevance threshold, so it says "not found" instead of hallucinating
- Source citations with every answer
- Optional LLM-written answers via the Anthropic API (set `ANTHROPIC_API_KEY`)
- Streamlit chat interface

## How it works
1. Documents in `kb/` are split into chunks at `##` headings.
2. The user's question is matched against the chunks using TF-IDF and cosine similarity.
3. The user's skill gaps lightly boost related chunks (personalization).
4. If the best match is below the relevance threshold, the assistant declines to answer.
5. Otherwise the answer is generated from the retrieved chunks, either directly or with an LLM.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

Optional, for LLM answers:

    set ANTHROPIC_API_KEY=your-key

## Project structure
    app.py            Streamlit interface
    rag.py            Retrieval, personalization and answer logic
    kb/               Knowledge base (markdown files)
    requirements.txt  Dependencies

## Note
The knowledge base in `kb/` is simulated sample content for demonstration, not real company data.
