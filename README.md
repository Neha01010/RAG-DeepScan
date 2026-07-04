# DeepScan

DeepScan is a Retrieval-Augmented Generation (RAG) system that lets users upload a PDF and ask questions grounded strictly in its content. It uses a hybrid local + cloud architecture: Ollama runs embedding and summarization locally, while a cloud LLM (Gemini) generates the final answer from retrieved context — balancing cost, speed, and answer quality.

## Features

- **Hallucination control** — the model is instructed to answer only from retrieved context and explicitly say "I don't know" when the answer isn't present, rather than guessing.
- **Context-grounded answers** — every response is generated strictly from retrieved document chunks, with source attribution for traceability.
- **Table-aware retrieval** — tables are detected and parsed separately from prose during ingestion, so numeric/structured data isn't lost or garbled in the chunking process.
- **Clean text extraction** — chunks affected by layout-parsing artifacts (e.g. reversed or jumbled text pulled from diagram/figure labels in complex PDFs) are filtered out before indexing, preventing corrupted content from polluting retrieval or answers.

## Technical Details

**Local embedding + summarization (Ollama)**
Embeddings (`nomic-embed-text`) and chunk summarization (`llama3.2`) run locally via Ollama rather than through a cloud API. This avoids rate limits and per-token costs on high-frequency operations — every chunk needs an embedding, and every table-containing chunk needs a summary, so running these locally keeps the pipeline usable at scale without hitting cloud quotas.

**Cloud LLM for final answer generation (Gemini)**
The final, user-facing answer is generated using Gemini rather than the local model. Reasoning-heavy synthesis (disambiguating similar facts, correctly reading structured tables, multi-source synthesis) benefits significantly from a larger model's stronger instruction-following — a tradeoff made deliberately after comparing local (3B-parameter) model outputs against Gemini on identical retrieved context and finding a measurable accuracy gap on tasks requiring precise discrimination between similar values.

**Context window and chunk size tuning**
The LLM context window (`num_ctx`) is dynamically sized per query based on the actual token length of the retrieved context, rather than using a fixed large value. This avoids two failure modes: silent prompt truncation (Ollama defaults to a 2048-token context window, which can cut off retrieved content without warning) and unnecessary compute overhead from over-allocating context on CPU-bound inference. Chunk size and retrieval count (`k`) were similarly tuned — chunks that were too large slowed generation and diluted relevance, while too few retrieved chunks missed answers that spanned multiple sections.

**Retrieval strategy**
- Query and document embeddings use task-specific prefixes (`search_query:` / `search_document:`) as required by `nomic-embed-text`'s training format, which measurably improves retrieval relevance over unprefixed embeddings.
- Maximal Marginal Relevance (MMR) retrieval is used instead of plain similarity search, reducing redundant near-duplicate chunks competing for the same retrieval slot and improving topic coverage.
- Missing-metadata fallback ensures retrieved chunks always contribute their content to the prompt, even if enrichment metadata failed to persist — preventing silent information loss.

**Streaming responses**
Answers are streamed token-by-token to the UI rather than returned as a single blocking call, improving perceived responsiveness — particularly important on CPU-bound local inference where full-response latency can be significant.

## How to Run

**1. Clone the repo and install Python dependencies**
```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt --break-system-packages
```

**2. Install and set up Ollama** (for local embeddings + summarization)
- Download from [ollama.com](https://ollama.com) and install for your OS.
- Pull the required models:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```
- Make sure the Ollama app/service is running in the background before continuing.

**3. Install system dependencies for PDF parsing**
`unstructured` needs Poppler and Tesseract for PDF/table/OCR extraction:
```bash
# Ubuntu/Debian
sudo apt-get install poppler-utils tesseract-ocr

# macOS
brew install poppler tesseract
```

**4. Set up your Gemini API key** (for final answer generation)
Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_gemini_api_key_here
```
Get a free key from [Google AI Studio](https://aistudio.google.com/apikey).

**5. Ingest a document**
Place a PDF at `./docs/your_file.pdf`, update the path in `ingestion_pipeline.py` if needed, then run:
```bash
python ingestion_pipeline.py
```
This builds the vector store at `dbv2/chroma_db/`. Only needs to be run once per document (re-run if you upload a new one via the app).

**6. Launch the app**
```bash
streamlit run app.py
```
Open the local URL shown in the terminal, upload a PDF, and start asking questions.

**Optional — CLI testing without the UI**
```bash
python retrieval.py
```
Runs the built-in test queries directly in the terminal, useful for quick debugging without launching Streamlit.



- **Orchestration:** LangChain
- **Document parsing:** Unstructured (PDF partitioning, table structure inference, title-based chunking)
- **Embeddings:** Ollama (`nomic-embed-text`)
- **Local LLM:** Ollama (`llama3.2`) — summarization
- **Cloud LLM:** Gemini — final answer generation
- **Vector store:** ChromaDB
- **UI:** Streamlit

## Scope for Improvement

1. **History-aware conversation** — currently each query is handled independently; adding conversation memory would allow follow-up questions and multi-turn dialogue grounded in prior exchanges.
2. **Multi-query retrieval and re-ranking** — generating multiple reformulations of a user's query and re-ranking combined retrieval results would improve recall on ambiguous or under-specified questions.
3. **Image and figure processing** — diagrams, charts, and figures are currently excluded from ingestion; incorporating a vision-capable model to caption or describe visual content would close a meaningful information gap for visually dense documents.
