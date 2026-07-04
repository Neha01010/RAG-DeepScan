import os
import json
from typing import List
import re
from dotenv import load_dotenv

# Unstructured for document parsing
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

# LangChain components
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DB_DIR = "dbv2/chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"

# CPU-only: an 8B model is much better at summarization but too slow on CPU.
# 3B is the right tradeoff here — ingestion runs many more LLM calls than
# retrieval (one per table-containing chunk), so model size matters even more.
LLM_MODEL_SUMMARY = "llama3.2:3b"

# Ollama defaults to num_ctx=2048 unless told otherwise, which can silently
# truncate prompts. But don't blanket-set something huge either — on CPU that
# directly costs compute. 4096 covers a 3000-char chunk + table + instructions
# comfortably without over-allocating.
NUM_CTX = 4096
NUM_THREADS = os.cpu_count()

# nomic-embed-text was trained with task prefixes. Skipping these measurably
# hurts retrieval quality — this is the single most common nomic mistake.
EMBED_DOC_PREFIX = "search_document: "


# ==========================================
# STEP 1: PARTITIONING THE PDF
# ==========================================
def partition_document(file_path: str):
    """Extract elements from PDF using unstructured"""
    print(f"Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        # Turn these on once you're ready to handle figures/diagrams:
        # extract_image_block_types=["Image", "Table"],
        # extract_image_block_to_payload=True,
    )

    print(f"Extracted {len(elements)} elements")
    return elements


def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy"""
    print("Creating smart chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )

    print(f"Created {len(chunks)} chunks")
    return chunks


def debug_dump_chunks(chunks, n: int = 8, out_path: str = "chunk_debug.txt"):
    """
    Two-column academic PDFs (like Attention Is All You Need) are the #1 cause
    of bad RAG answers on papers like this — the hi_res layout model can jumble
    reading order across columns, producing chunks that are grammatically broken
    even though the raw text/table extraction "worked". Always eyeball this
    before touching embeddings, models, or prompts.
    """
    print(f"Writing first {n} chunks to {out_path} for manual inspection...")
    with open(out_path, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks[:n]):
            f.write(f"\n{'='*20} CHUNK {i} {'='*20}\n")
            f.write(c.text[:800])
            f.write("\n")
    print("  -> Look for sentences that don't logically flow into each other.")
    print("  -> If you see column-jumbling, fix at the partition step (see notes),")
    print("     not by tuning the LLM prompt — garbled source text can't be prompted away.")


def html_table_to_markdown(html: str) -> str:
    """
    Convert extracted table HTML to a compact markdown-ish table.
    Raw HTML burns a lot of context-window budget for little benefit with
    small local models — markdown is denser and easier for the LLM to reason over.
    """
    try:
        rows = re.findall(r"<tr.*?>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        out_rows = []
        for row in rows:
            cells = re.findall(r"<t[dh].*?>(.*?)</t[dh]>", row, re.DOTALL | re.IGNORECASE)
            cells = [re.sub(r"<.*?>", "", c).strip() for c in cells]
            if cells:
                out_rows.append(" | ".join(cells))
        return "\n".join(out_rows) if out_rows else html
    except Exception:
        return html  # fall back to raw HTML rather than dropping the table

def is_likely_garbled(text: str, min_common_word_ratio: float = 0.15) -> bool:
    """Heuristic: real English has a decent ratio of common short words."""
    common = {"the","a","is","of","to","and","in","that","for","are","this","we"}
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < 10:
        return False  # too short to judge, let it through
    ratio = sum(1 for w in words if w in common) / len(words)
    return ratio < min_common_word_ratio


def is_likely_garbled(text: str, min_common_word_ratio: float = 0.15, max_single_char_ratio: float = 0.35, min_words: int = 10) -> bool:
    """
    Heuristic filter for text mangled by layout/vector-graphic extraction —
    e.g. reversed/mirrored text pulled from diagram labels (common with
    hi_res on figures like attention visualizations).
 
    Two signals, either triggers a "garbled" verdict:
    1. High ratio of single-character tokens — reversed/mirrored text often
       fragments into isolated letters ("n o i e h T w a L..."), which real
       prose essentially never does.
    2. Low ratio of common English function words ("the", "a", "is", ...).
 
    NOTE: this should only be called on chunks unstructured did NOT detect
    as containing a table — table headers and formula notation can trigger
    signal #2 as false positives (few function words), so table-detected
    chunks are trusted via unstructured's own detection instead.
 
    Returns True if the text looks garbled and should be filtered out.
    """
    common_words = {
        "the", "a", "an", "is", "of", "to", "and", "in", "that", "for",
        "are", "this", "we", "on", "as", "with", "be", "by", "it", "was",
    }
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < min_words:
        return False  # too short to judge reliably — let it through
 
    single_char_ratio = sum(1 for w in words if len(w) == 1) / len(words)
    if single_char_ratio > max_single_char_ratio:
        return True
 
    common_ratio = sum(1 for w in words if w in common_words) / len(words)
    return common_ratio < min_common_word_ratio


def separate_content_types(chunk):
    """Analyze what types of content are in a chunk"""
    content_data = {
        "text": chunk.text,
        "tables": [],
        "types": ["text"],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(html_table_to_markdown(table_html))

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def create_ai_enhanced_summary(text: str, tables: List[str]) -> str:
    """Create AI-enhanced summary using Ollama"""
    try:
        print("     -> Using Ollama for text/table content...")
        llm = ChatOllama(
            model=LLM_MODEL_SUMMARY,
            temperature=0,
            num_ctx=NUM_CTX,
            num_thread=NUM_THREADS,
        )

        content = f"Summarize this for search/retrieval:\n{text}"
        if tables:
            content += "\n\nTABLES (markdown):\n" + "\n\n".join(
                f"Table {i+1}:\n{table}" for i, table in enumerate(tables)
            )
        content += (
            "\n\nFocus on: key facts, numbers, named components, and search terms. "
            "Be concise but do not drop specific numeric values."
        )
        return llm.invoke(content).content

    except Exception as e:
        print(f"     [!] AI summary failed: {e}")
        return text[:300] + "..."

def summarise_chunks(chunks):
    """
    Process all chunks. IMPORTANT: previously, chunks WITHOUT tables were
    embedded on raw text while chunks WITH tables were embedded on an
    AI-generated summary. That inconsistency hurts retrieval — embedding raw
    text usually matches query vocabulary better than a paraphrased summary.
 
    New approach: always embed (prefixed) raw text. Only use the AI summary
    to *augment* what's embedded when tables are present, not replace it.
    """
    print("Processing chunks...")
    langchain_documents = []
    total_chunks = len(chunks)
    skipped = 0
 
    for i, chunk in enumerate(chunks):
        print(f"   Processing chunk {i+1}/{total_chunks}")
        content_data = separate_content_types(chunk)
 
        # Filter out chunks mangled by layout/vector-graphic extraction
        # (e.g. reversed text pulled from figure/diagram labels) BEFORE
        # spending an LLM call summarizing garbage or polluting the index
        # with a chunk that could get retrieved and even quoted later.
        #
        # Only applied when unstructured did NOT detect a table in this chunk —
        # table content (formula notation, dense headers) can trigger the same
        # "low common-word ratio" heuristic as genuinely garbled text, so we
        # trust unstructured's table detection over the heuristic there instead.
        if not content_data["tables"] and is_likely_garbled(content_data["text"]):
            print(f"     [!] Skipping chunk {i} — looks garbled, not real prose")
            print(f"         preview: {chunk.text[:80]!r}")
            skipped += 1
            continue
 
        if content_data["tables"]:
            table_summary = create_ai_enhanced_summary(
                content_data["text"], content_data["tables"]
            )
            # embed raw text + summary together so both vocab styles are searchable
            embed_text = f"{content_data['text']}\n\nSummary: {table_summary}"
        else:
            embed_text = content_data["text"]
 
        doc = Document(
            page_content=EMBED_DOC_PREFIX + embed_text,
            metadata={
                "chunk_index": i,
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_md": content_data["tables"],
                    }
                ),
            },
        )
        langchain_documents.append(doc)
 
    print(f"Processed {len(langchain_documents)} chunks ({skipped} skipped as garbled)")
    return langchain_documents


def create_vector_store(documents, persist_directory=DB_DIR):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Vector store saved to {persist_directory}")
    return vectorstore


def run_complete_ingestion_pipeline(pdf_path: str):
    """Run the complete RAG ingestion pipeline"""
    print("Starting RAG Ingestion Pipeline")
    print("=" * 50)

    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    debug_dump_chunks(chunks)  # <-- always check chunk_debug.txt before trusting the model
    summarised_chunks = summarise_chunks(chunks)
    db = create_vector_store(summarised_chunks)

    print("Pipeline completed successfully!")
    return db


if __name__ == "__main__":
    PDF_FILE = "./docs/rp4.pdf"
    run_complete_ingestion_pipeline(PDF_FILE)