import os
import json
from typing import List
import re
from dotenv import load_dotenv

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title


from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DB_DIR = "dbv2/chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"


LLM_MODEL_SUMMARY = "llama3.2:3b"


NUM_CTX = 4096
NUM_THREADS = os.cpu_count()


EMBED_DOC_PREFIX = "search_document: "



def partition_document(file_path: str):
    """Extract elements from PDF using unstructured"""
    print(f"Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        # extract_image_block_types=["Image", "Table"],
        # extract_image_block_to_payload=True,
    )

    print(f"Extracted {len(elements)} elements")
    return elements


def create_chunks_by_title(elements):
    print("Creating chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )

    print(f"Created {len(chunks)} chunks")
    return chunks


'''def debug_dump_chunks(chunks, n: int = 8, out_path: str = "chunk_debug.txt"):
    
    print(f"Writing first {n} chunks to {out_path} for manual inspection...")
    with open(out_path, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks[:n]):
            f.write(f"\n{'='*20} CHUNK {i} {'='*20}\n")
            f.write(c.text[:800])
            f.write("\n")
    print("  -> Look for sentences that don't logically flow into each other.")
    print("  -> If you see column-jumbling, fix at the partition step (see notes),")
    print("     not by tuning the LLM prompt — garbled source text can't be prompted away.")'''


def html_table_to_markdown(html: str) -> str:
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
        return html 

def is_likely_garbled(text: str, min_common_word_ratio: float = 0.15) -> bool:
    common = {"the","a","is","of","to","and","in","that","for","are","this","we"}
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < 10:
        return False 
    ratio = sum(1 for w in words if w in common) / len(words)
    return ratio < min_common_word_ratio


def is_likely_garbled(text: str, min_common_word_ratio: float = 0.15, max_single_char_ratio: float = 0.35, min_words: int = 10) -> bool:
    
    common_words = {
        "the", "a", "an", "is", "of", "to", "and", "in", "that", "for",
        "are", "this", "we", "on", "as", "with", "be", "by", "it", "was",
    }
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < min_words:
        return False 
 
    single_char_ratio = sum(1 for w in words if len(w) == 1) / len(words)
    if single_char_ratio > max_single_char_ratio:
        return True
 
    common_ratio = sum(1 for w in words if w in common_words) / len(words)
    return common_ratio < min_common_word_ratio


def separate_content_types(chunk):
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
    print("Processing chunks...")
    langchain_documents = []
    total_chunks = len(chunks)
    skipped = 0
 
    for i, chunk in enumerate(chunks):
        print(f"   Processing chunk {i+1}/{total_chunks}")
        content_data = separate_content_types(chunk)
 
        if not content_data["tables"] and is_likely_garbled(content_data["text"]):
            print(f"     [!] Skipping chunk {i} ---garbled")
            print(f"         preview: {chunk.text[:80]!r}")
            skipped += 1
            continue
 
        if content_data["tables"]:
            table_summary = create_ai_enhanced_summary(content_data["text"], content_data["tables"])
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
    print("Starting RAG Ingestion Pipeline")
    print("=" * 50)

    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    summarised_chunks = summarise_chunks(chunks)
    db = create_vector_store(summarised_chunks)

    print("Pipeline completed successfully!")
    return db


if __name__ == "__main__":
    PDF_FILE = "./docs/rp4.pdf"
    run_complete_ingestion_pipeline(PDF_FILE)