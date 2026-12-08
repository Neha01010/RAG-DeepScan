import os
import json
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

DB_DIR = "dbv2/chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"

LLM_MODEL = "gemini-2.5-flash"

EMBED_QUERY_PREFIX = "search_query: "

SYSTEM_PROMPT = """You are a precise research assistant answering questions about a technical document.

Rules:
- Only answer using the CONTENT provided below. Do not use outside knowledge.
- Prioritize sentences that directly name/define architecture-level components over sentences describing sub-layers or minor details.
- If retrieved context contains garbled or non-sentence fragments (e.g. from diagram labels), do not quote them directly — describe the concept in your own words or omit it.
- If the answer is not present in the content, say clearly that you don't know — do not guess.
- Cite which Source number(s) you used for each claim.
"""


def get_vector_store():
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError(
            f"Vector database not found at '{DB_DIR}'. "
            f"Run the ingestion pipeline first to build your index."
        )

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectorstore


def retrieve_chunks(db, query: str, k: int = 4, use_mmr: bool = True):
    prefixed_query = EMBED_QUERY_PREFIX + query

    if use_mmr:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": max(20, k * 4), "lambda_mult": 0.5},
        )
        chunks = retriever.invoke(prefixed_query)
    else:
        retriever = db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": 0.3},
        )
        chunks = retriever.invoke(prefixed_query)

    print(f"Retrieved {len(chunks)} chunks for query: '{query}'")
    for i, c in enumerate(chunks):
        preview = c.page_content[:100].replace("\n", " ")
        print(f"  [{i+1}] {preview}...")

    return chunks


def build_context_block(chunks, max_chars_per_chunk: int = 2500) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"\n--- Source {i+1} ---\n"

        if "original_content" in chunk.metadata:
            try:
                original_data = json.loads(chunk.metadata["original_content"])
                raw_text = original_data.get("raw_text")
                tables_md = original_data.get("tables_md", [])
            except (json.JSONDecodeError, TypeError):
                raw_text, tables_md = None, []
        else:
            raw_text, tables_md = None, []

        text = (raw_text or chunk.page_content)[:max_chars_per_chunk]
        context += f"TEXT: {text}\n"

        for j, table in enumerate(tables_md):
            context += f"TABLE {j+1}:\n{table}\n"

    return context





def generate_final_answer(chunks, query: str, stream: bool = True) -> str:
    
    try:
        context = build_context_block(chunks)
        user_prompt = f"Question: {query}\n\nCONTENT TO ANALYZE:\n{context}"


        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

        messages = [SystemMessage(content=SYSTEM_PROMPT),HumanMessage(content=user_prompt),]

        if stream:
            full_text = ""
            for chunk in llm.stream(messages):
                print(chunk.content, end="", flush=True)
                full_text += chunk.content
            print()  
            return full_text
        else:
            response = llm.invoke(messages)
            return response.content

    except Exception as e:
        print(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."



def deep_scan(query: str, num_chunks: int = 6) -> str:
 
    print(f"Searching database for: '{query}'")

    db = get_vector_store()
    retrieved_chunks = retrieve_chunks(db, query, k=num_chunks)

    if not retrieved_chunks:
        return "I couldn't find anything relevant to that question in the document."

    final_answer = generate_final_answer(retrieved_chunks, query)
    return final_answer



if __name__ == "__main__":
    test_queries = [
        "What are the two main components of the Transformer architecture?",
        "How many attention heads does the base model use?",
        "According to Table 1, what is the maximum path length for a self-attention layer compared to a recurrent layer?",
        "What GPU model did the authors use for the 'big' model's inference benchmarking?",  # trap question
    ]

    for q in test_queries:
        print("\n" + "=" * 60)
        print(f"Q: {q}\n")

        answer = deep_scan(q)