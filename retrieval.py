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

# CPU-only: model size is roughly linear with latency, so smaller wins big here.
# llama3.1:8b was noticeably better quality but too slow on CPU — 3B is the right tradeoff.
# Worth A/B testing qwen2.5:3b too, it's often better-per-size than llama3.2.
LLM_MODEL = "gemini-2.5-flash"

# On CPU, num_ctx directly drives compute cost even if your prompt is short.
# Don't blanket-set a large number — size it to what the prompt actually needs.
MIN_CTX = 2048
MAX_CTX = 4096

# Ollama doesn't always use all cores by default on CPU-only setups.
NUM_THREADS = os.cpu_count()

# Must match the prefix convention used at ingestion time for nomic-embed-text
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
    """Load the pre-existing ChromaDB vector store safely"""
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError(
            f"Vector database not found at '{DB_DIR}'. "
            f"Run the ingestion pipeline first to build your index."
        )

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectorstore


def retrieve_chunks(db, query: str, k: int = 4, use_mmr: bool = True):
    """
    Retrieve relevant chunks.
    - k=4 balances coverage against prompt length: with max_characters=3000
      chunks, k=3 was too small to guarantee the right section is in the
      candidate set, but on CPU every extra chunk adds real prefill latency —
      raise back to 5-6 only if you see answers missing information.
    - MMR (max marginal relevance) reduces redundant near-duplicate chunks
      competing for the same slot, which matters a lot with title-based chunking.
    - Also returns similarity scores so you can debug relevance at the console.
    """
    prefixed_query = EMBED_QUERY_PREFIX + query

    if use_mmr:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": max(20, k * 4), "lambda_mult": 0.5},
        )
        chunks = retriever.invoke(prefixed_query)
    else:
        # similarity_score_threshold lets you filter out weak/irrelevant matches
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
    """
    Build the CONTENT block for the prompt. Falls back to page_content if
    original_content metadata is missing instead of silently dropping the
    chunk entirely (the old code did this and could feed the LLM fewer
    sources than were actually retrieved, with no warning).

    max_chars_per_chunk truncates each chunk's raw text before it hits the
    prompt — full 3000-char chunks aren't usually needed and directly add to
    CPU prefill time. Raise this if you notice answers cutting off mid-fact.
    """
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

        # fallback: never silently skip a retrieved chunk
        text = (raw_text or chunk.page_content)[:max_chars_per_chunk]
        context += f"TEXT: {text}\n"

        for j, table in enumerate(tables_md):
            context += f"TABLE {j+1}:\n{table}\n"

    return context


def estimate_num_ctx(prompt: str, min_ctx: int = MIN_CTX, max_ctx: int = MAX_CTX) -> int:
    """
    Rough token estimate (~1.4 tokens/word for English technical text) so
    num_ctx is sized to the actual prompt instead of a blanket large value.
    On CPU this matters a lot: Ollama allocates compute proportional to
    num_ctx regardless of how much of it is actually used.
    """
    approx_tokens = int(len(prompt.split()) * 1.4)
    return min(max_ctx, max(min_ctx, approx_tokens + 512))  # +512 headroom for the answer itself


def generate_final_answer(chunks, query: str, stream: bool = True) -> str:
    """
    Generate final answer using retrieved text and tables.

    stream=True prints tokens as they're generated. This doesn't reduce total
    CPU time, but on CPU (where generation can take many seconds) it makes a
    real difference in *felt* latency — you see output immediately instead of
    staring at a blank screen until the whole response is ready.
    """
    try:
        context = build_context_block(chunks)
        user_prompt = f"Question: {query}\n\nCONTENT TO ANALYZE:\n{context}"

        # size num_ctx to the actual prompt instead of a fixed large value
        ctx_size = estimate_num_ctx(SYSTEM_PROMPT + user_prompt)

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", # Or your preferred model like gemini-2.5-pro
            temperature=0
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        if stream:
            full_text = ""
            for chunk in llm.stream(messages):
                print(chunk.content, end="", flush=True)
                full_text += chunk.content
            print()  # newline after streaming finishes
            return full_text
        else:
            response = llm.invoke(messages)
            return response.content

    except Exception as e:
        print(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."


# ==========================================
# MAIN QUERY ENTRY POINT
# ==========================================
def ask_study_buddy(query: str, num_chunks: int = 6) -> str:
    """The central function to query your RAG database"""
    print(f"Searching database for: '{query}'")

    db = get_vector_store()
    retrieved_chunks = retrieve_chunks(db, query, k=num_chunks)

    if not retrieved_chunks:
        return "I couldn't find anything relevant to that question in the document."

    final_answer = generate_final_answer(retrieved_chunks, query)
    return final_answer


# ==========================================
# TEST EXECUTION
# ==========================================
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
        # generate_final_answer streams tokens to console directly when stream=True,
        # so no need to print `answer` again here.
        answer = ask_study_buddy(q)