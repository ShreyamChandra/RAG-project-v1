import hashlib
import os
import sys
from pathlib import Path
from google.genai import types


import tiktoken
from google import genai
from pinecone import DenseVectorQuery, EmbedQuery, Pinecone
from pypdf import PdfReader

#declaration and initialization

KNOWLEDGE_DIR = (
    Path(__file__).resolve().parent
    / "knowledge"
)
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "shop-support")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "policies")

INDEX_NAME = "shop-support"
NAMESPACE ="policies"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
CHAT_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 300
TOP_K = 4


def require_key(name: str, fallback_name: str) -> str:
    value = os.getenv(name) or os.getenv(fallback_name)
    if not value:
        raise RuntimeError(
            f"Set {name} (or {fallback_name}) before running the program."
        )
    return value


#clients 
genai_client = genai.Client(api_key=require_key("GENAI_API_KEY", "OWN_KEY"))
pinecone_client = Pinecone(api_key=require_key("PINECONE_API_KEY", "OWN_KEY"))
pinecone_index = pinecone_client.Index(INDEX_NAME)
tokenizer = tiktoken.get_encoding("cl100k_base")

#custom logs
print(pinecone_client.list_indexes())
print(pinecone_client.indexes.describe(INDEX_NAME).schema)
print(INDEX_NAME)
print(pinecone_client.has_index(INDEX_NAME))


def split_into_token_chunks(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    tokens = tokenizer.encode(text)
    chunks = []

    for start in range(0, len(tokens), chunk_size):
        chunk = tokenizer.decode(tokens[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)

    return chunks


def read_knowledge_base() -> list[dict]:
    chunks = []
    print(KNOWLEDGE_DIR)
    for pdf_path in sorted(KNOWLEDGE_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)

        for chunk_number, chunk_text in enumerate(split_into_token_chunks(text)):
            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "source": pdf_path.name,
                        "chunk": chunk_number,
                    },
                }
            )

    return chunks


def stable_id(chunk: dict) -> str:
    raw_id = (
        f"{chunk['metadata']['source']}:{chunk['metadata']['chunk']}:{chunk['text']}"
    )
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def load_knowledge_base() -> int:
    chunks = read_knowledge_base()
    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embedding_response = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[chunk["text"] for chunk in batch],
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSIONS,       # Optional (default is 3072)
            ),
        )

        records = []
        for chunk, embedding in zip(batch, embedding_response.embeddings):
            records.append(
                {
                    "_id": stable_id(chunk),
                    # "chunk_text": embedding.values,
                     "chunk_text": chunk["text"],
                    "source": chunk["metadata"]["source"],
                    "chunk": chunk["metadata"]["chunk"]
                }
            )
        # print(records)
        pinecone_index.documents.upsert(documents=records, namespace=NAMESPACE)

    return len(chunks)


def answer_user_query(question: str) -> str:
    
    # query_embedding = genai_client.models.embed_content(
    #     model=EMBEDDING_MODEL,
    #     contents=question,
    #     config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS),
    # )

    # query_vector = query_embedding.embeddings[0].values
    # print(query_vector)
    search_result = pinecone_index.documents.search(
        namespace=NAMESPACE,
        top_k=TOP_K,
        score_by=[
            EmbedQuery(field="chunk_text", query=question)
        ],
        include_fields=["chunk_text", "source", "chunk"]
    )

    # context = "\n\n".join(
    #     match.metadata.get("text", "")
    #     for match in search_result.matches
    #     if match.metadata and match.metadata.get("text")
    # )

    context = "\n\n".join(
        match.get("chunk_text", "")
        for match in search_result.matches
        if match.get("chunk_text")
    )

    instructions = f'''You are an AI customer support assistant for our e-commerce company.

Answer the customer using ONLY the company information provided below.

If the answer is not available in the provided information, say:
"I don't have that information in the company documents."

COMPANY INFORMATION
{context}'''

    # response = openai_client.responses.create(
    response = genai_client.interactions.create(
        model=CHAT_MODEL,
        system_instruction=instructions,
        input=question,
    )
    return response.output_text


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is the return policy?"
    chunk_count = load_knowledge_base()
    print(f"Loaded {chunk_count} knowledge chunks.")

    # Simple function call; no REST API or web framework is used.
    answer = answer_user_query(question)
    print(answer)


if __name__ == "__main__":
    main()