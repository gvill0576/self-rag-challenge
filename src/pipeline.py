from src.embeddings import invoke_bedrock
from src.vectorstore import VectorStore
from src.validators import validate_relevance, validate_grounding, retrieve_with_validation
from src.corrective import corrective_retrieve, decompose_query
from src.memory import ConversationalMemory

vectorstore = VectorStore()

def basic_rag(query: str) -> dict:
    docs = vectorstore.retrieve(query, k=3)
    context = "\n\n".join([d["content"] for d in docs])

    prompt = f"""Answer the question based on the context provided.

Context:
{context}

Question: {query}

Answer:"""

    answer = invoke_bedrock(prompt)
    return {"answer": answer, "documents": docs, "validated": False}

def self_rag_pipeline(query: str) -> dict:
    print(f"\nSelf-RAG: {query}")

    retrieval = retrieve_with_validation(query, vectorstore, k=3)

    if not retrieval["documents"]:
        return {
            "answer": "I could not find relevant information to answer this question.",
            "confidence": "LOW",
            "documents_used": 0,
            "documents_rejected": len(retrieval["rejected"]),
            "fully_grounded": False,
            "validation_rate": 0
        }

    context = "\n\n".join([d["content"] for d in retrieval["documents"]])

    generation_prompt = f"""Answer the question based only on the context provided.
If the context does not contain enough information, say so.

Context:
{context}

Question: {query}

Answer:"""

    answer = invoke_bedrock(generation_prompt)

    print("Validating grounding...")
    grounding = validate_grounding(query, context, answer)

    if grounding["fully_grounded"] and retrieval["validation_rate"] >= 0.5:
        confidence = "HIGH"
    elif grounding["partially_grounded"] or retrieval["validation_rate"] >= 0.3:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    return {
        "answer": answer,
        "confidence": confidence,
        "documents_used": len(retrieval["documents"]),
        "documents_rejected": len(retrieval["rejected"]),
        "fully_grounded": grounding["fully_grounded"],
        "validation_rate": retrieval["validation_rate"]
    }

class SelfRAGPipeline:
    def basic_rag(self, query: str) -> dict:
        return basic_rag(query)

    def self_rag(self, query: str) -> dict:
        return self_rag_pipeline(query)

    def compare(self, query: str):
        print("\n" + "=" * 60)
        print(f"Comparing: {query}")
        print("=" * 60)

        print("\nBASIC RAG:")
        basic = basic_rag(query)
        print(f"Answer: {basic['answer'][:300]}")
        print("No validation performed.")

        print("\nSELF-RAG:")
        smart = self_rag_pipeline(query)
        print(f"Answer: {smart['answer'][:300]}")
        print(f"Confidence: {smart['confidence']}")
        print(f"Documents used: {smart['documents_used']}, rejected: {smart['documents_rejected']}")
