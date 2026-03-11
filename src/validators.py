from src.embeddings import invoke_bedrock

def validate_relevance(query: str, document: str) -> dict:
    prompt = f"""Evaluate if this document is relevant to answering the question.

Question: {query}
Document: {document}

Respond in this exact format:
RELEVANT: [YES or NO]
REASON: [One sentence explanation]"""

    response = invoke_bedrock(prompt, max_tokens=100, temperature=0.1)

    is_relevant = "YES" in response.upper().split("RELEVANT:")[1].split("\n")[0] if "RELEVANT:" in response else False
    reason = response.split("REASON:")[1].strip() if "REASON:" in response else "Could not parse"

    return {"relevant": is_relevant, "reason": reason}

def validate_grounding(query: str, context: str, answer: str) -> dict:
    prompt = f"""Evaluate if this answer is fully supported by the context provided.

Context:
{context}

Question: {query}
Answer: {answer}

Respond in this exact format:
GROUNDED: [FULLY, PARTIALLY, or NOT]
UNSUPPORTED: [List claims not in context, or "None"]
CONFIDENCE: [HIGH, MEDIUM, or LOW]"""

    response = invoke_bedrock(prompt, max_tokens=200, temperature=0.1)

    grounded_line = response.split("GROUNDED:")[1].split("\n")[0] if "GROUNDED:" in response else ""
    fully_grounded = "FULLY" in grounded_line.upper()
    partially_grounded = "PARTIALLY" in grounded_line.upper()

    confidence_line = response.split("CONFIDENCE:")[1].split("\n")[0] if "CONFIDENCE:" in response else ""
    confidence = "HIGH" if "HIGH" in confidence_line else "LOW" if "LOW" in confidence_line else "MEDIUM"

    return {
        "fully_grounded": fully_grounded,
        "partially_grounded": partially_grounded,
        "confidence": confidence,
        "raw": response
    }

def retrieve_with_validation(query: str, vectorstore, k: int = 3) -> dict:
    candidates = vectorstore.retrieve(query, k=k * 2)

    validated = []
    rejected = []

    print(f"Validating {len(candidates)} candidates...")

    for doc in candidates:
        result = validate_relevance(query, doc["content"])
        if result["relevant"]:
            validated.append(doc)
            print(f"  Relevant: {doc['source']}")
        else:
            rejected.append({"doc": doc, "reason": result["reason"]})
            print(f"  Rejected: {doc['source']} - {result['reason'][:60]}")

        if len(validated) >= k:
            break

    return {
        "documents": validated,
        "rejected": rejected,
        "validation_rate": len(validated) / len(candidates) if candidates else 0
    }
