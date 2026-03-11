from src.embeddings import invoke_bedrock
from src.validators import validate_relevance

def rewrite_query(query: str) -> str:
    prompt = f"""The search query below returned poor results.
Rewrite it to be more specific and likely to match technical documentation.

Original: {query}

Return ONLY the rewritten query, nothing else."""

    return invoke_bedrock(prompt, max_tokens=50, temperature=0.7).strip()

def decompose_query(query: str) -> list:
    prompt = f"""Break this question into 2-3 simpler sub-questions that can be answered independently.

Question: {query}

Return each sub-question on a new line, numbered. If the question is already simple, return just the original."""

    response = invoke_bedrock(prompt, max_tokens=200, temperature=0.3)

    sub_questions = []
    for line in response.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            parts = line.split(". ", 1)
            if len(parts) > 1:
                sub_questions.append(parts[1])

    return sub_questions if sub_questions else [query]

def corrective_retrieve(query: str, vectorstore, min_relevant: int = 2) -> dict:
    docs = vectorstore.retrieve(query, k=5)
    validated = [d for d in docs if validate_relevance(query, d["content"])["relevant"]]

    if len(validated) >= min_relevant:
        return {"documents": validated, "corrected": False}

    print(f"Only {len(validated)} relevant docs found. Rewriting query...")

    rewritten = rewrite_query(query)
    print(f"Rewritten query: {rewritten}")

    docs_retry = vectorstore.retrieve(rewritten, k=5)
    validated_retry = [d for d in docs_retry if validate_relevance(rewritten, d["content"])["relevant"]]

    seen = set()
    combined = []
    for d in validated + validated_retry:
        if d["content"] not in seen:
            combined.append(d)
            seen.add(d["content"])

    return {
        "documents": combined,
        "corrected": True,
        "original_query": query,
        "rewritten_query": rewritten
    }
