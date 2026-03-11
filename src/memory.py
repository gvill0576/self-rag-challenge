from src.embeddings import invoke_bedrock

class ConversationalMemory:
    def __init__(self, max_history: int = 5):
        self.history = []
        self.max_history = max_history

    def add(self, query: str, answer: str):
        self.history.append({"query": query, "answer": answer})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def expand_query(self, query: str) -> str:
        if not self.history:
            return query

        last = self.history[-1]

        prompt = f"""Rewrite this query to be self-contained using the conversation context.

Previous Q: {last['query']}
Previous A: {last['answer'][:150]}
Current Q: {query}

If the current query uses pronouns like "it", "they", or "that" referring to the previous context, rewrite it to be standalone.
Otherwise return the original. Return ONLY the rewritten query."""

        expanded = invoke_bedrock(prompt, max_tokens=100, temperature=0.1).strip()
        return expanded if len(expanded) < len(query) * 3 else query

    def summarize(self) -> str:
        if len(self.history) <= 2:
            return "\n".join([f"Q: {h['query']}\nA: {h['answer'][:100]}" for h in self.history])

        old = self.history[:-2]
        recent = self.history[-2:]

        old_text = "\n".join([f"Q: {h['query']}\nA: {h['answer'][:80]}" for h in old])

        summary = invoke_bedrock(
            f"Summarize this conversation in 2 sentences:\n{old_text}\n\nSummary:",
            max_tokens=80,
            temperature=0.3
        )

        recent_text = "\n".join([f"Q: {h['query']}\nA: {h['answer'][:100]}" for h in recent])
        return f"Earlier: {summary}\n\nRecent:\n{recent_text}"

    def clear(self):
        self.history = []
        print("Conversation history cleared.")
