import pytest
from src.validators import validate_relevance, validate_grounding
from src.pipeline import self_rag_pipeline
from src.memory import ConversationalMemory

class TestRelevanceValidation:
    def test_relevant_document_accepted(self):
        result = validate_relevance(
            "How do neural networks learn?",
            "Neural networks learn through backpropagation by adjusting weights based on gradients."
        )
        assert result["relevant"] == True, f"Expected relevant=True but got: {result}"

    def test_irrelevant_document_rejected(self):
        result = validate_relevance(
            "How do neural networks learn?",
            "Python is a programming language used for web development and scripting."
        )
        assert result["relevant"] == False, f"Expected relevant=False but got: {result}"

class TestGroundingValidation:
    def test_grounded_answer_accepted(self):
        result = validate_grounding(
            "How do neural networks learn?",
            "Neural networks learn through backpropagation.",
            "Neural networks use backpropagation to learn."
        )
        assert result["fully_grounded"] or result["partially_grounded"], f"Expected grounded answer but got: {result}"

class TestSelfRAGQuality:
    def test_technical_query_returns_answer(self):
        result = self_rag_pipeline("How do neural networks learn?")
        assert result["confidence"] in ["HIGH", "MEDIUM"], f"Expected HIGH or MEDIUM confidence but got: {result['confidence']}"
        assert any(kw in result["answer"].lower() for kw in ["backpropagation", "gradient", "weight"]), \
            f"Expected technical keywords in answer but got: {result['answer']}"

    def test_out_of_scope_query_low_confidence(self):
        result = self_rag_pipeline("What is the weather today?")
        assert result["confidence"] == "LOW" or result["documents_used"] == 0, \
            f"Expected LOW confidence for out-of-scope query but got: {result['confidence']}"

class TestConversationalMemory:
    def test_pronoun_expansion(self):
        memory = ConversationalMemory()
        memory.add("What is overfitting?", "Overfitting is when a model memorizes training data instead of learning patterns.")
        expanded = memory.expand_query("How do I prevent it?")
        assert "overfit" in expanded.lower() or "prevent" in expanded.lower(), \
            f"Expected expanded query to reference overfitting but got: {expanded}"

    def test_history_summarization(self):
        memory = ConversationalMemory()
        for i in range(4):
            memory.add(f"Question {i}", f"Answer {i} with some content about machine learning")
        summary = memory.summarize()
        assert "Earlier:" in summary, f"Expected summarized history but got: {summary}"

    def test_history_limit_enforced(self):
        memory = ConversationalMemory(max_history=3)
        for i in range(5):
            memory.add(f"Question {i}", f"Answer {i}")
        assert len(memory.history) <= 3, f"Expected max 3 history items but got: {len(memory.history)}"

    def test_clear_resets_history(self):
        memory = ConversationalMemory()
        memory.add("A question", "An answer")
        memory.clear()
        assert len(memory.history) == 0, "Expected empty history after clear"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
