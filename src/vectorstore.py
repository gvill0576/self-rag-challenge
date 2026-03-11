import chromadb
from src.embeddings import create_embedding

DOCUMENTS = [
    {"id": "doc1", "content": "Neural networks learn through backpropagation. The algorithm calculates gradients of the loss function with respect to each weight and adjusts them to minimize error."},
    {"id": "doc2", "content": "Overfitting occurs when a model memorizes training data instead of learning patterns. It performs well on training data but poorly on new, unseen data."},
    {"id": "doc3", "content": "To prevent overfitting, use techniques like regularization (L1/L2), dropout, early stopping, or collect more training data."},
    {"id": "doc4", "content": "Python is a popular programming language used for web development, data science, and automation."},
    {"id": "doc5", "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data."},
    {"id": "doc6", "content": "Learning rate controls how much to adjust weights during training. Too high causes instability, too low causes slow convergence."}
]

class VectorStore:
    def __init__(self):
        client = chromadb.Client()
        self.collection = client.create_collection(
            name="ml_docs",
            metadata={"hnsw:space": "cosine"}
        )
        self._load_documents()

    def _load_documents(self):
        print("Loading documents into vector store...")
        for doc in DOCUMENTS:
            embedding = create_embedding(doc["content"])
            self.collection.add(
                ids=[doc["id"]],
                embeddings=[embedding],
                documents=[doc["content"]],
                metadatas=[{"source": doc["id"]}]
            )
        print(f"Loaded {len(DOCUMENTS)} documents")

    def retrieve(self, query: str, k: int = 3) -> list:
        query_embedding = create_embedding(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        documents = []
        for i, doc in enumerate(results["documents"][0]):
            documents.append({
                "content": doc,
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i]
            })
        return documents
