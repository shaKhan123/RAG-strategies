"""
Test TF-IDF with Main Framework
"""

from main import RetrievalLab, create_sample_documents
from TFIDFRetriever import TFIDFRetriever

def test_tfidf_with_framework():
    print("🧪 Testing TF-IDF with Main Framework")
    print("=" * 50)
    
    # Create lab
    lab = RetrievalLab()
    
    # Add sample documents
    documents = create_sample_documents()
    for doc in documents:
        print(f"Adding document: {doc.id}")
        lab.add_document(doc, chunking_method="words", chunk_size=30, overlap=5)
    
    # Add TF-IDF retriever
    print(f"\nAdding TF-IDF retriever...")
    tfidf = TFIDFRetriever()
    lab.add_retriever(tfidf)
    
    # Test searches
    test_queries = [
        "machine learning algorithms",
        "python programming language",
        "web development",
        "data science"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 30)
        
        results = lab.search("TF_IDF", query, top_k=2)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result.score:.4f}")
            print(f"   Doc: {result.chunk.document_id}")
            print(f"   Text: {result.chunk.content[:60]}...")

if __name__ == "__main__":
    test_tfidf_with_framework()