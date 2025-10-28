# baby_retrieval.py - Our first simple retrieval system

# Step 1: Store some text
documents = {
    "doc1": "Machine learning is a type of artificial intelligence. It helps computers learn from data.",
    "doc2": "Python is a programming language. It's easy to learn and very popular.",
    "doc3": "Web development involves creating websites. HTML, CSS, and JavaScript are the main tools."
}

# Step 2: Simple search function
def simple_search(question, documents):
    """Find documents that contain words from the question"""
    question_words = question.lower().split()
    results = []
    
    for doc_id, text in documents.items():
        text_words = text.lower().split()
        
        # Count how many question words appear in this document
        matches = 0
        for word in question_words:
            if word in text_words:
                matches += 1
        
        if matches > 0:
            results.append((doc_id, text, matches))
    
    # Sort by number of matches (best first)
    results.sort(key=lambda x: x[2], reverse=True)
    return results

# Step 3: Test it
if __name__ == "__main__":
    question = "What is machine learning?"
    results = simple_search(question, documents)
    
    print(f"Question: {question}")
    print("Results:")
    for doc_id, text, matches in results:
        print(f"  {doc_id}: {matches} matches")
        print(f"  Text: {text}")
        print()

# Add these test questions at the end of baby_retrieval.py

test_questions = [
    "What is machine learning?",
    "How to learn Python?", 
    "What is web development?",
    "Tell me about computers"
]

for question in test_questions:
    print(f"\n--- Question: {question} ---")
    results = simple_search(question, documents)
    
    if results:
        best_doc = results[0]
        print(f"Best match: {best_doc[0]} ({best_doc[2]} matches)")
        print(f"Text: {best_doc[1]}")
    else:
        print("No matches found")