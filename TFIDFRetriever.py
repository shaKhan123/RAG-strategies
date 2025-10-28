"""
TF-IDF Retriever Implementation - Step by Step
"""

import math
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Set
from main import BaseRetriever, Chunk, SearchResult

class TFIDFRetriever(BaseRetriever):
    """TF-IDF based retrieval algorithm"""
    
    def __init__(self):
        super().__init__("TF_IDF")
        
        # Add all the properties we need
        self.vocabulary = set()              
        self.document_frequencies = {}       
        self.tf_idf_vectors = []            
        self.word_to_index = {}             
        self.index_to_word = {}             
        
        print("🎯 TF-IDF Retriever initialized")

    def add_chunks(self, chunks: List[Chunk]):
        """Add chunks and build TF-IDF index"""
        print(f"📝 TF-IDF: Processing {len(chunks)} chunks...")
        
        # Store chunks
        self.chunks.extend(chunks)
        
        # Build vocabulary from all chunks
        self._build_vocabulary(self.chunks)
        
        # Calculate document frequencies
        self._calculate_document_frequencies(self.chunks)
        
        # NEW: Calculate TF-IDF vectors for all chunks
        print("   🧮 Calculating TF-IDF vectors...")
        self.tf_idf_vectors = []
    
        for i, chunk in enumerate(self.chunks):
            print(f"   Processing chunk {i+1}/{len(self.chunks)}")
            vector = self._calculate_tf_idf_vector(chunk)
            self.tf_idf_vectors.append(vector)
        
        self.is_trained = True
        print(f"✅ TF-IDF: Created {len(self.tf_idf_vectors)} vectors")

    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search for relevant chunks using TF-IDF"""
        print(f"🔍 TF-IDF: Searching for '{query}' (top {top_k})")
        
        # Step 1: Check if we're trained
        if not self.is_trained:
            print(f"   ❌ Retriever not trained yet!")
            return []
        
        # Step 2: Convert query to vector
        print(f"   🔄 Converting query to vector...")
        query_vector = self._calculate_query_vector(query)
        
        # Step 3: Calculate similarities with all chunk vectors
        print(f"   📊 Calculating similarities with {len(self.tf_idf_vectors)} chunks...")
        similarities = []
        
        for i, chunk_vector in enumerate(self.tf_idf_vectors):
            print(f"      Comparing with chunk {i+1}: '{self.chunks[i].content[:30]}...'")
            similarity = self._cosine_similarity(query_vector, chunk_vector)
            similarities.append((i, similarity))
            print(f"         Similarity: {similarity:.4f}")
        
        # Step 4: Sort by similarity (highest first)
        print(f"   🔽 Sorting results by similarity...")
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Step 5: Create search results
        print(f"   📋 Creating search results...")
        results = []
        
        for rank, (chunk_idx, similarity) in enumerate(similarities[:top_k], 1):
            if similarity > 0:  # Only return results with non-zero similarity
                chunk = self.chunks[chunk_idx]
                result = SearchResult(
                    chunk=chunk,
                    score=similarity,
                    rank=rank,
                    algorithm=self.name,
                    metadata={
                        "similarity_type": "cosine",
                        "query_terms": self._preprocess_text(query)
                    }
                )
                results.append(result)
                print(f"      Result {rank}: chunk {chunk_idx+1}, score {similarity:.4f}")
        
        print(f"✅ Found {len(results)} relevant results")
        return results
        
    def _preprocess_text(self, text: str) -> List[str]:
        """Clean and tokenize text"""
        print(f"   🧹 Preprocessing: '{text[:50]}...'")
        
        text = text.lower()
        print(f"      Lowercase: '{text[:50]}...'")
        
        words = text.split()
        print(f"      Split into {len(words)} words: {words[:5]}...")
        
        clean_words = []
        for word in words:
            clean_word = ''.join(char for char in word if char.isalnum())
            if clean_word and len(clean_word) > 2:
                clean_words.append(clean_word)
        
        print(f"      Clean words: {clean_words[:5]}...")
        return clean_words
    
    def _build_vocabulary(self, chunks: List[Chunk]):
        """Build vocabulary from all chunks"""
        print("   📚 Building vocabulary...")
        
        all_words = set()
        
        for i, chunk in enumerate(chunks):
            print(f"      Processing chunk {i+1}: '{chunk.content[:30]}...'")
            words = self._preprocess_text(chunk.content)
            all_words.update(words)
            print(f"         Added {len(words)} words, total unique: {len(all_words)}")
        
        self.vocabulary = all_words
        print(f"   📚 Final vocabulary size: {len(self.vocabulary)} unique words")
        print(f"      Sample words: {sorted(list(self.vocabulary))[:10]}")
        
        sorted_vocab = sorted(self.vocabulary)
        self.word_to_index = {word: idx for idx, word in enumerate(sorted_vocab)}
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        
        print(f"   🗺️ Created mappings for {len(self.word_to_index)} words")
        print(f"      Example: '{sorted_vocab[0]}' -> index {self.word_to_index[sorted_vocab[0]]}")

    def _calculate_document_frequencies(self, chunks: List[Chunk]):
        """Calculate how many documents contain each word"""
        print("   📊 Calculating document frequencies...")
        
        self.document_frequencies = defaultdict(int)
        
        for i, chunk in enumerate(chunks):
            print(f"      Processing chunk {i+1}...")
            
            words = self._preprocess_text(chunk.content)
            unique_words_in_chunk = set(words)
            print(f"         Unique words in chunk: {sorted(unique_words_in_chunk)}")
            
            for word in unique_words_in_chunk:
                self.document_frequencies[word] += 1
                print(f"           '{word}' now in {self.document_frequencies[word]} documents")
        
        print(f"   📊 Document frequencies calculated:")
        for word, freq in sorted(self.document_frequencies.items())[:10]:
            print(f"      '{word}': {freq} documents")


    def _calculate_tf_idf_vector(self, chunk: Chunk) -> np.ndarray:
        """Calculate TF-IDF vector for a single chunk"""
        print(f"      🧮 Calculating TF-IDF for chunk: '{chunk.content[:30]}...'")
        
        # Step 1: Get words from chunk
        words = self._preprocess_text(chunk.content)
        print(f"         Words: {words}")
        
        # Step 2: Count word frequencies in this chunk
        word_counts = Counter(words)
        total_words = len(words)
        print(f"         Word counts: {dict(word_counts)}")
        print(f"         Total words: {total_words}")
        
        # Step 3: Create vector of zeros (one position for each word in vocabulary)
        vector = np.zeros(len(self.vocabulary))
        print(f"         Created vector of size: {len(vector)}")
        
        # Step 4: Calculate TF-IDF for each word in this chunk
        for word, count in word_counts.items():
            if word in self.word_to_index:
                # Calculate TF (Term Frequency)
                tf = count / total_words
                
                # Calculate IDF (Inverse Document Frequency)
                df = self.document_frequencies[word]
                idf = math.log(len(self.chunks) / df) if df > 0 else 0
                
                # Calculate TF-IDF
                tf_idf = tf * idf
                
                # Put TF-IDF score in the right position in vector
                word_index = self.word_to_index[word]
                vector[word_index] = tf_idf
                
                print(f"           '{word}': TF={tf:.3f}, IDF={idf:.3f}, TF-IDF={tf_idf:.3f} -> position {word_index}")
        
        print(f"         Vector: {vector[:10]}... (showing first 10 values)")
        return vector
    
    def _calculate_query_vector(self, query: str) -> np.ndarray:
        """Convert query to TF-IDF vector"""
        print(f"      🔍 Converting query to vector: '{query}'")
        
        # Step 1: Preprocess query just like documents
        words = self._preprocess_text(query)
        print(f"         Query words: {words}")
        
        # Step 2: Count word frequencies in query
        word_counts = Counter(words)
        total_words = len(words)
        print(f"         Query word counts: {dict(word_counts)}")
        
        # Step 3: Create vector of zeros
        vector = np.zeros(len(self.vocabulary))
        
        # Step 4: For query, we use simple term frequency (no IDF weighting)
        for word, count in word_counts.items():
            if word in self.word_to_index:
                # Simple term frequency for query
                tf = count / total_words
                
                word_index = self.word_to_index[word]
                vector[word_index] = tf
                
                print(f"           '{word}': TF={tf:.3f} -> position {word_index}")
            else:
                print(f"           '{word}': NOT in vocabulary (ignored)")
        
        print(f"         Query vector: {vector[:10]}... (first 10 values)")
        return vector
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        print(f"         📐 Calculating cosine similarity...")
        
        # Step 1: Calculate norms (lengths) of vectors
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        print(f"            Vector 1 norm: {norm1:.4f}")
        print(f"            Vector 2 norm: {norm2:.4f}")
        
        # Step 2: Avoid division by zero
        if norm1 == 0 or norm2 == 0:
            print(f"            One vector is zero -> similarity = 0.0")
            return 0.0
        
        # Step 3: Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        similarity = dot_product / (norm1 * norm2)
        
        print(f"            Dot product: {dot_product:.4f}")
        print(f"            Cosine similarity: {similarity:.4f}")
        
        return similarity

# Test the complete search functionality
if __name__ == "__main__":
    from main import Chunk
    
    test_chunks = [
        Chunk(id="chunk1", content="machine learning is powerful technology", document_id="doc1"),
        Chunk(id="chunk2", content="python programming is easy to learn", document_id="doc2"),
        Chunk(id="chunk3", content="machine learning uses data and algorithms", document_id="doc3"),
        Chunk(id="chunk4", content="web development uses html and css", document_id="doc4"),
    ]
    
    # Build TF-IDF index
    print("=" * 60)
    print("BUILDING TF-IDF INDEX")
    print("=" * 60)
    
    retriever = TFIDFRetriever()
    retriever.add_chunks(test_chunks)
    
    # Test searches
    test_queries = [
        "machine learning",
        "python programming", 
        "web development",
        "data algorithms"
    ]
    
    for query in test_queries:
        print("\n" + "=" * 60)
        print(f"SEARCHING FOR: '{query}'")
        print("=" * 60)
        
        results = retriever.search(query, top_k=3)
        
        print(f"\n📊 SEARCH RESULTS:")
        print("-" * 40)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"{i}. Score: {result.score:.4f}")
                print(f"   Document: {result.chunk.document_id}")
                print(f"   Chunk: {result.chunk.id}")
                print(f"   Content: '{result.chunk.content}'")
                print()
        else:
            print("No results found!")
        
        print("-" * 40)
    from main import Chunk
    
    test_chunks = [
        Chunk(id="chunk1", content="machine learning is powerful", document_id="doc1"),
        Chunk(id="chunk2", content="python programming is easy", document_id="doc2"),
        Chunk(id="chunk3", content="machine learning uses data", document_id="doc3"),
    ]
    
    retriever = TFIDFRetriever()
    retriever.add_chunks(test_chunks)
    
    print(f"\nRetriever status:")
    print(f"  Is trained: {retriever.is_trained}")
    print(f"  Vocabulary size: {len(retriever.vocabulary)}")
    print(f"  Chunks processed: {len(retriever.chunks)}")