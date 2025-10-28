"""
Retrieval Algorithm Framework
Foundation for implementing and comparing different retrieval algorithms
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
import time
import json

@dataclass
class Document:
    """Document container"""
    id: str
    content: str
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class Chunk:
    """Document chunk after processing"""
    id: str
    content: str
    document_id: str
    start_pos: int = 0
    end_pos: int = 0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class SearchResult:
    """Single search result"""
    chunk: Chunk
    score: float
    rank: int
    algorithm: str
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class BaseRetriever(ABC):
    """Base class for all retrieval algorithms"""
    
    def __init__(self, name: str):
        self.name = name
        self.chunks = []
        self.is_trained = False
    
    @abstractmethod
    def add_chunks(self, chunks: List[Chunk]):
        """Add chunks to the retrieval system"""
        pass
    
    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search for relevant chunks"""
        pass
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about this retriever"""
        return {
            "name": self.name,
            "num_chunks": len(self.chunks),
            "is_trained": self.is_trained,
            "algorithm_type": self.__class__.__name__
        }

class SimpleChunker:
    """Simple text chunking utilities"""
    
    @staticmethod
    def by_words(text: str, doc_id: str, chunk_size: int = 100, overlap: int = 20) -> List[Chunk]:
        """Split text by word count with overlap"""
        words = text.split()
        chunks = []
        
        start = 0
        chunk_idx = 0
        
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = ' '.join(chunk_words)
            
            if chunk_text.strip():
                chunk = Chunk(
                    id=f"{doc_id}_chunk_{chunk_idx}",
                    content=chunk_text.strip(),
                    document_id=doc_id,
                    start_pos=start,
                    end_pos=end,
                    metadata={
                        "chunk_method": "words",
                        "word_count": len(chunk_words),
                        "char_count": len(chunk_text)
                    }
                )
                chunks.append(chunk)
                chunk_idx += 1
            
            start = end - overlap
            if start >= len(words):
                break
        
        return chunks
    
    @staticmethod
    def by_sentences(text: str, doc_id: str, sentences_per_chunk: int = 3) -> List[Chunk]:
        """Split text by sentences"""
        import re
        
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        for i in range(0, len(sentences), sentences_per_chunk):
            chunk_sentences = sentences[i:i + sentences_per_chunk]
            chunk_text = '. '.join(chunk_sentences)
            
            if chunk_text.strip():
                chunk = Chunk(
                    id=f"{doc_id}_sent_chunk_{len(chunks)}",
                    content=chunk_text.strip(),
                    document_id=doc_id,
                    start_pos=i,
                    end_pos=min(i + sentences_per_chunk, len(sentences)),
                    metadata={
                        "chunk_method": "sentences",
                        "sentence_count": len(chunk_sentences)
                    }
                )
                chunks.append(chunk)
        
        return chunks

class RetrievalLab:
    """Main lab for experimenting with retrieval algorithms"""
    
    def __init__(self):
        self.documents = {}
        self.chunks = []
        self.retrievers = {}
        self.search_history = []
    
    def add_document(self, document: Document, chunking_method: str = "words", **chunk_params):
        """Add document with chunking"""
        print(f"📄 Adding document: {document.id}")
        
        self.documents[document.id] = document
        
        # Chunk the document
        if chunking_method == "words":
            new_chunks = SimpleChunker.by_words(document.content, document.id, **chunk_params)
        elif chunking_method == "sentences":
            new_chunks = SimpleChunker.by_sentences(document.content, document.id, **chunk_params)
        else:
            # Default: treat entire document as one chunk
            new_chunks = [Chunk(
                id=f"{document.id}_full",
                content=document.content,
                document_id=document.id,
                metadata={"chunk_method": "full_document"}
            )]
        
        print(f"   Created {len(new_chunks)} chunks using '{chunking_method}' method")
        
        self.chunks.extend(new_chunks)
        
        # Add to all existing retrievers
        for retriever in self.retrievers.values():
            retriever.add_chunks(new_chunks)
        
        return new_chunks
    
    def add_retriever(self, retriever: BaseRetriever):
        """Add a new retrieval algorithm"""
        print(f"🔧 Adding retriever: {retriever.name}")
        
        self.retrievers[retriever.name] = retriever
        
        # Train on existing chunks
        if self.chunks:
            print(f"   Training on {len(self.chunks)} existing chunks...")
            retriever.add_chunks(self.chunks.copy())
        
        print(f"✅ {retriever.name} ready!")
    
    def search(self, retriever_name: str, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search using a specific retriever"""
        if retriever_name not in self.retrievers:
            available = list(self.retrievers.keys())
            raise ValueError(f"Retriever '{retriever_name}' not found. Available: {available}")
        
        start_time = time.time()
        results = self.retrievers[retriever_name].search(query, top_k)
        search_time = time.time() - start_time
        
        # Record search in history
        self.search_history.append({
            "query": query,
            "retriever": retriever_name,
            "results_count": len(results),
            "search_time": search_time,
            "timestamp": time.time()
        })
        
        return results
    
    def compare_all(self, query: str, top_k: int = 3):
        """Compare all retrievers on the same query"""
        print(f"\n🔍 Comparing all retrievers on: '{query}'")
        print("=" * 80)
        
        if not self.retrievers:
            print("❌ No retrievers available")
            return
        
        all_results = {}
        
        for name in self.retrievers.keys():
            print(f"\n📊 {name.upper()}")
            print("-" * 40)
            
            start_time = time.time()
            results = self.search(name, query, top_k)
            search_time = time.time() - start_time
            
            all_results[name] = results
            
            if not results:
                print("   No results found")
            else:
                for i, result in enumerate(results, 1):
                    print(f"   {i}. Score: {result.score:.4f}")
                    print(f"      Doc: {result.chunk.document_id}")
                    print(f"      Text: {result.chunk.content[:80]}...")
                    print()
            
            print(f"   Search time: {search_time:.4f}s")
        
        return all_results
    
    def get_stats(self):
        """Show system statistics"""
        print(f"\n📊 Retrieval Lab Statistics")
        print("=" * 40)
        print(f"Documents: {len(self.documents)}")
        print(f"Chunks: {len(self.chunks)}")
        print(f"Retrievers: {len(self.retrievers)}")
        print(f"Searches performed: {len(self.search_history)}")
        
        if self.retrievers:
            print(f"\n🔧 Available Retrievers:")
            for name, retriever in self.retrievers.items():
                info = retriever.get_info()
                print(f"   - {name}: {info['algorithm_type']}")

# Sample data for testing
def create_sample_documents() -> List[Document]:
    """Create sample documents for testing retrieval algorithms"""
    
    return [
        Document(
            id="ml_intro",
            content="""
            Machine learning is a method of data analysis that automates analytical model building. 
            It is a branch of artificial intelligence based on the idea that systems can learn from data, 
            identify patterns and make decisions with minimal human intervention. Machine learning algorithms 
            build mathematical models based on training data in order to make predictions or decisions 
            without being explicitly programmed to do so. Machine learning is used in a wide variety of 
            applications, such as in medicine, email filtering, speech recognition, and computer vision.
            """,
            metadata={"topic": "machine_learning", "difficulty": "beginner"}
        ),
        
        Document(
            id="python_basics",
            content="""
            Python is a high-level, interpreted programming language with dynamic semantics. 
            Its high-level built in data structures, combined with dynamic typing and dynamic binding, 
            make it very attractive for Rapid Application Development, as well as for use as a scripting 
            or glue language to connect existing components together. Python's simple, easy to learn syntax 
            emphasizes readability and therefore reduces the cost of program maintenance. Python supports 
            modules and packages, which encourages program modularity and code reuse.
            """,
            metadata={"topic": "programming", "language": "python"}
        ),
        
        Document(
            id="web_dev_intro",
            content="""
            Web development is the work involved in developing a website for the Internet or an intranet. 
            Web development can range from developing a simple single static page of plain text to complex 
            web applications, electronic businesses, and social network services. A more comprehensive list 
            of tasks to which web development commonly refers may include web engineering, web design, 
            web content development, client liaison, client-side/server-side scripting, web server and 
            network security configuration, and e-commerce development.
            """,
            metadata={"topic": "web_development", "type": "overview"}
        ),
        
        Document(
            id="data_science",
            content="""
            Data science is an interdisciplinary field that uses scientific methods, processes, algorithms 
            and systems to extract knowledge and insights from structured and unstructured data. Data science 
            is related to data mining, machine learning and big data. Data science is a concept to unify 
            statistics, data analysis, informatics, and their related methods in order to understand and 
            analyze actual phenomena with data. It uses techniques and theories drawn from many fields within 
            the context of mathematics, statistics, computer science, information science, and domain knowledge.
            """,
            metadata={"topic": "data_science", "interdisciplinary": True}
        )
    ]

# Demo the framework
if __name__ == "__main__":
    print("🎓 Retrieval Algorithm Learning Framework")
    print("=" * 50)
    
    # Initialize the lab
    lab = RetrievalLab()
    
    # Add sample documents
    documents = create_sample_documents()
    for doc in documents:
        lab.add_document(doc, chunking_method="words", chunk_size=50, overlap=10)
    
    # Show statistics
    lab.get_stats()
    
    print("\n✅ Framework ready!")
    print("💡 Next step: Add your first retrieval algorithm!")
    print("\nExample test queries:")
    test_queries = [
        "What is machine learning?",
        "How does Python work?",
        "Tell me about web development",
        "What is data science?"
    ]
    
    for query in test_queries:
        print(f"   - {query}")