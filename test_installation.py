"""
Test script to verify all dependencies are working
"""

def test_all_imports():
    """Test importing all required packages"""
    
    tests = []
    
    # Test 1: NumPy
    try:
        import numpy as np
        version = np.__version__
        tests.append(("✅ NumPy", f"Version: {version}"))
    except ImportError as e:
        tests.append(("❌ NumPy", f"Error: {e}"))
    
    # Test 2: tqdm
    try:
        from tqdm import tqdm
        tests.append(("✅ tqdm", "Progress bars available"))
    except ImportError as e:
        tests.append(("❌ tqdm", f"Error: {e}"))
    
    # Test 3: python-dotenv
    try:
        from dotenv import load_dotenv
        tests.append(("✅ python-dotenv", "Environment variables support"))
    except ImportError as e:
        tests.append(("❌ python-dotenv", f"Error: {e}"))
    
    # Test 4: sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
        tests.append(("✅ sentence-transformers", "Text embeddings available"))
    except ImportError as e:
        tests.append(("❌ sentence-transformers", f"Error: {e}"))
    
    # Test 5: FAISS
    try:
        import faiss
        version = faiss.__version__ if hasattr(faiss, '__version__') else "Unknown"
        tests.append(("✅ FAISS", f"Vector search available. Version: {version}"))
    except ImportError as e:
        tests.append(("❌ FAISS", f"Error: {e}"))
    
    # Test 6: OpenAI
    try:
        import openai
        version = openai.__version__ if hasattr(openai, '__version__') else "Unknown"
        tests.append(("✅ OpenAI", f"API client available. Version: {version}"))
    except ImportError as e:
        tests.append(("❌ OpenAI", f"Error: {e}"))
    
    return tests


def test_basic_functionality():
    """Test basic functionality of key packages"""
    
    print("\n🔧 Testing Basic Functionality:")
    print("-" * 40)
    
    # Test NumPy
    try:
        import numpy as np
        arr = np.array([1, 2, 3])
        print(f"✅ NumPy array creation: {arr}")
    except Exception as e:
        print(f"❌ NumPy test failed: {e}")
    
    # Test FAISS
    try:
        import faiss
        # Create a simple index
        dimension = 3
        index = faiss.IndexFlatL2(dimension)
        print(f"✅ FAISS index creation: {type(index).__name__}")
    except Exception as e:
        print(f"❌ FAISS test failed: {e}")
    
    # Test sentence-transformers (this will download a model on first run)
    try:
        from sentence_transformers import SentenceTransformer
        print("✅ SentenceTransformer import successful")
        print("   (Model will download on first use)")
    except Exception as e:
        print(f"❌ SentenceTransformer test failed: {e}")


def main():
    print("🧪 Testing RAG Dependencies Installation")
    print("=" * 50)
    
    # Test imports
    results = test_all_imports()
    
    print("\n📦 Package Import Results:")
    print("-" * 40)
    for status, message in results:
        print(f"{status}: {message}")
    
    # Count successful imports
    successful = sum(1 for status, _ in results if status.startswith("✅"))
    total = len(results)
    
    print(f"\n📊 Summary: {successful}/{total} packages installed correctly")
    
    if successful == total:
        print("🎉 All dependencies installed successfully!")
        test_basic_functionality()
        print("\n🚀 Ready to build RAG systems!")
    else:
        print("⚠️  Some packages failed to install. Please check errors above.")


if __name__ == "__main__":
    main()