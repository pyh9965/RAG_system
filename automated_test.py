# -*- coding: utf-8 -*-
"""
Automated test script for RAG system.
Tests all core functionality until 100% working.
"""
import sys
import os
import time

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

# Test results tracking
test_results = {
    "passed": [],
    "failed": []
}

def log_test(name, passed, message=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {message}")
    if passed:
        test_results["passed"].append(name)
    else:
        test_results["failed"].append((name, message))

def test_env_loading():
    """Test 1: Environment configuration loading."""
    try:
        from core.config import get_settings
        settings = get_settings()

        assert settings.openai_api_key, "API key not set"
        assert settings.openai_base_url, "Base URL not set"
        assert settings.openai_chat_model == "glm-4.5-flash", f"Model should be glm-4.5-flash, got {settings.openai_chat_model}"

        log_test("ENV Loading", True, f"Model: {settings.openai_chat_model}")
        return True
    except Exception as e:
        log_test("ENV Loading", False, str(e))
        return False

def test_embedder():
    """Test 2: HuggingFace Embedder."""
    try:
        from embedding.embedder import HuggingFaceEmbedder

        embedder = HuggingFaceEmbedder()

        # Test single embedding
        embedding = embedder.embed_query("테스트 문장입니다")
        assert len(embedding) > 0, "Embedding is empty"
        assert isinstance(embedding, list), "Embedding should be a list"

        # Test batch embedding
        embeddings = embedder.embed_batch(["문장 1", "문장 2"])
        assert len(embeddings) == 2, "Batch embedding count mismatch"

        log_test("Embedder", True, f"Embedding dim: {len(embedding)}")
        return True
    except Exception as e:
        log_test("Embedder", False, str(e))
        return False

def test_vectorstore():
    """Test 3: ChromaDB Vector Store."""
    try:
        from embedding.vectorstore import ChromaVectorStore

        vectorstore = ChromaVectorStore()

        # Check connection
        count = vectorstore.count()

        # Test search (if documents exist)
        if count > 0:
            results = vectorstore.search("아파트 분양", top_k=3)
            assert isinstance(results, list), "Search should return a list"

        log_test("VectorStore", True, f"Documents: {count}")
        return True
    except Exception as e:
        log_test("VectorStore", False, str(e))
        return False

def test_llm_api():
    """Test 4: LLM API (z.ai glm-4.5-flash)."""
    try:
        import httpx
        from core.config import get_settings

        settings = get_settings()

        response = httpx.post(
            f'{settings.openai_base_url}/chat/completions',
            headers={
                'Authorization': f'Bearer {settings.openai_api_key}',
                'Content-Type': 'application/json'
            },
            json={
                'model': settings.openai_chat_model,
                'messages': [{'role': 'user', 'content': '안녕하세요'}],
                'max_tokens': 50
            },
            timeout=60.0
        )

        assert response.status_code == 200, f"API returned {response.status_code}"
        data = response.json()
        content = data['choices'][0]['message']['content']

        log_test("LLM API", True, f"Response: {content[:30]}...")
        return True
    except Exception as e:
        log_test("LLM API", False, str(e))
        return False

def test_rag_chain():
    """Test 5: Full RAG Chain."""
    try:
        from retrieval.rag_chain import RAGChain
        from embedding.vectorstore import ChromaVectorStore

        vectorstore = ChromaVectorStore()

        # Only test if we have documents
        if vectorstore.count() == 0:
            log_test("RAG Chain", True, "Skipped (no documents)")
            return True

        # RAGChain uses HybridRetriever internally, no need to pass vectorstore
        rag_chain = RAGChain()

        # Test a simple query
        result = rag_chain.query("드파인 연희 아파트 정보를 알려주세요")

        assert result, "RAG chain returned no result"

        # RAGResponse object has answer attribute
        answer = result.answer if hasattr(result, 'answer') else str(result)

        log_test("RAG Chain", True, f"Answer: {str(answer)[:50]}...")
        return True
    except Exception as e:
        log_test("RAG Chain", False, str(e))
        return False

def test_chunker():
    """Test 6: Semantic Chunker."""
    try:
        from embedding.chunker import SemanticChunker

        chunker = SemanticChunker()

        test_text = """
        서울시 서대문구 연희동에 위치한 드파인 연희 아파트는
        총 500세대 규모로 2026년 입주 예정입니다.
        분양가는 3.3제곱미터당 약 5,000만원으로 책정되었습니다.
        """

        chunks = chunker.chunk(test_text)

        assert len(chunks) > 0, "No chunks created"

        log_test("Chunker", True, f"Chunks: {len(chunks)}")
        return True
    except Exception as e:
        log_test("Chunker", False, str(e))
        return False

def run_all_tests():
    """Run all tests and report results."""
    print("=" * 60)
    print("RAG SYSTEM AUTOMATED TESTS")
    print("=" * 60)
    print()

    tests = [
        test_env_loading,
        test_embedder,
        test_vectorstore,
        test_llm_api,
        test_chunker,
        test_rag_chain,
    ]

    for test_func in tests:
        try:
            test_func()
        except Exception as e:
            log_test(test_func.__name__, False, f"Unexpected error: {e}")
        print()

    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed = len(test_results["passed"])
    failed = len(test_results["failed"])
    total = passed + failed

    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")
    print(f"Success Rate: {(passed/total*100):.1f}%")

    if test_results["failed"]:
        print("\nFailed Tests:")
        for name, msg in test_results["failed"]:
            print(f"  - {name}: {msg}")

    print("=" * 60)

    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
