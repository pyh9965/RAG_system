# -*- coding: utf-8 -*-
"""Test RAG Q&A with price questions."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')

from retrieval.rag_chain import RAGChain

print("Initializing RAG chain...")
rag = RAGChain()
print(f"RAG chain ready. Document count: {rag.get_document_count()}")

print("\n" + "=" * 60)
print("Q: 드파인 연희 59A 타입 분양가는 얼마인가요?")
print("=" * 60)

try:
    result = rag.query("드파인 연희 59A 타입 분양가는 얼마인가요?")
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nSources ({len(result.source_documents)}):")
    for i, doc in enumerate(result.source_documents[:3], 1):
        print(f"  [{i}] {doc.metadata.get('chunk_type', 'unknown')} - Score: {doc.final_score:.4f}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 60)
print("Q: 84타입 분양가를 알려주세요")
print("=" * 60)

try:
    result = rag.query("84타입 분양가를 알려주세요")
    print(f"\nAnswer:\n{result.answer}")
except Exception as e:
    print(f"Error: {e}")
