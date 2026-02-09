"""
LangChain-based RAG chain for question answering.
Combines retrieval with LLM generation for Korean apartment announcement QA.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from core.config import get_settings
from core.exceptions import LLMGenerationError, RetrievalError
from retrieval.retriever import HybridRetriever, RetrievalResult, RetrievalFilters
from retrieval.reranker import BaseReranker, ScoreReranker, RerankConfig

logger = logging.getLogger(__name__)


# Korean RAG prompt templates
KOREAN_QA_SYSTEM_PROMPT = """당신은 아파트 분양 공고 정보를 분석하는 전문 AI 어시스턴트입니다.
제공된 문서 컨텍스트를 기반으로 사용자의 질문에 정확하고 상세하게 답변하세요.

답변 지침:
1. 반드시 제공된 컨텍스트 정보만을 사용하여 답변하세요.
2. 컨텍스트에 없는 정보는 추측하지 마세요.
3. 테이블 데이터가 포함된 경우, 숫자와 항목을 정확히 인용하세요.
4. 답변의 근거가 된 문서 출처를 명시하세요.
5. 관련 정보를 찾을 수 없는 경우, 솔직하게 말씀해 주세요.
6. 답변은 한국어로 작성하세요.

컨텍스트에서 정보를 찾을 수 없는 경우:
"제공된 문서에서 해당 정보를 찾을 수 없습니다. 다른 키워드로 검색하거나, 구체적인 연도/지역/단지명을 지정해 주세요."
"""

KOREAN_QA_USER_PROMPT = """## 참고 문서

{context}

## 질문

{question}

## 답변

위 문서를 참고하여 질문에 답변해 주세요. 답변 시 출처(문서명, 페이지 등)를 명시해 주세요."""


TABLE_INTERPRETATION_PROMPT = """## 테이블 데이터 해석

다음 테이블 형식의 데이터를 분석하여 질문에 답변하세요.

### 테이블 내용
{table_content}

### 질문
{question}

### 답변 형식
1. 테이블의 주요 정보를 요약하세요.
2. 질문과 관련된 데이터를 명확히 추출하세요.
3. 숫자 데이터는 원본 그대로 인용하세요.
4. 필요시 계산 결과도 제시하세요.

답변:"""


@dataclass
class RAGResponse:
    """Response from RAG chain execution."""

    question: str
    answer: str
    source_documents: list[RetrievalResult]
    metadata: dict[str, Any]

    def __repr__(self) -> str:
        return (
            f"RAGResponse(question='{self.question[:50]}...', "
            f"sources={len(self.source_documents)})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [
                {
                    "id": doc.id,
                    "content": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                    "metadata": doc.metadata,
                    "score": doc.final_score,
                }
                for doc in self.source_documents
            ],
            "metadata": self.metadata,
        }

    def format_sources(self) -> str:
        """Format source documents for display."""
        if not self.source_documents:
            return "출처 없음"

        sources = []
        for i, doc in enumerate(self.source_documents, 1):
            source_info = []
            if doc.source_file:
                source_info.append(doc.source_file)
            if doc.page_number:
                source_info.append(f"p.{doc.page_number}")
            if doc.metadata.get("year"):
                source_info.append(f"{doc.metadata['year']}년")
            if doc.metadata.get("region"):
                source_info.append(doc.metadata["region"])

            source_str = ", ".join(source_info) if source_info else f"문서 {i}"
            sources.append(f"[{i}] {source_str} (유사도: {doc.final_score:.2%})")

        return "\n".join(sources)


class RAGChain:
    """
    LangChain-based RAG chain for Korean apartment announcement QA.
    Integrates retrieval, reranking, and LLM generation.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[BaseReranker] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2000,
        top_k: int = 5,
    ) -> None:
        """
        Initialize the RAG chain.

        Args:
            retriever: HybridRetriever instance. Created if None.
            reranker: Optional reranker for result refinement.
            model_name: OpenAI model name. Uses settings if None.
            temperature: LLM temperature (lower = more deterministic).
            max_tokens: Maximum tokens in LLM response.
            top_k: Number of documents to retrieve.
        """
        settings = get_settings()

        # Initialize retriever
        self._retriever = retriever or HybridRetriever()

        # Initialize reranker
        self._reranker = reranker or ScoreReranker()

        # Initialize LLM (supports OpenAI and z.ai/GLM)
        self.model_name = model_name or settings.openai_chat_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_k = top_k

        llm_kwargs = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "api_key": settings.openai_api_key,
        }
        # Add base_url for z.ai compatibility
        if settings.openai_base_url:
            llm_kwargs["base_url"] = settings.openai_base_url

        self._llm = ChatOpenAI(**llm_kwargs)

        # Create prompt template
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", KOREAN_QA_SYSTEM_PROMPT),
            ("user", KOREAN_QA_USER_PROMPT),
        ])

        # Create output parser
        self._output_parser = StrOutputParser()

        logger.info(
            f"Initialized RAGChain: model={self.model_name}, "
            f"temperature={temperature}, top_k={top_k}"
        )

    @property
    def retriever(self) -> HybridRetriever:
        """Get the underlying retriever."""
        return self._retriever

    @property
    def llm(self) -> ChatOpenAI:
        """Get the underlying LLM."""
        return self._llm

    def _format_context(self, documents: list[RetrievalResult]) -> str:
        """
        Format retrieved documents into context string.

        Args:
            documents: List of retrieved documents.

        Returns:
            Formatted context string.
        """
        if not documents:
            return "관련 문서를 찾을 수 없습니다."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            # Build source info
            source_parts = []
            if doc.source_file:
                source_parts.append(f"파일: {doc.source_file}")
            if doc.page_number:
                source_parts.append(f"페이지: {doc.page_number}")
            if doc.metadata.get("year"):
                source_parts.append(f"연도: {doc.metadata['year']}")
            if doc.metadata.get("region"):
                source_parts.append(f"지역: {doc.metadata['region']}")
            if doc.metadata.get("complex_name"):
                source_parts.append(f"단지: {doc.metadata['complex_name']}")

            source_info = " | ".join(source_parts) if source_parts else "출처 미상"

            context_parts.append(
                f"### 문서 {i} [{source_info}]\n\n{doc.content}\n"
            )

        return "\n---\n\n".join(context_parts)

    def run(
        self,
        question: str,
        filters: Optional[RetrievalFilters] = None,
        top_k: Optional[int] = None,
        rerank: bool = True,
    ) -> RAGResponse:
        """
        Execute the RAG chain: retrieve, rerank, generate answer.

        Args:
            question: User's question in Korean.
            filters: Optional retrieval filters (year, region, etc.).
            top_k: Number of documents to retrieve.
            rerank: Whether to apply reranking.

        Returns:
            RAGResponse with answer and sources.

        Raises:
            RetrievalError: If retrieval fails.
            LLMGenerationError: If LLM generation fails.
        """
        top_k = top_k or self.top_k

        try:
            # Step 1: Retrieve documents
            logger.debug(f"Retrieving documents for: {question[:50]}...")
            retrieved_docs = self._retriever.retrieve(
                query=question,
                top_k=top_k * 2 if rerank else top_k,  # Fetch more for reranking
                filters=filters,
            )

            # Step 2: Rerank if enabled
            if rerank and retrieved_docs:
                rerank_config = RerankConfig(top_k=top_k)
                retrieved_docs = self._reranker.rerank(
                    query=question,
                    results=retrieved_docs,
                    config=rerank_config,
                )

            # Step 3: Format context
            context = self._format_context(retrieved_docs)

            # Step 4: Generate answer
            logger.debug("Generating answer with LLM...")
            chain = self._prompt | self._llm | self._output_parser

            answer = chain.invoke({
                "context": context,
                "question": question,
            })

            # Build response
            response = RAGResponse(
                question=question,
                answer=answer,
                source_documents=retrieved_docs,
                metadata={
                    "model": self.model_name,
                    "temperature": self.temperature,
                    "top_k": top_k,
                    "reranked": rerank,
                    "filters": str(filters) if filters else None,
                },
            )

            logger.info(f"Generated answer with {len(retrieved_docs)} sources")
            return response

        except RetrievalError:
            raise
        except Exception as e:
            raise LLMGenerationError(
                f"RAG chain execution failed: {str(e)}",
                model_name=self.model_name,
            ) from e

    def query(
        self,
        question: str,
        where: Optional[dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> RAGResponse:
        """
        Query the RAG chain with a question (legacy API compatibility).

        Args:
            question: User question.
            where: Optional metadata filter (legacy format).
            top_k: Override default top_k.

        Returns:
            RAGResponse with answer and sources.
        """
        # Convert legacy where clause to RetrievalFilters
        filters = None
        if where:
            filters = RetrievalFilters(custom_filters=where)

        return self.run(question, filters=filters, top_k=top_k)

    def run_with_context(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Generate answer using provided context (skip retrieval).

        Useful for:
        - Testing with known context
        - Processing pre-selected documents
        - Table data interpretation

        Args:
            question: User's question.
            context: Pre-formatted context string.

        Returns:
            Generated answer string.

        Raises:
            LLMGenerationError: If LLM generation fails.
        """
        try:
            chain = self._prompt | self._llm | self._output_parser

            answer = chain.invoke({
                "context": context,
                "question": question,
            })

            return answer

        except Exception as e:
            raise LLMGenerationError(
                f"Context-based generation failed: {str(e)}",
                model_name=self.model_name,
            ) from e

    def interpret_table(
        self,
        table_content: str,
        question: str,
    ) -> str:
        """
        Interpret table data and answer questions about it.

        Specialized for handling tabular data from PDF tables.

        Args:
            table_content: Table content as text.
            question: Question about the table.

        Returns:
            Interpretation and answer.

        Raises:
            LLMGenerationError: If interpretation fails.
        """
        try:
            prompt = PromptTemplate.from_template(TABLE_INTERPRETATION_PROMPT)
            chain = prompt | self._llm | self._output_parser

            answer = chain.invoke({
                "table_content": table_content,
                "question": question,
            })

            return answer

        except Exception as e:
            raise LLMGenerationError(
                f"Table interpretation failed: {str(e)}",
                model_name=self.model_name,
            ) from e

    def stream(
        self,
        question: str,
        filters: Optional[RetrievalFilters] = None,
        top_k: Optional[int] = None,
    ):
        """
        Stream the RAG chain response.

        Yields tokens as they are generated for real-time display.

        Args:
            question: User's question.
            filters: Optional retrieval filters.
            top_k: Number of documents to retrieve.

        Yields:
            Answer tokens as they are generated.
        """
        top_k = top_k or self.top_k

        # Retrieve and rerank
        retrieved_docs = self._retriever.retrieve(
            query=question,
            top_k=top_k,
            filters=filters,
        )

        # Format context
        context = self._format_context(retrieved_docs)

        # Stream generation
        chain = self._prompt | self._llm

        for chunk in chain.stream({
            "context": context,
            "question": question,
        }):
            if hasattr(chunk, "content"):
                yield chunk.content

    def get_similar_documents(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> list[RetrievalResult]:
        """
        Get similar documents without generating an answer.

        Args:
            query: Search query.
            top_k: Number of results.
            where: Metadata filter.

        Returns:
            List of RetrievalResult objects.
        """
        filters = None
        if where:
            filters = RetrievalFilters(custom_filters=where)

        return self._retriever.retrieve(query=query, top_k=top_k, filters=filters)

    def get_document_count(self) -> int:
        """Get total number of documents in vector store."""
        return self._retriever.count()

    def __repr__(self) -> str:
        return (
            f"RAGChain(model='{self.model_name}', "
            f"temperature={self.temperature}, top_k={self.top_k})"
        )


def create_rag_chain(
    retriever: Optional[HybridRetriever] = None,
    llm: Optional[ChatOpenAI] = None,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.1,
    max_tokens: int = 2000,
) -> RAGChain:
    """
    Factory function to create a RAG chain.

    Args:
        retriever: Optional retriever instance.
        llm: Optional LLM instance (overrides model_name if provided).
        model_name: OpenAI model name.
        temperature: LLM temperature.
        max_tokens: Maximum tokens in response.

    Returns:
        RAGChain instance.
    """
    chain = RAGChain(
        retriever=retriever,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Override LLM if provided
    if llm is not None:
        chain._llm = llm

    return chain


def run_qa(
    question: str,
    context: Optional[str] = None,
    filters: Optional[RetrievalFilters] = None,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.1,
) -> RAGResponse:
    """
    Convenience function for quick QA execution.

    Args:
        question: User's question.
        context: Optional pre-defined context (skips retrieval if provided).
        filters: Optional retrieval filters.
        model_name: OpenAI model name.
        temperature: LLM temperature.

    Returns:
        RAGResponse with answer and sources.
    """
    chain = create_rag_chain(
        model_name=model_name,
        temperature=temperature,
    )

    if context:
        answer = chain.run_with_context(question, context)
        return RAGResponse(
            question=question,
            answer=answer,
            source_documents=[],
            metadata={"model": model_name, "context_provided": True},
        )

    return chain.run(question, filters=filters)


# Convenience function aliases for common use cases
def ask(question: str, **kwargs) -> RAGResponse:
    """
    Simple alias for run_qa.

    Args:
        question: Question in Korean.
        **kwargs: Additional arguments for run_qa.

    Returns:
        RAGResponse with answer.
    """
    return run_qa(question, **kwargs)


def search_and_answer(
    question: str,
    year: Optional[int] = None,
    region: Optional[str] = None,
    complex_name: Optional[str] = None,
) -> RAGResponse:
    """
    Search with filters and generate answer.

    Args:
        question: Question in Korean.
        year: Filter by year (2020-2026).
        region: Filter by region.
        complex_name: Filter by apartment complex name.

    Returns:
        RAGResponse with answer and filtered sources.
    """
    filters = None
    if any([year, region, complex_name]):
        filters = RetrievalFilters(
            year=year,
            region=region,
            complex_name=complex_name,
        )

    return run_qa(question, filters=filters)
