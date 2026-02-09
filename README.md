# 🏠 아파트 입주자모집공고 RAG 시스템

아파트 입주자모집공고 PDF 문서를 분석하여 자연어 Q&A, 필터링 검색, 통계 분석을 제공하는 RAG(Retrieval-Augmented Generation) 시스템입니다.

## ✨ 주요 기능

| 기능 | 설명 |
|------|------|
| 📤 **PDF 일괄 처리** | 수백~수천 개 PDF 자동 파싱 및 인덱싱 |
| 📊 **테이블 추출** | 공급가격, 면적, 일정 등 구조화된 데이터 추출 |
| 🔍 **필터링 검색** | 연도/지역/단지별 메타데이터 기반 검색 |
| 💬 **Q&A 챗봇** | 자연어 질의응답 (GPT-4o-mini) |
| 📈 **통계 대시보드** | 가격 추이, 면적별 분석 시각화 |

## 🛠️ 기술 스택

| 구성요소 | 기술 |
|---------|------|
| **Framework** | LangChain + Python 3.11+ |
| **PDF Parser** | PyMuPDF |
| **Vector DB** | ChromaDB |
| **Embedding** | HuggingFace (paraphrase-multilingual-MiniLM-L12-v2) - 무료 |
| **LLM** | z.ai GLM-4.5-flash (무료) 또는 OpenAI GPT-4o-mini |
| **UI** | Streamlit |
| **Visualization** | Plotly |

> 💡 **무료 API 지원**: z.ai의 GLM-4.5-flash 모델과 HuggingFace의 로컬 임베딩을 사용하면 **완전 무료**로 운영 가능합니다!

## 📁 프로젝트 구조

```
RAG_system/
├── app/                    # Streamlit 웹 UI
│   ├── main.py            # 메인 엔트리포인트
│   ├── pages/             # 페이지별 UI
│   │   ├── 1_📤_업로드.py
│   │   ├── 2_🔍_검색.py
│   │   ├── 3_💬_Q&A.py
│   │   └── 4_📊_대시보드.py
│   └── components/        # 공통 컴포넌트
├── core/                   # 설정 및 예외
│   ├── config.py
│   └── exceptions.py
├── ingestion/              # PDF 처리 파이프라인
│   ├── pdf_loader.py
│   ├── table_extractor.py
│   ├── text_processor.py
│   ├── metadata_parser.py
│   └── pipeline.py
├── embedding/              # 임베딩 및 벡터화
│   ├── chunker.py
│   ├── embedder.py
│   └── vectorstore.py
├── retrieval/              # 검색 및 RAG
│   ├── retriever.py
│   ├── reranker.py
│   └── rag_chain.py
├── analytics/              # 통계 분석
│   ├── statistics.py
│   ├── price_analyzer.py
│   └── area_analyzer.py
├── data/                   # 데이터 저장소
│   ├── raw/               # 원본 PDF
│   ├── processed/         # 처리된 문서
│   ├── chroma_db/         # 벡터 DB
│   └── cache/             # 임베딩 캐시
├── scripts/                # 유틸리티 스크립트
│   └── batch_ingest.py    # 대량 처리 스크립트
├── DB/                     # 기존 PDF 저장소
├── requirements.txt
└── .env.example
```

## 🚀 설치 및 실행

### 1. 환경 설정

```bash
# 가상환경 생성 (권장)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 의존성 설치
pip install -r requirements.txt
```

### 2. API 키 설정

```bash
# .env 파일 생성
copy .env.example .env

# .env 파일 편집하여 OpenAI API 키 입력
OPENAI_API_KEY=sk-your-api-key-here
```

### 3. PDF 처리

```bash
# 단일 폴더 처리
python scripts/batch_ingest.py --input ./DB

# 하위 폴더까지 재귀 처리
python scripts/batch_ingest.py --input ./data/raw --recursive

# 처리할 파일 미리보기 (dry-run)
python scripts/batch_ingest.py --input ./DB --dry-run
```

### 4. 웹 UI 실행

```bash
streamlit run app/main.py
```

브라우저에서 `http://localhost:8501` 접속

## 📖 사용 가이드

### PDF 업로드

1. **📤 업로드** 페이지 접속
2. PDF 파일 드래그 앤 드롭 또는 파일 선택
3. 또는 폴더 경로 입력 후 "일괄 처리" 클릭
4. 처리 완료 후 결과 확인

### 문서 검색

1. **🔍 검색** 페이지 접속
2. 사이드바에서 필터 설정:
   - 연도 범위 선택
   - 지역 선택
   - 단지명 검색
3. 검색어 입력 후 결과 확인

### Q&A 챗봇

1. **💬 Q&A** 페이지 접속
2. 질문 예시:
   - "드파인 연희 분양가는 얼마인가요?"
   - "서울 지역 2024년 청약 일정을 알려주세요"
   - "84㎡ 타입의 평균 가격은?"
3. 답변과 함께 소스 문서 확인

### 통계 대시보드

1. **📊 대시보드** 페이지 접속
2. KPI 카드에서 핵심 지표 확인
3. 차트로 추이 및 분포 분석
4. 필터로 특정 연도/지역 분석

## 💰 예상 비용

| 항목 | 비용 |
|-----|------|
| Embedding | ~$0.02 / 1M tokens |
| GPT-4o-mini | ~$0.15 / 1M input tokens |
| **월간 예상** | **$10-20** (일 100회 질의 기준) |

## 🔧 설정 커스터마이징

`core/config.py` 또는 `.env` 파일에서 설정 변경:

```python
# 청킹 설정
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# 검색 설정
RETRIEVAL_TOP_K=5

# 모델 설정
OPENAI_MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

## 📝 라이선스

MIT License

## 🤝 기여

이슈 및 PR 환영합니다!
