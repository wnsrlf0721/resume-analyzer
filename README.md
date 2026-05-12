# AI 이력서 분석 서비스

이력서 PDF와 채용공고(JD)를 입력받아 역량을 비교 분석하는 AI 서비스입니다.  
Google Gemini 2.5와 ChromaDB(벡터 DB)를 기반으로 RAG(Retrieval-Augmented Generation) 방식으로 동작합니다.

---

## 주요 기능

| 기능 | 설명 |
|------|------|
| 이력서 PDF 업로드 | PyMuPDF로 텍스트 추출 → 청크 분할 → 임베딩 → ChromaDB 저장 |
| 채용공고 URL 크롤링 | BeautifulSoup으로 채용공고 본문 자동 추출 |
| 채용공고 직접 입력 | 이미지형 공고 등 크롤링이 어려울 때 텍스트 직접 붙여넣기 |
| JD 원문 미리보기 | 크롤링/입력된 채용공고 내용을 분석 전 확인 가능 |
| 이력서 ↔ JD 매칭 분석 | 잘 맞는 점 / 부족한 점 / 부각해야 할 강점 Top 3 리포트 생성 |

---

## 기술 스택

- **Backend**: Python, FastAPI, Uvicorn
- **AI / LLM**: Google Gemini 2.5 Flash (via `langchain-google-genai`)
- **Embedding**: `models/gemini-embedding-001`
- **Vector DB**: ChromaDB (로컬 영구 저장, `./chroma_db`)
- **RAG**: LangChain (`RecursiveCharacterTextSplitter`, `similarity_search`)
- **PDF 파싱**: PyMuPDF (fitz)
- **웹 크롤링**: BeautifulSoup4, requests
- **Frontend**: Vanilla HTML / CSS / JavaScript (정적 파일 서빙)

---

## 프로젝트 구조

```
resume-analyzer/
├── main.py          # FastAPI 서버, 엔드포인트 라우터
├── ingest.py        # PDF·GitHub 파싱 → ChromaDB 저장
├── analyzer.py      # JD 추출 + 이력서 매칭 분석 (RAG + Gemini)
├── generator.py     # 자소서 초안 생성 (미구현)
├── static/
│   └── index.html   # 3단계 UI (이력서 업로드 → JD 입력 → 분석)
├── requirements.txt
└── .env.example
```

---

## 동작 흐름

```
[STEP 1] 이력서 PDF 업로드
    PDF → PyMuPDF 텍스트 추출
        → RecursiveCharacterTextSplitter (chunk_size=500, overlap=50)
        → Gemini Embedding (gemini-embedding-001)
        → ChromaDB (./chroma_db, 컬렉션: user_profile)

[STEP 2] 채용공고 입력
    URL 입력  → BeautifulSoup 크롤링 → 원문 텍스트 추출
    직접 입력 → 텍스트 그대로 사용
    → 미리보기 패널로 추출된 내용 확인 가능

[STEP 3] 매칭 분석
    JD 텍스트 → ChromaDB similarity_search (top-k=5)
              → 관련 이력서 청크 검색
              → Gemini 2.5 Flash 프롬프트 주입
              → JSON 분석 결과 반환
    결과: 잘 맞는 점 / 부족한 점 / 부각해야 할 강점 Top 3
```

---

## API 엔드포인트

| Method | Path | 설명 |
|--------|------|------|
| `GET` | `/` | 메인 화면 (index.html) |
| `POST` | `/ingest/resume` | 이력서 PDF 업로드 → ChromaDB 저장 |
| `POST` | `/jd/preview` | 채용공고 URL 크롤링 → 원문 반환 |
| `POST` | `/jd/text` | 채용공고 텍스트 직접 입력 → 원문 반환 |
| `POST` | `/analyze` | 이력서 ↔ JD 매칭 분석 |
| `POST` | `/ingest/github` | GitHub URL 파싱 → ChromaDB 저장 (미구현) |
| `POST` | `/generate` | 자소서 초안 생성 (미구현) |

---

## 설치 및 실행

### 1. 저장소 클론

```bash
git clone https://github.com/{your-username}/resume-analyzer.git
cd resume-analyzer
```

### 2. Python 버전 확인

Python **3.12** 권장 (3.14는 protobuf 호환 문제로 미지원)

```bash
python3.12 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows
```

### 3. 패키지 설치

```bash
pip install -r requirements.txt
```

### 4. 환경변수 설정

```bash
cp .env.example .env
```

`.env` 파일을 열어 API 키를 입력합니다:

```env
GOOGLE_API_KEY=AIza...          # Google AI Studio에서 발급
GITHUB_TOKEN=ghp_...            # (선택) private 레포 파싱 시 필요
CHROMA_PERSIST_DIR=./chroma_db
GEMINI_MODEL=gemini-2.5-flash-lite
```

> Google AI Studio API 키 발급: https://aistudio.google.com/app/apikey

### 5. 서버 실행

```bash
uvicorn main:app --reload --port 8000
```

브라우저에서 `http://localhost:8000` 접속

---

## 사용 방법

1. **STEP 1** — 이력서 PDF를 드래그하거나 클릭해서 업로드 후 `이력서 저장` 클릭
2. **STEP 2** — 채용공고 URL을 붙여넣고 `확인` 클릭 (이미지형 공고는 `직접 붙여넣기` 탭 사용)
3. **STEP 3** — `분석 시작` 클릭 → 잘 맞는 점 / 부족한 점 / 강점 Top 3 확인

---

## 알려진 한계 및 향후 개선 계획

| 항목 | 현황 | 개선 방향 |
|------|------|-----------|
| 이미지형 채용공고 | URL 크롤링으로 텍스트 추출 불가 | Playwright + Gemini Vision으로 스크린샷 OCR |
| 자소서 생성 | `generator.py` 미구현 | `/generate` 엔드포인트 구현 예정 |
| GitHub 연동 | `ingest_github()` 미구현 | PyGithub로 README·언어 정보 파싱 예정 |
| 다중 이력서 | 단일 컬렉션만 지원 | 사용자별 컬렉션 분리 예정 |

---

## 환경변수 목록

| 변수명 | 필수 | 설명 |
|--------|------|------|
| `GOOGLE_API_KEY` | ✅ | Google AI Studio API 키 |
| `GEMINI_MODEL` | ✅ | 사용할 Gemini 모델명 (기본값: `gemini-2.5-flash-lite`) |
| `CHROMA_PERSIST_DIR` | - | ChromaDB 저장 경로 (기본값: `./chroma_db`) |
| `GITHUB_TOKEN` | - | GitHub Personal Access Token |
