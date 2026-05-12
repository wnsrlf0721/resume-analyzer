# analyzer.py
# 이력서(벡터 DB)와 JD를 매칭 분석하는 모듈
# 역할:
#   - URL 입력 시 BeautifulSoup으로 채용공고 크롤링
#   - PDF 입력 시 PyMuPDF로 JD 텍스트 추출
#   - ChromaDB에서 JD 관련 이력서 청크를 유사도 검색 (RAG)
#   - 검색된 컨텍스트 + JD 전문을 Gemini 2.0 Flash에 전달하여 분석 리포트 생성
#   - 출력 형식: 잘 맞는 점 / 부족한 점 / 부각해야 할 강점 Top 3 (JSON)
#
# 주요 함수:
#   extract_jd_from_url(url)         → str  (URL 크롤링)
#   extract_jd_from_pdf(file_bytes)  → str  (PDF 텍스트 추출)
#   analyze_match(jd_text)           → dict (매칭 분석 결과)

import os
import json
import re
from dotenv import load_dotenv

# PDF 파싱
import fitz  # PyMuPDF

# 웹 크롤링
import requests
from bs4 import BeautifulSoup

from fastapi import HTTPException
from google.api_core.exceptions import ResourceExhausted, NotFound

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import ingest  # 벡터스토어 및 get_vectorstore 접근용

load_dotenv()

def _get_model() -> str:
    """호출 시점마다 .env를 다시 읽어 최신 모델명을 반환합니다."""
    load_dotenv(override=True)
    return os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ── 프롬프트 템플릿 ────────────────────────────────────────────────────────────
# {resume_context}: 벡터 DB에서 유사도 검색된 이력서 청크들
# {jd_text}       : 채용공고 전문 텍스트
ANALYZE_PROMPT = ChatPromptTemplate.from_template("""
당신은 10년 경력의 채용 컨설턴트입니다.
아래 지원자의 이력서 정보와 채용공고를 꼼꼼히 비교하여 분석해주세요.

[지원자 이력서 정보]
{resume_context}

[채용공고 (JD)]
{jd_text}

다음 세 가지 항목을 분석하여 JSON 형식으로만 응답하세요.
다른 설명, 마크다운 코드블록 없이 순수 JSON만 출력하세요.

{{
  "fit_points": [
    "JD 요구사항과 이력서가 잘 맞는 점을 구체적 근거와 함께 서술 (3~5개)"
  ],
  "gap_points": [
    "JD 요구사항 대비 이력서에서 부족하거나 언급되지 않은 부분 (3~5개)"
  ],
  "top_strengths": [
    "이 포지션 지원 시 가장 부각해야 할 강점 Top 3 (구체적 수치나 사례 포함)"
  ]
}}
""")


# ── JD 텍스트 추출 ─────────────────────────────────────────────────────────────

def extract_jd_from_url(url: str) -> str:
    """
    채용공고 URL을 크롤링하여 본문 텍스트를 반환합니다.

    1. requests로 HTML 수신
    2. <script>, <style>, <nav>, <footer>, <header> 제거
    3. 텍스트 추출 후 공백 정리

    반환: JD 전문 텍스트 (str)
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [line.strip() for line in raw_text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_jd_from_pdf(file_bytes: bytes) -> str:
    """
    JD PDF 바이트 데이터에서 텍스트를 추출하여 반환합니다.

    반환: JD 전문 텍스트 (str)
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages_text = []
    for page in doc:
        text = page.get_text("text").strip()
        if text:
            pages_text.append(text)
    doc.close()
    return "\n\n".join(pages_text)


# ── 핵심 분석 함수 ─────────────────────────────────────────────────────────────

def analyze_match(jd_text: str) -> dict:
    """
    JD 텍스트를 받아 ChromaDB에서 관련 이력서 청크를 검색한 뒤
    Gemini 2.0 Flash로 매칭 분석 리포트를 생성합니다.

    처리 흐름:
    1. get_vectorstore()로 기존 이력서 벡터스토어 로드
    2. jd_text 전체를 쿼리로 similarity_search (top-k=5)
    3. 검색된 청크들을 하나의 컨텍스트 문자열로 병합
    4. ANALYZE_PROMPT에 resume_context + jd_text 주입
    5. Gemini 호출 → JSON 파싱 후 반환

    반환:
    {
        "fit_points":    ["..."],  # 잘 맞는 점 3~5개
        "gap_points":    ["..."],  # 부족한 점 3~5개
        "top_strengths": ["..."]   # 부각해야 할 강점 Top 3
    }
    """
    # 1. 벡터스토어 로드
    vectorstore = ingest.get_vectorstore()

    # 2. JD 기반 유사도 검색 (top-k=5)
    # JD가 길 경우 앞부분 1000자만 쿼리로 사용 (임베딩 토큰 제한 대응)
    query = jd_text[:1000]
    relevant_docs = vectorstore.similarity_search(query, k=5)

    if not relevant_docs:
        return {
            "fit_points":    ["이력서 데이터가 없습니다. 먼저 이력서를 업로드해주세요."],
            "gap_points":    [],
            "top_strengths": [],
        }

    # 3. 검색된 청크들을 구분자로 병합
    resume_context = "\n\n---\n\n".join(
        f"[청크 {i+1}]\n{doc.page_content}"
        for i, doc in enumerate(relevant_docs)
    )

    print(f"\n{'='*60}")
    print(f"[분석] JD 기반 유사도 검색 결과 ({len(relevant_docs)}개 청크)")
    print(f"{'='*60}")
    for i, doc in enumerate(relevant_docs):
        print(f"\n[청크 {i+1}]\n{doc.page_content[:150]}...")
    print(f"{'='*60}\n")

    # 4. Gemini 호출 (매 요청마다 .env에서 모델명을 새로 읽음)
    model = _get_model()
    print(f"[분석] 사용 모델: {model}")
    llm = ChatGoogleGenerativeAI(model=model, temperature=0.3)
    chain = ANALYZE_PROMPT | llm | StrOutputParser()

    try:
        raw_output = chain.invoke({
            "resume_context": resume_context,
            "jd_text": jd_text[:3000],  # JD도 토큰 제한 대응
        })
    except ResourceExhausted:
        # Free Tier 할당량 초과 (429)
        raise HTTPException(
            status_code=429,
            detail=(
                f"Gemini API 호출 한도를 초과했습니다. (모델: {model})\n"
                "해결 방법:\n"
                "1. .env의 GEMINI_MODEL을 gemini-2.5-flash-lite 로 변경 후 재시도\n"
                "2. 잠시 후 다시 시도하세요 (일일 한도 초기화 대기)\n"
                "3. Google AI Studio에서 유료 플랜으로 업그레이드하세요"
            ),
        )
    except NotFound:
        # 모델이 더 이상 지원되지 않음 (404)
        raise HTTPException(
            status_code=404,
            detail=(
                f"모델 '{model}'은 더 이상 사용할 수 없습니다.\n"
                ".env의 GEMINI_MODEL을 아래 중 하나로 변경하세요:\n"
                "- gemini-2.5-flash-lite (권장, 무료 한도 넉넉)\n"
                "- gemini-2.5-flash\n"
                "- gemini-2.0-flash"
            ),
        )

    # 5. JSON 파싱
    # Gemini가 간혹 ```json ... ``` 마크다운 블록으로 감싸는 경우 제거
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw_output).strip()
    result = json.loads(cleaned)

    return result
