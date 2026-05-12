# generator.py
# 이력서 + JD 기반으로 자소서 초안을 생성하는 모듈
# 역할:
#   - ChromaDB에서 이력서 정보를 검색하여 컨텍스트로 활용 (RAG)
#   - Gemini 2.0 Flash에게 회사명, 직무, JD, 이력서 컨텍스트를 제공하여 자소서 4개 항목 생성
#       · 자기소개   (self_introduction)
#       · 지원동기   (motivation)
#       · 장단점     (strengths_weaknesses)
#       · 입사 후 포부 (aspiration)
#
# 주요 함수:
#   generate_cover_letter(company_name, job_title, jd_text)  → dict

import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

import ingest  # 벡터스토어 접근용

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# 자소서 생성 프롬프트 템플릿
# 각 항목을 하나의 프롬프트에서 한 번에 생성하여 API 호출 횟수를 최소화합니다.
COVER_LETTER_PROMPT = ChatPromptTemplate.from_template("""
당신은 취업 전문 코치입니다. 아래 정보를 바탕으로 자기소개서 초안을 작성해주세요.

[지원 회사] {company_name}
[지원 직무] {job_title}

[채용공고]
{jd_text}

[지원자 이력서 정보]
{resume_context}

다음 네 가지 항목을 각각 200~300자 분량으로 작성하세요.
지원자의 실제 경험을 최대한 반영하고, 지원 직무와의 연관성을 강조하세요.

JSON 형식으로만 응답하세요:
{{
  "self_introduction":      "자기소개 내용...",
  "motivation":             "지원동기 내용...",
  "strengths_weaknesses":   "장단점 내용...",
  "aspiration":             "입사 후 포부 내용..."
}}
""")


def generate_cover_letter(
    company_name: str,
    job_title: str,
    jd_text: str,
) -> dict:
    """
    회사명, 직무, JD 텍스트를 받아 자소서 4개 항목 초안을 생성합니다.

    1. ingest.get_vectorstore()로 벡터스토어 로드
    2. f"{job_title} {company_name}"을 쿼리로 similarity_search (top-k=5)
    3. COVER_LETTER_PROMPT에 컨텍스트 주입 후 ChatGoogleGenerativeAI 호출
    4. JSON 파싱 후 반환

    반환:
    {
        "self_introduction":    "...",
        "motivation":           "...",
        "strengths_weaknesses": "...",
        "aspiration":           "..."
    }
    """
    # TODO: 구현
    pass
