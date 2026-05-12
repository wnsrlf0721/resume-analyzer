# main.py
# FastAPI 애플리케이션 진입점
# 역할:
#   - API 라우터 등록 및 서버 실행
#   - 엔드포인트:
#       POST /ingest/resume   : 이력서 PDF 업로드 → 벡터 DB 저장
#       POST /ingest/github   : GitHub URL → 레포 분석 후 벡터 DB 저장
#       POST /analyze         : JD(URL 또는 PDF)와 이력서 매칭 분석 리포트 반환
#       POST /generate        : 자소서 초안 생성 (자기소개/지원동기/장단점/포부)

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

import ingest
import analyzer
import generator

load_dotenv()

app = FastAPI(
    title="AI 이력서 분석 서비스",
    description="이력서와 채용공고를 매칭 분석하고 자소서 초안을 생성합니다.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    """메인 화면 (이력서 업로드 UI)"""
    return FileResponse("static/index.html")


# ── 이력서 PDF 업로드 ──────────────────────────────────────────────────────────
@app.post("/ingest/resume")
async def ingest_resume(file: UploadFile = File(...)):
    """
    이력서 PDF를 받아 텍스트를 추출하고 ChromaDB에 임베딩 저장합니다.
    반환: { "status": "ok", "chunks": <저장된 청크 수> }
    """
    file_bytes = await file.read()
    result = ingest.ingest_pdf(file_bytes)

    print(f"\n{'='*60}")
    print(f"[이력서 업로드] 총 {result['chunks']}개 청크 저장 완료")
    print(f"{'='*60}")
    for i, chunk in enumerate(result["chunk_list"]):
        print(f"\n[청크 {i+1}]\n{chunk}")
        print(f"{'-'*60}")

    return {"status": "ok", "chunks": result["chunks"]}


# ── 채용공고 URL 미리보기 ───────────────────────────────────────────────────────
@app.post("/jd/preview")
async def jd_preview(jd_url: str = Form(...)):
    """
    채용공고 URL을 크롤링하여 추출된 텍스트를 미리보기로 반환합니다.
    반환: { "text": <추출된 전문>, "length": <글자 수> }
    """
    from fastapi import HTTPException
    try:
        text = analyzer.extract_jd_from_url(jd_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"URL 크롤링 실패: {str(e)}")

    print(f"\n{'='*60}")
    print(f"[JD 미리보기] {jd_url}")
    print(f"추출 글자 수: {len(text)}")
    print(f"{'='*60}")
    print(text[:500], "...\n")

    return {"text": text, "length": len(text)}


# ── 채용공고 직접 텍스트 입력 ───────────────────────────────────────────────────
@app.post("/jd/text")
async def jd_text_input(jd_text: str = Form(...)):
    """
    사용자가 직접 붙여넣은 JD 텍스트를 그대로 반환합니다.
    이미지형 채용공고 등 URL 크롤링이 불가능할 때 사용합니다.
    반환: { "text": <입력된 텍스트>, "length": <글자 수> }
    """
    from fastapi import HTTPException
    text = jd_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="JD 텍스트를 입력해주세요.")

    print(f"\n{'='*60}")
    print(f"[JD 직접입력] {len(text)}자")
    print(f"{'='*60}")
    print(text[:300], "...\n")

    return {"text": text, "length": len(text)}


# ── GitHub URL 분석 ────────────────────────────────────────────────────────────
@app.post("/ingest/github")
async def ingest_github(github_url: str = Form(...)):
    """
    GitHub 프로필 또는 레포지토리 URL을 받아 README, 커밋 요약 등을 파싱하고
    ChromaDB에 저장합니다.
    반환: { "status": "ok", "repos_analyzed": <분석된 레포 수> }
    """
    pass


# ── 이력서 ↔ JD 매칭 분석 ──────────────────────────────────────────────────────
@app.post("/analyze")
async def analyze(
    jd_text: str = Form(None),   # 프론트에서 미리 추출한 텍스트 (URL·직접입력 공통)
    jd_url: str = Form(None),    # URL 직접 분석 (Swagger 테스트용)
    jd_file: UploadFile = File(None),  # PDF 업로드
):
    """
    채용공고 텍스트·URL·PDF 중 하나를 받아 이력서와 매칭 분석합니다.
    우선순위: jd_text > jd_url > jd_file
    반환:
    {
        "fit_points":    ["잘 맞는 점 ..."],
        "gap_points":    ["부족한 점 ..."],
        "top_strengths": ["부각해야 할 강점 Top 3 ..."]
    }
    """
    from fastapi import HTTPException

    if jd_text and jd_text.strip():
        text = jd_text.strip()
    elif jd_url:
        text = analyzer.extract_jd_from_url(jd_url)
    elif jd_file:
        file_bytes = await jd_file.read()
        text = analyzer.extract_jd_from_pdf(file_bytes)
    else:
        raise HTTPException(status_code=400, detail="jd_text, jd_url, jd_file 중 하나를 제공해야 합니다.")

    result = analyzer.analyze_match(text)
    return result


# ── 자소서 초안 생성 ───────────────────────────────────────────────────────────
@app.post("/generate")
async def generate(
    company_name: str = Form(...),
    job_title: str = Form(...),
    jd_url: str = Form(None),
    jd_file: UploadFile = File(None),
):
    """
    이력서 + JD 기반으로 자소서 4개 항목의 초안을 생성합니다.
    반환:
    {
        "self_introduction": "자기소개 ...",
        "motivation":        "지원동기 ...",
        "strengths_weaknesses": "장단점 ...",
        "aspiration":        "입사 후 포부 ..."
    }
    """
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
