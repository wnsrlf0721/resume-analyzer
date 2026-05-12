# ingest.py
# 외부 데이터를 파싱하고 ChromaDB 벡터 DB에 저장하는 모듈
# 역할:
#   - PDF(이력서/JD) 텍스트 추출 → 청크 분할 → 임베딩 생성 → ChromaDB 저장
#   - GitHub URL → 레포 목록/README/언어 정보 파싱 → ChromaDB 저장
#   - 채용공고 URL → BeautifulSoup으로 HTML 크롤링 → 텍스트 추출 → 반환
#
# 주요 함수:
#   ingest_pdf(file_bytes, collection_name)  → int (저장된 청크 수)
#   ingest_github(github_url)                → int (분석된 레포 수)
#   crawl_jd_url(url)                        → str (JD 전문 텍스트)
#   get_vectorstore(collection_name)         → Chroma (벡터스토어 인스턴스)

import os
import base64
from urllib.parse import urlparse
from dotenv import load_dotenv

# PDF 파싱
import fitz  # PyMuPDF

# GitHub 파싱
from github import Github, GithubException

# 웹 크롤링
import requests
from bs4 import BeautifulSoup

# LangChain 텍스트 분할 및 벡터스토어
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
USER_PROFILE_COLLECTION = "user_profile"  # 이력서/GitHub 데이터를 저장할 컬렉션 이름

# 청크 분할 설정
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""],
)


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Google text-embedding-004 임베딩 인스턴스를 반환합니다."""
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def get_vectorstore(collection_name: str = USER_PROFILE_COLLECTION) -> Chroma:
    """
    ChromaDB 벡터스토어 인스턴스를 반환합니다.
    이미 저장된 데이터가 있으면 기존 컬렉션을 불러옵니다.
    """
    return Chroma(
        collection_name=collection_name,
        embedding_function=_get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def ingest_pdf(file_bytes: bytes, collection_name: str = USER_PROFILE_COLLECTION) -> int:
    """
    PDF 바이트 데이터를 받아 텍스트를 추출하고 ChromaDB에 저장합니다.

    1. fitz(PyMuPDF)로 각 페이지 텍스트 추출
    2. RecursiveCharacterTextSplitter로 청크 분할 (chunk_size=500, overlap=50)
    3. Google 임베딩(text-embedding-004) 생성 후 ChromaDB 저장

    반환: { "chunks": 저장된 청크 수, "chunk_list": [청크 텍스트 목록] }
    """
    # 1. PDF 전체 텍스트 추출
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages_text = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages_text.append(text)
    doc.close()

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        return {"chunks": 0, "chunk_list": []}

    # 2. 청크 분할 후 Document 객체 생성
    chunk_texts = _splitter.split_text(full_text)
    documents = [
        Document(page_content=chunk, metadata={"source": "pdf", "chunk_index": i})
        for i, chunk in enumerate(chunk_texts)
    ]

    # 3. ChromaDB에 저장
    vectorstore = get_vectorstore(collection_name)
    vectorstore.add_documents(documents)

    return {"chunks": len(documents), "chunk_list": chunk_texts}


def _parse_github_path(github_url: str) -> tuple[str, str | None]:
    """
    GitHub URL에서 (username, repo_name 또는 None) 튜플을 반환합니다.
    - github.com/user       → ("user", None)
    - github.com/user/repo  → ("user", "repo")
    """
    path = urlparse(github_url).path.strip("/")
    parts = path.split("/")
    username = parts[0] if len(parts) >= 1 else ""
    repo_name = parts[1] if len(parts) >= 2 else None
    return username, repo_name


def _repo_to_text(repo) -> str:
    """
    단일 Repository 객체에서 텍스트를 수집합니다.
    - 레포명, 설명, 주요 언어 목록
    - README.md 본문 (없으면 빈 문자열)
    """
    lines = [f"# {repo.full_name}"]

    if repo.description:
        lines.append(f"설명: {repo.description}")

    # 주요 언어 (바이트 수 기준 상위 5개)
    try:
        languages = repo.get_languages()
        if languages:
            top_langs = sorted(languages, key=languages.get, reverse=True)[:5]
            lines.append(f"사용 언어: {', '.join(top_langs)}")
    except GithubException:
        pass

    # README 본문
    try:
        readme = repo.get_readme()
        readme_text = base64.b64decode(readme.content).decode("utf-8", errors="ignore")
        lines.append("\n[README]\n" + readme_text[:3000])  # 너무 긴 README 제한
    except GithubException:
        pass  # README가 없는 레포는 건너뜀

    return "\n".join(lines)


def ingest_github(github_url: str, collection_name: str = USER_PROFILE_COLLECTION) -> int:
    """
    GitHub 프로필 또는 레포지토리 URL을 받아 내용을 파싱하고 ChromaDB에 저장합니다.

    - 프로필 URL (github.com/{user}):
        · 공개 레포 목록, 각 레포의 README, 주요 언어 수집
    - 레포 URL (github.com/{user}/{repo}):
        · 해당 레포의 README + 언어 정보만 수집

    반환: 분석된 레포 수 (int)
    """
    token = os.getenv("GITHUB_TOKEN")
    gh = Github(token) if token else Github()

    username, repo_name = _parse_github_path(github_url)
    if not username:
        raise ValueError(f"유효하지 않은 GitHub URL: {github_url}")

    documents = []

    if repo_name:
        # 단일 레포 분석
        repo = gh.get_repo(f"{username}/{repo_name}")
        text = _repo_to_text(repo)
        chunks = _splitter.split_text(text)
        documents = [
            Document(
                page_content=chunk,
                metadata={"source": "github", "repo": repo.full_name, "chunk_index": i},
            )
            for i, chunk in enumerate(chunks)
        ]
        repos_analyzed = 1
    else:
        # 프로필 전체 레포 분석
        user = gh.get_user(username)
        repos_analyzed = 0
        for repo in user.get_repos(type="public", sort="updated"):
            if repo.fork:
                continue  # fork 레포는 제외
            text = _repo_to_text(repo)
            chunks = _splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": "github",
                            "repo": repo.full_name,
                            "chunk_index": i,
                        },
                    )
                )
            repos_analyzed += 1

    if documents:
        vectorstore = get_vectorstore(collection_name)
        vectorstore.add_documents(documents)

    return repos_analyzed


def crawl_jd_url(url: str) -> str:
    """
    채용공고 URL을 크롤링하여 본문 텍스트를 반환합니다.

    1. requests로 HTML 수신
    2. BeautifulSoup으로 <script>, <style> 태그 제거 후 텍스트 추출
    3. 공백 정리 후 반환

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

    # 불필요한 태그 제거
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    # 텍스트 추출 및 공백 정리
    raw_text = soup.get_text(separator="\n")
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)

    return cleaned
