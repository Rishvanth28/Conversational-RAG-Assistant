import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.audio import FasterWhisperParser
from langchain_community.document_loaders.blob_loaders import FileSystemBlobLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma


# -----------------------
# CONFIG
# -----------------------

PDF_PATH = r"C:\Users\rishv\OneDrive\Desktop\Rag_langchain\german cars.pdf"

YOUTUBE_URLS = [
    "https://youtu.be/Uzk-po3mAHA?si=yXgGLafi0xu5aVOf"
]

CHROMA_PATH = "chroma_db"

# -----------------------
# PDF
# -----------------------

print("Loading PDF...")

pdf_loader = PyPDFLoader(PDF_PATH)

pdf_docs = pdf_loader.load()

# -----------------------
# YOUTUBE
# -----------------------

print("Loading YouTube...")

# Download YouTube audio using yt_dlp so we can pass cookies if YouTube blocks access.
# If YouTube asks to sign in, set `YTDLP_COOKIES_FROM_BROWSER` (e.g. 'chrome' or 'firefox')
# or `YTDLP_COOKIEFILE` to point to an exported cookies.txt file.
COOKIES_FROM_BROWSER = os.getenv("YTDLP_COOKIES_FROM_BROWSER")
COOKIEFILE_PATH = os.getenv("YTDLP_COOKIEFILE")

def download_youtube_audio(urls, save_dir="youtube"):
    try:
        import yt_dlp
    except ImportError:
        raise ImportError("yt_dlp package not found, please install it with `pip install yt_dlp`")

    ydl_opts = {
        "format": "m4a/bestaudio/best",
        "noplaylist": True,
        "outtmpl": save_dir + "/%(title)s.%(ext)s",
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}
        ],
    }

    # Add cookies options if provided
    if COOKIES_FROM_BROWSER:
        ydl_opts["cookiesfrombrowser"] = COOKIES_FROM_BROWSER
    if COOKIEFILE_PATH:
        ydl_opts["cookiefile"] = COOKIEFILE_PATH

    # Ensure save dir exists
    os.makedirs(save_dir, exist_ok=True)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # yt_dlp accepts a list of URLs
        ydl.download(urls)


youtube_docs = []

try:
    download_youtube_audio(YOUTUBE_URLS, save_dir="youtube")

    # Use the FileSystemBlobLoader to load the downloaded audio files and parse them.
    youtube_docs = GenericLoader(
        FileSystemBlobLoader("youtube", glob="*.m4a"),
        FasterWhisperParser(),
    ).load()
except Exception as exc:
    print(f"Warning: skipping YouTube ingestion because it failed: {exc}")

# -----------------------
# COMBINE
# -----------------------

documents = pdf_docs + youtube_docs

# -----------------------
# CHUNKING
# -----------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 50
)

chunks = splitter.split_documents(documents)

print(f"Chunks: {len(chunks)}")

# -----------------------
# EMBEDDINGS
# -----------------------

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

# -----------------------
# CHROMA
# -----------------------

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_PATH
)

vectordb.persist()

print("Vector DB Created")