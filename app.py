"""Serve a local document search demo with Sentence Transformers bag-of-words.

Each request searches its own uploaded files or the built-in help article.
The API returns excerpts from the source documents and their similarity scores.
"""

import os
import re
from pathlib import Path
from textwrap import wrap
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel


MAX_FILES = 5
MAX_FILE_BYTES = 64 * 1024
CHUNK_SIZE = 620
BATCH_SIZE = 24
STOP_WORDS = set("a an and are be by can did do does for from how i in is it me my of on or should the to was what when where which who why will with you your".split())
SAMPLE = (
    "To reset your password, open the sign-in page and select Forgot password. "
    "Enter your work email address and follow the link in the reset email.\n\n"
    "For a lost security key, contact the help desk to verify your identity "
    "and register a replacement key."
)

app = FastAPI(title="Document Retrieval Demo", max_body_size=384 * 1024)


class Source(BaseModel):
    """A ranked excerpt with its filename, passage number, and cosine score.

    Passage numbers start at 1 within each file. The score is rounded to four
    decimal places for the response.
    """

    filename: str
    passage: int
    score: float
    text: str


class RetrievalResult(BaseModel):
    """Search results with the best excerpt, ranked sources, and passage count.

    A search with no matching terms returns ``answer=None`` and an empty list
    of sources. The count still includes all passages prepared for the search.
    """

    answer: str | None
    sources: list[Source]
    passages_searched: int


def read_text(upload: UploadFile, filename: str) -> str:
    """Validate a .txt upload and decode it as UTF-8, allowing a leading BOM."""
    if Path(filename).suffix.lower() != ".txt":
        raise HTTPException(415, f"{filename}: upload a .txt file.")

    # Reading one extra byte detects oversized uploads without loading the rest.
    contents = upload.file.read(MAX_FILE_BYTES + 1)
    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(413, f"{filename}: maximum file size is 64 KiB.")
    try:
        text = contents.decode("utf-8-sig").strip()
    except UnicodeDecodeError as error:
        raise HTTPException(422, f"{filename}: save the file as UTF-8 text.") from error
    if not text or "\x00" in text:
        raise HTTPException(422, f"{filename}: the file must contain plain text.")
    return text


def words(text: str) -> list[str]:
    """Extract Unicode word tokens, fold case, and remove common stop words."""
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP_WORDS]


def rank_passages(question: str, texts: list[str]) -> list[tuple[int, float]]:
    """Return up to three (passage index, cosine score) pairs, best first.

    Encode the question and passages as word counts in a shared vocabulary.
    Keep only positive scores. The index is zero-based in the input list so
    the caller can recover the original text and its source information.
    """
    query_words = words(question)
    passage_words = [words(text) for text in texts]
    vocab = {word for passage in passage_words for word in passage}
    if vocab.isdisjoint(query_words):
        return []

    # Enable offline mode before importing the model library.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import BoW

    # Keep question-only terms in the vectors so they affect the cosine score.
    model = SentenceTransformer(
        modules=[BoW(sorted(vocab.union(query_words)))], device="cpu", local_files_only=True
    )
    query = model.encode([" ".join(query_words)], convert_to_tensor=True, show_progress_bar=False)
    matches = []
    # Encode the question once and limit each batch of dense passage vectors.
    for offset in range(0, len(texts), BATCH_SIZE):
        batch = passage_words[offset : offset + BATCH_SIZE]
        encoded = model.encode(
            [" ".join(passage) for passage in batch],
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        scores = model.similarity(query, encoded)[0].tolist()
        matches.extend((offset + index, score) for index, score in enumerate(scores) if score > 0)
    return sorted(matches, key=lambda match: match[1], reverse=True)[:3]


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the document retrieval chat."""
    return FileResponse(Path(__file__).with_name("rag_demo.html"), media_type="text/html")


@app.get("/sample_library.txt", include_in_schema=False)
def download_sample() -> FileResponse:
    """Download the library guide used by the README's upload examples."""
    return FileResponse(
        Path(__file__).with_name("sample_library.txt"),
        media_type="text/plain",
        filename="sample_library.txt",
    )


@app.post("/api/ask")
def ask(
    question: Annotated[str, Form(min_length=1, max_length=500)],
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> RetrievalResult:
    """Search UTF-8 text uploads or the built-in help article for a question.

    The files supplied with the current request define the documents to search.
    The response reports the best original excerpt and up to three sources.
    """
    if not question.strip():
        raise HTTPException(422, "Enter a question.")
    if files and len(files) > MAX_FILES:
        raise HTTPException(422, f"Upload at most {MAX_FILES} text files.")

    documents = [("sample-help.txt", SAMPLE)]
    if files:
        documents = []
        for upload in files:
            filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
            documents.append((filename, read_text(upload, filename)))

    # Keep the source and per-file passage number attached to each excerpt.
    passages = []
    for filename, text in documents:
        chunks = [
            chunk
            for paragraph in re.split(r"\n\s*\n", text)
            for chunk in wrap(paragraph, width=CHUNK_SIZE, expand_tabs=False, replace_whitespace=False)
            if chunk.strip()
        ]
        passages.extend((filename, number, chunk) for number, chunk in enumerate(chunks, start=1))

    # Use the ranked indexes to recover the original excerpts and source details.
    matches = rank_passages(question, [text for _, _, text in passages])
    sources = []
    for index, score in matches:
        filename, number, text = passages[index]
        sources.append(Source(filename=filename, passage=number, score=round(score, 4), text=text))
    return RetrievalResult(
        answer=sources[0].text if sources else None,
        sources=sources,
        passages_searched=len(passages),
    )
