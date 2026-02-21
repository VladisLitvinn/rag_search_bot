#!/usr/bin/env python3
"""
Однократная индексация PDF и Word из папки-источника в векторную базу FAISS.
Папка задаётся через .env (RAG_SOURCE_DIR) или по умолчанию source/ рядом со скриптом.
PDF: постранично (pdfplumber + при необходимости OCR). Word: .docx через python-docx.
"""

import os
import pickle
from pathlib import Path

import faiss
import pdfplumber
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from dotenv import load_dotenv

# OCR — опционально: если установлены pdf2image и pytesseract, используется для сканов
try:
    from pdf2image import convert_from_path
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

load_dotenv()

# ============== Настройки ==============
_default_source = Path(__file__).resolve().parent / "source"
SOURCE_DIR = Path(os.environ.get("RAG_SOURCE_DIR", _default_source)).expanduser().resolve()
VECTOR_STORE_DIR = Path(__file__).resolve().parent / "vector_store"
CHUNK_SIZE = 450
CHUNK_OVERLAP = 50
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_META_PATH = VECTOR_STORE_DIR / "chunks.pkl"


def get_document_files(source_dir: Path) -> list[Path]:
    """Сканирует папку рекурсивно, возвращает список .pdf и .docx (отсортированный)."""
    if not source_dir.exists():
        return []
    pdfs = list(source_dir.rglob("*.pdf"))
    docxs = list(source_dir.rglob("*.docx")) if DOCX_AVAILABLE else []
    return sorted(pdfs + docxs, key=lambda p: (str(p).lower(),))


def _ocr_page(pdf_path: Path, page_num: int) -> str:
    """
    Извлекает текст со одной страницы PDF через OCR (Tesseract).
    Сначала пробует eng+rus (инструкции в учебниках часто на русском), при ошибке — только eng.
    Нумерация страниц с 1.
    """
    if not OCR_AVAILABLE:
        return ""
    try:
        images = convert_from_path(str(pdf_path), first_page=page_num, last_page=page_num)
        if not images:
            return ""
        for lang in ("eng+rus", "eng"):
            try:
                return pytesseract.image_to_string(images[0], lang=lang).strip()
            except pytesseract.TesseractError:
                continue
        return ""
    except Exception:
        return ""


def extract_text_by_page(
    pdf_path: Path, use_ocr_fallback: bool = True, show_page_progress: bool = True
) -> list[tuple[int, str]]:
    """
    Извлекает текст из PDF постранично: сначала pdfplumber, при пустой странице — OCR.
    Возвращает список пар (номер_страницы, текст_страницы). Нумерация страниц с 1.
    """
    pages_content = []
    with pdfplumber.open(pdf_path) as pdf:
        pages = list(enumerate(pdf.pages, start=1))
        iterator = tqdm(pages, desc="  страницы", leave=False) if show_page_progress else pages
        for i, page in iterator:
            text = page.extract_text()
            if text and text.strip():
                pages_content.append((i, text.strip()))
            elif use_ocr_fallback and OCR_AVAILABLE:
                ocr_text = _ocr_page(pdf_path, i)
                if ocr_text:
                    pages_content.append((i, ocr_text))
    return pages_content


def extract_text_docx(docx_path: Path) -> list[tuple[int, str]]:
    """
    Извлекает текст из .docx (все параграфы). Нумерация «страниц» условная: один блок = 1.
    Возвращает [(1, полный_текст)] для совместимости с make_chunks.
    """
    if not DOCX_AVAILABLE:
        return []
    try:
        doc = DocxDocument(docx_path)
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        if not parts:
            return []
        full_text = "\n".join(parts).strip()
        if not full_text:
            return []
        return [(1, full_text)]
    except Exception:
        return []


def make_chunks(
    pages_content: list[tuple[int, str]],
    source_file: str,
    file_path: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Режет текст на чанки с перекрытием.
    Каждый чанк — словарь с ключами: text, page_number, source_file, file_path.
    """
    step = chunk_size - overlap
    chunks = []
    for page_num, text in pages_content:
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size]
            if piece.strip():
                chunks.append({
                    "text": piece,
                    "page_number": page_num,
                    "source_file": source_file,
                    "file_path": file_path,
                })
            start += step
    return chunks


def _display_name(path: Path, source_dir: Path) -> str:
    """Имя файла для вывода: относительный путь от source_dir или просто имя."""
    try:
        rel = path.relative_to(source_dir)
        return str(rel)
    except ValueError:
        return path.name


def index_documents() -> tuple[list[dict], int]:
    """
    Сканирует папку-источник рекурсивно (PDF + .docx), извлекает текст, нарезает чанки.
    Возвращает (список всех чанков, количество обработанных файлов).
    """
    files = get_document_files(SOURCE_DIR)
    if not files:
        print(f"В папке {SOURCE_DIR} не найдено ни одного .pdf или .docx.")
        return [], 0
    print(f"Источник: {SOURCE_DIR}")
    print(f"Найдено файлов: {len(files)}")
    if OCR_AVAILABLE:
        print("OCR включён: страницы без текста будут распознаны через Tesseract.")

    all_chunks = []
    skipped = []
    for path in tqdm(files, desc="Обработка файлов"):
        try:
            if path.suffix.lower() == ".pdf":
                pages_content = extract_text_by_page(path)
            elif path.suffix.lower() == ".docx":
                pages_content = extract_text_docx(path)
            else:
                continue
            if not pages_content:
                continue
            name = _display_name(path, SOURCE_DIR)
            chunks = make_chunks(
                pages_content,
                source_file=name,
                file_path=str(path.resolve()),
            )
            all_chunks.extend(chunks)
        except Exception as e:
            skipped.append((_display_name(path, SOURCE_DIR), str(e)))
            continue

    if skipped:
        print(f"\nПропущено файлов (ошибка чтения): {len(skipped)}")
        for name, err in skipped:
            print(f"  — {name}: {err[:80]}{'…' if len(err) > 80 else ''}")

    return all_chunks, len(files)


def build_and_save_faiss(chunks: list[dict]) -> None:
    """
    Создаёт эмбеддинги для всех чанков, собирает FAISS-индекс,
    нормализует векторы (для косинусной близости через inner product) и сохраняет на диск.
    """
    if not chunks:
        return

    texts = [c["text"] for c in chunks]
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True)
    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine для нормализованных векторов
    index.add(embeddings)

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    with open(CHUNKS_META_PATH, "wb") as f:
        pickle.dump(chunks, f)


def print_statistics(chunks: list[dict], num_files: int) -> None:
    """Выводит статистику индексации."""
    print("\n" + "=" * 50)
    print("СТАТИСТИКА ИНДЕКСАЦИИ")
    print("=" * 50)
    print(f"Обработано файлов: {num_files}")
    print(f"Всего чанков:      {len(chunks)}")
    print("=" * 50)


def main() -> None:
    chunks, num_files = index_documents()
    print_statistics(chunks, num_files)
    if not chunks:
        print(
            "Текст не извлечён. Индекс не создан.\n"
            "Возможные причины: только сканы без OCR, пустые файлы или защита."
        )
        return
    build_and_save_faiss(chunks)
    print("Индекс сохранён в vector_store/")


if __name__ == "__main__":
    main()
