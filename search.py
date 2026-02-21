#!/usr/bin/env python3
"""
Поиск упражнений по запросу в терминале.
Загружает FAISS-индекс и выдаёт топ-N наиболее похожих фрагментов из проиндексированных PDF.
Никакой генерации — только вывод того, что найдено в базе.
"""

import argparse
import pickle
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

# ============== Настройки ==============
VECTOR_STORE_DIR = Path(__file__).resolve().parent / "vector_store"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_META_PATH = VECTOR_STORE_DIR / "chunks.pkl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 10


def load_index_and_chunks():
    """
    Загружает FAISS-индекс и список чанков с метаданными.
    Возвращает (faiss_index, chunks) или (None, None) при ошибке.
    """
    if not FAISS_INDEX_PATH.exists() or not CHUNKS_META_PATH.exists():
        return None, None
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(CHUNKS_META_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def search(query: str, index, chunks, model, k: int = TOP_K) -> list[dict]:
    """
    Преобразует запрос в эмбеддинг, ищет k ближайших чанков по косинусной близости.
    Возвращает список чанков (словарей с text, page_number, source_file, file_path).
    """
    query_embedding = model.encode([query], normalize_embeddings=True).astype("float32")
    k = min(k, index.ntotal)
    scores, indices = index.search(query_embedding, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < 0:
            continue
        chunk = chunks[idx].copy()
        chunk["score"] = float(scores[0][i])
        results.append(chunk)
    return results


def _snippet(text: str, max_len: int = 70) -> str:
    """Первая строка или начало текста, не длиннее max_len символов."""
    line = text.strip().split("\n")[0].strip() if text.strip() else ""
    if len(line) > max_len:
        line = line[: max_len - 1].rstrip() + "…"
    return line or "—"


def _short_name(filename: str, max_len: int = 40) -> str:
    """Сокращает имя файла для вывода."""
    if len(filename) <= max_len:
        return filename
    return filename[: max_len - 3].rstrip() + "…"


def print_results(query: str, results: list[dict]) -> None:
    """Краткий вывод: учебник, страница и название упражнения (одна строка на результат)."""
    print(f"\nПоиск: {query}\n")
    if not results:
        print("Ничего не найдено.\n")
        return
    for i, chunk in enumerate(results, start=1):
        snip = _snippet(chunk["text"])
        fname = _short_name(chunk["source_file"])
        print(f"  {i}. {fname} | Стр. {chunk['page_number']} — {snip}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поиск упражнений по английскому в проиндексированных PDF."
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="*",
        default=[],
        help='Поисковый запрос, например: "present continuous упражнения"',
    )
    args = parser.parse_args()
    query = " ".join(args.query).strip()

    if not query:
        print("Укажите запрос. Пример: python search.py \"past simple упражнения\"", file=sys.stderr)
        sys.exit(1)

    index, chunks = load_index_and_chunks()
    if index is None or chunks is None:
        print(
            "Индекс не найден. Сначала положите PDF в source/ и запустите: python index.py",
            file=sys.stderr,
        )
        sys.exit(1)

    if not chunks:
        print("База пуста. Запустите index.py после добавления PDF в source/.", file=sys.stderr)
        sys.exit(1)

    model = SentenceTransformer(MODEL_NAME)
    results = search(query, index, chunks, model, k=TOP_K)
    print_results(query, results)


if __name__ == "__main__":
    main()
