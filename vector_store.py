import json
import faiss
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from config import INDEX_DIR, SBERT_MODEL

sbert = SentenceTransformer(SBERT_MODEL)

def embed_texts(texts: List[str]) -> np.ndarray:
    embs = sbert.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)

def build_indexes(chunks_path, rebuild: bool = False):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "r", encoding="utf-8") as f:
        user_chunks = json.load(f)

    for user, chunks in tqdm(user_chunks.items(), desc="Building Indexes"):
        safe_user = user.replace("/", "_").replace(" ", "_")
        idx_file = INDEX_DIR / f"{safe_user}.faiss"
        meta_file = INDEX_DIR / f"{safe_user}_meta.json"

        if idx_file.exists() and not rebuild:
            continue
        if not chunks:
            continue

        embeddings = embed_texts(chunks)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(idx_file))

        with open(meta_file, "w", encoding="utf-8") as mf:
            json.dump({"user": user, "chunks": chunks}, mf, ensure_ascii=False, indent=2)

def load_index_for_user(user: str) -> Tuple[faiss.Index, Dict]:
    safe_user = user.replace("/", "_").replace(" ", "_")
    idx_file = INDEX_DIR / f"{safe_user}.faiss"
    meta_file = INDEX_DIR / f"{safe_user}_meta.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"No index found for user '{user}'. Did you run with --build?")

    index = faiss.read_index(str(idx_file))
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta