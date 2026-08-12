"""
index.py
--------
Etapa 1 - CODEFEST AD ASTRA 2026

Construye, guarda y carga indices FAISS (IndexFlatIP) sobre los vectores
generados por embed.py. Se mantiene un indice por encoder (e5, labse), cada
uno en su propia subcarpeta dentro de entrega/base_vectorial/, tal como exige
la estructura de entregables (Seccion 1.4):

    base_vectorial/
      encoder_e5/
        index.faiss
        metadata.jsonl
      encoder_labse/
        index.faiss
        metadata.jsonl

IndexFlatIP + vectores normalizados L2 == busqueda por similitud coseno
exacta (sin aproximacion), adecuado para el volumen de documentos del reto
(Seccion 5.2).

- index.faiss: serializado con faiss.write_index(), cargable directamente
  con faiss.read_index() sin dependencias adicionales (Seccion 1.4).
- metadata.jsonl: un objeto JSON por linea, EN EL MISMO ORDEN que los
  identificadores internos asignados por FAISS al indexar (Seccion 5.3/1.4).
  Cada objeto incluye todos los campos obligatorios de la Tabla 1.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger(__name__)


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Construye un IndexFlatIP a partir de una matriz (n, dim) ya normalizada L2."""
    if vectors.dtype != np.float32:
        vectors = vectors.astype("float32")
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    logger.info("Indice FAISS construido: %d vectores, dim=%d", index.ntotal, dim)
    return index


def save_index(index: faiss.Index, chunks_metadata: list[dict], out_dir: str | Path) -> None:
    """
    Guarda el indice (index.faiss) y la metadata (metadata.jsonl) en out_dir,
    en el formato exacto requerido por la especificacion (Seccion 1.4).
    chunks_metadata debe estar en el mismo orden en que los vectores fueron
    insertados en el indice (ver embed.py: embed_chunks preserva el orden).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if index.ntotal != len(chunks_metadata):
        raise ValueError(
            f"Inconsistencia: index.ntotal={index.ntotal} != len(chunks_metadata)={len(chunks_metadata)}"
        )

    faiss.write_index(index, str(out_dir / "index.faiss"))
    with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for chunk in chunks_metadata:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info("Indice guardado en %s (index.faiss + metadata.jsonl, %d fragmentos)", out_dir, index.ntotal)


def load_index(in_dir: str | Path) -> tuple[faiss.Index, list[dict]]:
    """Carga un indice guardado previamente junto con su metadata.jsonl asociado."""
    in_dir = Path(in_dir)
    index = faiss.read_index(str(in_dir / "index.faiss"))
    chunks_metadata = []
    with open(in_dir / "metadata.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks_metadata.append(json.loads(line))

    if index.ntotal != len(chunks_metadata):
        raise ValueError(
            f"Inconsistencia en {in_dir}: index.ntotal={index.ntotal} "
            f"!= metadata.jsonl con {len(chunks_metadata)} lineas"
        )
    return index, chunks_metadata


def search(index: faiss.Index, chunks_metadata: list[dict], query_vector: np.ndarray, top_k: int = 10) -> list[tuple[dict, float]]:
    """
    Busca los top_k chunks mas similares a query_vector.
    Devuelve lista de (chunk_metadata, score) ordenada de mayor a menor score.
    """
    q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
    scores, idxs = index.search(q, min(top_k, index.ntotal))
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        results.append((chunks_metadata[idx], float(score)))
    return results


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Construye un indice FAISS a partir de embeddings guardados.")
    parser.add_argument("vectors_prefix", help="Prefijo usado en embed.py (<prefix>.npy / <prefix>.chunks.jsonl)")
    parser.add_argument("out_dir", help="Carpeta de salida (ej. entrega/base_vectorial/encoder_e5)")
    args = parser.parse_args()

    vecs = np.load(f"{args.vectors_prefix}.npy")
    chunks_metadata = []
    with open(f"{args.vectors_prefix}.chunks.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks_metadata.append(json.loads(line))

    idx = build_index(vecs)
    save_index(idx, chunks_metadata, args.out_dir)
