"""
embed.py
--------
Etapa 1 - CODEFEST AD ASTRA 2026

Genera embeddings de los chunks usando dos encoders multilingues tipo BERT
(sin modelos generativos, segun las reglas del reto):

  - intfloat/multilingual-e5-large  (requiere prefijo "query: " / "passage: ")
  - sentence-transformers/LaBSE

Los vectores se normalizan L2 para poder usar producto interno (IndexFlatIP)
como similitud coseno en index.py. Usar dos encoders permite fusion posterior
por Reciprocal Rank Fusion (RRF) en retrieve.py, mejorando robustez frente a
sesgos de un unico modelo.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger(__name__)

ENCODERS = {
    "e5": "intfloat/multilingual-e5-large",
    "labse": "sentence-transformers/LaBSE",
}

_model_cache: dict[str, Any] = {}


def get_model(encoder_key: str):
    """Carga (con cache) el SentenceTransformer correspondiente a encoder_key."""
    if encoder_key not in ENCODERS:
        raise ValueError(f"Encoder desconocido: {encoder_key}. Opciones: {list(ENCODERS)}")
    if encoder_key not in _model_cache:
        from sentence_transformers import SentenceTransformer

        logger.info("Cargando modelo %s (%s)...", encoder_key, ENCODERS[encoder_key])
        _model_cache[encoder_key] = SentenceTransformer(ENCODERS[encoder_key])
    return _model_cache[encoder_key]


def _prepare_texts(texts: list[str], encoder_key: str, mode: str) -> list[str]:
    """
    multilingual-e5-* requiere prefijos "query: " / "passage: " para obtener
    el rendimiento reportado en el paper del modelo. LaBSE no los necesita.
    """
    if encoder_key == "e5":
        prefix = "query: " if mode == "query" else "passage: "
        return [prefix + t for t in texts]
    return texts


def embed_texts(
    texts: list[str],
    encoder_key: str,
    mode: str = "passage",
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """
    Calcula embeddings para una lista de textos con el encoder indicado.
    mode: "passage" para chunks/documentos, "query" para consultas.
    Devuelve un array float32 (n, dim) normalizado L2 si normalize=True.
    """
    model = get_model(encoder_key)
    prepared = _prepare_texts(texts, encoder_key, mode)
    vectors = model.encode(
        prepared,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return vectors.astype("float32")


def embed_chunks(
    chunks: Iterable[dict[str, Any]],
    encoder_key: str,
    batch_size: int = 32,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Embebe una coleccion de chunks (dicts con al menos 'chunk_id' y 'texto',
    ademas de los demas campos de metadata obligatoria de la Tabla 1).
    Devuelve (lista_de_chunks_en_orden, matriz_de_vectores) en el mismo orden,
    para que index.py pueda escribir metadata.jsonl alineado con el indice FAISS.
    """
    chunks = list(chunks)
    texts = [c["texto"] for c in chunks]
    vectors = embed_texts(texts, encoder_key=encoder_key, mode="passage", batch_size=batch_size)
    return chunks, vectors


def embed_query(query: str, encoder_key: str) -> np.ndarray:
    """Embebe una unica consulta; devuelve vector (dim,)."""
    return embed_texts([query], encoder_key=encoder_key, mode="query")[0]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Genera embeddings para chunks (JSONL) con un encoder dado.")
    parser.add_argument("input_jsonl", help="JSONL de chunks (salida de chunk.py)")
    parser.add_argument("output_prefix", help="Prefijo de salida: <prefix>.npy y <prefix>.chunks.jsonl")
    parser.add_argument("--encoder", choices=list(ENCODERS), default="e5")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    def read_chunks(path: str):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    chunks, vectors = embed_chunks(read_chunks(args.input_jsonl), encoder_key=args.encoder, batch_size=args.batch_size)

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{out_prefix}.npy", vectors)
    # Se guarda la metadata completa en el MISMO orden que los vectores, para
    # que index.py pueda escribir metadata.jsonl alineado con los ids internos
    # que FAISS asignara al indexar (Seccion 5.3 de la especificacion).
    with open(f"{out_prefix}.chunks.jsonl", "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logging.getLogger(__name__).info(
        "Guardados %d vectores (dim=%d) en %s.npy", vectors.shape[0], vectors.shape[1], out_prefix
    )
