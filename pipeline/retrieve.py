"""
retrieve.py
-----------
Etapa 1 - CODEFEST AD ASTRA 2026

Modulo de recuperacion (Seccion 8 de la especificacion). Dada una consulta en
lenguaje natural, produce exactamente el objeto de resultado por consulta
descrito en la Seccion 9: 3 documentos + 10 fragmentos (<=250 palabras c/u),
usando UNICAMENTE vectores, puntuaciones de similitud y metadata (esta
explicitamente prohibido cualquier modelo generativo, Seccion 8.3).

Flujo (Figura 2):
  consulta -> mismo(s) encoder(s) del indice -> vector(es) de consulta ->
  busqueda FAISS (similitud coseno via IndexFlatIP) -> fusion multi-encoder
  (RRF, Seccion 8.4) [+ senal opcional del grafo, Seccion 8.5] ->
  agregacion a nivel de documento (Seccion 8.6) -> construccion de la
  respuesta final respetando el limite de 250 palabras (Seccion 9.2.1).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Optional

try:
    from . import embed, index as index_mod
    from .chunk import split_sentences
except ImportError:  # permite ejecutar/importar sin instalar el paquete como tal
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pipeline import embed, index as index_mod
    from pipeline.chunk import split_sentences

logger = logging.getLogger(__name__)

RRF_K0 = 60  # constante de suavizado estandar (Seccion 8.4, Ecuacion 7)
MAX_WORDS_PER_FRAGMENT = 250


class RetrievalEngine:
    """
    Agrupa uno o mas indices FAISS (uno por encoder) y expone la busqueda +
    fusion RRF + agregacion a nivel de documento requerida por el reto.
    """

    def __init__(self, encoder_index_dirs: dict[str, str], graph: Optional[Any] = None, lang: str = "es"):
        """
        encoder_index_dirs: mapeo {encoder_key: carpeta_con_index.faiss_y_metadata.jsonl}
        graph: grafo de conocimiento opcional (networkx.Graph) de graph.py.
        """
        self.lang = lang
        self.graph = graph
        self.indices: dict[str, tuple] = {}
        for encoder_key, path in encoder_index_dirs.items():
            self.indices[encoder_key] = index_mod.load_index(path)
            logger.info("Indice '%s' cargado desde %s", encoder_key, path)

    def _rank_per_encoder(self, query: str, top_k: int) -> dict[str, list[tuple[dict, float]]]:
        """Devuelve, por encoder, la lista (chunk_metadata, score) ordenada de mayor a menor similitud."""
        rankings = {}
        for encoder_key, (faiss_index, chunks_meta) in self.indices.items():
            q_vec = embed.embed_query(query, encoder_key=encoder_key)
            rankings[encoder_key] = index_mod.search(faiss_index, chunks_meta, q_vec, top_k=top_k)
        return rankings

    def _rrf_fuse(self, rankings: dict[str, list[tuple[dict, float]]]) -> list[tuple[dict, float]]:
        """
        Fusiona las listas rankeadas de cada encoder mediante Reciprocal Rank
        Fusion (Seccion 8.4, Ecuacion 7): s_RRF(c) = sum_j 1 / (k0 + rank_j(c)).
        Usa chunk_id como clave de fusion (mismo chunk_id => mismo fragmento
        fisico, ya que todos los encoders indexan los mismos chunks).
        """
        scores: dict[str, float] = defaultdict(float)
        chunk_by_id: dict[str, dict] = {}

        for encoder_key, ranked in rankings.items():
            for rank, (chunk_meta, _raw_score) in enumerate(ranked, start=1):
                cid = chunk_meta["chunk_id"]
                chunk_by_id[cid] = chunk_meta
                scores[cid] += 1.0 / (RRF_K0 + rank)

        if self.graph is not None:
            self._add_graph_signal(rankings, scores, chunk_by_id)

        fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(chunk_by_id[cid], score) for cid, score in fused]

    def _add_graph_signal(self, rankings, scores, chunk_by_id) -> None:
        """
        Integra el grafo de conocimiento como una fuente adicional en la
        fusion RRF (Seccion 8.5): se trata como un "encoder" mas cuyo ranking
        esta dado por el numero de relaciones relevantes encontradas.
        """
        try:
            from . import graph as graph_mod
        except ImportError:
            from pipeline import graph as graph_mod

        query = getattr(self, "_current_query", None)
        if query is None or self.graph is None:
            return

        related_ids = graph_mod.related_chunk_ids(query, self.graph, lang=self.lang)
        if not related_ids:
            return

        # Se ordenan los chunks relacionados por su aparicion combinada en
        # los rankings vectoriales para producir un rank_j(c) coherente.
        already_ranked = [cid for cid in related_ids if cid in scores]
        already_ranked.sort(key=lambda cid: scores[cid], reverse=True)
        for rank, cid in enumerate(already_ranked, start=1):
            scores[cid] += 1.0 / (RRF_K0 + rank)

    def _truncate_to_word_limit(self, text: str, max_words: int = MAX_WORDS_PER_FRAGMENT) -> str:
        """
        Si el fragmento supera max_words, se recorta reteniendo unicamente
        oraciones completas (Seccion 9.2.1: nunca se cortan oraciones).
        """
        words = text.split()
        if len(words) <= max_words:
            return text

        sentences = split_sentences(text, lang=self.lang)
        kept: list[str] = []
        word_count = 0
        for sent_text, _start, _end in sentences:
            sent_words = len(sent_text.split())
            if word_count + sent_words > max_words and kept:
                break
            kept.append(sent_text.strip())
            word_count += sent_words
        result = " ".join(kept) if kept else " ".join(words[:max_words])

        # Salvaguarda: si la unica "oracion" disponible (p.ej. texto derivado
        # de CSV/XLSX/PBF sin puntuacion real, o un caso limite no anticipado)
        # ya supera max_words por si sola, no hay forma de respetar a la vez
        # "nunca cortar una oracion" y el limite de 250 palabras del esquema
        # de resultados.jsonl (Seccion 9.2.1). Se prioriza el contrato de
        # esquema (obligatorio para la entrega) y se recorta duro como ultimo
        # recurso; en la practica extract.py ya evita esto puntuando cada fila
        # de CSV/XLSX/PBF como oracion propia.
        if len(result.split()) > max_words:
            result = " ".join(result.split()[:max_words])
        return result

    def retrieve(self, query_id: str, query: str, k_chunks: int = 30) -> dict[str, Any]:
        """
        Ejecuta el flujo completo de recuperacion para una consulta y produce
        el objeto de resultado EXACTAMENTE en el esquema de la Seccion 9.3.1:
        {"query_id", "documents": [3], "fragments": [10]}.
        """
        self._current_query = query
        rankings = self._rank_per_encoder(query, top_k=k_chunks)
        fused = self._rrf_fuse(rankings)

        # --- Agregacion a nivel de documento (Seccion 8.6, max pooling) ---
        doc_scores: dict[str, float] = defaultdict(float)
        for chunk_meta, score in fused:
            doc_scores[chunk_meta["doc_id"]] = max(doc_scores[chunk_meta["doc_id"]], score)
        top_docs = sorted(doc_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
        documents = [{"rank": i, "doc_id": doc_id} for i, (doc_id, _s) in enumerate(top_docs, start=1)]

        # --- Top-10 fragmentos, recortados a <=250 palabras (Seccion 9.2) ---
        fragments = []
        for i, (chunk_meta, _score) in enumerate(fused[:10], start=1):
            fragments.append(
                {
                    "rank": i,
                    "chunk_id": chunk_meta["chunk_id"],
                    "doc_id": chunk_meta["doc_id"],
                    "text": self._truncate_to_word_limit(chunk_meta["texto"]),
                }
            )

        if len(documents) < 3:
            logger.warning("Consulta %s: solo se encontraron %d documentos (se esperaban 3)", query_id, len(documents))
        if len(fragments) < 10:
            logger.warning("Consulta %s: solo se encontraron %d fragmentos (se esperaban 10)", query_id, len(fragments))

        return {"query_id": query_id, "documents": documents, "fragments": fragments}
