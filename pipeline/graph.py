"""
graph.py
--------
Etapa 1 - CODEFEST AD ASTRA 2026 (componente OPCIONAL)

Construye un grafo de conocimiento ligero a partir de entidades nombradas
(NER) detectadas en los chunks, usando spacy para NER y networkx para el
grafo. Sirve como señal adicional (no obligatoria) para explicar por que un
documento es relevante a una consulta (co-ocurrencia de entidades) y, si se
desea, para re-rankear resultados por cercania de entidades en el grafo.

Este modulo es independiente del pipeline de embeddings/FAISS: puede omitirse
sin afectar retrieve.py ni el formato de resultados.jsonl.
"""

from __future__ import annotations

import logging
from collections import Counter
from itertools import combinations
from typing import Any, Iterable

import networkx as nx

logger = logging.getLogger(__name__)

_nlp_ner = None


def _get_ner_pipeline(lang: str = "es"):
    global _nlp_ner
    if _nlp_ner is not None:
        return _nlp_ner
    import spacy

    model_name = "es_core_news_sm" if lang == "es" else "en_core_web_sm"
    try:
        _nlp_ner = spacy.load(model_name)
    except OSError:
        logger.warning(
            "Modelo spacy '%s' no instalado; instalar con "
            "`python -m spacy download %s` para habilitar NER real. "
            "Se usara un pipeline en blanco (sin entidades).",
            model_name,
            model_name,
        )
        _nlp_ner = spacy.blank(lang)
    return _nlp_ner


def extract_entities(text: str, lang: str = "es") -> list[tuple[str, str]]:
    """Devuelve lista de (texto_entidad, tipo_entidad) detectadas en el texto."""
    nlp = _get_ner_pipeline(lang)
    doc = nlp(text)
    return [(ent.text.strip(), ent.label_) for ent in doc.ents if ent.text.strip()]


def build_knowledge_graph(chunks: Iterable[dict[str, Any]], lang: str = "es") -> nx.Graph:
    """
    Construye un grafo no dirigido donde:
      - los nodos son entidades (texto normalizado en minusculas) con
        atributo 'label' (tipo de entidad) y 'freq' (frecuencia global).
      - las aristas conectan entidades que co-ocurren en un mismo chunk,
        con peso = numero de chunks donde co-ocurren.
      - cada nodo/arista guarda en 'chunk_ids' los chunks donde aparece,
        para poder trazar la relevancia de vuelta a los fragmentos.
    """
    graph = nx.Graph()
    entity_freq: Counter[str] = Counter()

    for chunk in chunks:
        entities = extract_entities(chunk["texto"], lang=lang)
        norm_entities = sorted({(e.lower(), label) for e, label in entities})

        for ent, label in norm_entities:
            entity_freq[ent] += 1
            if graph.has_node(ent):
                graph.nodes[ent]["chunk_ids"].add(chunk["chunk_id"])
            else:
                graph.add_node(ent, label=label, chunk_ids={chunk["chunk_id"]})

        for (ent_a, _), (ent_b, _) in combinations(norm_entities, 2):
            if graph.has_edge(ent_a, ent_b):
                graph[ent_a][ent_b]["weight"] += 1
                graph[ent_a][ent_b]["chunk_ids"].add(chunk["chunk_id"])
            else:
                graph.add_edge(ent_a, ent_b, weight=1, chunk_ids={chunk["chunk_id"]})

    for node, freq in entity_freq.items():
        graph.nodes[node]["freq"] = freq

    logger.info("Grafo de conocimiento: %d entidades, %d relaciones", graph.number_of_nodes(), graph.number_of_edges())
    return graph


def entities_for_query(query: str, graph: nx.Graph, lang: str = "es") -> list[str]:
    """Entidades detectadas en la consulta que efectivamente existen en el grafo."""
    query_entities = {e.lower() for e, _ in extract_entities(query, lang=lang)}
    return [e for e in query_entities if graph.has_node(e)]


def related_chunk_ids(query: str, graph: nx.Graph, lang: str = "es", max_hops: int = 1) -> set[str]:
    """
    Devuelve el conjunto de chunk_ids relacionados con las entidades de la
    consulta, expandiendo hasta max_hops en el grafo. Pensado como señal
    complementaria (boost) para retrieve.py, no como mecanismo principal.
    """
    seed_entities = entities_for_query(query, graph, lang=lang)
    if not seed_entities:
        return set()

    related_nodes = set(seed_entities)
    frontier = set(seed_entities)
    for _ in range(max_hops):
        next_frontier = set()
        for node in frontier:
            next_frontier |= set(graph.neighbors(node))
        frontier = next_frontier - related_nodes
        related_nodes |= frontier

    chunk_ids: set[str] = set()
    for node in related_nodes:
        chunk_ids |= graph.nodes[node].get("chunk_ids", set())
    return chunk_ids


def save_graph(graph: nx.Graph, path: str) -> None:
    """Guarda el grafo en formato GraphML (los sets se serializan como listas)."""
    export_graph = graph.copy()
    for _, data in export_graph.nodes(data=True):
        if "chunk_ids" in data:
            data["chunk_ids"] = ",".join(sorted(data["chunk_ids"]))
    for _, _, data in export_graph.edges(data=True):
        if "chunk_ids" in data:
            data["chunk_ids"] = ",".join(sorted(data["chunk_ids"]))
    nx.write_graphml(export_graph, path)
    logger.info("Grafo guardado en %s", path)


def load_graph(path: str) -> nx.Graph:
    """Carga un grafo GraphML y reconstruye los chunk_ids como sets."""
    graph = nx.read_graphml(path)
    for _, data in graph.nodes(data=True):
        if "chunk_ids" in data:
            data["chunk_ids"] = set(data["chunk_ids"].split(",")) if data["chunk_ids"] else set()
    for _, _, data in graph.edges(data=True):
        if "chunk_ids" in data:
            data["chunk_ids"] = set(data["chunk_ids"].split(",")) if data["chunk_ids"] else set()
    return graph


if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Construye un grafo de conocimiento opcional a partir de chunks.")
    parser.add_argument("input_jsonl", help="JSONL de chunks (salida de chunk.py)")
    parser.add_argument("output_graphml", help="Ruta de salida del grafo (.graphml)")
    parser.add_argument("--lang", default="es")
    args = parser.parse_args()

    def read_chunks(path: str):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    g = build_knowledge_graph(read_chunks(args.input_jsonl), lang=args.lang)
    save_graph(g, args.output_graphml)
