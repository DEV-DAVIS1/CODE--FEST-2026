#!/usr/bin/env python3
"""
generador.py
------------
Etapa 1 - CODEFEST AD ASTRA 2026

Script de entrega obligatorio (Seccion 1.4, punto 4): utiliza el/los indice(s)
FAISS ya construidos en base_vectorial/, lee el archivo de consultas provisto
por ADL y genera resultados.jsonl con el esquema EXACTO de la Seccion 9.3.1:
50 lineas (q001-q050), cada una con "query_id", "documents" (3) y "fragments"
(10, <=250 palabras cada uno).

Requisito de reproducibilidad (Seccion 1.4): este script debe poder volver a
generar resultados.jsonl a partir de la base_vectorial/ entregada, sin pasos
manuales adicionales.

Uso:
    python generador.py \\
        --queries ruta/a/consultas.jsonl \\
        --base-vectorial base_vectorial \\
        --output resultados.jsonl \\
        [--graph base_vectorial/grafo/grafo.graphml]

Formato esperado de consultas.jsonl (una consulta por linea):
    {"query_id": "q001", "query": "texto de la consulta en lenguaje natural"}

Si el archivo de consultas provisto por ADL usa otros nombres de campo,
ajustar la funcion `read_queries` a continuacion.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Permite ejecutar generador.py directamente (python entrega/generador.py ...)
# sin necesidad de instalar el repo como paquete: se añade la raiz del repo
# (padre de entrega/ y pipeline/) al sys.path.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.retrieve import RetrievalEngine  # noqa: E402

logger = logging.getLogger(__name__)

EXPECTED_NUM_QUERIES = 50


def read_queries(path: str | Path) -> list[dict]:
    """Lee el archivo de consultas (JSON Lines) con campos query_id y query."""
    queries = []
    with open(path, encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "query_id" not in obj or "query" not in obj:
                raise ValueError(
                    f"Linea {line_num} de {path} no tiene los campos esperados "
                    f"'query_id'/'query': {obj}"
                )
            queries.append(obj)
    return queries


def discover_encoder_dirs(base_vectorial: Path) -> dict[str, str]:
    """
    Detecta subcarpetas encoder_<nombre>/ dentro de base_vectorial/, cada una
    con su index.faiss + metadata.jsonl (estructura obligatoria, Seccion 1.4).
    """
    encoder_dirs = {}
    for sub in sorted(base_vectorial.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("encoder_"):
            continue
        if (sub / "index.faiss").exists() and (sub / "metadata.jsonl").exists():
            encoder_key = sub.name.removeprefix("encoder_")
            encoder_dirs[encoder_key] = str(sub)
    return encoder_dirs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", required=True, help="JSONL de consultas (query_id, query)")
    parser.add_argument(
        "--base-vectorial",
        default=str(Path(__file__).parent / "base_vectorial"),
        help="Carpeta con encoder_<nombre>/index.faiss + metadata.jsonl",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).parent / "resultados.jsonl"),
        help="Ruta de salida de resultados.jsonl",
    )
    parser.add_argument("--graph", default=None, help="Ruta opcional a grafo.graphml (componente bonus)")
    parser.add_argument("--k-chunks", type=int, default=30, help="Candidatos por encoder antes de fusionar (RRF)")
    args = parser.parse_args()

    base_vectorial = Path(args.base_vectorial)
    encoder_dirs = discover_encoder_dirs(base_vectorial)
    if not encoder_dirs:
        raise SystemExit(
            f"No se encontraron subcarpetas encoder_*/ con index.faiss + metadata.jsonl en {base_vectorial}"
        )
    logger.info("Encoders detectados: %s", list(encoder_dirs))

    graph = None
    if args.graph and Path(args.graph).exists():
        from pipeline import graph as graph_mod

        graph = graph_mod.load_graph(args.graph)
        logger.info("Grafo de conocimiento cargado desde %s", args.graph)

    engine = RetrievalEngine(encoder_dirs, graph=graph)

    queries = read_queries(args.queries)
    if len(queries) != EXPECTED_NUM_QUERIES:
        logger.warning(
            "Se esperaban %d consultas (q001-q050) y se leyeron %d. "
            "Verificar el archivo de consultas antes de entregar.",
            EXPECTED_NUM_QUERIES,
            len(queries),
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for q in queries:
            result = engine.retrieve(q["query_id"], q["query"], k_chunks=args.k_chunks)
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    logger.info("resultados.jsonl generado en %s (%d consultas)", out_path, len(queries))


if __name__ == "__main__":
    main()
