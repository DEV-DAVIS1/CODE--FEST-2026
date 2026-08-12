"""
evaluate.py
-----------
Etapa 1 - CODEFEST AD ASTRA 2026

Implementa exactamente las metricas de la Seccion 10 de la especificacion:

  - NDCG@10 a nivel de fragmento (Seccion 10.2.1, Ecuaciones 8-10).
  - F1@3 a nivel de documento (Seccion 10.2.2, Ecuaciones 11-13).
  - Conteo de Borda para el leaderboard unificado (Seccion 11.2).

Estas funciones se usan localmente por el equipo para autoevaluarse contra su
propio ground truth de desarrollo (los organizadores aplican la misma logica
con su ground truth oficial, que no es publico).

Nota de emparejamiento (recuadro de la Seccion 10.2.1): la relevancia de un
fragmento se juzga sobre su texto (campo "text"/"texto"), no sobre chunk_id;
la relevancia de un documento se juzga sobre "fuente", no sobre doc_id.
Quien construya el ground truth local debe mantener esa misma convencion.
"""

from __future__ import annotations

import math
from typing import Sequence


def dcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    """DCG@k = sum_{i=1}^{k} r_i / log2(i + 1)  (Ecuacion 8)."""
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))


def ndcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    """
    NDCG@k = DCG@k / IDCG@k  (Ecuacion 9).
    relevances: relevancias (>=0) en el ORDEN entregado por el equipo para
    los k fragmentos de una consulta (posicion 0 = rank 1).
    """
    dcg = dcg_at_k(relevances, k)
    ideal = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mean_ndcg_at_10(all_relevances: Sequence[Sequence[float]]) -> float:
    """NDCG@10 promediado sobre las 50 consultas (Ecuacion 10)."""
    if not all_relevances:
        return 0.0
    scores = [ndcg_at_k(rel, k=10) for rel in all_relevances]
    return sum(scores) / len(scores)


def f1_at_3(predicted_docs: Sequence[str], relevant_docs: Sequence[str]) -> float:
    """
    F1@3 para una consulta (Ecuaciones 11-13).
    predicted_docs: hasta 3 identificadores devueltos por el equipo (se
    recomienda usar el campo "fuente", ver nota de modulo).
    relevant_docs: conjunto de documentos relevantes segun el ground truth.
    """
    predicted = set(predicted_docs[:3])
    relevant = set(relevant_docs)
    if not predicted:
        return 0.0

    hits = len(predicted & relevant)
    precision = hits / 3
    recall_denom = min(len(relevant), 3) or 1
    recall = hits / recall_denom

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def mean_f1_at_3(predicted_per_query: Sequence[Sequence[str]], relevant_per_query: Sequence[Sequence[str]]) -> float:
    """F1@3 promediado sobre las 50 consultas (Ecuacion 14)."""
    if not predicted_per_query:
        return 0.0
    scores = [f1_at_3(pred, rel) for pred, rel in zip(predicted_per_query, relevant_per_query)]
    return sum(scores) / len(scores)


def borda_points(rank: int, n_teams: int) -> int:
    """Puntos de Borda para la posicion `rank` (1-indexado) entre n_teams equipos."""
    return n_teams - rank


def borda_leaderboard(ndcg_by_team: dict[str, float], f1_by_team: dict[str, float]) -> list[tuple[str, int]]:
    """
    Combina dos tablas clasificatorias (NDCG@10 y F1@3) en un leaderboard
    unificado mediante Conteo de Borda (Seccion 11.2). Devuelve una lista de
    (equipo, puntaje_borda) ordenada de mayor a menor, con desempate por NDCG@10.
    """
    teams = list(ndcg_by_team.keys())
    n = len(teams)

    ranking_a = sorted(teams, key=lambda t: ndcg_by_team[t], reverse=True)
    ranking_b = sorted(teams, key=lambda t: f1_by_team[t], reverse=True)

    pos_a = {team: i + 1 for i, team in enumerate(ranking_a)}
    pos_b = {team: i + 1 for i, team in enumerate(ranking_b)}

    totals = {
        team: borda_points(pos_a[team], n) + borda_points(pos_b[team], n)
        for team in teams
    }

    return sorted(totals.items(), key=lambda kv: (kv[1], ndcg_by_team[kv[0]]), reverse=True)


if __name__ == "__main__":
    # Ejemplo minimo de humo (no requiere datos externos).
    example_relevances = [
        [3, 2, 3, 0, 0, 1, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    print("NDCG@10 medio (ejemplo):", round(mean_ndcg_at_10(example_relevances), 4))

    preds = [["DOC-042", "DOC-017", "DOC-091"]]
    rels = [["DOC-017", "DOC-042", "DOC-005"]]
    print("F1@3 medio (ejemplo):", round(mean_f1_at_3(preds, rels), 4))
