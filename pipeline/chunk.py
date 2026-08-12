"""
chunk.py
--------
Etapa 1 - CODEFEST AD ASTRA 2026

Divide el texto de cada documento en fragmentos ("chunks") respetando limites
oracionales, usando spacy (con fallback a pysbd si el modelo de spacy no esta
disponible). Los chunks son la unidad que se indexa y se devuelve como
"fragments" en resultados.jsonl.

Estrategia elegida: "semantica con superposicion" (Seccion 3.2 de la
especificacion) - se agrupan oraciones consecutivas hasta un tope de
caracteres, con solapamiento de N oraciones entre chunks consecutivos. Los
cortes ocurren siempre en limites oracionales completos (Seccion 3.3,
requisito obligatorio de completitud linguistica): nunca se corta una
oracion a la mitad.

Esquema de salida por chunk (dict) - coincide EXACTAMENTE con los campos
obligatorios de metadata por fragmento (Tabla 1, Seccion 3.4):
{
    "doc_id": str,          # documento de origen
    "chunk_id": str,        # f"{doc_id}_{posicion}", unico dentro del documento
    "fuente": str,          # nombre/URL del archivo original
    "formato": str,         # pdf | html | json | csv | xlsx
    "fenomeno": int | None, # 1, 2 o 3
    "posicion": int,        # indice ordinal del fragmento en el documento (0-based)
    "num_tokens": int,      # numero de tokens del fragmento
    "texto": str,           # texto original del fragmento, sin modificaciones
}
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Iterator

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 800
DEFAULT_OVERLAP_SENTENCES = 1

_nlp = None
_pysbd_seg = None


def _get_spacy_sentencizer(lang: str = "es"):
    """Carga un pipeline spacy liviano (solo sentencizer) para segmentar oraciones."""
    global _nlp
    if _nlp is not None:
        return _nlp
    import spacy

    model_name = "es_core_news_sm" if lang == "es" else "en_core_web_sm"
    try:
        _nlp = spacy.load(model_name, exclude=["ner", "tagger", "lemmatizer", "attribute_ruler"])
    except OSError:
        logger.warning("Modelo spacy '%s' no instalado, usando pipeline en blanco + sentencizer.", model_name)
        _nlp = spacy.blank(lang)
        _nlp.add_pipe("sentencizer")
    if "sentencizer" not in _nlp.pipe_names and "parser" not in _nlp.pipe_names:
        _nlp.add_pipe("sentencizer")
    # El limite por defecto de spacy (1,000,000 caracteres) esta pensado para
    # pipelines con parser/NER, que consumen ~1GB de RAM temporal por cada
    # 100k caracteres. Este pipeline solo usa el sentencizer (basado en
    # reglas, sin ese costo de memoria), asi que es seguro subir el limite
    # bastante para no caer al fallback de pysbd en documentos largos
    # (algunos XLSX/CSV del corpus real superan el millon de caracteres al
    # aplanarse a texto).
    _nlp.max_length = 20_000_000
    return _nlp


def _get_pysbd_segmenter(lang: str = "es"):
    global _pysbd_seg
    if _pysbd_seg is not None:
        return _pysbd_seg
    import pysbd

    _pysbd_seg = pysbd.Segmenter(language=lang, clean=False, char_span=True)
    return _pysbd_seg


def split_sentences(text: str, lang: str = "es", backend: str = "spacy") -> list[tuple[str, int, int]]:
    """
    Devuelve lista de (oracion, start_char, end_char) respetando limites
    oracionales reales (no solo split por punto, para manejar abreviaturas,
    numeros decimales, siglas, etc.).
    """
    if not text.strip():
        return []

    if backend == "spacy":
        try:
            nlp = _get_spacy_sentencizer(lang)
            doc = nlp(text)
            return [(s.text, s.start_char, s.end_char) for s in doc.sents if s.text.strip()]
        except Exception:
            logger.warning("spacy fallo, usando pysbd como fallback.", exc_info=True)

    seg = _get_pysbd_segmenter(lang)
    spans = seg.segment(text)
    return [(s.sent, s.start, s.end) for s in spans if s.sent.strip()]


def count_tokens(text: str, lang: str = "es") -> int:
    """Cuenta tokens de forma aproximada usando el tokenizador de spacy."""
    try:
        nlp = _get_spacy_sentencizer(lang)
        return len(nlp.tokenizer(text))
    except Exception:
        return len(text.split())


def chunk_document(
    doc: dict[str, Any],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    lang: str = "es",
) -> list[dict[str, Any]]:
    """
    Agrupa oraciones consecutivas en chunks de hasta max_chars caracteres,
    con solapamiento de overlap_sentences oraciones entre chunks consecutivos
    para no perder contexto en los bordes.
    """
    sentences = split_sentences(doc["text"], lang=lang)
    if not sentences:
        return []

    chunks: list[dict[str, Any]] = []
    current: list[tuple[str, int, int]] = []
    current_len = 0
    idx = 0

    def flush():
        nonlocal idx
        if not current:
            return
        texto = " ".join(s[0].strip() for s in current)
        chunks.append(
            {
                "doc_id": doc["doc_id"],
                "chunk_id": f"{doc['doc_id']}_{idx}",
                "fuente": doc.get("fuente", doc.get("source_path")),
                "formato": doc.get("formato", doc.get("source_type")),
                "fenomeno": doc.get("fenomeno"),
                "posicion": idx,
                "num_tokens": count_tokens(texto, lang=lang),
                "texto": texto,
            }
        )
        idx += 1

    for sent in sentences:
        sent_len = len(sent[0])
        if current and current_len + sent_len > max_chars:
            flush()
            # Solapamiento: retiene las ultimas N oraciones del chunk anterior.
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_len = sum(len(s[0]) for s in current)
        current.append(sent)
        current_len += sent_len
    flush()

    return chunks


def chunk_corpus(
    docs: Iterable[dict[str, Any]],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
    lang: str = "es",
) -> Iterator[dict[str, Any]]:
    """Aplica chunk_document a todo un corpus y produce un stream de chunks."""
    for doc in docs:
        for c in chunk_document(doc, max_chars=max_chars, overlap_sentences=overlap_sentences, lang=lang):
            yield c


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Genera chunks a partir de documentos extraidos (JSONL).")
    parser.add_argument("input_jsonl", help="JSONL de documentos (salida de extract.py)")
    parser.add_argument("output_jsonl", help="JSONL de chunks resultante")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--overlap-sentences", type=int, default=DEFAULT_OVERLAP_SENTENCES)
    parser.add_argument("--lang", default="es")
    args = parser.parse_args()

    def read_docs(path: str) -> Iterator[dict[str, Any]]:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunk_corpus(
            read_docs(args.input_jsonl),
            max_chars=args.max_chars,
            overlap_sentences=args.overlap_sentences,
            lang=args.lang,
        ):
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            count += 1
    logging.getLogger(__name__).info("Escritos %d chunks en %s", count, out_path)
