"""
clean.py
--------
Etapa 1 - CODEFEST AD ASTRA 2026

Utilidades de limpieza de texto compartidas por los extractores de
extract.py. No cambian el significado del contenido, solo lo normalizan
para que el chunking/embedding trabaje sobre texto legible en vez de
"ruido" (caracteres de control, espacios repetidos, valores sin
informacion como flags falsos o IDs internos).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Valores que en la practica no aportan senal semantica (flags negativos,
# nulos, placeholders de "sin dato"). Case-insensitive.
_FALSY_VALUES = {"falso", "false", "no", "0", "none", "null", "nan", "n/a", "na", ""}

# Nombres de propiedades que son identificadores/codigos internos, no
# contenido legible (comunes en tiles PBF y tablas exportadas de GIS).
_ID_LIKE_KEY_RE = re.compile(r"(?i)(^fid$|^id$|_id$|pcode$|^geometry$|^the_geom$)")


def clean_text(text: str) -> str:
    """Normaliza texto extraido: quita caracteres de control y colapsa
    espacios/lineas en blanco repetidos, sin alterar el contenido."""
    if not text:
        return text
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MULTI_BLANK_LINES_RE.sub("\n\n", text).strip()


def format_value(value: Any) -> str:
    """Formatea un valor de celda/propiedad de forma legible: redondea
    floats a 2 decimales y no deja ".0" colgando en numeros enteros."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.2f}"
    return str(value)


def is_informative(key: str, value: Any) -> bool:
    """
    Decide si un par (key, value) aporta algo al texto o es ruido: descarta
    identificadores internos (fid, *_id, *_PCODE) y valores "falsy" (FALSO,
    None, cadena vacia, etc.) que en datasets tipo PBF/CSV de este corpus
    son mayoritariamente columnas booleanas en negativo sin valor semantico.
    """
    if value is None:
        return False
    if _ID_LIKE_KEY_RE.search(key):
        return False
    if str(value).strip().lower() in _FALSY_VALUES:
        return False
    return True


def dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    """Elimina duplicados exactos manteniendo el primer orden de aparicion."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out
