"""
extract.py
----------
Etapa 1 - CODEFEST AD ASTRA 2026

Extrae texto plano y metadatos de documentos heterogeneos (PDF, HTML, JSON,
CSV, XLSX, PBF) y los normaliza a una estructura comun que el resto del
pipeline (chunk.py, embed.py, index.py) puede consumir sin conocer el formato
original.

Esquema de salida por documento (dict). Los campos fuente/formato/fenomeno
se propagan tal cual a la metadata obligatoria por fragmento (Tabla 1 de la
especificacion, Seccion 3.4):
{
    "doc_id": str,          # identificador estable, inmutable
    "fuente": str,          # nombre/URL del archivo original provisto por ADL
    "formato": str,         # "pdf" | "html" | "json" | "csv" | "xlsx" | "pbf"
    "fenomeno": int | None, # 1, 2 o 3
    "source_path": str,     # ruta original del archivo (uso interno/debug)
    "title": str | None,    # titulo si se pudo inferir
    "text": str,            # texto plano concatenado, listo para chunking
    "metadata": dict,       # campos auxiliares (autor, fecha, hojas, etc.)
}

Identificacion de doc_id y fenomeno (Seccion 3.4):
Si el corpus incluye, en su carpeta raiz, un archivo "Indice_Datos_Codefest*.xlsx"
(el inventario oficial que distribuye ADL, hoja "Inventario de Archivos" con
columnas Fenomeno/Observatorio/Codigo/DOC_ID/Nombre estandarizado/Carpeta/Tipo),
se usa como fuente de verdad: doc_id y fenomeno se toman directamente de ahi
por ruta relativa. Si un archivo no aparece en el indice oficial (o el indice
no esta presente, p.ej. en corpus de prueba propios), se cae de vuelta al
hash estable de la ruta (make_doc_id) y a la deteccion por nombre de carpeta
(infer_fenomeno).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

from .clean import clean_text, dedupe_preserve_order, format_value, is_informative

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".json", ".csv", ".xlsx", ".pbf"}

# Patrones aceptados para inferir el fenomeno (1, 2 o 3) a partir de la ruta,
# asumiendo que ADL entrega el corpus organizado en carpetas por fenomeno
# (p.ej. "fenomeno_1/", "fenomeno-2", "F3_Dinamicas_Territoriales/"). Anclado
# al inicio del nombre de carpeta/archivo y usando (?!\d) en vez de \b: con \b
# "F1_IA_..." NO matcheaba porque "1" y "_" son ambos caracteres \w, asi que
# no hay frontera de palabra entre ellos (bug detectado con el corpus real,
# cuyas carpetas se llaman literalmente F1_IA_y_Capacidades_Estrategicas,
# F2_Seguridad_Entorno_Espacial, F3_Dinamicas_Territoriales).
_FENOMENO_RE = re.compile(r"^(?:fenomeno|phenomenon|f)[\s_-]?([123])(?!\d)", re.IGNORECASE)

# --- Indice oficial de ADL (Indice_Datos_Codefest.xlsx) -------------------
# Se carga una sola vez por carpeta raiz de corpus (ver set_official_index) y
# se consulta por ruta relativa "Carpeta/Nombre estandarizado" -> (doc_id, fenomeno).
_active_official_index: dict[str, tuple[str, int]] = {}
_active_corpus_root: Path | None = None


def make_doc_id(path: Path) -> str:
    """ID estable basado en la ruta absoluta del archivo (evita colisiones)."""
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def infer_fenomeno(path: Path) -> int | None:
    """
    Intenta inferir el fenomeno tematico (1, 2 o 3) a partir de los nombres de
    carpeta en la ruta del documento. Devuelve None si no se puede determinar;
    en ese caso debe asignarse manualmente antes de indexar (campo obligatorio
    segun la Tabla 1 de la especificacion).
    """
    for part in path.parts:
        m = _FENOMENO_RE.search(part)
        if m:
            return int(m.group(1))
    return None


def _load_official_index(index_path: Path) -> dict[str, tuple[str, int]]:
    """Parsea la hoja 'Inventario de Archivos' de Indice_Datos_Codefest.xlsx."""
    from openpyxl import load_workbook

    wb = load_workbook(str(index_path), read_only=True, data_only=True)
    sheet_name = next((s for s in wb.sheetnames if "inventario" in s.lower()), None)
    if sheet_name is None:
        logger.warning("El indice oficial %s no tiene hoja 'Inventario de Archivos'", index_path)
        return {}
    ws = wb[sheet_name]

    lookup: dict[str, tuple[str, int]] = {}
    rows = ws.iter_rows(values_only=True)
    next(rows, None)  # encabezado
    for row in rows:
        if not row or len(row) < 6:
            continue
        fenomeno_raw, _observatorio, _codigo, doc_id, nombre, carpeta = row[:6]
        if not (fenomeno_raw and doc_id and nombre and carpeta):
            continue
        m = re.search(r"([123])", str(fenomeno_raw))
        if not m:
            continue
        key = f"{carpeta}/{nombre}"
        lookup[key] = (str(doc_id), int(m.group(1)))
    return lookup


def set_official_index(corpus_root: str | Path) -> int:
    """
    Busca 'Indice_Datos_Codefest*.xlsx' en la raiz del corpus y, si existe, lo
    carga como fuente de verdad de doc_id/fenomeno para toda la corrida.
    Devuelve el numero de archivos mapeados (0 si no se encontro el indice).
    Llamar antes de extract_corpus(); si no se llama, todo se resuelve por el
    metodo de respaldo (hash de ruta + deteccion por carpeta).
    """
    global _active_official_index, _active_corpus_root
    corpus_root = Path(corpus_root).resolve()
    _active_corpus_root = corpus_root

    matches = sorted(corpus_root.glob("Indice_Datos_Codefest*.xlsx")) or sorted(
        corpus_root.glob("[Ii]ndice_[Dd]atos*.xlsx")
    )
    if not matches:
        _active_official_index = {}
        logger.info("No se encontro indice oficial (Indice_Datos_Codefest.xlsx) en %s", corpus_root)
        return 0

    try:
        _active_official_index = _load_official_index(matches[0])
    except Exception:
        logger.exception("Fallo leyendo el indice oficial %s", matches[0])
        _active_official_index = {}
    logger.info(
        "Indice oficial cargado desde %s: %d archivos mapeados a doc_id/fenomeno",
        matches[0].name,
        len(_active_official_index),
    )
    return len(_active_official_index)


def _identify(path: Path) -> tuple[str, int | None]:
    """
    Devuelve (doc_id, fenomeno) para un archivo, priorizando el indice oficial
    de ADL (si esta cargado) y cayendo de vuelta al hash de ruta / deteccion
    por carpeta en caso contrario (o si el archivo no aparece en el indice).
    """
    doc_id: str | None = None
    fenomeno: int | None = None
    if _active_official_index and _active_corpus_root is not None:
        try:
            rel = path.resolve().relative_to(_active_corpus_root).as_posix()
        except ValueError:
            rel = None
        if rel is not None and rel in _active_official_index:
            doc_id, fenomeno = _active_official_index[rel]
    if doc_id is None:
        doc_id = make_doc_id(path)
    if fenomeno is None:
        fenomeno = infer_fenomeno(path)
    return doc_id, fenomeno


# Si pypdf extrae menos de esto por pagina, se asume que es una pagina
# escaneada (imagen sin capa de texto) y se intenta OCR sobre ella.
_OCR_MIN_CHARS_PER_PAGE = 20


def _ocr_page(path: Path, page_index: int, lang: str = "spa+eng") -> str:
    """
    OCR de respaldo para paginas de PDF sin capa de texto (escaneos). Renderiza
    la pagina a imagen con PyMuPDF y la pasa por Tesseract. Import perezoso:
    si pytesseract/PyMuPDF/el binario de tesseract no estan instalados, el
    caller debe capturar la excepcion y seguir con el texto vacio (mismo
    comportamiento que antes de agregar OCR, sin romper el resto del corpus).
    """
    import io

    import pymupdf as fitz
    import pytesseract
    from PIL import Image

    # Paginas escaneadas de gran formato pueden rendear a pixmaps enormes;
    # es contenido propio del corpus (no una imagen externa no confiable),
    # asi que se desactiva el limite de PIL en vez de perder la pagina.
    Image.MAX_IMAGE_PIXELS = None

    with fitz.open(str(path)) as pdf:
        pix = pdf[page_index].get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

    try:
        return pytesseract.image_to_string(img, lang=lang)
    except pytesseract.TesseractError:
        # Paquete de idioma (p.ej. "spa") no instalado en el entorno: se
        # reintenta solo con ingles en vez de perder la pagina por completo.
        return pytesseract.image_to_string(img, lang="eng")


def extract_pdf(path: Path) -> dict[str, Any]:
    """
    Extrae texto de un PDF pagina por pagina usando pypdf. Si una pagina no
    tiene capa de texto (PDF escaneado como imagen), cae a OCR (Tesseract)
    para no perder el documento por completo.
    """
    from pypdf import PdfReader

    doc_id, fenomeno = _identify(path)
    reader = PdfReader(str(path))
    pages_text = []
    ocr_pages = 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if len(text.strip()) < _OCR_MIN_CHARS_PER_PAGE:
            try:
                ocr_text = _ocr_page(path, i)
            except Exception:
                logger.warning(
                    "Pagina %d de %s parece escaneada y el OCR de respaldo fallo "
                    "(pytesseract/tesseract-ocr no disponible?); se deja sin texto.",
                    i,
                    path.name,
                )
            else:
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
                    ocr_pages += 1
        pages_text.append(text)

    metadata = dict(reader.metadata or {})
    title = metadata.get("/Title") or path.stem

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "pdf",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": title,
        "text": clean_text("\n\n".join(pages_text)),
        "metadata": {
            "num_pages": len(reader.pages),
            "ocr_pages": ocr_pages,
            **{k.lstrip("/").lower(): v for k, v in metadata.items()},
        },
    }


def extract_html(path: Path) -> dict[str, Any]:
    """Extrae texto visible de un documento HTML usando BeautifulSoup."""
    from bs4 import BeautifulSoup

    doc_id, fenomeno = _identify(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else path.stem

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "html",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": title,
        "text": clean_text("\n".join(lines)),
        "metadata": {},
    }


def extract_json(path: Path) -> dict[str, Any]:
    """
    Extrae texto de un JSON. Busca de forma heuristica campos de texto comunes
    (text, content, body, description) y, si no encuentra, aplana el objeto
    completo a texto "clave: valor".
    """
    doc_id, fenomeno = _identify(path)
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    # Orden de preferencia acorde a la Seccion 2.1 de la especificacion:
    # title + body_text/body_paragraphs (o variantes comunes de scraping).
    text_fields = ("body_text", "body_paragraphs", "text", "content", "body", "description", "summary")
    descriptive_fields = ("url", "date", "authors", "tags")

    def flatten(obj: Any, prefix: str = "") -> Iterator[str]:
        if isinstance(obj, dict):
            for key, value in obj.items():
                yield from flatten(value, f"{prefix}{key}: " if not prefix else f"{prefix}.{key}: ")
        elif isinstance(obj, list):
            for item in obj:
                yield from flatten(item, prefix)
        else:
            yield f"{prefix}{obj}"

    collected: list[str] = []
    if isinstance(data, dict):
        title_val = data.get("title")
        if isinstance(title_val, str):
            collected.append(title_val)
        for field in text_fields:
            if field not in data:
                continue
            value = data[field]
            if isinstance(value, str):
                collected.append(value)
            elif isinstance(value, list):
                # body_paragraphs u otra lista de parrafos: se unen en orden.
                collected.extend(str(p) for p in value if isinstance(p, str))
            if collected:
                break
    if not collected:
        collected = list(flatten(data))

    extra_metadata = {}
    if isinstance(data, dict):
        extra_metadata = {f: data[f] for f in descriptive_fields if f in data}

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "json",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": data.get("title") if isinstance(data, dict) else path.stem,
        "text": clean_text("\n".join(collected)),
        "metadata": extra_metadata,
    }


def extract_csv(path: Path) -> dict[str, Any]:
    """
    Extrae texto de un CSV serializando cada fila como "col: valor; col: valor".
    Util para tablas de datos que aportan contexto textual (ej. registros,
    catalogos, listados). Se descartan columnas sin senal (vacias, "N/A") y
    filas duplicadas para no inflar el texto con ruido repetido.
    """
    doc_id, fenomeno = _identify(path)
    rows_text = []
    with path.open(newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        for row in reader:
            line = "; ".join(f"{k}: {format_value(v)}" for k, v in row.items() if is_informative(k, v))
            if line:
                # Punto final para que el segmentador de oraciones (chunk.py)
                # trate cada fila como una oracion propia; sin puntuacion,
                # muchas filas seguidas se fusionan en una sola "oracion"
                # gigante que luego no se puede recortar a <=250 palabras
                # sin violar el requisito de no cortar oraciones (bug real
                # detectado al probar con datasets CSV del corpus).
                rows_text.append(line if line.endswith((".", "!", "?")) else line + ".")

    rows_text = dedupe_preserve_order(rows_text)

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "csv",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": path.stem,
        "text": clean_text("\n".join(rows_text)),
        "metadata": {"columns": fieldnames, "num_rows": len(rows_text)},
    }


def extract_xlsx(path: Path) -> dict[str, Any]:
    """
    Extrae texto de todas las hojas de un XLSX usando openpyxl. Se descartan
    columnas sin senal (vacias, flags en falso) y filas duplicadas, y los
    numeros se formatean sin decimales sobrantes (evita "...12.0" en IDs que
    en realidad son enteros).
    """
    from openpyxl import load_workbook

    doc_id, fenomeno = _identify(path)
    wb = load_workbook(str(path), data_only=True, read_only=True)
    sheets_text = []
    for sheet in wb.worksheets:
        header = None
        for i, row in enumerate(sheet.iter_rows(values_only=True)):
            if i == 0:
                header = row
                continue
            if header:
                pairs = [f"{h}: {format_value(v)}" for h, v in zip(header, row) if h and is_informative(str(h), v)]
                if pairs:
                    # Punto final por la misma razon que en extract_csv (ver
                    # comentario ahi): evita "oraciones" gigantes sin
                    # puntuacion al fusionar muchas filas consecutivas.
                    sheets_text.append(f"[{sheet.title}] " + "; ".join(pairs) + ".")

    sheets_text = dedupe_preserve_order(sheets_text)

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "xlsx",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": path.stem,
        "text": clean_text("\n".join(sheets_text)),
        "metadata": {"sheets": wb.sheetnames},
    }


# Tiles de mapa vecinos (mismo zoom o zooms distintos) suelen repetir
# features identicos (mismo municipio/zona). _seen_pbf_features se reinicia
# una vez por corrida de extract_corpus() (ver reset_pbf_dedup) para
# deduplicar a nivel de TODO el corpus, no solo dentro de un archivo, que es
# donde de verdad se concentraba el ruido casi-duplicado observado en el
# corpus real (decenas de tiles vecinos describiendo los mismos municipios).
_seen_pbf_features: set[str] = set()


def reset_pbf_dedup() -> None:
    """Limpia el estado de deduplicacion cross-archivo de extract_pbf. Llamar
    al principio de cada corrida de extract_corpus()."""
    _seen_pbf_features.clear()


def extract_pbf(path: Path) -> dict[str, Any]:
    """
    Extrae texto de un tile de mapa vectorial (Mapbox Vector Tile / PBF), tal
    como los distribuye ADL para las capas geoespaciales del corpus (Seccion
    1.3: "PBF: mapas... se recorren las capas y, dentro de cada una, los
    elementos del mapa (municipios, zonas), leyendo los atributos").

    Cada feature de cada capa se serializa como una linea "campo: valor;
    campo: valor" a partir de sus propiedades (geometria no se incluye, solo
    atributos), descartando propiedades sin senal (identificadores internos
    como fid/*_id/*_PCODE y flags booleanos en falso/nulo: en el corpus real
    la mayoria de las propiedades de un feature son columnas de presencia de
    grupos armados en FALSO, que no aportan nada al texto y lo hacen leerse
    como "ruido"). Como el mismo tileset repite features identicos en varias
    capas/zooms/archivos vecinos, se deduplican a nivel de todo el corpus
    (ver _seen_pbf_features) y no solo dentro de un archivo.
    """
    import mapbox_vector_tile

    doc_id, fenomeno = _identify(path)
    raw = path.read_bytes()
    decoded = mapbox_vector_tile.decode(raw)

    lines: list[str] = []
    layer_names = []
    for layer_name, layer in decoded.items():
        layer_names.append(layer_name)
        for feature in layer.get("features", []):
            props = feature.get("properties") or {}
            if not props:
                continue
            line = "; ".join(f"{k}: {format_value(v)}" for k, v in props.items() if is_informative(k, v))
            if not line or line in _seen_pbf_features:
                continue
            # Punto final por la misma razon que en extract_csv/extract_xlsx.
            line = line if line.endswith((".", "!", "?")) else line + "."
            _seen_pbf_features.add(line)
            lines.append(line)

    return {
        "doc_id": doc_id,
        "fuente": path.name,
        "formato": "pbf",
        "fenomeno": fenomeno,
        "source_path": str(path),
        "title": path.stem,
        "text": clean_text("\n".join(lines)),
        "metadata": {"layers": layer_names, "num_features": len(lines)},
    }


_EXTRACTORS = {
    ".pdf": extract_pdf,
    ".html": extract_html,
    ".htm": extract_html,
    ".json": extract_json,
    ".csv": extract_csv,
    ".xlsx": extract_xlsx,
    ".pbf": extract_pbf,
}


def extract_document(path: Path) -> dict[str, Any] | None:
    """Despacha al extractor correcto segun la extension del archivo."""
    extractor = _EXTRACTORS.get(path.suffix.lower())
    if extractor is None:
        logger.warning("Extension no soportada, se omite: %s", path)
        return None
    try:
        doc = extractor(path)
    except Exception:
        logger.exception("Fallo extrayendo %s", path)
        return None

    if not doc.get("text", "").strip():
        logger.warning("Documento sin texto util, se omite: %s", path)
        return None
    return doc


def extract_corpus(input_dir: str | Path) -> Iterable[dict[str, Any]]:
    """Recorre input_dir recursivamente y produce un dict normalizado por documento."""
    input_dir = Path(input_dir)
    set_official_index(input_dir)
    reset_pbf_dedup()
    paths = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    logger.info("Encontrados %d documentos soportados en %s", len(paths), input_dir)

    for path in paths:
        doc = extract_document(path)
        if doc is not None:
            yield doc


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Extrae texto de un corpus heterogeneo a JSONL.")
    parser.add_argument("input_dir", help="Carpeta con los documentos fuente (PDF/HTML/JSON/CSV/XLSX/PBF)")
    parser.add_argument("output_jsonl", help="Ruta de salida JSONL con un documento por linea")
    args = parser.parse_args()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in extract_corpus(args.input_dir):
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count += 1
    logger.info("Escritos %d documentos en %s", count, out_path)
