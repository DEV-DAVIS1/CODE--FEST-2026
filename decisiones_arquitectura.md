# Decisiones de Arquitectura — Etapa 1 (CODEFEST AD ASTRA 2026)

Bitácora viva de decisiones técnicas del equipo para la construcción de la base de conocimiento vectorial. Se actualiza a medida que se toman o revisan decisiones. Sirve como fuente única de verdad entre los seis chats de trabajo del proyecto y como insumo directo para `informe_tecnico.pdf`.

## 1. Alcance de la Etapa 1

Etapa 1 es un sistema de **recuperación**, no un chatbot: dada una consulta en lenguaje natural, se devuelven 3 documentos y 10 fragmentos rankeados en `resultados.jsonl`. Está explícitamente prohibido el uso de modelos generativos (decoders) en cualquier punto del pipeline de indexación o recuperación (Sección 8.3 de la especificación).

## 2. Extracción y preprocesamiento (`pipeline/extract.py`)

- Un extractor por formato de entrada: PDF (`pypdf`), HTML (`BeautifulSoup`), JSON (heurística sobre `body_text`/`body_paragraphs`/`title`), CSV (`csv.DictReader`, fila → pares `columna: valor`), XLSX (`openpyxl`, hoja por hoja).
- Cada documento recibe un `doc_id` estable (hash SHA-1 de la ruta absoluta), y se propagan los campos obligatorios de origen: `fuente` (nombre de archivo), `formato`, `fenomeno` (inferido de la carpeta contenedora; **pendiente de confirmar la convención real de carpetas que usará ADL** — ver sección "Pendientes").
- Limpieza básica: normalización UTF-8 y descarte de documentos sin texto útil. Pendiente: eliminación de boilerplate repetitivo (cabeceras/pies de página) si se detecta como problema en el corpus real.

## 3. Chunking (`pipeline/chunk.py`)

**Estrategia elegida: semántica con superposición, con fronteras oracionales estrictas.**

- Segmentación de oraciones vía `spacy` (con `pysbd` como fallback si el modelo de spacy no está instalado), nunca por regex ingenuo — evita cortar en abreviaturas, decimales, siglas.
- Los chunks se arman agrupando oraciones consecutivas hasta un tope de `max_chars` (por defecto 800 caracteres ≈ 512 tokens del encoder), con solapamiento de 1 oración entre chunks consecutivos para no perder contexto en los bordes.
- **Ninguna oración se corte a la mitad** (requisito obligatorio, Sección 3.3): el corte siempre retrocede al último límite oracional completo.
- Justificación: por tamaño fijo de tokens es simple pero rompe oraciones; por párrafo es demasiado irregular en HTML/JSON scrapeado; la variante semántica con superposición balancea cohesión temática, cumplimiento del requisito de completitud lingüística y control de tamaño para el límite de 512 tokens del encoder.
- Cada chunk incluye exactamente los campos obligatorios de la Tabla 1: `doc_id`, `chunk_id`, `fuente`, `formato`, `fenomeno`, `posicion`, `num_tokens`, `texto`.

## 4. Encoders (`pipeline/embed.py`)

Dos encoders multilingües en paralelo (no generativos, familia BERT):

| Encoder | Modelo HF | Motivo |
|---|---|---|
| `e5` | `intfloat/multilingual-e5-large` | Fuerte desempeño en recuperación densa (MTEB/BEIR), soporte multilingüe (ES/EN/PT), requiere prefijos `query:`/`passage:` |
| `labse` | `sentence-transformers/LaBSE` | Optimizado para alineación cross-lingual, útil cuando la consulta y el documento relevante están en idiomas distintos |

Ambos operan bajo licencias abiertas (Apache 2.0 / similar) y están disponibles públicamente en HuggingFace. Los vectores se normalizan L2 antes de indexar, para que el producto interno en FAISS equivalga a similitud coseno.

**Uso de múltiples encoders**: se combinan en la etapa de recuperación (no se concatenan vectores), vía fusión de rankings — ver sección 6.

## 5. Índice vectorial (`pipeline/index.py`)

- `faiss.IndexFlatIP` (búsqueda exacta por producto interno) sobre vectores normalizados. Se descartó `IndexIVFFlat`/`IndexHNSW` por ser aproximados y no necesarios al volumen de corpus esperado en esta etapa.
- Un índice independiente por encoder, cada uno en su propia subcarpeta `base_vectorial/encoder_<nombre>/` con `index.faiss` + `metadata.jsonl` (metadata en el mismo orden que los IDs internos de FAISS), tal como exige la Sección 1.4.

## 6. Recuperación y fusión multi-encoder (`pipeline/retrieve.py`)

- **Reciprocal Rank Fusion (RRF)**, con `k0 = 60` (Sección 8.4, Ecuación 7), para combinar los rankings de `e5` y `labse`. Se prefirió RRF sobre CombSUM/CombMNZ por ser robusto a diferencias de escala entre las puntuaciones de los dos encoders (no requiere normalizar puntuaciones entre espacios vectoriales distintos).
- Agregación a nivel de documento (Sección 8.6): **max pooling** sobre las puntuaciones RRF de los chunks de cada `doc_id` — se prioriza el mejor fragmento de cada documento en lugar de sumar/promediar, para no penalizar documentos con pocos fragmentos relevantes pero muy precisos.
- Fragmentos que excedan las 250 palabras se recortan reteniendo únicamente oraciones completas (nunca se cortan oraciones a la mitad), según Sección 9.2.1.

## 7. Grafo de conocimiento (`pipeline/graph.py`) — componente bonus

- NER vía `spacy` (modelo multilingüe de entidades) + `NetworkX` para el grafo no dirigido de co-ocurrencia de entidades por chunk.
- Integración con la recuperación: las entidades detectadas en la consulta se buscan en el grafo; los chunks vinculados a esas entidades (y a sus vecinos de primer orden) se tratan como una fuente adicional en la fusión RRF (Sección 8.5).
- Es estrictamente opcional: `retrieve.py` funciona completo sin el grafo.

## 8. Evaluación (`pipeline/evaluate.py`)

Implementación directa de las métricas oficiales para autoevaluación local contra un ground truth propio del equipo:

- **NDCG@10** a nivel de fragmento (Ecuaciones 8-10).
- **F1@3** a nivel de documento (Ecuaciones 11-13), recordando que el ground truth real empareja por `fuente`, no por `doc_id` arbitrario.
- **Conteo de Borda** para simular el leaderboard unificado (Sección 11.2).

## 9. Pendientes / decisiones abiertas

- Confirmar la convención exacta de carpetas/nombres que usará ADL para distinguir los 3 fenómenos (actualmente se infiere por regex sobre la ruta del archivo; si ADL entrega todo en una sola carpeta plana, habrá que asignar `fenomeno` manualmente vía un archivo de mapeo).
- Confirmar el formato exacto del archivo de consultas provisto por ADL (se asume JSONL con campos `query_id`/`query`; ajustar `entrega/generador.py::read_queries` si difiere).
- Decidir si se implementa el componente de grafo de conocimiento (bonus) para la entrega final, dado el tiempo disponible del equipo.
- Afinar `max_chars` de chunking y `k_chunks` de recuperación con el corpus real una vez ADL lo distribuya (los valores actuales son de partida, no calibrados).
