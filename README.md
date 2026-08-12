# codefest-adastra-2026 — Etapa 1: Base de Conocimiento Vectorial

Repositorio del equipo para la Etapa 1 (virtual) de **CODEFEST AD ASTRA 2026** (Fuerza Aeroespacial Colombiana + Universidad de los Andes + Aval Digital Labs). Construye una base de conocimiento vectorial (FAISS + encoders multilingües, sin modelos generativos) a partir del corpus PDF/HTML/JSON/CSV/XLSX provisto por ADL, y la usa para responder 50 consultas de evaluación (`q001`–`q050`) en el formato `resultados.jsonl` exigido por la especificación técnica.

## Estructura del repositorio

```
entrega/
  generador.py            # script de entrega: reproduce resultados.jsonl a partir de base_vectorial/
  resultados.jsonl         # 50 líneas (q001-q050), esquema de la Sección 9.3.1
  informe_tecnico.pdf      # documento técnico (máx. 8 páginas), decisiones de diseño
  base_vectorial/
    encoder_e5/            # index.faiss + metadata.jsonl (intfloat/multilingual-e5-large)
    encoder_labse/          # index.faiss + metadata.jsonl (sentence-transformers/LaBSE)
    grafo/                  # grafo.graphml (componente bonus, opcional)
pipeline/
  extract.py               # PDF/HTML/JSON/CSV/XLSX -> texto + metadata normalizada
  chunk.py                 # fragmentación respetando límites oracionales
  embed.py                 # embeddings multilingües (e5 + LaBSE)
  index.py                 # construcción/carga de índices FAISS (IndexFlatIP)
  graph.py                 # grafo de conocimiento opcional (NER + NetworkX)
  retrieve.py              # fusión multi-encoder (RRF) + agregación a nivel de documento
  evaluate.py              # NDCG@10, F1@3, Conteo de Borda
decisiones_arquitectura.md # bitácora de decisiones técnicas (fuente de verdad del equipo)
```

Esta estructura sigue al pie de la letra la Sección 1.4 (*Entregables*) de `CODEFEST_20261.pdf`.

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_sm   # opcional pero recomendado (chunking/NER)
```

## Flujo de trabajo

```bash
# 1. Extraer texto de los documentos provistos por ADL
python -m pipeline.extract   corpus_adl/   data/documentos.jsonl

# 2. Fragmentar respetando límites oracionales
python -m pipeline.chunk     data/documentos.jsonl   data/chunks.jsonl

# 3. Embeddings por encoder (repetir con --encoder labse)
python -m pipeline.embed     data/chunks.jsonl  data/vectores_e5     --encoder e5
python -m pipeline.embed     data/chunks.jsonl  data/vectores_labse  --encoder labse

# 4. Construir el índice FAISS de cada encoder en su carpeta final
python -m pipeline.index     data/vectores_e5     entrega/base_vectorial/encoder_e5
python -m pipeline.index     data/vectores_labse   entrega/base_vectorial/encoder_labse

# 5. (Opcional) grafo de conocimiento bonus
python -m pipeline.graph      data/chunks.jsonl  entrega/base_vectorial/grafo/grafo.graphml

# 6. Generar resultados.jsonl a partir de la base vectorial ya construida
python entrega/generador.py --queries data/consultas.jsonl \
    --base-vectorial entrega/base_vectorial \
    --output entrega/resultados.jsonl \
    --graph entrega/base_vectorial/grafo/grafo.graphml   # si aplica
```

`entrega/generador.py` es el script de reproducibilidad exigido por la Sección 1.4: solo necesita `base_vectorial/` (ya construida) y el archivo de consultas para regenerar `resultados.jsonl`.

## Decisiones de diseño

Ver [`decisiones_arquitectura.md`](decisiones_arquitectura.md) para la justificación completa de cada elección (estrategia de chunking, encoders, tipo de índice, fusión RRF, grafo opcional) — es la base directa de `entrega/informe_tecnico.pdf`.

## Reglas del reto que el código respeta

- **Sin modelos generativos** en ninguna etapa de indexación o recuperación (Sección 8.3).
- **Ninguna oración se corta a la mitad** entre chunks (Sección 3.3).
- Fragmentos de salida con **máximo 250 palabras** (Sección 9.2.1).
- `resultados.jsonl` con **exactamente 50 líneas**, 3 documentos y 10 fragmentos por consulta (Sección 9.3.2).
