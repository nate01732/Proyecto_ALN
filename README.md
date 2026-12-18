# Proyecto_ALN
Repositorio para el proyecto de la materia: Aplicaciones del Lenguaje Natural.

Sistema RAG (Retrieval-Augmented Generation) para consultar manuales de maquinaria
en lenguaje natural: haces una pregunta en español, el sistema busca los fragmentos
del manual (en inglés) que la responden y un LLM local redacta la respuesta citando
las páginas. Todo corre en tu computadora, sin APIs externas.

## Flujo

```
Indexación (una vez por manual)                rag/indexar.py
  PDF -> texto por página -> fragmentos -> vectores (embeddings) -> indice/

Consulta (cada pregunta)                       rag/preguntar.py
  pregunta -> vector -> top-k fragmentos -> prompt -> LLM local -> respuesta con páginas
```

| Paso | Módulo | Qué hace |
|------|--------|----------|
| 1 | `rag/ingesta.py` | Extrae el texto de cada página del PDF (PyMuPDF) |
| 2 | `rag/fragmentacion.py` | Parte las páginas en fragmentos de ~200 palabras con solapamiento |
| 3 | `rag/embeddings.py` | Convierte cada fragmento en un vector (`intfloat/multilingual-e5-small`) |
| 4 | `rag/almacen.py` | Guarda vectores, textos y metadatos en `indice/` |
| 5 | `rag/buscar.py`, `rag/bm25.py` | Búsqueda híbrida: vectores (significado, cruza idiomas) + BM25 (palabras exactas, siglas y códigos), fusionados con Reciprocal Rank Fusion |
| 6 | `rag/generacion.py` | Arma el prompt con los fragmentos y genera la respuesta (`Qwen/Qwen2.5-0.5B-Instruct`) |
| 7 | `rag/evaluar.py` | Mide si la búsqueda encuentra la página correcta (hit@k, MRR) y califica las respuestas, con las preguntas de `evaluacion/` |

Los parámetros (tamaño de fragmento, modelos, k, tokens de respuesta) están en `rag/config.py`.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

La primera ejecución descarga los modelos (~0.5 GB de embeddings + ~1 GB del LLM) en la
carpeta `.modelos/` del proyecto; la interfaz muestra el avance. Con internet lento conviene
bajarlos antes, con la barra de avance en la terminal:

```bash
python -m rag.modelos
```

Requisitos aproximados: 4 GB de RAM libres; no hace falta GPU.

## Uso

### Interfaz web (lo más fácil)

```bash
python -m rag.interfaz
```

Se abre en el navegador (http://127.0.0.1:7860, solo accesible desde tu computadora):

- **Cargar manuales:** sube uno o varios PDF y pulsa *Construir índice* (reemplaza el índice actual).
  Una barra muestra en qué paso va (lectura, descarga del modelo, embeddings, guardado).
- **Preguntar:** chat con la respuesta en vivo y las fuentes. Puedes elegir el tipo de búsqueda
  y cuántos fragmentos lee el LLM, y abrir los paneles *Fragmentos recuperados* y
  *Prompt que recibe el LLM* para ver qué pasa por dentro.

### Línea de comandos

```bash
# 1. Construir el índice (una vez por manual)
python -m rag.indexar ruta/al/manual.pdf

# 2. Preguntar (RAG completo)
python -m rag.preguntar "¿Qué hago si la batería está baja?"
python -m rag.preguntar "¿Qué es el modo E?" --ver-fragmentos --ver-prompt
python -m rag.preguntar          # modo interactivo

# Solo la búsqueda (sin LLM), para revisar qué fragmentos se recuperan
python -m rag.buscar "batería baja"

# Comparar tipos de búsqueda: hibrida (por defecto), vectorial o bm25
python -m rag.buscar "modo SPE" --modo bm25
python -m rag.preguntar "¿Qué es el modo SPE?" --modo vectorial --ver-fragmentos

# Evaluar (paso 7) con las preguntas de prueba de evaluacion/preguntas_isp1004.json
python -m rag.evaluar                 # búsqueda: hit@k y MRR de los 3 modos (segundos)
python -m rag.evaluar --generar       # además genera y califica las respuestas (lento en CPU)
```

Las preguntas pueden ir en español aunque el manual esté en inglés. Para términos,
siglas o códigos del manual, escríbelos tal como aparecen ("tilt lever", "SPE", "E-07"):
así también los encuentra la búsqueda por palabras exactas.

### Google Colab (con GPU)

`Colab_RAG.ipynb` corre el mismo proyecto en Colab con la GPU gratuita (T4): los modelos se
descargan rápido, las respuestas tardan segundos y caben modelos más grandes
(`Qwen2.5-1.5B` y `3B`), que responden mejor. El notebook trae el código, construye el índice,
evalúa la búsqueda, compara modelos de lenguaje y abre la interfaz dentro del notebook.

Ábrelo en [colab.research.google.com](https://colab.research.google.com) con
*Archivo → Subir cuaderno*, y elige en la celda 2 de dónde trae el código (GitHub o un .zip).

## Versión anterior

`Codigo/` tiene la primera versión del proyecto (extracción con BLIP/EasyOCR/LayoutLM,
resumen con DistilBART y traducción con Google Translate), y `Resultado/` su salida.
