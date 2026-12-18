"""RAG (Retrieval-Augmented Generation) sobre manuales de maquinaria.

Fase de indexación (offline, una vez por manual)       -> rag/indexar.py
    1. ingesta.py        PDF -> páginas con texto limpio
    2. fragmentacion.py  páginas -> fragmentos con solapamiento
    3. embeddings.py     fragmentos -> vectores
    4. almacen.py        vectores + textos -> índice en disco

Fase de consulta (online, en cada pregunta)             -> rag/preguntar.py
    5. buscar.py         pregunta -> búsqueda híbrida (vectores + bm25.py, fusión RRF) -> top-k fragmentos
    6. generacion.py     fragmentos + pregunta -> LLM local -> respuesta con citas

Interfaz web (cargar PDFs y preguntar)                  -> rag/interfaz.py
Descarga de los modelos a .modelos/                     -> rag/modelos.py
"""
# Va primero a propósito: config.py fija HF_HOME (carpeta .modelos/) y huggingface_hub
# solo lee esa variable al importarse. Python ejecuta este archivo antes que cualquier
# módulo del paquete, así que los modelos nunca terminan en C:\Users\<usuario>\.cache.
from . import config  # noqa: F401
