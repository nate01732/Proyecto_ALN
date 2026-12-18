"""Paso 3 — Embeddings: convertir texto en vectores.

Un modelo de embeddings transforma un texto en una lista fija de números (384 en
multilingual-e5-small). Textos con significado parecido quedan como vectores que
apuntan en direcciones parecidas, aunque usen palabras distintas o estén en otro idioma.

Normalizamos los vectores (longitud 1). Así la similitud coseno entre dos vectores
es simplemente su producto punto, que es lo que usa almacen.py para buscar.

Regla de oro: la pregunta se vectoriza con EL MISMO modelo que los fragmentos.
Vectores de modelos distintos no se pueden comparar.
"""
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from tqdm.auto import tqdm

from . import config

TAMANO_LOTE = 32  # fragmentos que se vectorizan juntos


@lru_cache(maxsize=2)
def cargar_modelo(nombre: str):
    # Importación diferida: sentence_transformers carga torch y tarda unos segundos.
    from sentence_transformers import SentenceTransformer

    print(f"Cargando modelo de embeddings '{nombre}' (la primera vez se descarga)...")
    return SentenceTransformer(nombre)


def vectorizar_fragmentos(
    textos: list[str],
    modelo: str = config.MODELO_EMBEDDINGS,
    prefijo: str = config.PREFIJO_FRAGMENTO,
    al_avanzar: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Devuelve una matriz (n_fragmentos x dimensión) con un vector por fila.

    al_avanzar(hechos, total) se llama después de cada lote (lo usa la interfaz).
    """
    st = cargar_modelo(modelo)
    entradas = [prefijo + t for t in textos]
    lotes = []
    for inicio in tqdm(range(0, len(entradas), TAMANO_LOTE), desc="Embeddings", unit="lote"):
        lote = entradas[inicio : inicio + TAMANO_LOTE]
        lotes.append(st.encode(lote, batch_size=TAMANO_LOTE, normalize_embeddings=True, convert_to_numpy=True))
        if al_avanzar:
            al_avanzar(inicio + len(lote), len(entradas))
    return np.vstack(lotes).astype(np.float32)


def vectorizar_pregunta(
    pregunta: str,
    modelo: str = config.MODELO_EMBEDDINGS,
    prefijo: str = config.PREFIJO_PREGUNTA,
) -> np.ndarray:
    """Devuelve un vector (dimensión,) para la pregunta."""
    vector = cargar_modelo(modelo).encode(
        prefijo + pregunta,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vector.astype(np.float32)
