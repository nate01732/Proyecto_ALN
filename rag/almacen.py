"""Paso 4 — Índice vectorial: guardar los vectores junto con su texto y metadatos.

Para un manual (cientos de fragmentos) basta una matriz de numpy: comparar la
pregunta contra todos los fragmentos toma milisegundos. Las bases vectoriales
(FAISS, Chroma, pgvector...) hacen lo mismo, pero con búsqueda aproximada para
millones de vectores. La idea es idéntica; aquí puedes ver cada paso.

En disco el índice son 3 archivos dentro de la carpeta indice/:
    vectores.npy      matriz (n_fragmentos x dimensión)
    fragmentos.json   texto, página y fuente de cada fila de la matriz
    meta.json         con qué modelo y parámetros se construyó
"""
import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .fragmentacion import Fragmento

ARCHIVO_VECTORES = "vectores.npy"
ARCHIVO_FRAGMENTOS = "fragmentos.json"
ARCHIVO_META = "meta.json"


@dataclass
class Resultado:
    fragmento: Fragmento
    puntaje: float                     # el que decide el orden (depende del modo de búsqueda)
    similitud: float | None = None     # coseno con la pregunta: 1 = idéntico, 0 = sin relación
    bm25: float | None = None          # coincidencia de palabras exactas: 0 = ninguna


class IndiceVectorial:
    def __init__(self, vectores: np.ndarray, fragmentos: list[Fragmento], meta: dict):
        if len(vectores) != len(fragmentos):
            raise ValueError("Debe haber exactamente un vector por fragmento")
        self.vectores = vectores
        self.fragmentos = fragmentos
        self.meta = meta

    def similitudes(self, vector_pregunta: np.ndarray) -> np.ndarray:
        # Todos los vectores están normalizados, así que producto punto = similitud coseno.
        # Una sola multiplicación matriz-vector compara la pregunta contra todo el manual.
        return self.vectores @ vector_pregunta

    @cached_property
    def bm25(self) -> BM25:
        # El índice léxico se construye al vuelo a partir de los textos (toma milisegundos),
        # así que no hace falta guardarlo en disco ni volver a indexar.
        return BM25([f.texto for f in self.fragmentos])

    def guardar(self, carpeta: str | Path) -> None:
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        np.save(carpeta / ARCHIVO_VECTORES, self.vectores)
        (carpeta / ARCHIVO_FRAGMENTOS).write_text(
            json.dumps([asdict(f) for f in self.fragmentos], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (carpeta / ARCHIVO_META).write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def cargar(cls, carpeta: str | Path) -> "IndiceVectorial":
        carpeta = Path(carpeta)
        if not (carpeta / ARCHIVO_VECTORES).is_file():
            raise FileNotFoundError(
                f"No hay índice en '{carpeta}'. Créalo primero con: python -m rag.indexar <manual.pdf>"
            )
        vectores = np.load(carpeta / ARCHIVO_VECTORES)
        fragmentos = [
            Fragmento(**d)
            for d in json.loads((carpeta / ARCHIVO_FRAGMENTOS).read_text(encoding="utf-8"))
        ]
        meta = json.loads((carpeta / ARCHIVO_META).read_text(encoding="utf-8"))
        return cls(vectores, fragmentos, meta)
