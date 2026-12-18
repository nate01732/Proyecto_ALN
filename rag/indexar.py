"""Fase de indexación (offline): pasos 1 a 4. Se ejecuta una vez por manual
(o cada vez que cambies el manual o los parámetros de config.py).

Uso:
    python -m rag.indexar datos/manual.pdf
    python -m rag.indexar manual1.pdf manual2.pdf --salida indice
"""
import argparse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from . import config
from .almacen import IndiceVectorial
from .embeddings import vectorizar_fragmentos
from .fragmentacion import fragmentar
from .ingesta import extraer_paginas
from .modelos import descargar, esta_descargado

# Recibe (fracción del paso actual entre 0 y 1, o None si no se sabe; descripción).
AlAvanzar = Callable[[float | None, str], None]


def _mb(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:,.0f} MB"


def indexar(
    rutas_pdf: list[str | Path],
    carpeta_salida: str | Path = config.DIR_INDICE,
    al_avanzar: AlAvanzar | None = None,
) -> IndiceVectorial:
    """Pasos 1 a 4. `al_avanzar` recibe el avance de cada paso (lo usa la interfaz)."""
    avisar = al_avanzar or (lambda fraccion, texto: None)

    # Paso 1: ingesta
    paginas = []
    for i, ruta in enumerate(rutas_pdf):
        avisar(i / len(rutas_pdf), f"Paso 1/4 · leyendo {Path(ruta).name}")
        print(f"[1/4] Extrayendo texto de {ruta}")
        paginas_pdf = extraer_paginas(ruta)
        print(f"      {len(paginas_pdf)} páginas con texto")
        paginas.extend(paginas_pdf)
    if not paginas:
        raise ValueError("No se extrajo texto de ningún PDF. ¿Son PDFs escaneados sin capa de texto?")

    # Paso 2: fragmentación
    avisar(None, "Paso 2/4 · fragmentando")
    print("[2/4] Fragmentando")
    fragmentos = fragmentar(paginas)
    promedio = sum(len(f.texto.split()) for f in fragmentos) / len(fragmentos)
    print(f"      {len(fragmentos)} fragmentos, ~{promedio:.0f} palabras en promedio")

    # Paso 3: embeddings (la primera vez, antes se descarga el modelo)
    if not esta_descargado(config.MODELO_EMBEDDINGS):
        avisar(None, "Paso 3/4 · descargando el modelo de embeddings (solo la primera vez)")
        print(f"[3/4] Descargando el modelo de embeddings {config.MODELO_EMBEDDINGS} (solo la primera vez)")
        descargar(
            config.MODELO_EMBEDDINGS,
            lambda hechos, total: avisar(
                hechos / total if total else None,
                f"Paso 3/4 · descargando el modelo de embeddings (solo la primera vez): "
                f"{_mb(hechos)} de {_mb(total)}",
            ),
        )
    avisar(None, "Paso 3/4 · cargando el modelo de embeddings")
    print("[3/4] Calculando embeddings")
    vectores = vectorizar_fragmentos(
        [f.texto for f in fragmentos],
        al_avanzar=lambda hechos, total: avisar(
            hechos / total, f"Paso 3/4 · calculando embeddings: {hechos} de {total} fragmentos"
        ),
    )
    print(f"      matriz de {vectores.shape[0]} vectores x {vectores.shape[1]} dimensiones")

    # Paso 4: índice
    avisar(None, "Paso 4/4 · guardando el índice")
    print(f"[4/4] Guardando índice en {carpeta_salida}")
    meta = {
        # Se guarda el modelo y los prefijos para que buscar.py vectorice la pregunta
        # exactamente igual que los fragmentos, aunque después cambies config.py.
        "modelo": config.MODELO_EMBEDDINGS,
        "prefijo_pregunta": config.PREFIJO_PREGUNTA,
        "prefijo_fragmento": config.PREFIJO_FRAGMENTO,
        "dimension": int(vectores.shape[1]),
        "palabras_por_fragmento": config.PALABRAS_POR_FRAGMENTO,
        "palabras_solapamiento": config.PALABRAS_SOLAPAMIENTO,
        "fuentes": sorted({Path(r).name for r in rutas_pdf}),
        "num_paginas": len(paginas),
        "num_fragmentos": len(fragmentos),
        "creado": datetime.now().isoformat(timespec="seconds"),
    }
    indice = IndiceVectorial(vectores, fragmentos, meta)
    indice.guardar(carpeta_salida)
    print("Listo. Prueba la búsqueda con: python -m rag.buscar \"tu pregunta\"")
    return indice


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el índice vectorial a partir de uno o más PDFs.")
    parser.add_argument("pdfs", nargs="+", help="Ruta(s) a los PDFs del manual")
    parser.add_argument("--salida", default=config.DIR_INDICE, help="Carpeta donde guardar el índice")
    args = parser.parse_args()
    try:
        indexar(args.pdfs, args.salida)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
