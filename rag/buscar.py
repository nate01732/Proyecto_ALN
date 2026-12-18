"""Paso 5 — Recuperación: encontrar los fragmentos del manual más relevantes para una pregunta.

Tres modos (ver MODO_BUSQUEDA en config.py):

    vectorial  pregunta -> vector -> similitud coseno contra todos los fragmentos
               Entiende significado y cruza idiomas ("batería baja" ~ "low battery").
    bm25       coincidencia de palabras exactas (rag/bm25.py)
               No cruza idiomas, pero no falla con siglas y códigos ("SPE", "E-07").
    hibrida    las dos listas combinadas con Reciprocal Rank Fusion (RRF):

                   puntaje_rrf(d) = Σ_listas  1 / (RRF_K + posición de d en la lista)

               RRF usa posiciones, no puntajes, porque coseno (0..1) y BM25 (0..∞)
               no son comparables. Un fragmento que sale arriba en ambas listas gana.
               Si la pregunta no comparte ninguna palabra con el manual (p. ej. está
               toda en español), BM25 no aporta nada y el resultado es el vectorial.

Este paso todavía no usa ningún LLM: solo busca. Revisar a mano qué fragmentos
devuelve es la mejor forma de saber si el RAG va a responder bien, porque si
aquí no aparece la información correcta, el LLM tampoco la va a tener.

Uso:
    python -m rag.buscar "¿Qué hago si la batería está baja?"
    python -m rag.buscar "modo SPE" --modo bm25
    python -m rag.buscar            (modo interactivo: carga el modelo una sola vez)
"""
import argparse
import textwrap

import numpy as np

from . import config
from .almacen import IndiceVectorial, Resultado
from .embeddings import vectorizar_pregunta

MODOS = ("hibrida", "vectorial", "bm25")


def fusion_rrf(rankings: list[np.ndarray], k_rrf: int = config.RRF_K) -> dict[int, float]:
    """Combina varias listas ordenadas de índices en un solo puntaje por fragmento."""
    puntajes: dict[int, float] = {}
    for ranking in rankings:
        for posicion, indice_fragmento in enumerate(ranking, start=1):
            puntajes[int(indice_fragmento)] = puntajes.get(int(indice_fragmento), 0.0) + 1 / (k_rrf + posicion)
    return puntajes


def recuperar(
    pregunta: str,
    indice: IndiceVectorial,
    k: int = config.TOP_K,
    modo: str = config.MODO_BUSQUEDA,
) -> list[Resultado]:
    if modo not in MODOS:
        raise ValueError(f"Modo de búsqueda desconocido: {modo!r}. Opciones: {', '.join(MODOS)}")

    # BM25 es barato: se calcula siempre, para poder mostrarlo junto a la similitud.
    bm25 = indice.bm25.puntajes(pregunta)
    # Solo los fragmentos con al menos una palabra en común entran al ranking léxico.
    con_coincidencia = np.flatnonzero(bm25 > 0)
    ranking_bm25 = con_coincidencia[np.argsort(-bm25[con_coincidencia], kind="stable")]

    similitud = None
    if modo != "bm25":
        # Usamos el modelo y prefijo guardados en el índice, no los de config.py,
        # para que la pregunta y los fragmentos vivan en el mismo espacio vectorial.
        vector = vectorizar_pregunta(
            pregunta,
            modelo=indice.meta["modelo"],
            prefijo=indice.meta["prefijo_pregunta"],
        )
        similitud = indice.similitudes(vector)
        ranking_vectorial = np.argsort(-similitud, kind="stable")

    if modo == "vectorial":
        orden = [(int(i), float(similitud[i])) for i in ranking_vectorial[:k]]
    elif modo == "bm25":
        orden = [(int(i), float(bm25[i])) for i in ranking_bm25[:k]]
    else:
        rrf = fusion_rrf([ranking_vectorial, ranking_bm25])
        orden = sorted(rrf.items(), key=lambda par: par[1], reverse=True)[:k]

    return [
        Resultado(
            fragmento=indice.fragmentos[i],
            puntaje=puntaje,
            similitud=float(similitud[i]) if similitud is not None else None,
            bm25=float(bm25[i]),
        )
        for i, puntaje in orden
    ]


def resumen_fuentes(resultados: list[Resultado]) -> str:
    """Páginas consultadas agrupadas por manual, sin repetir: 'manual.pdf: pág. 3, 7'."""
    por_fuente: dict[str, dict[int, None]] = {}
    for r in resultados:
        por_fuente.setdefault(r.fragmento.fuente, {})[r.fragmento.pagina] = None
    return " · ".join(
        f"{fuente}: pág. {', '.join(str(p) for p in paginas)}" for fuente, paginas in por_fuente.items()
    )


def imprimir_resultados(resultados: list[Resultado]) -> None:
    if not resultados:
        print("\n(No se encontró ningún fragmento. En modo bm25 la pregunta debe usar palabras del manual.)")
    for posicion, r in enumerate(resultados, start=1):
        f = r.fragmento
        similitud = f"{r.similitud:.3f}" if r.similitud is not None else "-"
        print(
            f"\n#{posicion}  puntaje={r.puntaje:.4f}  (coseno={similitud}, bm25={r.bm25:.2f})"
            f"  |  {f.fuente}, página {f.pagina}  |  fragmento {f.id}"
        )
        print(textwrap.fill(f.texto, width=100, initial_indent="    ", subsequent_indent="    "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca en el índice los fragmentos más relevantes para una pregunta.")
    parser.add_argument("pregunta", nargs="?", help="Pregunta (si se omite, entra en modo interactivo)")
    parser.add_argument("-k", type=int, default=config.TOP_K, help="Número de fragmentos a recuperar")
    parser.add_argument("--modo", choices=MODOS, default=config.MODO_BUSQUEDA, help="Tipo de búsqueda")
    parser.add_argument("--indice", default=config.DIR_INDICE, help="Carpeta del índice")
    args = parser.parse_args()

    try:
        indice = IndiceVectorial.cargar(args.indice)
    except FileNotFoundError as e:
        raise SystemExit(f"Error: {e}")
    print(f"Índice: {indice.meta['num_fragmentos']} fragmentos de {', '.join(indice.meta['fuentes'])}  |  búsqueda: {args.modo}")

    if args.pregunta:
        imprimir_resultados(recuperar(args.pregunta, indice, args.k, args.modo))
        return

    print("Modo interactivo. Escribe una pregunta (Enter vacío para salir).")
    while True:
        try:
            pregunta = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pregunta:
            break
        imprimir_resultados(recuperar(pregunta, indice, args.k, args.modo))


if __name__ == "__main__":
    main()
