"""RAG completo: pregunta -> recuperación (paso 5) -> generación (paso 6) -> respuesta con fuentes.

Uso:
    python -m rag.preguntar "¿Qué hago si la batería está baja?"
    python -m rag.preguntar "¿Qué es el modo E?" --ver-fragmentos --ver-prompt
    python -m rag.preguntar            (modo interactivo: carga los modelos una sola vez)

Opciones para entender qué pasa por dentro:
    --ver-fragmentos   muestra los fragmentos que recuperó la búsqueda
    --ver-prompt       muestra el prompt exacto que recibe el LLM
    --modo             hibrida (por defecto), vectorial o bm25, para comparar búsquedas
"""
import argparse

from . import config
from .almacen import IndiceVectorial
from .buscar import MODOS, imprimir_resultados, recuperar, resumen_fuentes
from .generacion import generar_respuesta, prompt_como_texto


def responder(
    pregunta: str, indice: IndiceVectorial, k: int, modo: str, ver_fragmentos: bool, ver_prompt: bool
) -> None:
    resultados = recuperar(pregunta, indice, k, modo)
    if not resultados:
        # Solo pasa en modo bm25 cuando la pregunta no comparte ninguna palabra con el manual.
        print("\nNo se encontró ningún fragmento relacionado; no se consulta al LLM.")
        return

    if ver_fragmentos:
        print("\n--- Fragmentos recuperados " + "-" * 50)
        imprimir_resultados(resultados)
    if ver_prompt:
        print("\n--- Prompt que recibe el LLM " + "-" * 48)
        print(prompt_como_texto(pregunta, resultados))

    print("\n--- Respuesta " + "-" * 63)
    respuesta = generar_respuesta(pregunta, resultados, en_vivo=True)

    velocidad = respuesta.tokens_generados / respuesta.segundos if respuesta.segundos else 0
    print(f"\nFuentes consultadas: {resumen_fuentes(resultados)}")
    print(
        f"[{respuesta.tokens_prompt} tokens de prompt, {respuesta.tokens_generados} generados, "
        f"{respuesta.segundos:.1f} s, {velocidad:.1f} tokens/s]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Responde preguntas sobre el manual con RAG.")
    parser.add_argument("pregunta", nargs="?", help="Pregunta (si se omite, entra en modo interactivo)")
    parser.add_argument("-k", type=int, default=config.TOP_K, help="Fragmentos que se pasan al LLM")
    parser.add_argument("--modo", choices=MODOS, default=config.MODO_BUSQUEDA, help="Tipo de búsqueda")
    parser.add_argument("--indice", default=config.DIR_INDICE, help="Carpeta del índice")
    parser.add_argument("--ver-fragmentos", action="store_true", help="Mostrar los fragmentos recuperados")
    parser.add_argument("--ver-prompt", action="store_true", help="Mostrar el prompt completo del LLM")
    args = parser.parse_args()

    try:
        indice = IndiceVectorial.cargar(args.indice)
    except FileNotFoundError as e:
        raise SystemExit(f"Error: {e}")
    print(f"Índice: {indice.meta['num_fragmentos']} fragmentos de {', '.join(indice.meta['fuentes'])}  |  búsqueda: {args.modo}")

    if args.pregunta:
        responder(args.pregunta, indice, args.k, args.modo, args.ver_fragmentos, args.ver_prompt)
        return

    print("Modo interactivo. Escribe una pregunta (Enter vacío para salir).")
    while True:
        try:
            pregunta = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pregunta:
            break
        responder(pregunta, indice, args.k, args.modo, args.ver_fragmentos, args.ver_prompt)


if __name__ == "__main__":
    main()
