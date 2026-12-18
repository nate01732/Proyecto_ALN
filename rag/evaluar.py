"""Paso 7 — Evaluación: medir si el RAG encuentra las páginas correctas y si responde bien.

Se usa una lista de preguntas de prueba, cada una con la página del manual donde está
la respuesta (evaluacion/preguntas_isp1004.json). Se mide en dos niveles:

  Búsqueda (paso 5, sin LLM, tarda segundos)
    hit@k   fracción de preguntas con al menos un fragmento de la página correcta entre
            los k primeros. Si aquí falla, el LLM no tiene de dónde sacar la respuesta.
    MRR     promedio de 1 / posición del primer fragmento correcto (1.0 = siempre el primero).

  Generación (paso 6, con el LLM, tarda minutos)
    dato_clave  fracción de los datos esperados (años, cifras, nombres) que aparecen en la respuesta
    cita_ok     si la respuesta cita alguna de las páginas correctas, p. ej. "(pág. 12)"
    cortada     si llegó al límite MAX_TOKENS_RESPUESTA y quedó a medias
    tokens/s    velocidad de generación

Son medidas automáticas y aproximadas: sirven para comparar configuraciones (modo de
búsqueda, k, modelo), pero las respuestas hay que leerlas para juzgar si son correctas.

Uso:
    python -m rag.evaluar                         # solo búsqueda, compara los 3 modos
    python -m rag.evaluar --generar               # además genera y califica las respuestas
    python -m rag.evaluar --generar --modelo Qwen/Qwen2.5-1.5B-Instruct
    python -m rag.evaluar --preguntas mis_preguntas.json
"""
import argparse
import json
import re
import textwrap
import unicodedata
from pathlib import Path

from . import config
from .almacen import IndiceVectorial, Resultado
from .buscar import MODOS, recuperar
from .generacion import Respuesta, generar_respuesta

PREGUNTAS_POR_DEFECTO = config.RAIZ_PROYECTO / "evaluacion" / "preguntas_isp1004.json"


def cargar_preguntas(ruta: str | Path = PREGUNTAS_POR_DEFECTO) -> dict:
    """Lee el archivo de preguntas: {"manual": "...pdf", "preguntas": [{"pregunta", "paginas", "clave"}]}."""
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def _es_relevante(resultado: Resultado, pregunta: dict, manual: str | None) -> bool:
    f = resultado.fragmento
    return f.pagina in pregunta["paginas"] and (manual is None or f.fuente == manual)


def evaluar_busqueda(
    preguntas: list[dict],
    indice: IndiceVectorial,
    modos: tuple[str, ...] = MODOS,
    k: int = config.TOP_K,
    manual: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Devuelve (resumen por modo, detalle por pregunta y modo).

    Las preguntas sin página esperada (las que el manual no responde) no cuentan aquí.
    """
    con_pagina = [p for p in preguntas if p["paginas"]]
    cortes = sorted({n for n in (1, 3, k) if n <= k})
    resumen, detalle = [], []
    for modo in modos:
        posiciones = []
        for p in con_pagina:
            resultados = recuperar(p["pregunta"], indice, k, modo)
            posicion = next(
                (i for i, r in enumerate(resultados, start=1) if _es_relevante(r, p, manual)), None
            )
            posiciones.append(posicion)
            detalle.append({
                "modo": modo,
                "pregunta": p["pregunta"],
                "esperadas": p["paginas"],
                "recuperadas": [r.fragmento.pagina for r in resultados],
                "posicion": posicion,
            })
        fila = {"modo": modo, "preguntas": len(con_pagina)}
        for n in cortes:
            fila[f"hit@{n}"] = sum(1 for pos in posiciones if pos and pos <= n) / len(con_pagina)
        fila["MRR"] = sum(1 / pos for pos in posiciones if pos) / len(con_pagina)
        resumen.append(fila)
    return resumen, detalle


def _sin_acentos(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")


def paginas_citadas(texto: str) -> set[int]:
    """Números de página que cita la respuesta: "(pág. 12)", "(págs. 2 y 4)", "página 7"..."""
    citadas = set()
    for m in re.finditer(r"p[aá]g(?:ina)?s?\.?\s*((?:\d+\s*(?:,|y|-|–)?\s*)+)", texto, re.IGNORECASE):
        citadas.update(int(n) for n in re.findall(r"\d+", m.group(1)))
    return citadas


def calificar(texto: str, pregunta: dict) -> dict:
    """Medidas automáticas de una respuesta: datos clave encontrados y páginas citadas."""
    clave = pregunta.get("clave") or []
    normal = _sin_acentos(texto)
    encontrados = sum(any(_sin_acentos(alt) in normal for alt in grupo) for grupo in clave)
    citadas = paginas_citadas(texto)
    return {
        "dato_clave": encontrados / len(clave) if clave else None,
        "cita_ok": bool(citadas & set(pregunta["paginas"])) if pregunta["paginas"] else None,
        "citadas": sorted(citadas),
    }


def evaluar_generacion(
    preguntas: list[dict],
    indice: IndiceVectorial,
    modelo: str | None = None,
    modo: str = config.MODO_BUSQUEDA,
    k: int = config.TOP_K,
    al_terminar_pregunta=None,
) -> list[dict]:
    """Responde cada pregunta con el RAG completo y la califica. Una fila por pregunta."""
    modelo = modelo or config.MODELO_LLM
    filas = []
    for p in preguntas:
        resultados = recuperar(p["pregunta"], indice, k, modo)
        if resultados:
            r = generar_respuesta(p["pregunta"], resultados, modelo=modelo, en_vivo=False)
        else:  # solo en modo bm25: igual que la interfaz, sin fragmentos no se consulta al LLM
            r = Respuesta("(sin fragmentos recuperados: no se consultó al LLM)", 0, 0, 0.0)
        fila = {
            "modelo": modelo,
            "pregunta": p["pregunta"],
            "respuesta": r.texto,
            "esperadas": p["paginas"],
            "recuperadas": [x.fragmento.pagina for x in resultados],
            **calificar(r.texto, p),
            "cortada": r.tokens_generados >= config.MAX_TOKENS_RESPUESTA,
            "tokens": r.tokens_generados,
            "segundos": round(r.segundos, 1),
            "tokens_s": round(r.tokens_generados / r.segundos, 1) if r.segundos else 0.0,
        }
        filas.append(fila)
        if al_terminar_pregunta:
            al_terminar_pregunta(fila)
    return filas


def resumen_generacion(filas: list[dict]) -> list[dict]:
    """Promedios por modelo."""
    def promedio(valores):
        valores = [float(v) for v in valores if v is not None]
        return round(sum(valores) / len(valores), 2) if valores else None

    resumen = []
    for modelo in dict.fromkeys(f["modelo"] for f in filas):
        de_este = [f for f in filas if f["modelo"] == modelo]
        resumen.append({
            "modelo": modelo,
            "dato_clave": promedio(f["dato_clave"] for f in de_este),
            "cita_ok": promedio(f["cita_ok"] for f in de_este),
            "cortadas": sum(f["cortada"] for f in de_este),
            "segundos": promedio(f["segundos"] for f in de_este),
            "tokens_s": promedio(f["tokens_s"] for f in de_este),
        })
    return resumen


def _tabla(filas: list[dict]) -> str:
    """Tabla de texto simple (sin depender de pandas)."""
    if not filas:
        return "(vacía)"
    columnas = list(filas[0])
    celdas = [[f"{v:.2f}" if isinstance(v, float) else str(v) for v in (f[c] for c in columnas)] for f in filas]
    anchos = [max(len(c), *(len(fila[i]) for fila in celdas)) for i, c in enumerate(columnas)]
    lineas = ["  ".join(c.ljust(a) for c, a in zip(columnas, anchos))]
    lineas.append("  ".join("-" * a for a in anchos))
    lineas += ["  ".join(v.ljust(a) for v, a in zip(fila, anchos)) for fila in celdas]
    return "\n".join(lineas)


def _imprimir_respuesta(fila: dict) -> None:
    print(f"\n> {fila['pregunta']}")
    print(textwrap.fill(fila["respuesta"], width=100, initial_indent="  ", subsequent_indent="  "))
    print(
        f"  [esperadas: {fila['esperadas']}  recuperadas: {fila['recuperadas']}  citadas: {fila['citadas']}  "
        f"dato_clave: {fila['dato_clave']}  cita_ok: {fila['cita_ok']}  cortada: {fila['cortada']}  "
        f"{fila['tokens']} tokens en {fila['segundos']} s]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa la búsqueda (y opcionalmente las respuestas) del RAG.")
    parser.add_argument("--preguntas", default=PREGUNTAS_POR_DEFECTO, help="Archivo JSON de preguntas de prueba")
    parser.add_argument("--indice", default=config.DIR_INDICE, help="Carpeta del índice")
    parser.add_argument("-k", type=int, default=config.TOP_K, help="Fragmentos recuperados por pregunta")
    parser.add_argument("--generar", action="store_true", help="También generar y calificar respuestas (lento en CPU)")
    parser.add_argument("--modelo", default=None, help=f"LLM para --generar (por defecto {config.MODELO_LLM})")
    parser.add_argument("--modo", choices=MODOS, default=config.MODO_BUSQUEDA, help="Búsqueda para --generar")
    args = parser.parse_args()

    try:
        indice = IndiceVectorial.cargar(args.indice)
    except FileNotFoundError as e:
        raise SystemExit(f"Error: {e}")
    datos = cargar_preguntas(args.preguntas)
    manual, preguntas = datos.get("manual"), datos["preguntas"]
    if manual and manual not in indice.meta["fuentes"]:
        raise SystemExit(
            f"Las preguntas son del manual {manual!r}, pero el índice tiene {indice.meta['fuentes']}. "
            f"Indexa ese manual o usa --preguntas con preguntas de tu manual."
        )

    print(f"Búsqueda: {len([p for p in preguntas if p['paginas']])} preguntas, k={args.k}\n")
    resumen, detalle = evaluar_busqueda(preguntas, indice, k=args.k, manual=manual)
    print(_tabla(resumen))
    fallos = [d for d in detalle if d["posicion"] is None]
    if fallos:
        print("\nPreguntas donde la página correcta no salió entre los k primeros:")
        for d in fallos:
            print(f"  [{d['modo']}] {d['pregunta']}  (esperadas {d['esperadas']}, recuperadas {d['recuperadas']})")

    if args.generar:
        print(f"\nGeneración con {args.modelo or config.MODELO_LLM} (búsqueda {args.modo}):")
        filas = evaluar_generacion(
            preguntas, indice, args.modelo, args.modo, args.k, al_terminar_pregunta=_imprimir_respuesta
        )
        print("\n" + _tabla(resumen_generacion(filas)))


if __name__ == "__main__":
    main()
