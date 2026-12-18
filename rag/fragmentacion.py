"""Paso 2 — Fragmentación (chunking): partir cada página en trozos pequeños.

¿Por qué no vectorizar la página completa?
  - El modelo de embeddings solo lee 512 tokens; lo que sobra se descarta sin aviso.
  - Un vector de un texto largo "promedia" varios temas y se parece un poco a todo,
    así que la búsqueda pierde precisión.
  - Al LLM le pasamos solo los fragmentos relevantes: más cortos = menos ruido.

Usamos una ventana deslizante de palabras con solapamiento:

    palabras:  [------ fragmento 0 ------]
                                [------ fragmento 1 ------]
                                ^^^^^^ solapamiento ^^^^^^

Los fragmentos no cruzan de una página a otra, así cada uno tiene una sola página que citar.
"""
from dataclasses import dataclass

from . import config
from .ingesta import Pagina


@dataclass
class Fragmento:
    id: int
    texto: str
    pagina: int
    fuente: str


def _ventanas(palabras: list[str], tamano: int, solapamiento: int) -> list[list[str]]:
    if len(palabras) <= tamano:
        return [palabras]
    paso = tamano - solapamiento
    ventanas = []
    for inicio in range(0, len(palabras), paso):
        ventanas.append(palabras[inicio:inicio + tamano])
        if inicio + tamano >= len(palabras):
            break
    return ventanas


def fragmentar(
    paginas: list[Pagina],
    tamano: int = config.PALABRAS_POR_FRAGMENTO,
    solapamiento: int = config.PALABRAS_SOLAPAMIENTO,
) -> list[Fragmento]:
    if not 0 <= solapamiento < tamano:
        raise ValueError("El solapamiento debe ser >= 0 y menor que el tamaño del fragmento")

    fragmentos = []
    for pagina in paginas:
        for ventana in _ventanas(pagina.texto.split(), tamano, solapamiento):
            fragmentos.append(Fragmento(
                id=len(fragmentos),
                texto=" ".join(ventana),
                pagina=pagina.numero,
                fuente=pagina.fuente,
            ))
    return fragmentos
