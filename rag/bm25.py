"""BM25: búsqueda léxica (por palabras exactas), el complemento de la búsqueda por vectores.

Los embeddings buscan por SIGNIFICADO: entienden que "batería baja" ~ "low battery",
pero con un término aislado, una sigla o un código ("SPE", "E-07", "KM-3175") pueden
traer un fragmento que "habla de algo parecido" en vez del que contiene ese código.
BM25 busca por COINCIDENCIA EXACTA de palabras y es justo lo contrario: no entiende
sinónimos ni otros idiomas, pero no falla con códigos.

Fórmula (Okapi BM25). Para una consulta Q y un fragmento D:

    puntaje(D, Q) = Σ_{t ∈ Q}  IDF(t) · tf(t,D) · (k1 + 1) / (tf(t,D) + k1 · (1 - b + b · |D| / promedio))

    tf(t,D)  veces que aparece el término t en el fragmento D
    IDF(t)   = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1): términos raros pesan más
             (N = número de fragmentos, df(t) = fragmentos que contienen t)
    k1       satura tf: que una palabra aparezca 10 veces no vale 10 veces más que 1 vez
    b        normaliza por longitud: un fragmento largo no gana solo por tener más palabras
"""
import math
import re
import unicodedata
from collections import Counter

import numpy as np

from . import config

# Palabras vacías (sin acentos, porque el texto se normaliza antes). Las preguntas pueden
# venir en español o inglés; el manual está en inglés.
PALABRAS_VACIAS = set("""
a an the and or of to in on at for with by from is are was were be been being it its this that
these those as if then than so such any all into out about your you he she they we i me my our
their has have had do does did can could will would should must may might what which who whom how
when where why there here not no
el la los las un una unos unas de del al en y e o u que es son se por para con sin como cual
cuales cuando donde quien mi me lo le les su sus este esta esto estos estas ese esa eso hay si
pero mas muy ya tiene tienen hace hacer debo debe puedo puede
""".split())

# Una "palabra" es una secuencia de letras/dígitos, que puede incluir - . / internos.
# Así "KM-3175", "1-5tJ", "3.5" o "km/h" se conservan como un solo token.
_PATRON_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")


def _quitar_acentos(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in descompuesto if not unicodedata.combining(c))


def tokenizar(texto: str) -> list[str]:
    """Minúsculas, sin acentos, sin palabras vacías. Los códigos compuestos se indexan
    completos y también por partes: "KM-3175" -> ["km-3175", "km", "3175"], para que
    coincida tanto si el usuario escribe "KM-3175" como "3175"."""
    tokens = []
    for token in _PATRON_TOKEN.findall(_quitar_acentos(texto.lower())):
        if token in PALABRAS_VACIAS:
            continue
        tokens.append(token)
        if re.search(r"[-./]", token):
            tokens.extend(p for p in re.split(r"[-./]", token) if p and p not in PALABRAS_VACIAS)
    return tokens


class BM25:
    def __init__(self, textos: list[str], k1: float = config.BM25_K1, b: float = config.BM25_B):
        self.k1, self.b = k1, b
        # Frecuencia de cada término en cada fragmento
        self.frecuencias = [Counter(tokenizar(t)) for t in textos]
        self.longitudes = np.array([sum(f.values()) for f in self.frecuencias], dtype=np.float32)
        promedio = float(self.longitudes.mean()) if len(textos) else 1.0
        # Parte del denominador que solo depende del fragmento: se calcula una vez
        self._normalizacion = k1 * (1 - b + b * self.longitudes / max(promedio, 1e-9))

        n = len(textos)
        df = Counter()
        for f in self.frecuencias:
            df.update(f.keys())
        self.idf = {t: math.log((n - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    def puntajes(self, consulta: str) -> np.ndarray:
        """Puntaje BM25 de la consulta contra cada fragmento (0 = ninguna palabra en común)."""
        resultado = np.zeros(len(self.frecuencias), dtype=np.float32)
        for termino in set(tokenizar(consulta)):
            idf = self.idf.get(termino)
            if idf is None:  # el término no aparece en ningún fragmento
                continue
            tf = np.array([f[termino] for f in self.frecuencias], dtype=np.float32)
            resultado += idf * tf * (self.k1 + 1) / (tf + self._normalizacion)
        return resultado
