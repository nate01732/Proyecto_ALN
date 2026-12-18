"""Paso 1 — Ingesta: convertir el PDF en una lista de páginas con texto limpio.

Guardamos el número de página de cada texto. Ese dato viaja con cada fragmento
hasta la respuesta final, y es lo que permite citar "ver página 12 del manual".
"""
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF (antes se importaba como `fitz`, como en Extracción.py)

from . import config


@dataclass
class Pagina:
    numero: int   # empieza en 1, igual que en el visor de PDF
    texto: str
    fuente: str   # nombre del archivo PDF


def limpiar_texto(texto: str) -> str:
    # Une palabras partidas con guion al final de línea: "lubri-\ncation" -> "lubrication"
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)
    # Colapsa espacios y tabuladores repetidos.
    texto = re.sub(r"[ \t]+", " ", texto)
    # Colapsa líneas vacías repetidas.
    texto = re.sub(r"\n\s*\n+", "\n\n", texto)
    return texto.strip()


def extraer_paginas(ruta_pdf: str | Path) -> list[Pagina]:
    ruta_pdf = Path(ruta_pdf)
    if not ruta_pdf.is_file():
        raise FileNotFoundError(f"No existe el PDF: {ruta_pdf}")

    try:
        documento = pymupdf.open(ruta_pdf)
    except pymupdf.FileDataError:
        raise ValueError(f"'{ruta_pdf.name}' no es un PDF válido o está dañado") from None

    paginas = []
    with documento:
        for numero, pagina in enumerate(documento, start=1):
            texto = limpiar_texto(pagina.get_text("text"))
            if len(texto) < config.MIN_CARACTERES_PAGINA:
                # Sin capa de texto: puede ser una página escaneada o solo un diagrama.
                # Para recuperarla habría que pasarle OCR (como hacía Extracción.py con EasyOCR).
                print(f"      [aviso] página {numero}: casi sin texto, se omite")
                continue
            paginas.append(Pagina(numero=numero, texto=texto, fuente=ruta_pdf.name))
    return paginas
