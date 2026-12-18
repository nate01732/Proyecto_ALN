"""Paso 6 — Generación: el LLM redacta la respuesta usando SOLO los fragmentos recuperados.

Esta es la "G" de RAG. El LLM no sabe nada del manual: todo lo que sabe del manual
es lo que le ponemos en el prompt. El prompt tiene tres partes:

    1. Instrucciones (mensaje "system"): responder en español aunque el manual esté en
       inglés, sacar los datos solo del contexto, traducir y explicar los términos
       técnicos, citar la página y admitir cuando la respuesta no está.
    2. Contexto: los k fragmentos recuperados, cada uno etiquetado con su página.
    3. La pregunta del usuario.

Después, la plantilla de chat del modelo convierte esos mensajes en el texto exacto,
con tokens especiales, que el modelo vio durante su entrenamiento. Puedes verlo con:
    python -m rag.preguntar "tu pregunta" --ver-prompt
"""
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from threading import Thread

from . import config
from .almacen import Resultado

# El manual está en inglés y las respuestas van en español. Los datos (pasos, valores,
# advertencias) solo pueden salir de los fragmentos; lo único que se permite aportar
# desde el conocimiento general del modelo es la traducción de términos técnicos.
INSTRUCCIONES = (
    "Eres un asistente que responde preguntas sobre un manual técnico de maquinaria. "
    "Responde siempre en español, aunque los fragmentos estén en inglés. "
    "Los datos, pasos, valores y advertencias deben salir únicamente de los fragmentos del manual. "
    "Si te preguntan qué significa un término del manual, tradúcelo al español y explica para qué sirve "
    "según cómo lo usan los fragmentos. "
    "Cuando menciones un término técnico, escribe la traducción y el término original entre paréntesis, "
    "por ejemplo: palanca de inclinación (tilt lever). "
    "Si la respuesta no está en los fragmentos, responde: "
    "\"No encontré esa información en el manual.\" "
    "Indica la página de donde sacas cada dato, por ejemplo (pág. 12). "
    "Responde de forma breve y directa."
)


@dataclass
class Respuesta:
    texto: str
    tokens_prompt: int     # cuántos tokens leyó el modelo (instrucciones + contexto + pregunta)
    tokens_generados: int  # cuántos tokens escribió
    segundos: float


def construir_mensajes(pregunta: str, resultados: list[Resultado]) -> list[dict]:
    contexto = "\n\n".join(
        f"[Fragmento {i} | {r.fragmento.fuente}, página {r.fragmento.pagina}]\n{r.fragmento.texto}"
        for i, r in enumerate(resultados, start=1)
    )
    return [
        {"role": "system", "content": INSTRUCCIONES},
        {"role": "user", "content": f"Fragmentos del manual:\n\n{contexto}\n\nPregunta: {pregunta}"},
    ]


@lru_cache(maxsize=1)
def cargar_llm(nombre: str):
    # Importaciones diferidas: torch y transformers tardan unos segundos en cargar.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    en_gpu = torch.cuda.is_available()  # GPU NVIDIA con PyTorch para CUDA; si no, CPU
    tipo = config.TIPO_DATOS_LLM
    if tipo == "auto":
        tipo = "float16" if en_gpu else "float32"
    print(f"Cargando LLM '{nombre}' en {'GPU' if en_gpu else 'CPU'} ({tipo}; la primera vez se descarga)...")
    tokenizador = AutoTokenizer.from_pretrained(nombre)
    modelo = AutoModelForCausalLM.from_pretrained(nombre, dtype=getattr(torch, tipo))
    if en_gpu:
        modelo = modelo.to("cuda")
    modelo.eval()  # modo inferencia: desactiva dropout
    return tokenizador, modelo


def liberar_llm() -> None:
    """Saca de memoria el LLM cargado (útil para comparar modelos sin llenar la GPU)."""
    import gc

    import torch

    cargar_llm.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prompt_como_texto(pregunta: str, resultados: list[Resultado], modelo: str | None = None) -> str:
    """El prompt exactamente como lo ve el LLM, con los tokens especiales de su plantilla de chat."""
    # El modelo se lee de config en cada llamada (no al importar), para poder cambiarlo en un notebook.
    tokenizador, _ = cargar_llm(modelo or config.MODELO_LLM)
    return tokenizador.apply_chat_template(
        construir_mensajes(pregunta, resultados), add_generation_prompt=True, tokenize=False
    )


def _parametros_generacion() -> dict:
    return dict(
        max_new_tokens=config.MAX_TOKENS_RESPUESTA,
        # Decodificación voraz (greedy): siempre el token más probable. Respuestas
        # deterministas y pegadas al contexto, que es lo que queremos en un RAG.
        # Se anulan los parámetros de muestreo que trae el modelo por defecto.
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )


def _tokenizar_prompt(tokenizador, llm, pregunta: str, resultados: list[Resultado]):
    # Plantilla de chat -> tokens. add_generation_prompt=True agrega el inicio del turno
    # del asistente, para que el modelo "sepa" que ahora le toca responder.
    return tokenizador.apply_chat_template(
        construir_mensajes(pregunta, resultados),
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(llm.device)


def generar_respuesta(
    pregunta: str,
    resultados: list[Resultado],
    modelo: str | None = None,
    en_vivo: bool = True,
) -> Respuesta:
    """Genera la respuesta completa. Con en_vivo=True la va imprimiendo en la terminal."""
    import torch
    from transformers import TextStreamer

    tokenizador, llm = cargar_llm(modelo or config.MODELO_LLM)
    entradas = _tokenizar_prompt(tokenizador, llm, pregunta, resultados)
    tokens_prompt = entradas["input_ids"].shape[1]

    # En CPU la respuesta tarda; el streamer va imprimiendo los tokens conforme salen.
    streamer = TextStreamer(tokenizador, skip_prompt=True, skip_special_tokens=True) if en_vivo else None

    inicio = time.perf_counter()
    with torch.inference_mode():  # sin cálculo de gradientes: menos memoria, más rápido
        salida = llm.generate(**entradas, **_parametros_generacion(), streamer=streamer)
    segundos = time.perf_counter() - inicio

    # generate() devuelve prompt + respuesta; nos quedamos solo con los tokens nuevos.
    tokens_nuevos = salida[0, tokens_prompt:]
    texto = tokenizador.decode(tokens_nuevos, skip_special_tokens=True).strip()
    return Respuesta(texto, tokens_prompt, len(tokens_nuevos), segundos)


def generar_en_vivo(
    pregunta: str,
    resultados: list[Resultado],
    modelo: str | None = None,
) -> Iterator[str]:
    """Versión para la interfaz: va entregando el texto acumulado conforme se genera.

    generate() bloquea hasta terminar, así que corre en un hilo aparte y escribe los
    tokens en un TextIteratorStreamer, del que este generador los va leyendo.
    """
    import torch
    from transformers import TextIteratorStreamer

    tokenizador, llm = cargar_llm(modelo or config.MODELO_LLM)
    entradas = _tokenizar_prompt(tokenizador, llm, pregunta, resultados)
    streamer = TextIteratorStreamer(tokenizador, skip_prompt=True, skip_special_tokens=True)
    error: list[BaseException] = []

    def _generar():
        try:
            with torch.inference_mode():
                llm.generate(**entradas, **_parametros_generacion(), streamer=streamer)
        except BaseException as e:  # sin esto, un error dejaría a la interfaz esperando para siempre
            error.append(e)
            streamer.end()

    hilo = Thread(target=_generar, daemon=True)
    hilo.start()
    texto = ""
    for pedazo in streamer:
        texto += pedazo
        yield texto
    hilo.join()
    if error:
        raise error[0]
