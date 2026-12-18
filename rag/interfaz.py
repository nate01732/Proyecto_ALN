"""Interfaz web del RAG (Gradio): cargar manuales en PDF y hacerles preguntas.

Uso:
    python -m rag.interfaz

Se abre en el navegador en http://127.0.0.1:7860. Solo es accesible desde tu
computadora (no se publica en internet).

Pestañas:
    Preguntar         chat con la respuesta en vivo, fragmentos recuperados y prompt del LLM
    Cargar manuales   subir uno o varios PDF y construir el índice (pasos 1 a 4)
"""
import os
from threading import Thread

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no enviar estadísticas de uso

import gradio as gr  # noqa: E402

from . import config  # noqa: E402
from .almacen import IndiceVectorial, Resultado  # noqa: E402
from .buscar import recuperar, resumen_fuentes  # noqa: E402
from .generacion import generar_en_vivo, prompt_como_texto  # noqa: E402
from .indexar import indexar  # noqa: E402
from .modelos import descargar, esta_descargado  # noqa: E402

# Es una app local de un solo usuario, así que el índice cargado vive en el módulo.
_estado: dict[str, IndiceVectorial | None] = {"indice": None}

# Una sola tarea pesada a la vez (indexar o generar): con poca RAM, dos en paralelo no caben.
_GRUPO_MODELOS = dict(concurrency_id="modelos", concurrency_limit=1)


class _Tarea:
    """Ejecuta funcion(*args, al_avanzar=...) en otro hilo y deja leer su avance.

    gr.Progress y los yield solo llegan al navegador desde el hilo del evento de
    Gradio, pero la descarga de modelos avisa desde hilos internos de huggingface_hub.
    Por eso el trabajo solo anota su último avance y el evento lo va leyendo.
    """

    def __init__(self, funcion, *args):
        self.avance = None  # lo último que pasó a al_avanzar (una tupla)
        self.resultado = None
        self._error = None
        self._hilo = Thread(target=self._correr, args=(funcion, args), daemon=True)
        self._hilo.start()

    def _correr(self, funcion, args):
        try:
            self.resultado = funcion(*args, al_avanzar=self._anotar)
        except BaseException as e:
            self._error = e

    def _anotar(self, *avance):
        self.avance = avance

    def esperar(self, cada: float = 0.3):
        """Generador: entrega el avance cada `cada` segundos hasta que el trabajo termina."""
        while self._hilo.is_alive():
            if self.avance is not None:
                yield self.avance
            self._hilo.join(cada)
        if self._error is not None:
            raise self._error


def _barra(fraccion: float, ancho: int = 24) -> str:
    llenos = round(max(0.0, min(fraccion, 1.0)) * ancho)
    return "█" * llenos + "░" * (ancho - llenos)


def _descargar_si_falta(repo: str, que: str):
    """Generador: descarga `repo` si aún no está, entregando el texto de avance para el chat."""
    if esta_descargado(repo):
        return
    aviso = f"Descargando {que} (solo la primera vez; queda guardado en la carpeta .modelos)"
    yield f"_{aviso}..._"
    for hechos, total in _Tarea(descargar, repo).esperar():
        if total:
            yield f"_{aviso}_\n\n`{_barra(hechos / total)}` {hechos / total:.0%} · {hechos / 1e6:,.0f} de {total / 1e6:,.0f} MB"

OPCIONES_BUSQUEDA = [
    ("Híbrida (significado + palabras exactas)", "hibrida"),
    ("Vectorial (solo significado)", "vectorial"),
    ("BM25 (solo palabras exactas)", "bm25"),
]


def cargar_indice_existente() -> None:
    try:
        _estado["indice"] = IndiceVectorial.cargar(config.DIR_INDICE)
    except FileNotFoundError:
        _estado["indice"] = None


def descripcion_indice() -> str:
    indice = _estado["indice"]
    if indice is None:
        return "**Índice:** vacío. Sube un manual en la pestaña *Cargar manuales*."
    m = indice.meta
    paginas = f"{m['num_paginas']} páginas, " if "num_paginas" in m else ""
    return f"**Índice:** {', '.join(m['fuentes'])} ({paginas}{m['num_fragmentos']} fragmentos)"


def formatear_fragmentos(resultados: list[Resultado]) -> str:
    if not resultados:
        return "_No se recuperó ningún fragmento._"
    bloques = []
    for i, r in enumerate(resultados, start=1):
        f = r.fragmento
        coseno = f"{r.similitud:.3f}" if r.similitud is not None else "–"
        bloques.append(
            f"**#{i} · {f.fuente}, pág. {f.pagina}** · puntaje {r.puntaje:.4f} · "
            f"coseno {coseno} · bm25 {r.bm25:.2f}\n\n> {f.texto}"
        )
    return "\n\n".join(bloques)


def indexar_pdfs(archivos, progreso=gr.Progress()):
    """Pasos 1 a 4 con los PDF subidos. Reemplaza el índice actual."""
    if not archivos:
        return "Sube al menos un PDF.", descripcion_indice()
    rutas = [a if isinstance(a, str) else a.name for a in archivos]
    progreso(0, desc="Paso 1/4 · leyendo el PDF")
    tarea = _Tarea(indexar, rutas, config.DIR_INDICE)
    try:
        for fraccion, texto in tarea.esperar():
            progreso(fraccion, desc=texto)
        _estado["indice"] = tarea.resultado
    except Exception as e:  # PDF dañado, sin texto, sin internet, etc.: se muestra en la interfaz
        return f"**No se pudo indexar:** {e}", descripcion_indice()
    m = _estado["indice"].meta
    return (
        f"Listo: {m['num_paginas']} páginas con texto y {m['num_fragmentos']} fragmentos "
        f"de {', '.join(m['fuentes'])}. Ya puedes preguntar en la pestaña *Preguntar*.",
        descripcion_indice(),
    )


def responder(pregunta: str, historial: list, modo: str, k: float):
    """Pasos 5 y 6. Es un generador: cada yield actualiza la interfaz (respuesta en vivo)."""
    pregunta = (pregunta or "").strip()
    historial = list(historial or [])
    if not pregunta:
        yield historial, "", gr.update(), gr.update()
        return

    previos = historial + [{"role": "user", "content": pregunta}]

    def con_respuesta(contenido: str) -> list:
        return previos + [{"role": "assistant", "content": contenido}]

    yield con_respuesta("_Buscando en el manual..._"), "", "", ""

    indice = _estado["indice"]
    if indice is None:
        yield con_respuesta("Primero carga un manual en la pestaña **Cargar manuales**."), "", "", ""
        return

    if modo != "bm25":  # BM25 no usa el modelo de embeddings
        for avance in _descargar_si_falta(indice.meta["modelo"], "el modelo de embeddings (~0.5 GB)"):
            yield con_respuesta(avance), "", "", ""
    resultados = recuperar(pregunta, indice, int(k), modo)
    fragmentos = formatear_fragmentos(resultados)
    if not resultados:
        aviso = "No encontré fragmentos relacionados. En modo BM25 la pregunta debe usar palabras del manual."
        yield con_respuesta(aviso), "", fragmentos, ""
        return

    for avance in _descargar_si_falta(config.MODELO_LLM, f"el modelo de lenguaje {config.MODELO_LLM}"):
        yield con_respuesta(avance), "", fragmentos, ""
    yield con_respuesta("_Generando respuesta... (la primera vez se carga el modelo)_"), "", fragmentos, ""
    prompt = prompt_como_texto(pregunta, resultados)

    texto = ""
    for texto in generar_en_vivo(pregunta, resultados):
        yield con_respuesta(texto), "", fragmentos, prompt

    final = f"{texto.strip()}\n\n*Fuentes: {resumen_fuentes(resultados)}*"
    yield con_respuesta(final), "", fragmentos, prompt


def crear_interfaz() -> gr.Blocks:
    with gr.Blocks(title="RAG de manuales") as demo:
        gr.Markdown(
            "# Consulta de manuales con RAG\n"
            "Pregunta en español aunque el manual esté en inglés. Para términos, siglas o "
            "códigos, escríbelos como aparecen en el manual (*tilt lever*, *SPE*, *E-07*)."
        )

        with gr.Tab("Preguntar"):
            estado_md = gr.Markdown(descripcion_indice())
            with gr.Row():
                with gr.Column(scale=3):
                    chat = gr.Chatbot(label="Conversación", height=430)
                    with gr.Row():
                        caja = gr.Textbox(
                            placeholder="Ej.: ¿Qué hago si la batería está baja?  ·  ¿Qué significa tilt lever?",
                            show_label=False,
                            scale=5,
                        )
                        boton = gr.Button("Preguntar", variant="primary", scale=1)
                with gr.Column(scale=1):
                    modo = gr.Radio(OPCIONES_BUSQUEDA, value=config.MODO_BUSQUEDA, label="Tipo de búsqueda")
                    k = gr.Slider(1, 8, value=config.TOP_K, step=1, label="Fragmentos que lee el LLM (k)")
                    limpiar = gr.Button("Limpiar conversación")
                    gr.Markdown("_Cada pregunta se responde por separado: el modelo no recuerda las anteriores._")
            with gr.Accordion("Fragmentos recuperados (paso 5)", open=False):
                fragmentos_md = gr.Markdown()
            with gr.Accordion("Prompt que recibe el LLM (paso 6)", open=False):
                prompt_txt = gr.Textbox(show_label=False, lines=14, max_lines=40, interactive=False)

        with gr.Tab("Cargar manuales"):
            gr.Markdown(
                "Sube uno o varios PDF y pulsa **Construir índice**. El nuevo índice **reemplaza** "
                "al actual. Los PDF deben tener texto seleccionable (no escaneados). La primera vez "
                "se descarga el modelo de embeddings (~0.5 GB); con internet lento puedes bajarlo "
                "antes desde la terminal con `python -m rag.modelos`."
            )
            archivos = gr.File(label="Manuales en PDF", file_count="multiple", file_types=[".pdf"])
            boton_indexar = gr.Button("Construir índice", variant="primary")
            # Con altura mínima: la barra de avance se dibuja encima de este cuadro y,
            # si está vacío y sin altura, no se ve.
            resultado_md = gr.Markdown("_El avance aparecerá aquí._", min_height=110, container=True)

        entradas, salidas = [caja, chat, modo, k], [chat, caja, fragmentos_md, prompt_txt]
        caja.submit(responder, entradas, salidas, **_GRUPO_MODELOS)
        boton.click(responder, entradas, salidas, **_GRUPO_MODELOS)
        limpiar.click(lambda: ([], "", ""), None, [chat, fragmentos_md, prompt_txt])
        boton_indexar.click(indexar_pdfs, [archivos], [resultado_md, estado_md], **_GRUPO_MODELOS)
    return demo


def main() -> None:
    cargar_indice_existente()
    # share=False explícito: en Colab y otros notebooks en la nube Gradio activa share=True
    # por su cuenta, lo que publica la interfaz en un enlace *.gradio.live. En Colab, con
    # share=False se muestra dentro del notebook, a través del proxy privado de tu sesión.
    crear_interfaz().launch(inbrowser=True, share=False)


if __name__ == "__main__":
    main()
