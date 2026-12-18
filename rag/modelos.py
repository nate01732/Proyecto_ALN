"""Descarga de los modelos de Hugging Face a la carpeta .modelos/ (solo la primera vez).

La interfaz y los comandos descargan solos lo que falte, pero puedes hacerlo antes,
con el avance en la terminal (útil si tu internet es lento):

    python -m rag.modelos
"""
from collections.abc import Callable

from huggingface_hub import HfApi, constants, snapshot_download, try_to_load_from_cache
from huggingface_hub.utils import filter_repo_objects
from huggingface_hub.utils import tqdm as BarraHF

from . import config

# Los repositorios traen el mismo modelo en varios formatos (ONNX, OpenVINO,
# pytorch_model.bin...) y aquí solo se usa safetensors. Para multilingual-e5-small
# esto baja la descarga de ~2.7 GB a ~0.5 GB.
IGNORAR = [
    "*.bin", "*.onnx", "*.onnx_data", "*.h5", "*.msgpack", "*.ot", "*.gguf",
    "onnx/*", "openvino/*", ".eval_results/*",
]

# Recibe (bytes descargados, bytes totales). Se llama desde hilos internos de
# huggingface_hub: quien la reciba solo debe guardar los números, no tocar la interfaz.
AlAvanzar = Callable[[int, int], None]


def esta_descargado(repo: str) -> bool:
    """True si los pesos del modelo ya están en la caché local. No usa internet."""
    return any(
        isinstance(try_to_load_from_cache(repo, archivo), str)
        for archivo in ("model.safetensors", "model.safetensors.index.json")
    )


def tamano_descarga(repo: str) -> int:
    """Bytes que ocupan los archivos que se descargan del repositorio (consulta a internet)."""
    info = HfApi().model_info(repo, files_metadata=True)
    archivos = filter_repo_objects(info.siblings, ignore_patterns=IGNORAR, key=lambda s: s.rfilename)
    return sum(s.size or 0 for s in archivos)


def _clase_barra(al_avanzar: AlAvanzar, total: int) -> type[BarraHF]:
    """Barra de progreso de huggingface_hub que además avisa cuántos bytes lleva.

    La descarga crea dos barras en bytes: lo recibido por red y lo escrito en disco.
    Se reporta la más avanzada sobre `total` (el tamaño de todos los archivos).
    """
    barras = []

    class Barra(BarraHF):
        def __init__(self, *args, **kwargs):
            # Se cuenta aparte: si la barra está desactivada (sin terminal), tqdm no avanza `n`.
            self._en_bytes = kwargs.get("unit") == "B"
            self._hechos = kwargs.get("initial") or 0
            super().__init__(*args, **kwargs)
            if self._en_bytes:
                barras.append(self)

        def update(self, n=1):
            if self._en_bytes and n:
                self._hechos += n
                hechos = max(b._hechos for b in barras)
                # Sin `total` conocido se usa el de las barras, que crece al registrarse cada archivo.
                tope = total or max((b.total or 0) for b in barras)
                al_avanzar(min(hechos, tope) if tope else hechos, tope)
            return super().update(n)

    return Barra


def descargar(repo: str, al_avanzar: AlAvanzar | None = None) -> str:
    """Descarga el modelo (solo los archivos que faltan) y devuelve su carpeta local."""
    clase_barra = None
    if al_avanzar:
        try:
            total = tamano_descarga(repo)
        except Exception:  # sin internet, etc.: snapshot_download dará el error claro
            total = 0
        clase_barra = _clase_barra(al_avanzar, total)
    carpeta = snapshot_download(repo, ignore_patterns=IGNORAR, tqdm_class=clase_barra)
    # Sin internet, snapshot_download devuelve la carpeta aunque solo tenga parte de los archivos.
    if not esta_descargado(repo):
        raise RuntimeError(
            f"La descarga de {repo} quedó incompleta (faltan los pesos model.safetensors). "
            "Revisa tu conexión a internet y vuelve a intentarlo."
        )
    return carpeta


def main() -> None:
    print(f"Carpeta de modelos: {constants.HF_HUB_CACHE}")
    for repo in (config.MODELO_EMBEDDINGS, config.MODELO_LLM):
        if esta_descargado(repo):
            print(f"- {repo}: ya está descargado")
            continue
        try:
            tamano = f" ({tamano_descarga(repo) / 1e6:,.0f} MB)"
        except Exception:
            tamano = ""
        print(f"- {repo}: descargando{tamano}...")
        try:
            print(f"  listo en {descargar(repo)}")
        except Exception as e:  # sin internet, repositorio inexistente, disco lleno...
            raise SystemExit(f"Error al descargar {repo}: {e}") from None


if __name__ == "__main__":
    main()
