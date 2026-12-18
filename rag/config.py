"""Parámetros del RAG en un solo lugar.

Si quieres experimentar (otro tamaño de fragmento, otro modelo, más resultados),
cambia los valores aquí y vuelve a ejecutar `python -m rag.indexar`.
"""
import os
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIR_INDICE = RAIZ_PROYECTO / "indice"

# Carpeta donde Hugging Face descarga los modelos (~1.5 GB entre los dos).
# Por defecto sería C:\Users\<usuario>\.cache, que suele tener poco espacio, así que
# se guardan dentro del proyecto (carpeta ignorada por git). Si ya tienes la variable
# de entorno HF_HOME definida en tu sistema, se respeta la tuya.
# Ojo: huggingface_hub lee HF_HOME UNA vez, al importarse. Por eso rag/__init__.py
# importa este archivo antes que cualquier otra cosa (gradio, sentence_transformers...).
DIR_MODELOS = RAIZ_PROYECTO / ".modelos"
os.environ.setdefault("HF_HOME", str(DIR_MODELOS))

# --- Paso 1: ingesta ---
# Una página con menos caracteres que esto se considera vacía o escaneada (solo imagen).
MIN_CARACTERES_PAGINA = 50

# --- Paso 2: fragmentación ---
# ~200 palabras en inglés son ~260-300 tokens: cabe de sobra en los 512 tokens
# que acepta el modelo de embeddings, y es lo bastante corto para tratar un solo tema.
PALABRAS_POR_FRAGMENTO = 200
# Palabras que se repiten entre un fragmento y el siguiente, para no cortar
# una instrucción a la mitad y perder su contexto.
PALABRAS_SOLAPAMIENTO = 40

# --- Paso 3: embeddings ---
# Modelo multilingüe: el manual está en inglés y las preguntas pueden ser en español.
# Pone "batería baja" y "low battery" cerca en el espacio vectorial, sin traducir nada.
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"
# Los modelos E5 se entrenaron con estos prefijos; usarlos mejora la búsqueda.
# Si cambias a un modelo que no los usa, déjalos como cadenas vacías "".
PREFIJO_PREGUNTA = "query: "
PREFIJO_FRAGMENTO = "passage: "

# --- Paso 5: recuperación ---
# Cuántos fragmentos se recuperan por pregunta.
TOP_K = 4
# Cómo se busca:
#   "hibrida"   vectores (significado) + BM25 (palabras exactas), fusionados con RRF
#   "vectorial" solo embeddings
#   "bm25"      solo palabras exactas (no cruza idiomas: pregunta con los términos del manual)
MODO_BUSQUEDA = "hibrida"
# Reciprocal Rank Fusion: cada lista aporta 1 / (RRF_K + posición). 60 es el valor
# estándar en la literatura; más alto = las primeras posiciones pesan relativamente menos.
RRF_K = 60
# Parámetros de BM25 (valores clásicos). k1: saturación de la frecuencia del término.
# b: cuánto se penaliza a los fragmentos largos (0 = nada, 1 = normalización completa).
BM25_K1 = 1.5
BM25_B = 0.75

# --- Paso 6: generación ---
# LLM local que redacta la respuesta. En una laptop con ~6 GB de RAM y sin GPU NVIDIA,
# el de 0.5B es el que cabe con holgura (~2 GB de RAM en float32).
# Con 12 GB de RAM o más: "Qwen/Qwen2.5-1.5B-Instruct" (~6 GB en float32) responde bastante mejor.
# Con GPU (p. ej. la T4 de Google Colab, 15 GB): "Qwen/Qwen2.5-1.5B-Instruct" (~3 GB en float16)
# o "Qwen/Qwen2.5-3B-Instruct" (~6 GB en float16). Ver Colab_RAG.ipynb.
MODELO_LLM = "Qwen/Qwen2.5-0.5B-Instruct"
# "auto": float16 si hay GPU NVIDIA (la mitad de memoria y mucho más rápido) y float32 en CPU,
# que es lo más rápido en CPUs sin soporte nativo de bfloat16 (la mayoría de laptops).
# También puedes forzar "float32", "float16" o "bfloat16".
TIPO_DATOS_LLM = "auto"
# Límite de tokens que el LLM puede generar en una respuesta.
MAX_TOKENS_RESPUESTA = 300
