"""
Constructor del cuaderno de Google Colab y local para la reunion del 14 de octubre de 2026:
notebooks/05_ajuste_e_hibridos/experimento_colab_reunion_2026_10_14.ipynb

Implementa el protocolo acordado en el plan (plan_colab_reunion_2026-10-14.md):
- Bloque A: Modelos clasicos (TF-IDF + RL, SVM, NB), busqueda de hiperparametros,
  regla 1-EE contra sobreajuste, curvas de aprendizaje.
- Bloque B: Transformers (all-MiniLM-L6-v2), medicion de tokens, busqueda en dos etapas,
  parada temprana anti-fuga en split interno, confirmacion, transferencia a L12 y DistilBERT,
  importancia de hiperparametros.
- Bloque C: Hibridos transformer + espectral (H1: Fusion SVD, H2: Fourier FNet,
  H3: GFNet aprendible, H4: Fusion Grafo SVD), mascara de padding rigurosa, entrenamiento e2e.
- Estadistica: Wilcoxon de rangos con signo, correccion de Holm por bloque,
  t corregida de Nadeau y Bengio.
- Salidas: CSVs utf-8-sig, Excel multi-hoja, manifiesto JSON, figuras 300 DPI con paleta sobria.
"""

import ast
import os
from pathlib import Path
import nbformat as nbf


def crear_cuaderno():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    }

    celdas = []

    # =========================================================================
    # Celda 0: Markdown - Introduccion y Contrato Experimental
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""# Proyecto de Tesis — Maestria en Ciencia e Ingenieria de Datos (FIC-UAT)
## Experimento Integral: Ajuste Fino, Control de Sobreajuste en Modelos Clasicos y Modelos Hibridos Transformer-Espectrales

* **Tesista:** Hugo Emiliano Vargas Briones
* **Directores:** Dr. Jose Lazaro Martinez Rodriguez y Dr. Melesio Crespo Sanchez
* **Fecha:** 14 de octubre de 2026
* **Entorno de ejecucion:** Google Colab (GPU) o Local (`conda activate data_mining`)

---

### Contrato Experimental y Marco Metodologico

1. **Fuente de Pseudoetiquetas:**
   * Las pseudoetiquetas provienen del ensamble mayoritario de estudiantes 7B-9B (`Qwen2.5-7B`, `Llama3.1-8B` y `Gemma2-9B`), registrado en `datos/etiquetados/linea_base_estudiantes_7b_9b.csv` (`voto_ensamble_alumnos`).
   * Se excluyen rigurosamente las 927 resenas con consenso humano, dejando exactamente **57,181 pseudoetiquetas** para entrenamiento y evaluacion interna.
   * La particion estratificada 80/20 (semilla 42) produce **45,744 casos de desarrollo** y **11,437 casos de prueba interna**.
   * **Control de textos nulos:** De las 102 resenas con texto nulo en el archivo de estudiantes (todas con etiqueta `Neutral`), se recuperan 17 textos a partir de `resenas_llm_local_3clases.json` mediante concordancia por `idx`; los 85 casos restantes se conservan como cadenas vacias `''` para preservar la particion canonica 45,744 / 11,437 (declarada como limitacion metodologica no aleatoria).

2. **Aislamiento del Estandar de Oro Humano:**
   * El estandar de oro humano oficial consta de **927 resenas** (distribucion natural) y una muestra balanceada de **492 resenas** (164 por clase).
   * **Principio de no-fuga:** El estandar de oro se reserva exclusivamente para:
     * Servir como prueba externa ciega informativa para los modelos entrenados.
     * **Nunca** se utiliza para entrenamiento, validacion cruzada, seleccion de hiperparametros, ajuste de representaciones ni calibracion de probabilidades.
     * Las funciones de seleccion de hiperparametros reciben exclusivamente metricas de validacion de los folds de desarrollo; cualquier presencia de columnas `test` u `oro` activa una asercion de fallo inmediato.

3. **Exclusion del Estandar de Oro 999:**
   * El archivo historico `estandar_oro_999_balanceado.csv` queda **estrictamente excluido** debido a que fue generado sinteticamente mediante Gemini (no consenso humano) y 965 de sus 999 indices presentan solapamiento directo con el conjunto de entrenamiento de 57,181 resenas, lo que constituiria una grave fuga de datos.

4. **Condicion Linguistica:**
   * Se declara explicitamente que los formularios de anotacion humana presentaron las resenas tanto en espanol (traduccion) como en ingles (original), mientras que todos los modelos evaluados en este experimento procesan directamente el texto original en idioma ingles.

5. **Parada Temprana Anti-Fuga en Transformers:**
   * La parada temprana (early stopping) de los transformers se evalua sobre una subparticion interna estratificada del 10 % extraida exclusivamente del **conjunto de entrenamiento de cada fold**, preservando el fold de validacion intacto e independiente.

6. **Ajuste in-fold y Validacion Cruzada:**
   * Todo componente que aprende de datos (vectorizadores TF-IDF, reducciones SVD, grafos de terminos, escaladores y ponderaciones de clase) se ajusta **estrictamente dentro del conjunto de entrenamiento de cada fold**."""))

    # =========================================================================
    # Celda 1: Codigo - Deteccion de Entorno, Hardware y Montaje de Drive
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# 1. Deteccion automatica de entorno (Google Colab vs Local) y resolucion de raiz
import os
import sys
from pathlib import Path

def encontrar_raiz():
    cur = Path.cwd().resolve()
    for p in [cur, *cur.parents]:
        if (p / 'datos/etiquetados').exists():
            return p
    return cur

RAIZ_PROYECTO = encontrar_raiz()

EN_COLAB = 'google.colab' in sys.modules
if not EN_COLAB:
    try:
        import google.colab
        EN_COLAB = True
    except ImportError:
        EN_COLAB = False

# Configuracion de directorios de entrada y salida
if EN_COLAB:
    drive_montado = False
    if os.path.exists('/content/drive/MyDrive'):
        drive_montado = True
    else:
        # Solo intentar montar si estamos en sesión interactiva
        try:
            from google.colab import drive
            drive.mount('/content/drive', timeout_ms=3000)
            drive_montado = os.path.exists('/content/drive/MyDrive')
            if drive_montado:
                print("Google Drive montado exitosamente.")
        except Exception as e:
            print(f"Aviso: Drive no montado interactivamente. Se utilizara almacenamiento de VM /content.")
            drive_montado = False

    if drive_montado and Path('/content/drive/MyDrive').exists():
        DIR_DRIVE_BASE = Path('/content/drive/MyDrive/Colab Notebooks')
        DIR_DATOS_DRIVE = DIR_DRIVE_BASE / 'Datasets'
        DIR_SALIDA = DIR_DRIVE_BASE / 'Resultados_Tesis_Reunion_2026_10_14'
    else:
        DIR_DATOS_DRIVE = Path('/content/datos/etiquetados')
        DIR_SALIDA = Path('/content/Resultados_Tesis_Reunion_2026_10_14')
else:
    DIR_DATOS_DRIVE = RAIZ_PROYECTO / 'datos/etiquetados'
    DIR_SALIDA = RAIZ_PROYECTO / 'resultados/colab_reunion_2026_10_14'

DIR_SALIDA.mkdir(parents=True, exist_ok=True)
print(f"Raiz detectada: {RAIZ_PROYECTO}")
print(f"Entorno: {'Google Colab' if EN_COLAB else 'Local'}")
print(f"Directorio de salida: {DIR_SALIDA}")

# 2. Deteccion de hardware acelerador (CUDA / MPS / CPU)
import torch

if torch.cuda.is_available():
    dispositivo = torch.device('cuda')
    nombre_gpu = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Acelerador CUDA activo: {nombre_gpu} ({vram_gb:.2f} GB VRAM)")
    usar_fp16 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
elif torch.backends.mps.is_available():
    dispositivo = torch.device('mps')
    print("Acelerador Apple Silicon MPS detectado.")
    usar_fp16 = False
    AMP_DTYPE = torch.float32
else:
    dispositivo = torch.device('cpu')
    print("Ejecutando en CPU.")
    usar_fp16 = False
    AMP_DTYPE = torch.float32
"""))

    # =========================================================================
    # Celda 2: Codigo - Configuracion Global, Modos y Banderas
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Parametros globales y reproducibilidad
SEMILLA = 42
CLASES = ["Negativo", "Neutral", "Positivo"]
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

# Modo de ejecucion:
# 'PRUEBA': submuestra estratificada (3,000 dev, 800 test, oro completo), 2 folds,
#           busqueda compacta (2-3 configs), max_length reducido, ejecucion rapida local.
# 'COMPLETO': corpus integro (45,744 dev, 11,437 test, oro completo), 10 folds,
#             busqueda exhaustiva (30 clasicos, 24 transformer, 4 hibridos).
MODO = "COMPLETO"  # Configurado por defecto para ejecucion en Google Colab GPU (RTX PRO 6000 / T4 / A100)

# Banderas modulares para habilitar o deshabilitar bloques
EJECUTAR_BLOQUE_A = True
EJECUTAR_BLOQUE_B = True
EJECUTAR_BLOQUE_C = True
REPORTAR_ORO_EN_MODELOS = True

# Tamano de lote optimizado para inferencia de alto rendimiento en GPU
BATCH_SIZE_INFERENCIA = 1024 if MODO == "COMPLETO" else 32

if MODO == "PRUEBA":
    FOLDS = 2
    FOLDS_BUSQUEDA_TRANSFORMER = 2
    N_ITER_CLASICOS = 2
    N_CONFIGS_TRANSFORMER = 2
    MAX_LENGTH_TRANSFORMER = 32
    BATCH_SIZE_TRANSFORMER = 16
    MAX_STEPS_TRANSFORMER = 10
    EPOCHS_TRANSFORMER_BUSQUEDA = 1
    EPOCHS_TRANSFORMER_CONFIRMACION = 1
    SUBMUESTRA_DEV = 3000
    SUBMUESTRA_TEST = 800
    DIR_SALIDA = DIR_SALIDA / 'prueba'
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    # En modo de prueba local, forzamos CPU si no hay CUDA para maxima estabilidad en MPS
    if not torch.cuda.is_available():
        dispositivo = torch.device('cpu')
        usar_fp16 = False
else:
    FOLDS = 10
    FOLDS_BUSQUEDA_TRANSFORMER = 3
    N_ITER_CLASICOS = 10
    N_CONFIGS_TRANSFORMER = 12
    MAX_LENGTH_TRANSFORMER = 128
    BATCH_SIZE_TRANSFORMER = 32
    MAX_STEPS_TRANSFORMER = -1  # Entrena por epocas completas
    EPOCHS_TRANSFORMER_BUSQUEDA = 2
    EPOCHS_TRANSFORMER_CONFIRMACION = 2
    SUBMUESTRA_DEV = None
    SUBMUESTRA_TEST = None

import random
import numpy as np

def fijar_semillas(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
        if MODO == "COMPLETO":
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        else:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(semilla)

fijar_semillas()
print(f"Configuracion activa:")
print(f"  Modo: {MODO}")
print(f"  Semilla: {SEMILLA}")
print(f"  Folds CV: {FOLDS} (Busqueda Transformers: {FOLDS_BUSQUEDA_TRANSFORMER})")
print(f"  Dispositivo de entrenamiento: {dispositivo} (fp16={usar_fp16})")
print(f"  Directorio de resultados: {DIR_SALIDA}")
print(f"  Lote de inferencia rapida: {BATCH_SIZE_INFERENCIA}")
"""))

    # =========================================================================
    # Celda 3: Codigo - Dependencias e Importaciones
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Instalacion de dependencias solo si se ejecuta en Google Colab
import subprocess
import sys

if EN_COLAB:
    paquetes_colab = [
        "transformers>=4.40.0",
        "datasets",
        "accelerate",
        "sentencepiece",
        "evaluate",
        "scikit-learn",
        "scipy",
        "openpyxl",
        "matplotlib",
        "psutil"
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + paquetes_colab)
    print("Dependencias verificadas en Colab.")

import copy
import datetime
import gc
import hashlib
import json
import math
import shutil
import threading
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import openpyxl
import pandas as pd
import psutil
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

# Deteccion de Optuna opcional
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAY_OPTUNA = True
    print("Optuna disponible para optimizacion bayesiana.")
except ImportError:
    HAY_OPTUNA = False
    print("Optuna no disponible; se empleara muestreo aleatorio con semilla fija.")

warnings.filterwarnings('ignore')
print("Librerias importadas exitosamente.")

# =============================================================================
# Monitor de Recursos en Tiempo Real y Guardia de Memoria para A100 / Colab
# =============================================================================
class MonitorRecursosColab:
    def __init__(self, ruta_csv, intervalo_seg=2.0):
        self.ruta_csv = Path(ruta_csv)
        self.intervalo_seg = intervalo_seg
        self._activo = False
        self._hilo = None
        self._lock = threading.Lock()
        self.ultimo_registro = {}
        self.pico_vram_gb = 0.0
        self.pico_ram_gb = 0.0
        
        self.ruta_csv.parent.mkdir(parents=True, exist_ok=True)
        if not self.ruta_csv.exists():
            with open(self.ruta_csv, 'w', encoding='utf-8') as f:
                f.write("timestamp,ram_usada_gb,ram_pct,cpu_pct,vram_alloc_gb,vram_reservada_gb,vram_pico_gb,vram_total_gb,gpu_util_pct,gpu_temp_c\\n")

    def _muestrear(self):
        ram = psutil.virtual_memory()
        ram_gb = ram.used / (1024**3)
        ram_pct = ram.percent
        cpu_pct = psutil.cpu_percent(interval=None)
        
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_pico = torch.cuda.max_memory_allocated() / (1024**3)
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                    encoding='utf-8', stderr=subprocess.DEVNULL
                ).strip()
                partes = [p.strip() for p in out.split(',')]
                gpu_util = float(partes[0])
                gpu_temp = float(partes[1])
            except Exception:
                gpu_util = 0.0
                gpu_temp = 0.0
        else:
            vram_alloc = 0.0
            vram_res = 0.0
            vram_pico = 0.0
            vram_total = 0.0
            gpu_util = 0.0
            gpu_temp = 0.0

        self.pico_vram_gb = max(self.pico_vram_gb, vram_res, vram_pico)
        self.pico_ram_gb = max(self.pico_ram_gb, ram_gb)

        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "timestamp": ts,
            "ram_usada_gb": ram_gb,
            "ram_pct": ram_pct,
            "cpu_pct": cpu_pct,
            "vram_alloc_gb": vram_alloc,
            "vram_reservada_gb": vram_res,
            "vram_pico_gb": vram_pico,
            "vram_total_gb": vram_total,
            "gpu_util_pct": gpu_util,
            "gpu_temp_c": gpu_temp
        }

    def _bucle(self):
        while self._activo:
            try:
                reg = self._muestrear()
                with self._lock:
                    self.ultimo_registro = copy.deepcopy(reg)
                    with open(self.ruta_csv, 'a', encoding='utf-8') as f:
                        f.write(f"{reg['timestamp']},{reg['ram_usada_gb']:.3f},{reg['ram_pct']:.1f},{reg['cpu_pct']:.1f},"
                                f"{reg['vram_alloc_gb']:.3f},{reg['vram_reservada_gb']:.3f},{reg['vram_pico_gb']:.3f},"
                                f"{reg['vram_total_gb']:.3f},{reg['gpu_util_pct']:.1f},{reg['gpu_temp_c']:.1f}\\n")
            except Exception:
                pass
            time.sleep(self.intervalo_seg)

    def iniciar(self):
        if not self._activo:
            self._activo = True
            self._hilo = threading.Thread(target=self._bucle, daemon=True)
            self._hilo.start()
            print("MonitorRecursosColab iniciado (muestreo continuo en segundo plano cada 2.0 s).")

    def detener(self):
        self._activo = False
        if self._hilo is not None:
            self._hilo.join(timeout=1.0)
            self._hilo = None

    def guardia_recursos(self, etiqueta="", imprimir=True):
        reg = self._muestrear()
        with self._lock:
            self.ultimo_registro = copy.deepcopy(reg)
            
        limpieza_hecha = False
        if (reg['vram_reservada_gb'] > 65.0) or (reg['ram_pct'] > 82.0):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            limpieza_hecha = True
            
        if imprimir:
            etiq = f" {etiqueta}" if etiqueta else ""
            aviso_limp = " [GC+VRAM liberada]" if limpieza_hecha else ""
            print(f"[Telemetria{etiq}] GPU: {reg['gpu_util_pct']:.0f}% ({reg['gpu_temp_c']:.0f}C) | "
                  f"VRAM: {reg['vram_alloc_gb']:.2f}/{reg['vram_total_gb']:.1f} GB "
                  f"(Res: {reg['vram_reservada_gb']:.2f} GB, Pico: {reg['vram_pico_gb']:.2f} GB) | "
                  f"RAM: {reg['ram_usada_gb']:.1f} GB ({reg['ram_pct']:.0f}%) | "
                  f"CPU: {reg['cpu_pct']:.0f}%{aviso_limp}")
        return reg

monitor_hw = MonitorRecursosColab(DIR_SALIDA / 'telemetria_recursos.csv')
monitor_hw.iniciar()
"""))

    # =========================================================================
    # Celda 4: Markdown - Carga de Datos y Contrato Experimental
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Carga de Datos y Verificacion del Contrato Experimental
En esta etapa cargamos las fuentes oficiales:
1. `linea_base_estudiantes_7b_9b.csv`: Corpus de pseudoetiquetas del ensamble 7B-9B (`voto_ensamble_alumnos`).
2. `resenas_llm_local_3clases.json`: Archivo complementario para recuperacion de textos nulos.
3. `estandar_oro_927.csv`: 927 resenas con consenso humano oficial.
4. `muestra_balanceada.csv`: 492 resenas con consenso humano balanceado (164 por clase).

Se comprueban rigurosamente los tamanos contractuales, la no-interseccion entre los conjuntos de entrenamiento y el estandar de oro, y se calcula el hash SHA-256 de las particiones para garantizar reproducibilidad exacta entre corridas."""))

    # =========================================================================
    # Celda 5: Codigo - Carga de Datos, Recuperacion de Textos, Particion y Hash
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Busqueda resiliente de archivos de datos
def encontrar_archivo(nombres_candidatos, posibles_rutas):
    if isinstance(nombres_candidatos, str):
        nombres_candidatos = [nombres_candidatos]
    for ruta in posibles_rutas:
        r_path = Path(ruta)
        if not r_path.exists():
            continue
        for nombre in nombres_candidatos:
            p = r_path / nombre
            if p.exists() and p.is_file():
                return p
            p_sub = r_path / 'datos' / nombre
            if p_sub.exists() and p_sub.is_file():
                return p_sub
            p_sub2 = r_path / 'datos/etiquetados' / nombre
            if p_sub2.exists() and p_sub2.is_file():
                return p_sub2
            p_sub3 = r_path / 'resultados/estandar_oro' / nombre
            if p_sub3.exists() and p_sub3.is_file():
                return p_sub3
    raise FileNotFoundError(f"No se encontro ninguno de {nombres_candidatos} en las rutas: {posibles_rutas}")

rutas_busqueda = [
    DIR_DATOS_DRIVE,
    RAIZ_PROYECTO / 'datos/etiquetados',
    RAIZ_PROYECTO / 'resultados/estandar_oro',
    Path('/content/drive/MyDrive/Colab Notebooks/Datasets'),
    Path('/content/drive/MyDrive/Colab Notebooks/Datasets/datos'),
    Path('/content/drive/MyDrive/Colab Notebooks'),
    Path('/content/drive/MyDrive/Datasets'),
    Path('/content'),
    Path('datos/etiquetados'),
    Path('resultados/estandar_oro'),
]

path_7b = encontrar_archivo([
    'corpus_pseudoetiquetas_ensamble_7b_9b.csv',
    'linea_base_estudiantes_7b_9b.csv'
], rutas_busqueda)

path_json = encontrar_archivo([
    'resenas_corpus_recuperacion_textos.json',
    'resenas_llm_local_3clases.json'
], rutas_busqueda)

path_oro_927 = encontrar_archivo([
    'estandar_oro_humano_oficial_927.csv',
    'estandar_oro_927.csv'
], rutas_busqueda)

path_oro_492 = encontrar_archivo([
    'estandar_oro_humano_balanceado_492.csv',
    'muestra_balanceada.csv'
], rutas_busqueda)

print(f"Archivos localizados:")
print(f"  7B-9B: {path_7b}")
print(f"  JSON: {path_json}")
print(f"  Oro 927: {path_oro_927}")
print(f"  Oro 492: {path_oro_492}")

# Carga de datos
df_7b = pd.read_csv(path_7b)
with open(path_json, 'r', encoding='utf-8') as f:
    df_json = pd.DataFrame(json.load(f))
gold_927 = pd.read_csv(path_oro_927)
gold_492 = pd.read_csv(path_oro_492)

# Normalizacion estandar de cadenas de texto de etiquetas
df_7b['voto_ensamble_alumnos'] = df_7b['voto_ensamble_alumnos'].astype(str).str.strip().str.capitalize()
gold_927['voto_humano_final'] = gold_927['voto_humano_final'].astype(str).str.strip().str.capitalize()
gold_492['voto_humano_final'] = gold_492['voto_humano_final'].astype(str).str.strip().str.capitalize()

# Incorporacion de voto_ensamble_alumnos en las tablas de oro mediante 'idx'
mapa_7b = df_7b.set_index('idx')['voto_ensamble_alumnos'].to_dict()
gold_927['voto_ensamble_alumnos'] = gold_927['idx'].map(mapa_7b)
gold_492['voto_ensamble_alumnos'] = gold_492['idx'].map(mapa_7b)

# Filtrado estricto anti-fuga: excluir los 927 casos de oro humano
entrenamiento = df_7b.loc[~df_7b['idx'].isin(gold_927['idx'])].copy()

# Aserciones contractuales de tamano y disjuncion
assert len(entrenamiento) == 57181, f"Error: se esperaban 57,181 pseudoetiquetas, se obtuvieron {len(entrenamiento)}"
assert len(gold_927) == 927, f"Error: se esperaban 927 casos en oro oficial, se obtuvieron {len(gold_927)}"
assert len(gold_492) == 492, f"Error: se esperaban 492 casos en oro balanceado, se obtuvieron {len(gold_492)}"
assert set(entrenamiento['idx']).isdisjoint(gold_927['idx']), "Fuga detectada: indices de entrenamiento se solapan con oro 927"
assert set(gold_492['idx']).issubset(gold_927['idx']), "Inconsistencia: oro 492 no es subconjunto de oro 927"

# Recuperacion de textos nulos a partir del JSON
mapa_textos_json = df_json.set_index('idx')['text'].dropna().to_dict()
recuperados_desde_json = 0
textos_vacios = 0

for i, fila in entrenamiento.iterrows():
    texto_actual = fila['text']
    if pd.isna(texto_actual) or str(texto_actual).strip() == '':
        idx_caso = fila['idx']
        if idx_caso in mapa_textos_json and str(mapa_textos_json[idx_caso]).strip() != '':
            entrenamiento.at[i, 'text'] = str(mapa_textos_json[idx_caso])
            recuperados_desde_json += 1
        else:
            entrenamiento.at[i, 'text'] = ''
            textos_vacios += 1
    else:
        entrenamiento.at[i, 'text'] = str(texto_actual)

print(f"Recuperacion de textos nulos en entrenamiento:")
print(f"  Recuperados con exito desde JSON: {recuperados_desde_json}")
print(f"  Conservados como cadena vacia '': {textos_vacios}")
print(f"  Total casos especiales: {recuperados_desde_json + textos_vacios} (102 esperados)")

# Asignacion de etiquetas numericas
entrenamiento['label'] = entrenamiento['voto_ensamble_alumnos'].map(LABEL2ID)
gold_927['label'] = gold_927['voto_humano_final'].map(LABEL2ID)
gold_492['label'] = gold_492['voto_humano_final'].map(LABEL2ID)

# Particion estratificada 80/20 fija (Semilla 42)
desarrollo_full, prueba_full = train_test_split(
    entrenamiento,
    test_size=0.20,
    stratify=entrenamiento['label'],
    random_state=SEMILLA
)

assert len(desarrollo_full) == 45744, f"Se esperaban 45,744 en desarrollo, se obtuvieron {len(desarrollo_full)}"
assert len(prueba_full) == 11437, f"Se esperaban 11,437 en prueba interna, se obtuvieron {len(prueba_full)}"
assert set(desarrollo_full['idx']).isdisjoint(prueba_full['idx']), "Fuga interna entre desarrollo y prueba"

# Hash de folds canonicos sobre los 45,744 casos de desarrollo completos
skf_canonico = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEMILLA)
hasher_canonico = hashlib.sha256()
for fold_c, (tr_c, vl_c) in enumerate(skf_canonico.split(desarrollo_full, desarrollo_full['label'])):
    hasher_canonico.update(vl_c.tobytes())
HASH_FOLDS_CANONICO = hasher_canonico.hexdigest()
print(f"Hash SHA-256 de los 10 folds canonicos de desarrollo: {HASH_FOLDS_CANONICO}")

# Seleccion de submuestra en modo PRUEBA
if MODO == "PRUEBA":
    desarrollo_df, _ = train_test_split(desarrollo_full, train_size=SUBMUESTRA_DEV, stratify=desarrollo_full['label'], random_state=SEMILLA)
    prueba_df, _ = train_test_split(prueba_full, train_size=SUBMUESTRA_TEST, stratify=prueba_full['label'], random_state=SEMILLA)
    print(f"MODO PRUEBA activo: submuestra desarrollo={len(desarrollo_df)}, prueba interna={len(prueba_df)}")
else:
    desarrollo_df = desarrollo_full.copy()
    prueba_df = prueba_full.copy()
    print(f"MODO COMPLETO activo: desarrollo={len(desarrollo_df)}, prueba interna={len(prueba_df)}")

desarrollo_df = desarrollo_df.reset_index(drop=True)
prueba_df = prueba_df.reset_index(drop=True)
gold_927 = gold_927.reset_index(drop=True)
gold_492 = gold_492.reset_index(drop=True)

# Division estratificada activa segun MODO
skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
y_desarrollo = desarrollo_df['label'].values
textos_desarrollo = desarrollo_df['text'].tolist()
textos_prueba = prueba_df['text'].tolist()
textos_oro_927 = gold_927['text'].tolist()
textos_oro_492 = gold_492['text'].tolist()

# Generacion y persistencia de listas de indices de folds activos
folds_indices = list(skf.split(desarrollo_df, y_desarrollo))
hasher_activo = hashlib.sha256()
for tr_i, vl_i in folds_indices:
    hasher_activo.update(vl_i.tobytes())
HASH_FOLDS_ACTIVO = hasher_activo.hexdigest()
print(f"Hash SHA-256 de folds activos ({FOLDS} folds): {HASH_FOLDS_ACTIVO}")
"""))

    # =========================================================================
    # Celda 6: Codigo - Funciones de Metricas y Esquema de Registro Largo
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Definicion de funciones de evaluacion y persistencia fold a fold
def medir_metricas(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if np.issubdtype(y_true.dtype, np.integer):
        etiquetas = [0, 1, 2]
    else:
        etiquetas = CLASES
    return {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=etiquetas, average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=etiquetas, average='macro', zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=etiquetas, average='macro', zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=etiquetas))
    }

ruta_metricas_folds = DIR_SALIDA / 'metricas_por_fold.csv'
COLUMNAS_METRICAS_FOLDS = [
    'bloque', 'modelo', 'configuracion_id', 'fold', 'conjunto', 'n',
    'exactitud', 'precision_macro', 'recall_macro', 'f1_macro', 'kappa'
]

if ruta_metricas_folds.exists():
    df_metricas_folds = pd.read_csv(ruta_metricas_folds)
    filas_folds = df_metricas_folds.to_dict('records')
    print(f"Reanudacion: {len(filas_folds)} registros previos cargados desde {ruta_metricas_folds.name}")
else:
    filas_folds = []

def fold_ya_procesado(bloque, configuracion_id, fold_num):
    return any(
        f.get('bloque') == bloque and
        f.get('configuracion_id') == configuracion_id and
        str(f.get('fold')) == str(fold_num) and
        f.get('conjunto') == 'val'
        for f in filas_folds
    )

def registrar_evaluaciones_fold(bloque, modelo, config_id, fold_num, evals):
    for conj, n_c, yt_c, yp_c in evals:
        if yt_c is not None and yp_c is not None:
            m = medir_metricas(yt_c, yp_c)
            filas_folds.append({
                "bloque": bloque,
                "modelo": modelo,
                "configuracion_id": config_id,
                "fold": str(fold_num),
                "conjunto": conj,
                "n": n_c,
                **m
            })
    pd.DataFrame(filas_folds)[COLUMNAS_METRICAS_FOLDS].to_csv(ruta_metricas_folds, index=False, encoding='utf-8-sig')

print("Esquema de metricas y reanudacion inicializado.")
"""))

    # =========================================================================
    # Celda 7: Markdown - Bloque A: Modelos Clasicos y Control de Sobreajuste
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell(r"""### Bloque A. Modelos Clasicos: Ajuste de Hiperparametros y Control de Sobreajuste
En la reunion se evidencio que los modelos clasicos v4.0 presentan un sobreajuste severo:
* Regresion Logistica v4.0: F1 train 0.957 vs F1 val 0.794 (brecha de 0.163).
* SVM lineal: F1 train 0.984 vs F1 val 0.788 (brecha de 0.196).

Para mitigar este problema sin sacrificar generalizacion:
1. Exploramos un espacio de busqueda amplio para TF-IDF (unigramas, bigramas, trigramas, umbrales de frecuencia y union con n-gramas de caracteres a nivel palabra `char_wb`).
2. Optimizamos regularizacion en Regresion Logistica ($C$, penalizaciones L1 y L2), LinearSVC y Naive Bayes (Multinomial y ComplementNB).
3. **Regla de Seleccion de 1-EE contra Sobreajuste:** Entre todas las configuraciones cuya F1 macro media de validacion se encuentra a menos de 1 desviacion estandar de la mejor configuracion ($F1_{val} \ge F1_{val}^{max} - \sigma_{val}$), seleccionamos aquella con la **menor brecha $F1_{train} - F1_{val}$**.
4. **Garantia de No-Fuga:** La tabla de busqueda contiene exclusivamente columnas `val` y `train`. Una asercion explicita valida la ausencia total de metricas `test` u `oro`.
5. Se calculan **curvas de aprendizaje** (10 %, 25 %, 50 %, 75 %, 100 % de los datos de entrenamiento del fold) para la configuracion elegida y para la v4.0."""))

    # =========================================================================
    # Celda 8: Codigo - Bloque A: Busqueda de Hiperparametros en Modelos Clasicos
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Definicion del espacio de busqueda para modelos clasicos
def generar_espacio_clasicos(n_iter, semilla=SEMILLA):
    rng = np.random.RandomState(semilla)
    
    ngram_ranges = [(1, 1), (1, 2)]
    min_dfs = [2, 5, 10]
    max_dfs = [0.8, 0.95, 1.0]
    max_features_opts = [25000, 50000, None]
    
    configs = []
    
    # 1. Regresion Logistica (L2 + L-BFGS)
    c_pool_lr = [0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0]
    for i in range(n_iter):
        vec_type = "word"
        ng = ngram_ranges[rng.randint(len(ngram_ranges))]
        mdf = min_dfs[rng.randint(len(min_dfs))]
        xdf = max_dfs[rng.randint(len(max_dfs))]
        mf = max_features_opts[rng.randint(len(max_features_opts))]
        c_val = float(rng.choice(c_pool_lr))
        cw = rng.choice([None, 'balanced'])
        
        configs.append({
            "modelo": "TF-IDF + Regresion Logistica",
            "tipo": "lr",
            "config_id": f"lr_cand_{i+1:02d}",
            "vec_type": vec_type,
            "ngram_range": ng,
            "min_df": mdf,
            "max_df": xdf,
            "max_features": mf,
            "C": round(c_val, 4),
            "penalty": "l2",
            "solver": "lbfgs",
            "class_weight": cw
        })
        
    # 2. LinearSVC
    c_pool_svm = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    for i in range(n_iter):
        vec_type = "word"
        ng = ngram_ranges[rng.randint(len(ngram_ranges))]
        mdf = min_dfs[rng.randint(len(min_dfs))]
        xdf = max_dfs[rng.randint(len(max_dfs))]
        mf = max_features_opts[rng.randint(len(max_features_opts))]
        c_val = float(rng.choice(c_pool_svm))
        cw = rng.choice([None, 'balanced'])
        
        configs.append({
            "modelo": "TF-IDF + SVM lineal",
            "tipo": "svm",
            "config_id": f"svm_cand_{i+1:02d}",
            "vec_type": vec_type,
            "ngram_range": ng,
            "min_df": mdf,
            "max_df": xdf,
            "max_features": mf,
            "C": round(c_val, 4),
            "class_weight": cw
        })
        
    # 3. Naive Bayes (Multinomial y Complement)
    alpha_pool = [0.01, 0.1, 0.5, 1.0, 2.0]
    for i in range(n_iter):
        vec_type = "word"
        ng = ngram_ranges[rng.randint(len(ngram_ranges))]
        mdf = min_dfs[rng.randint(len(min_dfs))]
        xdf = max_dfs[rng.randint(len(max_dfs))]
        mf = max_features_opts[rng.randint(len(max_features_opts))]
        alpha_val = float(rng.choice(alpha_pool))
        subtipo = rng.choice(['multinomial', 'complement'])
        
        configs.append({
            "modelo": f"TF-IDF + Naive Bayes ({subtipo.capitalize()})",
            "tipo": f"nb_{subtipo}",
            "config_id": f"nb_cand_{i+1:02d}",
            "vec_type": vec_type,
            "ngram_range": ng,
            "min_df": mdf,
            "max_df": xdf,
            "max_features": mf,
            "alpha": round(alpha_val, 4)
        })
        
    return configs

def construir_vectorizador(cfg):
    if cfg["vec_type"] == "union_char_wb":
        mf_word = cfg["max_features"]
        mf_char = min(mf_word, 25000) if mf_word is not None else 25000
        return FeatureUnion([
            ("word", TfidfVectorizer(
                ngram_range=cfg["ngram_range"],
                min_df=cfg["min_df"],
                max_df=cfg["max_df"],
                max_features=mf_word,
                sublinear_tf=True
            )),
            ("char_wb", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=cfg["min_df"],
                max_features=mf_char,
                sublinear_tf=True
            ))
        ])
    else:
        return TfidfVectorizer(
            ngram_range=cfg["ngram_range"],
            min_df=cfg["min_df"],
            max_df=cfg["max_df"],
            max_features=cfg["max_features"],
            sublinear_tf=True
        )

def construir_clasificador(cfg):
    if cfg["tipo"] == "lr":
        return LogisticRegression(
            C=cfg["C"],
            penalty=cfg["penalty"],
            solver=cfg["solver"],
            class_weight=cfg["class_weight"],
            max_iter=300,
            random_state=SEMILLA
        )
    elif cfg["tipo"] == "svm":
        return LinearSVC(
            C=cfg["C"],
            class_weight=cfg["class_weight"],
            max_iter=500,
            random_state=SEMILLA
        )
    elif cfg["tipo"] == "nb_multinomial":
        return MultinomialNB(alpha=cfg["alpha"])
    elif cfg["tipo"] == "nb_complement":
        return ComplementNB(alpha=cfg["alpha"])
    raise ValueError(f"Tipo desconocido: {cfg['tipo']}")

def _evaluar_un_fold_clasico(f_idx, tr_idx, vl_idx, cfg):
    y_tr_f = y_desarrollo[tr_idx]
    y_vl_f = y_desarrollo[vl_idx]
    
    txt_tr = [textos_desarrollo[i] for i in tr_idx]
    txt_vl = [textos_desarrollo[i] for i in vl_idx]
    
    vec = construir_vectorizador(cfg)
    X_tr = vec.fit_transform(txt_tr)
    X_vl = vec.transform(txt_vl)
    
    clf = construir_clasificador(cfg)
    clf.fit(X_tr, y_tr_f)
    
    p_tr = clf.predict(X_tr)
    p_vl = clf.predict(X_vl)
    
    f1_tr = f1_score(y_tr_f, p_tr, average='macro', zero_division=0)
    f1_vl = f1_score(y_vl_f, p_vl, average='macro', zero_division=0)
    return f1_tr, f1_vl

# Ejecucion de la busqueda de hiperparametros
ruta_busqueda_clasicos = DIR_SALIDA / 'busqueda_clasicos.csv'

if EJECUTAR_BLOQUE_A:
    espacio_clasicos = generar_espacio_clasicos(N_ITER_CLASICOS)
    if ruta_busqueda_clasicos.exists():
        df_busqueda_clasicos = pd.read_csv(ruta_busqueda_clasicos)
        print("Reanudacion: busqueda_clasicos.csv ya existe, cargando resultados previos...")
    else:
        print(f"\\nIniciando busqueda de hiperparametros en modelos clasicos ({N_ITER_CLASICOS} iter/modelo en {FOLDS} folds)...")
        resultados_busqueda_clasicos = []
        n_cpus_disponibles = os.cpu_count() or 4
        n_jobs_pliegues = min(len(folds_indices), n_cpus_disponibles)
        print(f"  Paralelizacion activa: {n_jobs_pliegues} folds en paralelo ({n_cpus_disponibles} vCPUs disponibles).")
        
        for idx_c, cfg in enumerate(espacio_clasicos, 1):
            nombre_m = cfg["modelo"]
            cid = cfg["config_id"]
            
            resultados_pliegues = joblib.Parallel(n_jobs=n_jobs_pliegues)(
                joblib.delayed(_evaluar_un_fold_clasico)(fold, tr_idx, vl_idx, cfg)
                for fold, (tr_idx, vl_idx) in enumerate(folds_indices, 1)
            )
            f1_train_folds = [r[0] for r in resultados_pliegues]
            f1_val_folds = [r[1] for r in resultados_pliegues]
            
            m_tr = float(np.mean(f1_train_folds))
            m_vl = float(np.mean(f1_val_folds))
            s_vl = float(np.std(f1_val_folds))
            brecha = m_tr - m_vl
            
            res_row = {
                "modelo": nombre_m,
                "tipo": cfg["tipo"],
                "configuracion_id": cid,
                "f1_train_media": round(m_tr, 4),
                "f1_val_media": round(m_vl, 4),
                "f1_val_std": round(s_vl, 4),
                "brecha_train_val": round(brecha, 4),
                "parametros": str({k: v for k, v in cfg.items() if k not in ['modelo', 'tipo', 'config_id']})
            }
            resultados_busqueda_clasicos.append(res_row)
            if idx_c % 5 == 0 or idx_c == len(espacio_clasicos):
                print(f"  [{idx_c:02d}/{len(espacio_clasicos)}] {nombre_m} ({cid}): Val F1={m_vl:.4f} (DE={s_vl:.4f}) | Brecha={brecha:.4f}")
                
        df_busqueda_clasicos = pd.DataFrame(resultados_busqueda_clasicos)
        df_busqueda_clasicos.to_csv(ruta_busqueda_clasicos, index=False, encoding='utf-8-sig')
        print(f"Busqueda de clasicos guardada en: {ruta_busqueda_clasicos}")
"""))

    # =========================================================================
    # Celda 9: Codigo - Bloque A: Regla 1-EE, Evaluacion de Elegidos y Curvas de Aprendizaje
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Seleccion estricta anti-fuga (Regla 1-EE)
def seleccionar_1ee_clasico(df_busqueda, tipo_filtro):
    # Verificacion estricta anti-fuga: prohibida la presencia de test u oro
    cols_prohibidas = [c for c in df_busqueda.columns if any(k in c.lower() for k in ['test', 'oro'])]
    assert len(cols_prohibidas) == 0, f"Violacion de no-fuga: columnas prohibidas detectadas: {cols_prohibidas}"
    
    sub = df_busqueda[df_busqueda['tipo'].str.startswith(tipo_filtro)].copy()
    if len(sub) == 0:
        raise ValueError(f"No hay configuraciones para tipo: {tipo_filtro}")
        
    mejor_val = sub.sort_values(by='f1_val_media', ascending=False).iloc[0]
    umbral_1ee = mejor_val['f1_val_media'] - mejor_val['f1_val_std']
    
    candidatos_1ee = sub[sub['f1_val_media'] >= umbral_1ee]
    elegido_1ee = candidatos_1ee.sort_values(by='brecha_train_val', ascending=True).iloc[0]
    
    return mejor_val, elegido_1ee

if EJECUTAR_BLOQUE_A:
    df_bclas = pd.read_csv(ruta_busqueda_clasicos)
    
    # Seleccion para cada familia
    mv_lr, e1ee_lr = seleccionar_1ee_clasico(df_bclas, 'lr')
    mv_svm, e1ee_svm = seleccionar_1ee_clasico(df_bclas, 'svm')
    mv_nb, e1ee_nb = seleccionar_1ee_clasico(df_bclas, 'nb')
    
    print("\\n=== Configuraciones Seleccionadas Bloque A ===")
    print(f"RL Max Val: {mv_lr['configuracion_id']} | Val F1={mv_lr['f1_val_media']:.4f} | Brecha={mv_lr['brecha_train_val']:.4f}")
    print(f"RL 1-EE:    {e1ee_lr['configuracion_id']} | Val F1={e1ee_lr['f1_val_media']:.4f} | Brecha={e1ee_lr['brecha_train_val']:.4f}")
    print(f"SVM 1-EE:   {e1ee_svm['configuracion_id']} | Val F1={e1ee_svm['f1_val_media']:.4f} | Brecha={e1ee_svm['brecha_train_val']:.4f}")
    print(f"NB 1-EE:    {e1ee_nb['configuracion_id']} | Val F1={e1ee_nb['f1_val_media']:.4f} | Brecha={e1ee_nb['brecha_train_val']:.4f}")
    
    # Mapeo de configuraciones a evaluar en metricas_por_fold.csv
    # Incluimos la linea base historica v4.0 (C=4.0, balanced, word min_df=5, ngram=(1,2))
    cfg_map_all = {c['config_id']: c for c in espacio_clasicos}
    
    modelos_a_evaluar_a = [
        {
            "modelo": "TF-IDF + Regresion Logistica (v4.0)",
            "config_id": "lr_v4_base",
            "vec_type": "word", "ngram_range": (1, 2), "min_df": 5, "max_df": 1.0, "max_features": None,
            "C": 4.0, "penalty": "l2", "solver": "lbfgs", "class_weight": "balanced", "tipo": "lr"
        },
        {
            **cfg_map_all[e1ee_lr['configuracion_id']],
            "modelo": "TF-IDF + Regresion Logistica (1-EE)",
            "config_id": e1ee_lr['configuracion_id']
        },
        {
            **cfg_map_all[e1ee_svm['configuracion_id']],
            "modelo": "TF-IDF + SVM lineal (1-EE)",
            "config_id": e1ee_svm['configuracion_id']
        },
        {
            **cfg_map_all[e1ee_nb['configuracion_id']],
            "modelo": "TF-IDF + Naive Bayes (1-EE)",
            "config_id": e1ee_nb['configuracion_id']
        }
    ]
    
    print("\\nEvaluando modelos clasicos seleccionados en los folds (Train, Val, Test, Oro)...")
    for mcfg in modelos_a_evaluar_a:
        nom_m = mcfg["modelo"]
        cid = mcfg["config_id"]
        
        for fold, (train_idx, val_idx) in enumerate(folds_indices, 1):
            if fold_ya_procesado("Bloque A", cid, fold):
                continue
                
            y_tr_f = y_desarrollo[train_idx]
            y_vl_f = y_desarrollo[val_idx]
            
            txt_tr = [textos_desarrollo[i] for i in train_idx]
            txt_vl = [textos_desarrollo[i] for i in val_idx]
            
            vec = construir_vectorizador(mcfg)
            X_tr = vec.fit_transform(txt_tr)
            X_vl = vec.transform(txt_vl)
            X_te = vec.transform(textos_prueba)
            X_o927 = vec.transform(textos_oro_927) if REPORTAR_ORO_EN_MODELOS else None
            X_o492 = vec.transform(textos_oro_492) if REPORTAR_ORO_EN_MODELOS else None
            
            clf = construir_clasificador(mcfg)
            clf.fit(X_tr, y_tr_f)
            
            preds_tr = clf.predict(X_tr)
            preds_vl = clf.predict(X_vl)
            preds_te = clf.predict(X_te)
            preds_o927 = clf.predict(X_o927) if REPORTAR_ORO_EN_MODELOS else None
            preds_o492 = clf.predict(X_o492) if REPORTAR_ORO_EN_MODELOS else None
            
            evals = [
                ("train", len(train_idx), y_tr_f, preds_tr),
                ("val", len(val_idx), y_vl_f, preds_vl),
                ("test", len(prueba_df), prueba_df['label'].values, preds_te),
            ]
            if REPORTAR_ORO_EN_MODELOS:
                evals.append(("oro_927", len(gold_927), gold_927['label'].values, preds_o927))
                evals.append(("oro_492", len(gold_492), gold_492['label'].values, preds_o492))
                
            registrar_evaluaciones_fold("Bloque A", nom_m, cid, fold, evals)
            
        print(f"  Completado: {nom_m} ({cid})")

    # Curvas de aprendizaje: RL v4.0 vs RL 1-EE
    ruta_curva = DIR_SALIDA / 'curva_aprendizaje.csv'
    if ruta_curva.exists():
        df_curva = pd.read_csv(ruta_curva)
        print("Reanudacion: curva_aprendizaje.csv ya existe, cargando resultados previos...")
    else:
        print("\\nCalculando curvas de aprendizaje para RL v4.0 vs RL 1-EE (paralelizado en vCPUs)...")
        fracciones = [0.10, 0.25, 0.50, 0.75, 1.0]
        modelos_curva = [
            ("TF-IDF + Regresion Logistica (v4.0)", modelos_a_evaluar_a[0]),
            ("TF-IDF + Regresion Logistica (1-EE)", modelos_a_evaluar_a[1])
        ]
        n_folds_curva = min(5, FOLDS)
        n_cpus_disponibles = os.cpu_count() or 4
        n_jobs_curva = min(n_cpus_disponibles, 12)

        def _eval_punto_curva(nom_m, mcfg, frac, fold):
            train_idx, val_idx = folds_indices[fold - 1]
            n_sub = int(math.ceil(len(train_idx) * frac))
            sub_tr_idx = train_idx[:n_sub]
            
            txt_sub_tr = [textos_desarrollo[i] for i in sub_tr_idx]
            y_sub_tr = y_desarrollo[sub_tr_idx]
            txt_vl = [textos_desarrollo[i] for i in val_idx]
            y_vl = y_desarrollo[val_idx]
            
            vec = construir_vectorizador(mcfg)
            X_tr = vec.fit_transform(txt_sub_tr)
            X_vl = vec.transform(txt_vl)
            
            clf = construir_clasificador(mcfg)
            clf.fit(X_tr, y_sub_tr)
            
            p_tr = clf.predict(X_tr)
            p_vl = clf.predict(X_vl)
            
            f1_tr = f1_score(y_sub_tr, p_tr, average='macro', zero_division=0)
            f1_vl = f1_score(y_vl, p_vl, average='macro', zero_division=0)
            
            return {
                "modelo": nom_m,
                "fraccion": frac,
                "n_entrenamiento": n_sub,
                "fold": fold,
                "f1_train": round(f1_tr, 4),
                "f1_val": round(f1_vl, 4),
                "brecha": round(f1_tr - f1_vl, 4)
            }

        filas_curva = joblib.Parallel(n_jobs=n_jobs_curva)(
            joblib.delayed(_eval_punto_curva)(nom_m, mcfg, frac, fold)
            for nom_m, mcfg in modelos_curva
            for frac in fracciones
            for fold in range(1, n_folds_curva + 1)
        )
        df_curva = pd.DataFrame(filas_curva)
        df_curva.to_csv(ruta_curva, index=False, encoding='utf-8-sig')
        print(f"Curvas de aprendizaje guardadas en: {ruta_curva}")

    monitor_hw.guardia_recursos("Fin Bloque A")
"""))

    # =========================================================================
    # Celda 10: Markdown - Bloque B: Transformers y Espacio de Ajuste
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Bloque B. Transformers: Espacio de Ajuste Fino y Generalizacion
En este bloque exploramos exhaustivamente la capacidad de optimizacion del modelo base propuesto (`all-MiniLM-L6-v2`, 22M parametros):
1. **Medicion previa de longitud de tokens:** Distribucion percentil de longitud y porcentaje de secuencias truncadas para 64, 128 y 256 tokens (`longitud_tokens.csv`).
2. **Espacio de Hiperparametros:**
   * Tasa de aprendizaje $\\in [10^{-5}, 10^{-4}]$ (escala log-uniforme).
   * Epocas $\\in \\{2, 3, 4\\}$ con parada temprana interna.
   * Tamano de lote $\\in \\{16, 32, 64\\}$, warmup $\\in \\{0.0, 0.06, 0.1\\}$, weight decay $\\in \\{0.0, 0.01, 0.1\\}$.
   * Programador de tasa: lineal vs coseno.
   * Regularizacion: dropout $\\in \\{0.1, 0.2\\}$ y label smoothing $\\in \\{0.0, 0.1\\}$.
   * Arquitectura: CLS pooling vs Mean pooling, congelamiento de capas inferiores (0 vs 2 capas).
   * Perdida: Cross-Entropy ponderada vs sin ponderar.
3. **Protocolo en Dos Etapas para Optimizar Tiempo:**
   * **Etapa 1 (Busqueda):** Cada configuracion se entrena y valida en los folds 1 a 3 (1 a 2 en modo PRUEBA) con parada temprana anti-fuga en split interno (10 % del train del fold).
   * **Etapa 2 (Confirmacion):** Las 3 mejores configuraciones validadas + la configuracion por defecto se ejecutan sobre los 10 folds completos con evaluacion en prueba interna y estandar de oro.
   * **Etapa 3 (Transferencia):** La mejor configuracion confirmada se transfiere a `all-MiniLM-L12-v2` y `distilbert-base-uncased`.
4. **Importancia de Hiperparametros:** Regresion de importancia (`RandomForestRegressor`) para determinar el impacto marginal de cada parametro en la F1 macro de validacion."""))

    # =========================================================================
    # Celda 11: Codigo - Bloque B.1: Medicion de Distribucion de Tokens
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Medicion de longitud de tokens en el corpus de desarrollo
print("Midiendo distribucion de longitud de tokens con AutoTokenizer (all-MiniLM-L6-v2)...")
tok_medicion = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

longitudes = [len(tok_medicion.encode(t, truncation=False)) for t in textos_desarrollo]
longitudes = np.array(longitudes)

p50 = float(np.percentile(longitudes, 50))
p75 = float(np.percentile(longitudes, 75))
p90 = float(np.percentile(longitudes, 90))
p95 = float(np.percentile(longitudes, 95))
p99 = float(np.percentile(longitudes, 99))
max_len = int(np.max(longitudes))

pct_trunc_64 = float(np.mean(longitudes > 64) * 100)
pct_trunc_128 = float(np.mean(longitudes > 128) * 100)
pct_trunc_256 = float(np.mean(longitudes > 256) * 100)

df_longitud = pd.DataFrame([{
    "n_textos": len(longitudes),
    "p50": p50,
    "p75": p75,
    "p90": p90,
    "p95": p95,
    "p99": p99,
    "max_longitud": max_len,
    "pct_truncado_64": round(pct_trunc_64, 2),
    "pct_truncado_128": round(pct_trunc_128, 2),
    "pct_truncado_256": round(pct_trunc_256, 2)
}])

ruta_longitud = DIR_SALIDA / 'longitud_tokens.csv'
df_longitud.to_csv(ruta_longitud, index=False, encoding='utf-8-sig')
print(f"Estadisticas de longitud guardadas en: {ruta_longitud}")
print(f"  P50: {p50} | P90: {p90} | P95: {p95} | Max: {max_len}")
print(f"  % Truncado a 64 tokens: {pct_trunc_64:.2f}%")
print(f"  % Truncado a 128 tokens: {pct_trunc_128:.2f}%")
print(f"  % Truncado a 256 tokens: {pct_trunc_256:.2f}%")
"""))

    # =========================================================================
    # Celda 12: Codigo - Bloque B.2: Modulo PyTorch y Busqueda de Hiperparametros
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Modulo PyTorch flexible para clasificacion con Transformers
class TransformerClasificador(nn.Module):
    def __init__(self, hf_tag, num_clases=3, pooling='cls', dropout=0.1, freeze_layers=0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_tag)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        hidden_size = self.encoder.config.hidden_size
        
        # Congelamiento de capas inferiores si se solicita
        if freeze_layers > 0:
            if hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'layer'):
                for layer in self.encoder.encoder.layer[:freeze_layers]:
                    for p in layer.parameters():
                        p.requires_grad = False
            elif hasattr(self.encoder, 'transformer') and hasattr(self.encoder.transformer, 'layer'):
                for layer in self.encoder.transformer.layer[:freeze_layers]:
                    for p in layer.parameters():
                        p.requires_grad = False
                        
        self.classifier = nn.Linear(hidden_size, num_clases)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        if self.pooling == 'cls':
            pooled = hidden[:, 0, :]
        else: # mean pooling
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        logits = self.classifier(self.dropout(pooled))
        return logits

# =============================================================================
# Cache Global de Tokens en GPU e Inferencia Vectorizada de Alto Rendimiento
# =============================================================================
CACHE_TOKENIZERS = {}
CACHE_TOKENS_GPU = {}

def obtener_tensores_tokenizados(hf_tag, max_len):
    clave = (hf_tag, int(max_len))
    if clave in CACHE_TOKENS_GPU:
        return CACHE_TOKENS_GPU[clave]
        
    if hf_tag not in CACHE_TOKENIZERS:
        CACHE_TOKENIZERS[hf_tag] = AutoTokenizer.from_pretrained(hf_tag)
    tok = CACHE_TOKENIZERS[hf_tag]
    
    enc_dev = tok(textos_desarrollo, padding='max_length', truncation=True, max_length=int(max_len), return_tensors='pt')
    enc_te = tok(textos_prueba, padding='max_length', truncation=True, max_length=int(max_len), return_tensors='pt')
    enc_o927 = tok(textos_oro_927, padding='max_length', truncation=True, max_length=int(max_len), return_tensors='pt') if REPORTAR_ORO_EN_MODELOS else None
    enc_o492 = tok(textos_oro_492, padding='max_length', truncation=True, max_length=int(max_len), return_tensors='pt') if REPORTAR_ORO_EN_MODELOS else None
    
    dev_ids = enc_dev['input_ids'].to(dispositivo)
    dev_mask = enc_dev['attention_mask'].to(dispositivo)
    te_ids = enc_te['input_ids'].to(dispositivo)
    te_mask = enc_te['attention_mask'].to(dispositivo)
    
    o927_ids = enc_o927['input_ids'].to(dispositivo) if enc_o927 is not None else None
    o927_mask = enc_o927['attention_mask'].to(dispositivo) if enc_o927 is not None else None
    o492_ids = enc_o492['input_ids'].to(dispositivo) if enc_o492 is not None else None
    o492_mask = enc_o492['attention_mask'].to(dispositivo) if enc_o492 is not None else None
    
    CACHE_TOKENS_GPU[clave] = {
        'dev_ids': dev_ids, 'dev_mask': dev_mask,
        'te_ids': te_ids, 'te_mask': te_mask,
        'o927_ids': o927_ids, 'o927_mask': o927_mask,
        'o492_ids': o492_ids, 'o492_mask': o492_mask
    }
    return CACHE_TOKENS_GPU[clave]

def iterar_lotes_gpu(in_ids_gpu, att_mask_gpu, labels_gpu=None, indices=None, batch_size=32, shuffle=True, semilla=SEMILLA, svd_gpu=None):
    n_samples = len(indices) if indices is not None else in_ids_gpu.shape[0]
    if indices is not None:
        if not isinstance(indices, torch.Tensor):
            idx_t = torch.as_tensor(indices, dtype=torch.long, device=in_ids_gpu.device)
        else:
            idx_t = indices.to(device=in_ids_gpu.device, dtype=torch.long)
    else:
        idx_t = torch.arange(n_samples, device=in_ids_gpu.device)
        
    local_perm = torch.randperm(n_samples, device=in_ids_gpu.device) if shuffle else torch.arange(n_samples, device=in_ids_gpu.device)
        
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        loc_b = local_perm[start:end]
        glob_b = idx_t[loc_b]
        b_ids = in_ids_gpu[glob_b]
        b_mask = att_mask_gpu[glob_b]
        b_lbl = labels_gpu[glob_b] if labels_gpu is not None else None
        if svd_gpu is not None:
            b_svd = svd_gpu[loc_b] if svd_gpu.shape[0] == n_samples else svd_gpu[glob_b]
        else:
            b_svd = None
        yield b_ids, b_mask, b_lbl, b_svd

def predecir_gpu_rapido(modelo, in_ids_gpu, att_mask_gpu, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=None, indices=None):
    modelo.eval()
    n_samples = len(indices) if indices is not None else in_ids_gpu.shape[0]
    if indices is not None:
        if not isinstance(indices, torch.Tensor):
            idx_t = torch.as_tensor(indices, dtype=torch.long, device=in_ids_gpu.device)
        else:
            idx_t = indices.to(device=in_ids_gpu.device, dtype=torch.long)
    else:
        idx_t = None

    preds_all = []
    with torch.inference_mode(), torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', dtype=AMP_DTYPE, enabled=usar_fp16):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            if idx_t is not None:
                b_idx = idx_t[start:end]
                b_ids = in_ids_gpu[b_idx]
                b_mask = att_mask_gpu[b_idx]
                if svd_gpu is not None:
                    b_svd = svd_gpu[start:end] if svd_gpu.shape[0] == n_samples else svd_gpu[b_idx]
                else:
                    b_svd = None
            else:
                b_ids = in_ids_gpu[start:end]
                b_mask = att_mask_gpu[start:end]
                b_svd = svd_gpu[start:end] if svd_gpu is not None else None
                
            if b_svd is not None:
                logits = modelo(b_ids, b_mask, b_svd)
            else:
                logits = modelo(b_ids, b_mask)
            preds_all.append(torch.argmax(logits, dim=-1))
            
    if len(preds_all) == 0:
        return np.array([], dtype=int)
    return torch.cat(preds_all, dim=0).cpu().numpy()

# Utilidades de compatibilidad
def crear_dataloader_textos(tokenizer, textos, labels=None, batch_size=32, max_len=128, shuffle=False):
    enc = tokenizer(textos, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
    if labels is not None:
        dataset = TensorDataset(enc['input_ids'], enc['attention_mask'], torch.tensor(labels, dtype=torch.long))
    else:
        dataset = TensorDataset(enc['input_ids'], enc['attention_mask'])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def predecir_modulo_torch(modelo, dataloader, disp):
    modelo.eval()
    modelo.to(disp)
    preds = []
    with torch.no_grad():
        for lote in dataloader:
            in_ids = lote[0].to(disp)
            att_mask = lote[1].to(disp)
            logits = modelo(in_ids, att_mask)
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.array(preds)

# Espacio de busqueda de configuraciones de Transformer
def generar_configs_transformer(n_configs, semilla=SEMILLA):
    rng = np.random.RandomState(semilla)
    configs = []
    
    # Configuracion por defecto del 13-octubre
    configs.append({
        "config_id": "tf_default_13oct",
        "learning_rate": 3e-5,
        "num_train_epochs": EPOCHS_TRANSFORMER_BUSQUEDA,
        "batch_size": BATCH_SIZE_TRANSFORMER,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "lr_scheduler": "linear",
        "dropout": 0.1,
        "label_smoothing": 0.0,
        "max_length": MAX_LENGTH_TRANSFORMER,
        "pooling": "cls",
        "freeze_layers": 0,
        "class_weight": "balanced"
    })
    
    for i in range(1, n_configs):
        lr_val = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-4))))
        ep_val = rng.choice([2, 3, 4]) if MODO == "COMPLETO" else 1
        bs_val = rng.choice([16, 32, 64]) if MODO == "COMPLETO" else 16
        wm_val = rng.choice([0.0, 0.06, 0.1])
        wd_val = rng.choice([0.0, 0.01, 0.1])
        sch_val = rng.choice(["linear", "cosine"])
        dp_val = rng.choice([0.1, 0.2])
        ls_val = rng.choice([0.0, 0.1])
        ml_val = rng.choice([64, 128, 256]) if MODO == "COMPLETO" else MAX_LENGTH_TRANSFORMER
        pool_val = rng.choice(["cls", "mean"])
        frz_val = rng.choice([0, 2])
        cw_val = rng.choice(["balanced", "none"])
        
        configs.append({
            "config_id": f"tf_cand_{i:02d}",
            "learning_rate": round(lr_val, 6),
            "num_train_epochs": ep_val,
            "batch_size": bs_val,
            "warmup_ratio": wm_val,
            "weight_decay": wd_val,
            "lr_scheduler": sch_val,
            "dropout": dp_val,
            "label_smoothing": ls_val,
            "max_length": ml_val,
            "pooling": pool_val,
            "freeze_layers": frz_val,
            "class_weight": cw_val
        })
    return configs

# Bucle de entrenamiento y evaluacion de un modelo Transformer con Early Stopping interno y aceleracion A100
def entrenar_evaluar_transformer(cfg, hf_tag, train_idx, val_idx, disp):
    tokens = obtener_tensores_tokenizados(hf_tag, int(cfg["max_length"]))
    dev_ids = tokens['dev_ids']
    dev_mask = tokens['dev_mask']
    y_dev_gpu = torch.as_tensor(y_desarrollo, dtype=torch.long, device=disp)
    
    y_tr_fold = y_desarrollo[train_idx]
    sub_tr_local, sub_es_local = train_test_split(
        np.arange(len(train_idx)),
        test_size=0.10,
        stratify=y_tr_fold,
        random_state=SEMILLA
    )
    sub_tr_idx = train_idx[sub_tr_local]
    sub_es_idx = train_idx[sub_es_local]
    sub_tr_idx_t = torch.as_tensor(sub_tr_idx, dtype=torch.long, device=disp)
    sub_es_idx_t = torch.as_tensor(sub_es_idx, dtype=torch.long, device=disp)
    val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=disp)
    
    modelo = TransformerClasificador(
        hf_tag=hf_tag,
        num_clases=3,
        pooling=cfg["pooling"],
        dropout=cfg["dropout"],
        freeze_layers=cfg["freeze_layers"]
    ).to(disp)
    
    if cfg["class_weight"] == "balanced":
        pesos_f = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_desarrollo[sub_tr_idx])
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(pesos_f, dtype=torch.float, device=disp), label_smoothing=cfg["label_smoothing"])
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
        
    use_fused = torch.cuda.is_available()
    try:
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], fused=use_fused)
    except TypeError:
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        
    n_batches = (len(sub_tr_idx) + cfg["batch_size"] - 1) // cfg["batch_size"]
    total_steps = n_batches * int(cfg["num_train_epochs"])
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    if cfg.get("lr_scheduler", "linear") == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        
    mejor_es_f1 = -1.0
    best_state = None
    paciencia = 1
    epocas_sin_mejora = 0
    paso_global = 0
    
    modelo.train()
    for ep in range(int(cfg["num_train_epochs"])):
        for b_ids, b_mask, b_lbl, _ in iterar_lotes_gpu(dev_ids, dev_mask, y_dev_gpu, indices=sub_tr_idx_t, batch_size=cfg["batch_size"], shuffle=True):
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', dtype=AMP_DTYPE, enabled=usar_fp16):
                logits = modelo(b_ids, b_mask)
                loss = criterion(logits, b_lbl)
            loss.backward()
            optimizer.step()
            scheduler.step()
            paso_global += 1
            if MAX_STEPS_TRANSFORMER > 0 and paso_global >= MAX_STEPS_TRANSFORMER:
                break
                
        # Evaluacion de parada temprana en el subsplit interno
        p_es = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=sub_es_idx_t)
        f1_es = f1_score(y_desarrollo[sub_es_idx], p_es, average='macro', zero_division=0)
        
        if f1_es > mejor_es_f1:
            mejor_es_f1 = f1_es
            best_state = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            epocas_sin_mejora = 0
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= paciencia and MODO == "COMPLETO":
                break
                
        if MAX_STEPS_TRANSFORMER > 0 and paso_global >= MAX_STEPS_TRANSFORMER:
            break
            
    if best_state is not None:
        modelo.load_state_dict(best_state)
        
    # Evaluacion final sobre el fold de validacion (independiente)
    p_vl = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=val_idx_t)
    f1_vl = f1_score(y_desarrollo[val_idx], p_vl, average='macro', zero_division=0)
    
    # Prediccion en train para medir sobreajuste (min(2000, len(train_idx)))
    n_eval_tr = min(2000, len(train_idx))
    sub_tr_eval_idx_t = torch.as_tensor(train_idx[:n_eval_tr], dtype=torch.long, device=disp)
    p_tr = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=sub_tr_eval_idx_t)
    f1_tr = f1_score(y_desarrollo[train_idx[:n_eval_tr]], p_tr, average='macro', zero_division=0)
    
    del modelo, optimizer, scheduler, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    return f1_tr, f1_vl

# Etapa 1: Busqueda de Hiperparametros de Transformer
ruta_busqueda_transformer = DIR_SALIDA / 'busqueda_transformer.csv'

if EJECUTAR_BLOQUE_B:
    configs_transformer = generar_configs_transformer(N_CONFIGS_TRANSFORMER)
    if ruta_busqueda_transformer.exists():
        df_busqueda_transformer = pd.read_csv(ruta_busqueda_transformer)
        print("Reanudacion: busqueda_transformer.csv ya existe, cargando resultados previos...")
    else:
        print(f"\\nIniciando Etapa 1: Busqueda de Hiperparametros Transformer ({N_CONFIGS_TRANSFORMER} configs en {FOLDS_BUSQUEDA_TRANSFORMER} folds)...")
        filas_busq_tf = []
        
        for idx_cfg, cfg in enumerate(configs_transformer, 1):
            cid = cfg["config_id"]
            f1_tr_folds = []
            f1_vl_folds = []
            
            for fold in range(1, FOLDS_BUSQUEDA_TRANSFORMER + 1):
                tr_idx, vl_idx = folds_indices[fold - 1]
                f1_tr, f1_vl = entrenar_evaluar_transformer(cfg, "sentence-transformers/all-MiniLM-L6-v2", tr_idx, vl_idx, dispositivo)
                f1_tr_folds.append(f1_tr)
                f1_vl_folds.append(f1_vl)
                
            m_tr = float(np.mean(f1_tr_folds))
            m_vl = float(np.mean(f1_vl_folds))
            s_vl = float(np.std(f1_vl_folds))
            brecha = m_tr - m_vl
            
            filas_busq_tf.append({
                **cfg,
                "f1_train_media": round(m_tr, 4),
                "f1_val_media": round(m_vl, 4),
                "f1_val_std": round(s_vl, 4),
                "brecha_train_val": round(brecha, 4)
            })
            print(f"  [{idx_cfg:02d}/{len(configs_transformer)}] Config {cid}: Val F1={m_vl:.4f} (DE={s_vl:.4f}) | Brecha={brecha:.4f}")
            monitor_hw.guardia_recursos(f"Busq_TF_{cid}")
            
        df_busqueda_transformer = pd.DataFrame(filas_busq_tf)
        df_busqueda_transformer.to_csv(ruta_busqueda_transformer, index=False, encoding='utf-8-sig')
        print(f"Resultados de busqueda Transformer guardados en: {ruta_busqueda_transformer}")
"""))

    # =========================================================================
    # Celda 13: Codigo - Bloque B.3: Confirmacion, Transferencia e Importancia
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Etapa 2 y 3: Confirmacion en 10 Folds, Transferencia e Importancia
if EJECUTAR_BLOQUE_B:
    df_btf = pd.read_csv(ruta_busqueda_transformer)
    
    # Asercion estricta anti-fuga en la seleccion de transformers
    cols_prohibidas_tf = [c for c in df_btf.columns if any(k in c.lower() for k in ['test', 'oro'])]
    assert len(cols_prohibidas_tf) == 0, f"Fuga detectada en tabla de busqueda transformer: {cols_prohibidas_tf}"
    
    # Configuracion por defecto
    cfg_default = df_btf[df_btf['config_id'] == 'tf_default_13oct'].iloc[0].to_dict()
    
    # Seleccion de las 3 mejores configuraciones por F1 val
    df_candidatos = df_btf[df_btf['config_id'] != 'tf_default_13oct'].sort_values(by='f1_val_media', ascending=False)
    top_3_configs = [row.to_dict() for _, row in df_candidatos.head(3).iterrows()]
    
    # Lista de configuraciones a confirmar en 10 folds
    configs_confirmacion = [cfg_default] + top_3_configs
    print(f"\\n=== Configuraciones Seleccionadas para Confirmacion (10 Folds) ===")
    for c in configs_confirmacion:
        print(f"  ID: {c['config_id']} | Val F1 (Etapa 1) = {c.get('f1_val_media', 'N/A')}")
        
    # Funcion completa para entrenar y registrar un modelo Transformer en todos los folds
    def evaluar_transformer_completo(nombre_modelo, cfg, hf_tag):
        print(f"\\nEjecutando evaluacion completa de: {nombre_modelo} ({cfg['config_id']}) en {FOLDS} folds...")
        tokens = obtener_tensores_tokenizados(hf_tag, int(cfg["max_length"]))
        dev_ids = tokens['dev_ids']
        dev_mask = tokens['dev_mask']
        te_ids = tokens['te_ids']
        te_mask = tokens['te_mask']
        o927_ids = tokens['o927_ids']
        o927_mask = tokens['o927_mask']
        o492_ids = tokens['o492_ids']
        o492_mask = tokens['o492_mask']
        
        y_dev_gpu = torch.as_tensor(y_desarrollo, dtype=torch.long, device=dispositivo)
        epochs_a_entrenar = int(cfg["num_train_epochs"]) if MODO == "COMPLETO" else EPOCHS_TRANSFORMER_CONFIRMACION
        
        for fold, (train_idx, val_idx) in enumerate(folds_indices, 1):
            if fold_ya_procesado("Bloque B", cfg["config_id"], fold):
                continue
                
            y_tr = y_desarrollo[train_idx]
            y_vl = y_desarrollo[val_idx]
            
            # Split interno estratificado del 10% para parada temprana
            sub_tr_local, sub_es_local = train_test_split(np.arange(len(train_idx)), test_size=0.10, stratify=y_tr, random_state=SEMILLA)
            sub_tr_idx = train_idx[sub_tr_local]
            sub_es_idx = train_idx[sub_es_local]
            
            sub_tr_idx_t = torch.as_tensor(sub_tr_idx, dtype=torch.long, device=dispositivo)
            sub_es_idx_t = torch.as_tensor(sub_es_idx, dtype=torch.long, device=dispositivo)
            val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=dispositivo)
            
            modelo = TransformerClasificador(
                hf_tag=hf_tag,
                num_clases=3,
                pooling=cfg["pooling"],
                dropout=cfg["dropout"],
                freeze_layers=cfg["freeze_layers"]
            ).to(dispositivo)
            
            if cfg["class_weight"] == "balanced":
                pesos_f = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_desarrollo[sub_tr_idx])
                criterion = nn.CrossEntropyLoss(weight=torch.tensor(pesos_f, dtype=torch.float, device=dispositivo), label_smoothing=cfg["label_smoothing"])
            else:
                criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
                
            use_fused = torch.cuda.is_available()
            try:
                optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], fused=use_fused)
            except TypeError:
                optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                
            n_batches = (len(sub_tr_idx) + cfg["batch_size"] - 1) // cfg["batch_size"]
            total_steps = n_batches * epochs_a_entrenar
            warmup_steps = int(total_steps * cfg["warmup_ratio"])
            if cfg.get("lr_scheduler", "linear") == "cosine":
                scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
            else:
                scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
                
            mejor_es_f1 = -1.0
            best_state = None
            paciencia = 1
            epocas_sin_mejora = 0
            paso_g = 0
            
            modelo.train()
            for ep in range(epochs_a_entrenar):
                for b_ids, b_mask, b_lbl, _ in iterar_lotes_gpu(dev_ids, dev_mask, y_dev_gpu, indices=sub_tr_idx_t, batch_size=cfg["batch_size"], shuffle=True):
                    optimizer.zero_grad()
                    with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', dtype=AMP_DTYPE, enabled=usar_fp16):
                        logits = modelo(b_ids, b_mask)
                        loss = criterion(logits, b_lbl)
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    paso_g += 1
                    if MAX_STEPS_TRANSFORMER > 0 and paso_g >= MAX_STEPS_TRANSFORMER:
                        break
                        
                # Evaluacion de early stopping interno
                p_es = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=sub_es_idx_t)
                f1_es = f1_score(y_desarrollo[sub_es_idx], p_es, average='macro', zero_division=0)
                
                if f1_es > mejor_es_f1:
                    mejor_es_f1 = f1_es
                    best_state = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
                    epocas_sin_mejora = 0
                else:
                    epocas_sin_mejora += 1
                    if epocas_sin_mejora >= paciencia and MODO == "COMPLETO":
                        break
                        
                if MAX_STEPS_TRANSFORMER > 0 and paso_g >= MAX_STEPS_TRANSFORMER:
                    break
                    
            if best_state is not None:
                modelo.load_state_dict(best_state)
                
            # Predicciones completas con inferencia acelerada
            preds_vl = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=val_idx_t)
            preds_te = predecir_gpu_rapido(modelo, te_ids, te_mask, batch_size=BATCH_SIZE_INFERENCIA)
            preds_o927 = predecir_gpu_rapido(modelo, o927_ids, o927_mask, batch_size=BATCH_SIZE_INFERENCIA) if REPORTAR_ORO_EN_MODELOS else None
            preds_o492 = predecir_gpu_rapido(modelo, o492_ids, o492_mask, batch_size=BATCH_SIZE_INFERENCIA) if REPORTAR_ORO_EN_MODELOS else None
            
            # Subconjunto de train para evaluacion rapida (min(2000, len(train_idx)))
            n_eval_tr = min(2000, len(train_idx))
            sub_tr_eval_idx_t = torch.as_tensor(train_idx[:n_eval_tr], dtype=torch.long, device=dispositivo)
            preds_tr = predecir_gpu_rapido(modelo, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, indices=sub_tr_eval_idx_t)
            
            evals = [
                ("train", n_eval_tr, y_tr[:n_eval_tr], preds_tr),
                ("val", len(val_idx), y_vl, preds_vl),
                ("test", len(prueba_df), prueba_df['label'].values, preds_te)
            ]
            if REPORTAR_ORO_EN_MODELOS:
                evals.append(("oro_927", len(gold_927), gold_927['label'].values, preds_o927))
                evals.append(("oro_492", len(gold_492), gold_492['label'].values, preds_o492))
                
            registrar_evaluaciones_fold("Bloque B", nombre_modelo, cfg["config_id"], fold, evals)
            
            del modelo, optimizer, scheduler, best_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            
        print(f"  Completado: {nombre_modelo} ({cfg['config_id']})")
        monitor_hw.guardia_recursos(f"Fin_{cfg['config_id']}")
            
    # Ejecucion de confirmacion de MiniLM-L6
    for c in configs_confirmacion:
        nom_mod = f"all-MiniLM-L6-v2 ({'Defecto' if c['config_id'] == 'tf_default_13oct' else 'Opt.' + c['config_id']})"
        evaluar_transformer_completo(nom_mod, c, "sentence-transformers/all-MiniLM-L6-v2")
        
    # Mejor configuracion confirmada
    mejor_cfg_l6 = top_3_configs[0]
    
    # Etapa 3: Transferencia a MiniLM-L12 y DistilBERT
    print("\\nIniciando Etapa 3: Transferencia de mejor configuracion a MiniLM-L12 y DistilBERT...")
    cfg_l12_transfer = {**mejor_cfg_l6, "config_id": f"l12_transfer_{mejor_cfg_l6['config_id']}"}
    evaluar_transformer_completo("all-MiniLM-L12-v2 (Transferencia)", cfg_l12_transfer, "sentence-transformers/all-MiniLM-L12-v2")
    
    cfg_distil_transfer = {**mejor_cfg_l6, "config_id": f"distilbert_transfer_{mejor_cfg_l6['config_id']}"}
    evaluar_transformer_completo("distilbert-base-uncased (Transferencia)", cfg_distil_transfer, "distilbert-base-uncased")
    
    # Analisis de Importancia de Hiperparametros
    print("\\nCalculando importancia de hiperparametros con Random Forest...")
    ruta_importancia = DIR_SALIDA / 'importancia_hiperparametros.csv'
    
    # Preparacion de variables predictoras
    columnas_hp = ['learning_rate', 'num_train_epochs', 'batch_size', 'warmup_ratio', 'weight_decay', 'dropout', 'label_smoothing', 'max_length']
    X_hp = df_btf[columnas_hp].copy()
    
    # Codificacion one-hot de categoricos
    for col_cat in ['lr_scheduler', 'pooling', 'class_weight']:
        dummies = pd.get_dummies(df_btf[col_cat], prefix=col_cat)
        X_hp = pd.concat([X_hp, dummies], axis=1)
        
    y_hp = df_btf['f1_val_media'].values
    
    rf_imp = RandomForestRegressor(n_estimators=100, random_state=SEMILLA)
    rf_imp.fit(X_hp, y_hp)
    
    df_importancia = pd.DataFrame({
        "hiperparametro": X_hp.columns,
        "importancia": rf_imp.feature_importances_
    }).sort_values(by="importancia", ascending=False)
    
    df_importancia.to_csv(ruta_importancia, index=False, encoding='utf-8-sig')
    print(f"Tabla de importancia guardada en: {ruta_importancia}")
    print(df_importancia.head(8).to_string(index=False))
    monitor_hw.guardia_recursos("Fin Bloque B")
"""))

    # =========================================================================
    # Celda 14: Markdown - Bloque C: Modelos Hibridos Transformer-Espectrales
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Bloque C. Hibridos Transformer + Espectral
En este bloque evaluamos la hipotesis central de la tesis: *¿La integracion de componentes espectrales enriquece la representacion de un transformer compacto?*

Todos los modelos hibridos se construyen sobre el mismo codificador base (`all-MiniLM-L6-v2`), utilizan la mejor configuracion de hiperparametros identificada en el Bloque B y se entrenan **de extremo a extremo (end-to-end)** mediante subclases de `nn.Module`.

| Id | Arquitectura Hibrida | Descripcion Matematica e Implementacion |
|---|---|---|
| **H1** | Fusion con TF-IDF $\\to$ SVD | Vector SVD ($k=300$) de TF-IDF ajustado estrictamente in-fold, concatenado con el embedding contextual del transformer; clasificador MLP conjunto. Combina senal lexica espectral global con senal contextual profunda. |
| **H2** | Capa de Fourier Entrenable (FNet) | $\\text{Re}(\\text{FFT})$ a lo largo de la dimension de secuencia de los estados ocultos, con residuo, LayerNorm, bloque FFN y pooling. Mascara de padding estricta (ceros antes de FFT, enmascarado en pooling). |
| **H3** | Filtro Espectral Aprendible (GFNet) | Multiplicacion espectral con pesos complejos entrenables por frecuencia: $\\text{IFFT}(W_{complejo} \\odot \\text{FFT}(H))$, residual y LayerNorm. Permite al modelo seleccionar frecuencias optimas dinamicamente. |
| **H4** | Fusion con TF-IDF en Grafo + SVD | Suavizado espectral en grafo de terminos: $X' = X(I - \\alpha \\tilde{L})$ con $\\alpha=0.3$ previo al SVD ($k=300$), concatenado con el embedding del transformer. |

**Garantias Metodologicas:**
* Todo vectorizador, matriz SVD y Laplaciano de grafo se calcula **exclusivamente dentro de los indices de entrenamiento de cada fold**.
* En H2 y H3, los tokens de padding se fuerzan a cero antes de cualquier transformada de Fourier y el pooling posterior enmascara rigurosamente las posiciones no validas."""))

    # =========================================================================
    # Celda 15: Codigo - Bloque C: Definicion de Modulos y Evaluacion de Hibridos
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Definicion de los 4 Modulos Hibridos en PyTorch
# H1: Fusion SVD
class HibridoH1_SVD(nn.Module):
    def __init__(self, hf_tag, svd_dim=300, num_clases=3, pooling='cls', dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_tag)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        h_dim = self.encoder.config.hidden_size
        
        self.mlp = nn.Sequential(
            nn.Linear(h_dim + svd_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_clases)
        )
        
    def forward(self, in_ids, att_mask, svd_feats):
        outputs = self.encoder(input_ids=in_ids, attention_mask=att_mask)
        hidden = outputs.last_hidden_state
        if self.pooling == 'cls':
            pooled = hidden[:, 0, :]
        else:
            mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        concat = torch.cat([pooled, svd_feats], dim=-1)
        return self.mlp(self.dropout(concat))

# H2: Capa de Fourier entrenable estilo FNet
class HibridoH2_Fourier(nn.Module):
    def __init__(self, hf_tag, num_clases=3, pooling='cls', dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_tag)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        h_dim = self.encoder.config.hidden_size
        
        self.norm1 = nn.LayerNorm(h_dim)
        self.ffn = nn.Sequential(
            nn.Linear(h_dim, h_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim * 2, h_dim)
        )
        self.norm2 = nn.LayerNorm(h_dim)
        self.classifier = nn.Linear(h_dim, num_clases)
        
    def forward(self, in_ids, att_mask):
        outputs = self.encoder(input_ids=in_ids, attention_mask=att_mask)
        hidden = outputs.last_hidden_state
        
        # 1. Poner a cero los tokens de padding antes de la FFT
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        hidden_masked = hidden * mask
        
        # 2. Re(FFT) sobre la dimension de secuencia (dim=1)
        fft_out = torch.fft.fft(hidden_masked.float(), dim=1).real.to(hidden.dtype)
        
        # 3. Residual + LayerNorm
        h_res = self.norm1(hidden + fft_out)
        
        # 4. FFN + Residual + LayerNorm
        h_ffn = self.ffn(h_res)
        h_out = self.norm2(h_res + h_ffn)
        
        # 5. Pooling enmascarado
        if self.pooling == 'cls':
            pooled = h_out[:, 0, :]
        else:
            pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.dropout(pooled))

# H3: Filtro Espectral Aprendible estilo GFNet
class HibridoH3_GFNet(nn.Module):
    def __init__(self, hf_tag, max_len=128, num_clases=3, pooling='cls', dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_tag)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len
        h_dim = self.encoder.config.hidden_size
        
        # Pesos complejos entrenables por frecuencia
        n_freq = max_len // 2 + 1
        self.weight_re = nn.Parameter(torch.ones(n_freq, h_dim) + torch.randn(n_freq, h_dim) * 0.02)
        self.weight_im = nn.Parameter(torch.randn(n_freq, h_dim) * 0.02)
        
        self.norm = nn.LayerNorm(h_dim)
        self.classifier = nn.Linear(h_dim, num_clases)
        
    def forward(self, in_ids, att_mask):
        outputs = self.encoder(input_ids=in_ids, attention_mask=att_mask)
        hidden = outputs.last_hidden_state
        B, L, D = hidden.shape
        
        # 1. Mascara de padding
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        hidden_masked = hidden * mask
        
        # 2. RFFT a lo largo de secuencia (dim=1)
        H_fft = torch.fft.rfft(hidden_masked.float(), dim=1)
        n_f = H_fft.shape[1]
        
        w_re = self.weight_re[:n_f, :].unsqueeze(0)
        w_im = self.weight_im[:n_f, :].unsqueeze(0)
        W_complex = torch.complex(w_re, w_im).to(H_fft.device)
        
        H_filt = H_fft * W_complex
        H_ifft = torch.fft.irfft(H_filt, n=L, dim=1).to(hidden.dtype)
        
        # 3. Residual + LayerNorm
        h_out = self.norm(hidden + H_ifft)
        
        # 4. Pooling enmascarado
        if self.pooling == 'cls':
            pooled = h_out[:, 0, :]
        else:
            pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.dropout(pooled))

# H4: Fusion Grafo SVD (subclase de H1 que procesa matriz suavizada)
class HibridoH4_GrafoSVD(HibridoH1_SVD):
    pass

# Helper de SVD Truncado acelerado en GPU con fallback automatico
class SVDTruncadoGPU:
    def __init__(self, n_components=300, random_state=SEMILLA):
        self.n_components = n_components
        self.random_state = random_state
        self.components_ = None
        self.fallback_svd = None

    def fit_transform(self, X_csr):
        N, V = X_csr.shape
        k_eff = min(self.n_components, N - 1, V - 1)
        if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3) >= 16.0):
            try:
                X_dense = torch.from_numpy(X_csr.astype(np.float32).toarray()).to(dispositivo)
                U, S, V_mat = torch.svd_lowrank(X_dense, q=k_eff, niter=3)
                self.components_ = V_mat.cpu().numpy().T  # shape (k_eff, V)
                S_tr = (U * S).cpu().numpy()
                del X_dense, U, S, V_mat
                torch.cuda.empty_cache()
                return S_tr
            except Exception as e:
                print(f"Aviso: SVD GPU fallo ({e}), recurriendo a TruncatedSVD.")
                
        self.fallback_svd = TruncatedSVD(n_components=k_eff, random_state=self.random_state)
        S_tr = self.fallback_svd.fit_transform(X_csr)
        self.components_ = self.fallback_svd.components_
        return S_tr

    def transform(self, X_csr):
        if X_csr is None:
            return None
        if self.components_ is not None:
            return (X_csr @ self.components_.T).astype(np.float32)
        elif self.fallback_svd is not None:
            return self.fallback_svd.transform(X_csr)
        raise RuntimeError("SVDTruncadoGPU no ha sido ajustado.")

# Construccion de grafo k-NN de terminos con similitud coseno acelerada en GPU
def grafo_knn_terminos_gpu(term_vecs_np, n_vecinos=10):
    V_terms = term_vecs_np.shape[0]
    k_vec = min(n_vecinos, V_terms - 1)
    if torch.cuda.is_available():
        try:
            tv_gpu = torch.from_numpy(term_vecs_np.astype(np.float32)).to(dispositivo)
            tv_gpu = torch.nn.functional.normalize(tv_gpu, p=2, dim=1)
            chunk_size = 4096
            row_indices = []
            col_indices = []
            for start_idx in range(0, V_terms, chunk_size):
                end_idx = min(start_idx + chunk_size, V_terms)
                chunk = tv_gpu[start_idx:end_idx]
                sim = torch.matmul(chunk, tv_gpu.t())
                diag_offset = torch.arange(end_idx - start_idx, device=dispositivo)
                sim[diag_offset, start_idx + diag_offset] = -2.0
                vals, idxs = torch.topk(sim, k=k_vec, dim=1)
                idxs_cpu = idxs.cpu().numpy()
                r_idxs = np.repeat(np.arange(start_idx, end_idx), k_vec)
                c_idxs = idxs_cpu.flatten()
                row_indices.append(r_idxs)
                col_indices.append(c_idxs)
            row_indices = np.concatenate(row_indices)
            col_indices = np.concatenate(col_indices)
            data_vals = np.ones(len(row_indices), dtype=np.float32)
            A_gr = sp.csr_matrix((data_vals, (row_indices, col_indices)), shape=(V_terms, V_terms))
            del tv_gpu
            torch.cuda.empty_cache()
            return A_gr
        except Exception as e:
            print(f"Aviso: Grafo GPU fallo ({e}), recurriendo a NearestNeighbors.")
            
    nn_graph = NearestNeighbors(n_neighbors=k_vec, metric='cosine', n_jobs=-1).fit(term_vecs_np)
    return nn_graph.kneighbors_graph(mode='connectivity')

# Utilidades de dataloader SVD para compatibilidad
def crear_dataloader_hibrido_svd(tokenizer, textos, svd_matrix, labels=None, batch_size=32, max_len=128, shuffle=False):
    enc = tokenizer(textos, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
    svd_t = torch.tensor(svd_matrix, dtype=torch.float)
    if labels is not None:
        dataset = TensorDataset(enc['input_ids'], enc['attention_mask'], svd_t, torch.tensor(labels, dtype=torch.long))
    else:
        dataset = TensorDataset(enc['input_ids'], enc['attention_mask'], svd_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def predecir_hibrido_svd(modelo, dataloader, disp):
    modelo.eval()
    modelo.to(disp)
    preds = []
    with torch.no_grad():
        for lote in dataloader:
            in_ids = lote[0].to(disp)
            att_mask = lote[1].to(disp)
            svd_f = lote[2].to(disp)
            logits = modelo(in_ids, att_mask, svd_f)
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.array(preds)

# Bucle de ejecucion de los 4 hibridos en los 10 folds
if EJECUTAR_BLOQUE_C:
    print(f"\\nIniciando evaluacion de Modelos Hibridos H1-H4 en {FOLDS} folds (GPU Resident + AMP BF16)...")
    minilm_tag = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Configuracion base obtenida del Bloque B
    cfg_base_h = top_3_configs[0] if (EJECUTAR_BLOQUE_B and 'top_3_configs' in locals()) else {
        "learning_rate": 3e-5, "batch_size": BATCH_SIZE_TRANSFORMER, "max_length": MAX_LENGTH_TRANSFORMER,
        "dropout": 0.1, "pooling": "cls", "class_weight": "balanced", "warmup_ratio": 0.06
    }
    
    tokens = obtener_tensores_tokenizados(minilm_tag, int(cfg_base_h["max_length"]))
    dev_ids = tokens['dev_ids']
    dev_mask = tokens['dev_mask']
    te_ids = tokens['te_ids']
    te_mask = tokens['te_mask']
    o927_ids = tokens['o927_ids']
    o927_mask = tokens['o927_mask']
    o492_ids = tokens['o492_ids']
    o492_mask = tokens['o492_mask']
    
    y_dev_gpu = torch.as_tensor(y_desarrollo, dtype=torch.long, device=dispositivo)
    
    for fold, (train_idx, val_idx) in enumerate(folds_indices, 1):
        if all(fold_ya_procesado("Bloque C", cid_h, fold) for cid_h in ["hibrido_h1_svd", "hibrido_h2_fourier", "hibrido_h3_gfnet", "hibrido_h4_grafo_svd"]):
            print(f"Bloque C - Fold {fold}/{len(folds_indices)} ya procesado para los 4 modelos hibridos. Omitiendo computo.")
            continue
            
        txt_tr = [textos_desarrollo[i] for i in train_idx]
        y_tr = y_desarrollo[train_idx]
        txt_vl = [textos_desarrollo[i] for i in val_idx]
        y_vl = y_desarrollo[val_idx]
        
        # 1. Ajuste estricto in-fold de TF-IDF y SVD para H1 (max_features acotado a 50k)
        k_svd = min(300, len(txt_tr) - 1)
        vec_h1 = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True, max_features=50000)
        X_tr_tfidf = vec_h1.fit_transform(txt_tr)
        X_vl_tfidf = vec_h1.transform(txt_vl)
        X_te_tfidf = vec_h1.transform(textos_prueba)
        X_o927_tfidf = vec_h1.transform(textos_oro_927) if REPORTAR_ORO_EN_MODELOS else None
        X_o492_tfidf = vec_h1.transform(textos_oro_492) if REPORTAR_ORO_EN_MODELOS else None
        
        svd_h1 = SVDTruncadoGPU(n_components=min(k_svd, X_tr_tfidf.shape[1] - 1), random_state=SEMILLA)
        S_tr_h1 = svd_h1.fit_transform(X_tr_tfidf)
        S_vl_h1 = svd_h1.transform(X_vl_tfidf)
        S_te_h1 = svd_h1.transform(X_te_tfidf)
        S_o927_h1 = svd_h1.transform(X_o927_tfidf) if REPORTAR_ORO_EN_MODELOS else None
        S_o492_h1 = svd_h1.transform(X_o492_tfidf) if REPORTAR_ORO_EN_MODELOS else None
        svd_dim_h1 = S_tr_h1.shape[1]
        
        # 2. Ajuste estricto in-fold de Grafo de terminos y SVD para H4
        k_term = min(100, X_tr_tfidf.shape[1] - 1)
        svd_t = SVDTruncadoGPU(n_components=k_term, random_state=SEMILLA)
        _ = svd_t.fit_transform(X_tr_tfidf)
        term_vecs = svd_t.components_.T
        
        n_vecinos = min(10, term_vecs.shape[0] - 1)
        A_gr = grafo_knn_terminos_gpu(term_vecs, n_vecinos=n_vecinos)
        W_gr = 0.5 * (A_gr + A_gr.T)
        W_gr.setdiag(0)
        W_gr.eliminate_zeros()
        
        deg = np.array(W_gr.sum(axis=1)).flatten()
        deg_inv_sqrt = np.zeros_like(deg)
        mask_d = deg > 0
        deg_inv_sqrt[mask_d] = 1.0 / np.sqrt(deg[mask_d])
        D_inv_sqrt = sp.diags(deg_inv_sqrt)
        L_norm = sp.eye(W_gr.shape[0]) - D_inv_sqrt @ W_gr @ D_inv_sqrt
        
        # Suavizado espectral X' = X(I - alpha*L_norm)
        H_filter = sp.eye(W_gr.shape[0]) - 0.3 * L_norm
        X_tr_smooth = X_tr_tfidf @ H_filter
        X_vl_smooth = X_vl_tfidf @ H_filter
        X_te_smooth = X_te_tfidf @ H_filter
        X_o927_smooth = X_o927_tfidf @ H_filter if REPORTAR_ORO_EN_MODELOS else None
        X_o492_smooth = X_o492_tfidf @ H_filter if REPORTAR_ORO_EN_MODELOS else None
        
        svd_h4 = SVDTruncadoGPU(n_components=min(k_svd, X_tr_smooth.shape[1] - 1), random_state=SEMILLA)
        S_tr_h4 = svd_h4.fit_transform(X_tr_smooth)
        S_vl_h4 = svd_h4.transform(X_vl_smooth)
        S_te_h4 = svd_h4.transform(X_te_smooth)
        S_o927_h4 = svd_h4.transform(X_o927_smooth) if REPORTAR_ORO_EN_MODELOS else None
        S_o492_h4 = svd_h4.transform(X_o492_smooth) if REPORTAR_ORO_EN_MODELOS else None
        svd_dim_h4 = S_tr_h4.shape[1]
        
        # Tensores SVD en GPU
        S_tr_h1_gpu = torch.from_numpy(S_tr_h1.astype(np.float32)).to(dispositivo)
        S_vl_h1_gpu = torch.from_numpy(S_vl_h1.astype(np.float32)).to(dispositivo)
        S_te_h1_gpu = torch.from_numpy(S_te_h1.astype(np.float32)).to(dispositivo)
        S_o927_h1_gpu = torch.from_numpy(S_o927_h1.astype(np.float32)).to(dispositivo) if S_o927_h1 is not None else None
        S_o492_h1_gpu = torch.from_numpy(S_o492_h1.astype(np.float32)).to(dispositivo) if S_o492_h1 is not None else None
        
        S_tr_h4_gpu = torch.from_numpy(S_tr_h4.astype(np.float32)).to(dispositivo)
        S_vl_h4_gpu = torch.from_numpy(S_vl_h4.astype(np.float32)).to(dispositivo)
        S_te_h4_gpu = torch.from_numpy(S_te_h4.astype(np.float32)).to(dispositivo)
        S_o927_h4_gpu = torch.from_numpy(S_o927_h4.astype(np.float32)).to(dispositivo) if S_o927_h4 is not None else None
        S_o492_h4_gpu = torch.from_numpy(S_o492_h4.astype(np.float32)).to(dispositivo) if S_o492_h4 is not None else None
        
        # Split interno estratificado del 10% para early stopping
        sub_tr_local, sub_es_local = train_test_split(np.arange(len(train_idx)), test_size=0.10, stratify=y_tr, random_state=SEMILLA)
        sub_tr_idx = train_idx[sub_tr_local]
        sub_es_idx = train_idx[sub_es_local]
        sub_tr_idx_t = torch.as_tensor(sub_tr_idx, dtype=torch.long, device=dispositivo)
        sub_es_idx_t = torch.as_tensor(sub_es_idx, dtype=torch.long, device=dispositivo)
        val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=dispositivo)
        
        pesos_f = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_desarrollo[sub_tr_idx])
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(pesos_f, dtype=torch.float).to(dispositivo))
        
        # Lista de hibridos a entrenar en este fold
        hibridos_loop = [
            ("H1: Fusion TF-IDF SVD", "hibrido_h1_svd", "svd", HibridoH1_SVD(minilm_tag, svd_dim=svd_dim_h1, pooling=cfg_base_h["pooling"], dropout=cfg_base_h["dropout"]), S_tr_h1_gpu, S_vl_h1_gpu, S_te_h1_gpu, S_o927_h1_gpu, S_o492_h1_gpu),
            ("H2: Fourier FNet", "hibrido_h2_fourier", "seq", HibridoH2_Fourier(minilm_tag, pooling=cfg_base_h["pooling"], dropout=cfg_base_h["dropout"]), None, None, None, None, None),
            ("H3: GFNet Aprendible", "hibrido_h3_gfnet", "seq", HibridoH3_GFNet(minilm_tag, max_len=cfg_base_h["max_length"], pooling=cfg_base_h["pooling"], dropout=cfg_base_h["dropout"]), None, None, None, None, None),
            ("H4: Fusion Grafo SVD", "hibrido_h4_grafo_svd", "svd", HibridoH4_GrafoSVD(minilm_tag, svd_dim=svd_dim_h4, pooling=cfg_base_h["pooling"], dropout=cfg_base_h["dropout"]), S_tr_h4_gpu, S_vl_h4_gpu, S_te_h4_gpu, S_o927_h4_gpu, S_o492_h4_gpu),
        ]
        
        for nom_hib, cid_hib, tipo_lote, mod_hib, s_tr_gpu, s_vl_gpu, s_te_gpu, s_o927_gpu, s_o492_gpu in hibridos_loop:
            if fold_ya_procesado("Bloque C", cid_hib, fold):
                continue
                
            mod_hib = mod_hib.to(dispositivo)
            use_fused = torch.cuda.is_available()
            try:
                opt_hib = torch.optim.AdamW(mod_hib.parameters(), lr=cfg_base_h["learning_rate"], weight_decay=0.01, fused=use_fused)
            except TypeError:
                opt_hib = torch.optim.AdamW(mod_hib.parameters(), lr=cfg_base_h["learning_rate"], weight_decay=0.01)
                
            n_batches_h = (len(sub_tr_idx) + cfg_base_h["batch_size"] - 1) // cfg_base_h["batch_size"]
            steps_hib = n_batches_h * EPOCHS_TRANSFORMER_CONFIRMACION
            sch_hib = get_linear_schedule_with_warmup(opt_hib, num_warmup_steps=int(steps_hib * 0.06), num_training_steps=steps_hib)
            
            s_sub_tr = s_tr_gpu[sub_tr_local] if s_tr_gpu is not None else None
            s_sub_es = s_tr_gpu[sub_es_local] if s_tr_gpu is not None else None
            
            mejor_es_f1 = -1.0
            best_state = None
            paciencia = 1
            epocas_sin_mejora = 0
            paso_h = 0
            
            mod_hib.train()
            for ep in range(EPOCHS_TRANSFORMER_CONFIRMACION):
                for b_ids, b_mask, b_lbl, b_svd in iterar_lotes_gpu(dev_ids, dev_mask, y_dev_gpu, indices=sub_tr_idx_t, batch_size=cfg_base_h["batch_size"], shuffle=True, svd_gpu=s_sub_tr):
                    opt_hib.zero_grad()
                    with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', dtype=AMP_DTYPE, enabled=usar_fp16):
                        if tipo_lote == "svd":
                            logits = mod_hib(b_ids, b_mask, b_svd)
                        else:
                            logits = mod_hib(b_ids, b_mask)
                        loss = criterion(logits, b_lbl)
                    loss.backward()
                    opt_hib.step()
                    sch_hib.step()
                    paso_h += 1
                    if MAX_STEPS_TRANSFORMER > 0 and paso_h >= MAX_STEPS_TRANSFORMER:
                        break
                        
                # Early stopping interno
                p_es = predecir_gpu_rapido(mod_hib, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_sub_es, indices=sub_es_idx_t)
                f1_es = f1_score(y_desarrollo[sub_es_idx], p_es, average='macro', zero_division=0)
                if f1_es > mejor_es_f1:
                    mejor_es_f1 = f1_es
                    best_state = {k: v.detach().clone() for k, v in mod_hib.state_dict().items()}
                    epocas_sin_mejora = 0
                else:
                    epocas_sin_mejora += 1
                    if epocas_sin_mejora >= paciencia and MODO == "COMPLETO":
                        break
                        
                if MAX_STEPS_TRANSFORMER > 0 and paso_h >= MAX_STEPS_TRANSFORMER:
                    break
                    
            if best_state is not None:
                mod_hib.load_state_dict(best_state)
                
            # Evaluaciones en validacion, test, oro_927, oro_492
            p_vl = predecir_gpu_rapido(mod_hib, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_vl_gpu, indices=val_idx_t)
            p_te = predecir_gpu_rapido(mod_hib, te_ids, te_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_te_gpu)
            p_o927 = predecir_gpu_rapido(mod_hib, o927_ids, o927_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_o927_gpu) if REPORTAR_ORO_EN_MODELOS else None
            p_o492 = predecir_gpu_rapido(mod_hib, o492_ids, o492_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_o492_gpu) if REPORTAR_ORO_EN_MODELOS else None
            
            # CRITICAL BUG 1 FIX: Evaluacion en train genuina (no p_vl[:500]!)
            n_eval_tr = min(2000, len(train_idx))
            sub_tr_eval_idx_t = torch.as_tensor(train_idx[:n_eval_tr], dtype=torch.long, device=dispositivo)
            s_tr_eval = s_tr_gpu[:n_eval_tr] if s_tr_gpu is not None else None
            p_tr = predecir_gpu_rapido(mod_hib, dev_ids, dev_mask, batch_size=BATCH_SIZE_INFERENCIA, svd_gpu=s_tr_eval, indices=sub_tr_eval_idx_t)
            
            evals = [
                ("train", n_eval_tr, y_tr[:n_eval_tr], p_tr),
                ("val", len(val_idx), y_vl, p_vl),
                ("test", len(prueba_df), prueba_df['label'].values, p_te),
            ]
            if REPORTAR_ORO_EN_MODELOS:
                evals.append(("oro_927", len(gold_927), gold_927['label'].values, p_o927))
                evals.append(("oro_492", len(gold_492), gold_492['label'].values, p_o492))
                
            registrar_evaluaciones_fold("Bloque C", nom_hib, cid_hib, fold, evals)
            del mod_hib, opt_hib, sch_hib, best_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            
        print(f"  Fold {fold}/{FOLDS} hibridos procesado exitosamente.")
        monitor_hw.guardia_recursos(f"BloqueC_Fold_{fold}")
"""))

    # =========================================================================
    # Celda 16: Markdown - Estadistica Inferencial y Comparaciones Pareadas
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Analisis Estadistico Inferencial, Correccion de Holm y t de Nadeau-Bengio
Para validar rigurosamente si las mejoras observadas son estadisticamente significativas:
1. **Diferencias Pareadas fold a fold:** $\\Delta_i = F1_{candidato, i} - F1_{base, i}$ para $i=1,\\dots, J$.
2. **Prueba de Rangos con Signo de Wilcoxon:** Prueba no parametrica exacta de dos colas (`scipy.stats.wilcoxon`).
3. **Correccion de Holm por Familia de Comparaciones:** Control de la tasa de error por familia (FWER) dentro de cada bloque experimental.
4. **Prueba t Corregida de Nadeau y Bengio:** Ajuste para validacion cruzada donde los subconjuntos de entrenamiento se solapan:
   $$\\sigma_{NB}^2 = \\left(\\frac{1}{J} + \\frac{n_{val}}{n_{train}}\\right) s^2, \\quad t_{NB} = \\frac{\\bar{\\Delta}}{\\sqrt{\\sigma_{NB}^2}}$$
   con $J-1$ grados de libertad, evitando el optimismo espurio de la prueba t clasica."""))

    # =========================================================================
    # Celda 17: Codigo - Estadistica, Comparaciones Pareadas y Resumen de Modelos
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Implementacion de Holm y Nadeau-Bengio
def correccion_holm(p_valores):
    p_vals = np.asarray(p_valores, dtype=float)
    n = len(p_vals)
    if n == 0:
        return []
    orden = np.argsort(p_vals)
    p_ordenados = p_vals[orden]
    p_ajustados = np.empty(n, dtype=float)
    acum = 0.0
    for i, p in enumerate(p_ordenados):
        val = (n - i) * p
        acum = max(acum, val)
        p_ajustados[i] = min(1.0, acum)
    res = np.empty(n, dtype=float)
    res[orden] = p_ajustados
    return res

def test_nadeau_bengio(deltas, n_train_fold, n_val_fold):
    deltas = np.asarray(deltas, dtype=float)
    J = len(deltas)
    d_mean = float(np.mean(deltas))
    if J < 2:
        return d_mean, 0.0, np.nan, np.nan
    s2 = float(np.var(deltas, ddof=1))
    if s2 == 0:
        return d_mean, 0.0, 0.0, 1.0
    ratio = float(n_val_fold) / float(n_train_fold)
    var_nb = (1.0 / J + ratio) * s2
    t_nb = d_mean / np.sqrt(var_nb)
    p_nb = float(stats.t.sf(abs(t_nb), df=J - 1) * 2)
    return d_mean, float(np.sqrt(s2)), float(t_nb), p_nb

# Carga de metricas registradas para comparaciones
df_mf = pd.read_csv(ruta_metricas_folds)
filas_pareadas = []

# Pares de comparacion organizados por bloque
comparaciones_definidas = [
    # Bloque A (Base: RL v4.0)
    {"bloque": "Bloque A", "base_cid": "lr_v4_base", "cand_cid": e1ee_lr['configuracion_id'] if 'e1ee_lr' in locals() else "lr_cand_01", "base_nom": "TF-IDF + RL (v4.0)", "cand_nom": "TF-IDF + RL (1-EE)"},
    {"bloque": "Bloque A", "base_cid": "lr_v4_base", "cand_cid": e1ee_svm['configuracion_id'] if 'e1ee_svm' in locals() else "svm_cand_01", "base_nom": "TF-IDF + RL (v4.0)", "cand_nom": "TF-IDF + SVM lineal (1-EE)"},
    {"bloque": "Bloque A", "base_cid": "lr_v4_base", "cand_cid": e1ee_nb['configuracion_id'] if 'e1ee_nb' in locals() else "nb_cand_01", "base_nom": "TF-IDF + RL (v4.0)", "cand_nom": "TF-IDF + Naive Bayes (1-EE)"},
    
    # Bloque B (Base: MiniLM-L6 Defecto)
    {"bloque": "Bloque B", "base_cid": "tf_default_13oct", "cand_cid": top_3_configs[0]["config_id"] if 'top_3_configs' in locals() else "tf_cand_01", "base_nom": "MiniLM-L6 (Defecto)", "cand_nom": "MiniLM-L6 (Opt. Top 1)"},
    
    # Bloque C (Base: MiniLM-L6 Defecto o Top 1)
    {"bloque": "Bloque C", "base_cid": "tf_default_13oct", "cand_cid": "hibrido_h1_svd", "base_nom": "MiniLM-L6 Base", "cand_nom": "H1: Fusion TF-IDF SVD"},
    {"bloque": "Bloque C", "base_cid": "tf_default_13oct", "cand_cid": "hibrido_h2_fourier", "base_nom": "MiniLM-L6 Base", "cand_nom": "H2: Fourier FNet"},
    {"bloque": "Bloque C", "base_cid": "tf_default_13oct", "cand_cid": "hibrido_h3_gfnet", "base_nom": "MiniLM-L6 Base", "cand_nom": "H3: GFNet Aprendible"},
    {"bloque": "Bloque C", "base_cid": "tf_default_13oct", "cand_cid": "hibrido_h4_grafo_svd", "base_nom": "MiniLM-L6 Base", "cand_nom": "H4: Fusion Grafo SVD"},
]

val_df_mf = df_mf[df_mf['conjunto'] == 'val']

for comp in comparaciones_definidas:
    bloque = comp["bloque"]
    b_cid = comp["base_cid"]
    c_cid = comp["cand_cid"]
    
    sub_b = val_df_mf[val_df_mf['configuracion_id'] == b_cid].sort_values(by='fold')
    sub_c = val_df_mf[val_df_mf['configuracion_id'] == c_cid].sort_values(by='fold')
    
    if len(sub_b) > 0 and len(sub_c) > 0:
        folds_comunes = sorted(list(set(sub_b['fold']).intersection(set(sub_c['fold']))))
        f1_b = [sub_b[sub_b['fold'] == f]['f1_macro'].iloc[0] for f in folds_comunes]
        f1_c = [sub_c[sub_c['fold'] == f]['f1_macro'].iloc[0] for f in folds_comunes]
        deltas = np.array(f1_c) - np.array(f1_b)
        
        # Wilcoxon
        if len(deltas) >= 5 and np.any(deltas != 0):
            try:
                w_stat, p_w = stats.wilcoxon(deltas, alternative='two-sided')
            except Exception:
                w_stat, p_w = np.nan, np.nan
        else:
            w_stat, p_w = np.nan, np.nan
            
        n_tr = len(textos_desarrollo) * (FOLDS - 1) / FOLDS
        n_vl = len(textos_desarrollo) / FOLDS
        d_mean, d_std, t_nb, p_nb = test_nadeau_bengio(deltas, n_tr, n_vl)
        
        filas_pareadas.append({
            "bloque": bloque,
            "base": comp["base_nom"],
            "base_cid": b_cid,
            "candidato": comp["cand_nom"],
            "candidato_cid": c_cid,
            "n_folds": len(deltas),
            "delta_media": round(d_mean, 4),
            "delta_std": round(d_std, 4),
            "wilcoxon_stat": w_stat,
            "wilcoxon_p_valor": p_w,
            "t_nadeau_bengio": round(t_nb, 4) if pd.notna(t_nb) else np.nan,
            "p_nadeau_bengio": round(p_nb, 4) if pd.notna(p_nb) else np.nan
        })

df_pareadas = pd.DataFrame(filas_pareadas)

# Correccion de Holm por familia (bloque)
if len(df_pareadas) > 0:
    df_pareadas['p_holm'] = np.nan
    for blq in df_pareadas['bloque'].unique():
        idx_blq = df_pareadas[df_pareadas['bloque'] == blq].index
        p_raw = df_pareadas.loc[idx_blq, 'wilcoxon_p_valor'].fillna(1.0).values
        df_pareadas.loc[idx_blq, 'p_holm'] = correccion_holm(p_raw)

ruta_pareadas = DIR_SALIDA / 'comparaciones_pareadas.csv'
df_pareadas.to_csv(ruta_pareadas, index=False, encoding='utf-8-sig')
print(f"Comparaciones pareadas guardadas en: {ruta_pareadas}")
print(df_pareadas[['bloque', 'base', 'candidato', 'delta_media', 'delta_std', 't_nadeau_bengio', 'p_nadeau_bengio']].to_string(index=False))

# Generacion de resumen_modelos.csv consolidado
filas_resumen = []
for cid in df_mf['configuracion_id'].unique():
    sub_c = df_mf[df_mf['configuracion_id'] == cid]
    nom_m = sub_c['modelo'].iloc[0]
    blq = sub_c['bloque'].iloc[0]
    for conj in ['train', 'val', 'test', 'oro_927', 'oro_492']:
        sub_cj = sub_c[sub_c['conjunto'] == conj]
        if len(sub_cj) > 0:
            filas_resumen.append({
                "bloque": blq,
                "modelo": nom_m,
                "configuracion_id": cid,
                "conjunto": conj,
                "n_casos": sub_cj['n'].iloc[0],
                "f1_macro_media": round(sub_cj['f1_macro'].mean(), 4),
                "f1_macro_std": round(sub_cj['f1_macro'].std(), 4),
                "exactitud_media": round(sub_cj['exactitud'].mean(), 4),
                "exactitud_std": round(sub_cj['exactitud'].std(), 4),
                "kappa_media": round(sub_cj['kappa'].mean(), 4),
                "kappa_std": round(sub_cj['kappa'].std(), 4)
            })

df_resumen_modelos = pd.DataFrame(filas_resumen)
ruta_resumen = DIR_SALIDA / 'resumen_modelos.csv'
df_resumen_modelos.to_csv(ruta_resumen, index=False, encoding='utf-8-sig')
print(f"\\nResumen de modelos generado en: {ruta_resumen}")
"""))

    # =========================================================================
    # Celda 18: Codigo - Medicion Dinamica de Costo Computacional
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Medicion dinamica de costo computacional (Parametros, Tamano MB y Latencia CPU)
print("Midiendo costos computacionales en CPU sobre 200 resenas de prueba...")
textos_costo = prueba_df['text'].iloc[:200].tolist()
dir_tmp_costo = DIR_SALIDA / 'temp_medicion_costos'
dir_tmp_costo.mkdir(parents=True, exist_ok=True)

filas_costo = []

# 1. Costo Regresion Logistica (v4.0)
vec_c = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True).fit(desarrollo_df['text'].iloc[:1000])
clf_lr_c = LogisticRegression(C=4.0, max_iter=1000).fit(vec_c.transform(desarrollo_df['text'].iloc[:1000]), y_desarrollo[:1000])
p_dump = dir_tmp_costo / "lr_costo.joblib"
joblib.dump((vec_c, clf_lr_c), p_dump)
tam_lr_mb = p_dump.stat().st_size / (1024 * 1024)
p_dump.unlink()

_ = clf_lr_c.predict(vec_c.transform(textos_costo[:5]))
t0 = time.perf_counter()
_ = clf_lr_c.predict(vec_c.transform(textos_costo))
t1 = time.perf_counter()
lat_lr = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "TF-IDF + Regresion Logistica",
    "configuracion_id": "lr_v4_base",
    "tipo": "Lexico",
    "parametros": int(clf_lr_c.coef_.size + clf_lr_c.intercept_.size),
    "tamano_mb": round(tam_lr_mb, 2),
    "latencia_cpu_ms": round(lat_lr, 3)
})

# 2. Costo MiniLM-L6 Base
mod_l6_cpu = AutoModelForSequenceClassification.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", num_labels=3).to('cpu')
mod_l6_cpu.eval()
tok_l6_cpu = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
n_p_l6 = sum(p.numel() for p in mod_l6_cpu.parameters())
dir_l6_tmp = dir_tmp_costo / "l6_tmp"
mod_l6_cpu.save_pretrained(dir_l6_tmp)
tam_l6_mb = sum(f.stat().st_size for f in dir_l6_tmp.glob("**/*") if f.is_file()) / (1024 * 1024)
shutil.rmtree(dir_l6_tmp, ignore_errors=True)

with torch.no_grad():
    inps_l6 = tok_l6_cpu(textos_costo, padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt')
    _ = mod_l6_cpu(**tok_l6_cpu(textos_costo[:5], padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt'))
    t0 = time.perf_counter()
    _ = mod_l6_cpu(**inps_l6)
    t1 = time.perf_counter()
lat_l6 = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "all-MiniLM-L6-v2",
    "configuracion_id": "tf_default_13oct",
    "tipo": "Transformer",
    "parametros": int(n_p_l6),
    "tamano_mb": round(tam_l6_mb, 2),
    "latencia_cpu_ms": round(lat_l6, 3)
})
del mod_l6_cpu

# Pipeline base SVD sobre 1000 textos para medicion de H1 y H4
X_c_tfidf_1k = vec_c.transform(desarrollo_df['text'].iloc[:1000])
k_svd_c = min(300, X_c_tfidf_1k.shape[1] - 1)
svd_c = TruncatedSVD(n_components=k_svd_c, random_state=SEMILLA).fit(X_c_tfidf_1k)

# 3. Costo H1: Fusion SVD (Medido de forma real y directa)
mod_h1_cpu = HibridoH1_SVD("sentence-transformers/all-MiniLM-L6-v2", svd_dim=k_svd_c).to('cpu')
mod_h1_cpu.eval()
n_p_h1 = sum(p.numel() for p in mod_h1_cpu.parameters())

p_pipe_h1 = dir_tmp_costo / "h1_pipeline.joblib"
joblib.dump((vec_c, svd_c), p_pipe_h1)
p_mod_h1 = dir_tmp_costo / "h1_mod.pt"
torch.save(mod_h1_cpu.state_dict(), p_mod_h1)
tam_h1_mb = (p_pipe_h1.stat().st_size + p_mod_h1.stat().st_size) / (1024 * 1024)
p_pipe_h1.unlink()
p_mod_h1.unlink()

_s5_h1 = torch.tensor(svd_c.transform(vec_c.transform(textos_costo[:5])), dtype=torch.float)
with torch.no_grad():
    _ = mod_h1_cpu(inps_l6['input_ids'][:5], inps_l6['attention_mask'][:5], _s5_h1)
t0 = time.perf_counter()
_X_tfidf_c = vec_c.transform(textos_costo)
_S_h1_c = svd_c.transform(_X_tfidf_c)
_S_h1_t = torch.tensor(_S_h1_c, dtype=torch.float)
with torch.no_grad():
    _ = mod_h1_cpu(inps_l6['input_ids'], inps_l6['attention_mask'], _S_h1_t)
t1 = time.perf_counter()
lat_h1 = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "H1: Fusion TF-IDF SVD",
    "configuracion_id": "hibrido_h1_svd",
    "tipo": "Hibrido",
    "parametros": int(n_p_h1),
    "tamano_mb": round(tam_h1_mb, 2),
    "latencia_cpu_ms": round(lat_h1, 3)
})
del mod_h1_cpu

# 4. Costo H2: Fourier FNet
mod_h2_cpu = HibridoH2_Fourier("sentence-transformers/all-MiniLM-L6-v2").to('cpu')
mod_h2_cpu.eval()
n_p_h2 = sum(p.numel() for p in mod_h2_cpu.parameters())
p_mod_h2 = dir_tmp_costo / "h2_mod.pt"
torch.save(mod_h2_cpu.state_dict(), p_mod_h2)
tam_h2_mb = (p_mod_h2.stat().st_size) / (1024 * 1024) + tam_l6_mb
p_mod_h2.unlink()

with torch.no_grad():
    _ = mod_h2_cpu(inps_l6['input_ids'][:5], inps_l6['attention_mask'][:5])
    t0 = time.perf_counter()
    _ = mod_h2_cpu(inps_l6['input_ids'], inps_l6['attention_mask'])
    t1 = time.perf_counter()
lat_h2 = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "H2: Fourier FNet",
    "configuracion_id": "hibrido_h2_fourier",
    "tipo": "Hibrido",
    "parametros": int(n_p_h2),
    "tamano_mb": round(tam_h2_mb, 2),
    "latencia_cpu_ms": round(lat_h2, 3)
})
del mod_h2_cpu

# 5. Costo H3: GFNet Aprendible
mod_h3_cpu = HibridoH3_GFNet("sentence-transformers/all-MiniLM-L6-v2", max_len=MAX_LENGTH_TRANSFORMER).to('cpu')
mod_h3_cpu.eval()
n_p_h3 = sum(p.numel() for p in mod_h3_cpu.parameters())
p_mod_h3 = dir_tmp_costo / "h3_mod.pt"
torch.save(mod_h3_cpu.state_dict(), p_mod_h3)
tam_h3_mb = (p_mod_h3.stat().st_size) / (1024 * 1024) + tam_l6_mb
p_mod_h3.unlink()

with torch.no_grad():
    _ = mod_h3_cpu(inps_l6['input_ids'][:5], inps_l6['attention_mask'][:5])
    t0 = time.perf_counter()
    _ = mod_h3_cpu(inps_l6['input_ids'], inps_l6['attention_mask'])
    t1 = time.perf_counter()
lat_h3 = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "H3: GFNet Aprendible",
    "configuracion_id": "hibrido_h3_gfnet",
    "tipo": "Hibrido",
    "parametros": int(n_p_h3),
    "tamano_mb": round(tam_h3_mb, 2),
    "latencia_cpu_ms": round(lat_h3, 3)
})
del mod_h3_cpu

# 6. Costo H4: Fusion Grafo SVD (Medido de forma real y directa)
k_term_c = min(100, X_c_tfidf_1k.shape[1] - 1)
svd_term_c = TruncatedSVD(n_components=k_term_c, random_state=SEMILLA).fit(X_c_tfidf_1k)
tv_c = svd_term_c.components_.T
nn_c = NearestNeighbors(n_neighbors=min(10, tv_c.shape[0] - 1), metric='cosine').fit(tv_c)
A_c = nn_c.kneighbors_graph(mode='connectivity')
W_c = 0.5 * (A_c + A_c.T)
W_c.setdiag(0)
W_c.eliminate_zeros()
deg_c = np.array(W_c.sum(axis=1)).flatten()
deg_inv_sqrt_c = np.zeros_like(deg_c)
mask_d_c = deg_c > 0
deg_inv_sqrt_c[mask_d_c] = 1.0 / np.sqrt(deg_c[mask_d_c])
D_inv_sqrt_c = sp.diags(deg_inv_sqrt_c)
L_norm_c = sp.eye(W_c.shape[0]) - D_inv_sqrt_c @ W_c @ D_inv_sqrt_c
H_filter_c = sp.eye(W_c.shape[0]) - 0.3 * L_norm_c
X_smooth_c = X_c_tfidf_1k @ H_filter_c
svd_h4_c = TruncatedSVD(n_components=k_svd_c, random_state=SEMILLA).fit(X_smooth_c)

mod_h4_cpu = HibridoH4_GrafoSVD("sentence-transformers/all-MiniLM-L6-v2", svd_dim=k_svd_c).to('cpu')
mod_h4_cpu.eval()
n_p_h4 = sum(p.numel() for p in mod_h4_cpu.parameters())

p_pipe_h4 = dir_tmp_costo / "h4_pipeline.joblib"
joblib.dump((vec_c, H_filter_c, svd_h4_c), p_pipe_h4)
p_mod_h4 = dir_tmp_costo / "h4_mod.pt"
torch.save(mod_h4_cpu.state_dict(), p_mod_h4)
tam_h4_mb = (p_pipe_h4.stat().st_size + p_mod_h4.stat().st_size) / (1024 * 1024)
p_pipe_h4.unlink()
p_mod_h4.unlink()

_s5_h4 = torch.tensor(svd_h4_c.transform(vec_c.transform(textos_costo[:5]) @ H_filter_c), dtype=torch.float)
with torch.no_grad():
    _ = mod_h4_cpu(inps_l6['input_ids'][:5], inps_l6['attention_mask'][:5], _s5_h4)
t0 = time.perf_counter()
_X_tfidf_c4 = vec_c.transform(textos_costo)
_X_smooth_c4 = _X_tfidf_c4 @ H_filter_c
_S_h4_c = svd_h4_c.transform(_X_smooth_c4)
_S_h4_t = torch.tensor(_S_h4_c, dtype=torch.float)
with torch.no_grad():
    _ = mod_h4_cpu(inps_l6['input_ids'], inps_l6['attention_mask'], _S_h4_t)
t1 = time.perf_counter()
lat_h4 = ((t1 - t0) * 1000.0) / len(textos_costo)

filas_costo.append({
    "modelo": "H4: Fusion Grafo SVD",
    "configuracion_id": "hibrido_h4_grafo_svd",
    "tipo": "Hibrido",
    "parametros": int(n_p_h4),
    "tamano_mb": round(tam_h4_mb, 2),
    "latencia_cpu_ms": round(lat_h4, 3)
})
del mod_h4_cpu

shutil.rmtree(dir_tmp_costo, ignore_errors=True)
df_costo = pd.DataFrame(filas_costo)
ruta_costo = DIR_SALIDA / 'costo_modelos.csv'
df_costo.to_csv(ruta_costo, index=False, encoding='utf-8-sig')
print(f"Costos computacionales guardados en: {ruta_costo}")
print(df_costo.to_string(index=False))
"""))

    # =========================================================================
    # Celda 19: Codigo - Manifiesto JSON y Exportacion Multi-Hoja a Excel
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# 1. Generacion del Manifiesto de Corrida
if 'monitor_hw' in locals():
    monitor_hw.guardia_recursos("Fin Experimento")
    monitor_hw.detener()

manifiesto = {
    "fecha_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "modo": MODO,
    "semilla": SEMILLA,
    "folds_cv": FOLDS,
    "folds_busqueda_transformer": FOLDS_BUSQUEDA_TRANSFORMER,
    "dispositivo": str(dispositivo),
    "gpu_nombre": nombre_gpu if 'nombre_gpu' in locals() else "N/A",
    "hash_folds_canonico_desarrollo": HASH_FOLDS_CANONICO,
    "hash_folds_activo": HASH_FOLDS_ACTIVO,
    "tamanos_conjuntos": {
        "corpus_total_linea_base": len(df_7b),
        "pseudoetiquetas_entrenamiento": len(entrenamiento),
        "desarrollo_efectivo": len(desarrollo_df),
        "prueba_interna_efectiva": len(prueba_df),
        "estandar_oro_oficial": len(gold_927),
        "estandar_oro_balanceado": len(gold_492),
        "textos_recuperados_desde_json": recuperados_desde_json,
        "textos_conservados_vacios": textos_vacios
    },
    "banderas_fuga": {
        "oro_en_entrenamiento": False,
        "oro_en_seleccion_hiperparametros": False,
        "test_en_seleccion_hiperparametros": False,
        "parada_temprana_en_val_fold": False,
        "estandar_oro_999_excluido": True,
        "vectorizador_en_train_fold_solamente": True
    },
    "telemetria": {
        "pico_vram_reservada_gb": round(monitor_hw.pico_vram_gb, 2) if 'monitor_hw' in locals() else None,
        "pico_ram_sistema_gb": round(monitor_hw.pico_ram_gb, 2) if 'monitor_hw' in locals() else None
    },
    "versiones_librerias": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": sys.modules['transformers'].__version__,
        "scikit_learn": sys.modules['sklearn'].__version__,
        "scipy": sys.modules['scipy'].__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__
    }
}

ruta_manifiesto = DIR_SALIDA / 'manifiesto_corrida.json'
with open(ruta_manifiesto, 'w', encoding='utf-8') as f:
    json.dump(manifiesto, f, indent=2, ensure_ascii=False)
print(f"Manifiesto guardado en: {ruta_manifiesto}")

# 2. Exportacion a Libro Excel Consolidado Multi-Hoja
ruta_excel = DIR_SALIDA / 'reporte_consolidado_reunion_2026_10_14.xlsx'
with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
    if Path(ruta_resumen).exists():
        pd.read_csv(ruta_resumen).to_excel(writer, sheet_name='Resumen_Modelos', index=False)
    if Path(ruta_metricas_folds).exists():
        pd.read_csv(ruta_metricas_folds).to_excel(writer, sheet_name='Metricas_Por_Fold', index=False)
    if (DIR_SALIDA / 'busqueda_clasicos.csv').exists():
        pd.read_csv(DIR_SALIDA / 'busqueda_clasicos.csv').to_excel(writer, sheet_name='Busqueda_Clasicos', index=False)
    if (DIR_SALIDA / 'curva_aprendizaje.csv').exists():
        pd.read_csv(DIR_SALIDA / 'curva_aprendizaje.csv').to_excel(writer, sheet_name='Curva_Aprendizaje', index=False)
    if (DIR_SALIDA / 'longitud_tokens.csv').exists():
        pd.read_csv(DIR_SALIDA / 'longitud_tokens.csv').to_excel(writer, sheet_name='Longitud_Tokens', index=False)
    if (DIR_SALIDA / 'busqueda_transformer.csv').exists():
        pd.read_csv(DIR_SALIDA / 'busqueda_transformer.csv').to_excel(writer, sheet_name='Busqueda_Transformer', index=False)
    if (DIR_SALIDA / 'importancia_hiperparametros.csv').exists():
        pd.read_csv(DIR_SALIDA / 'importancia_hiperparametros.csv').to_excel(writer, sheet_name='Importancia_HP', index=False)
    if (DIR_SALIDA / 'comparaciones_pareadas.csv').exists():
        pd.read_csv(DIR_SALIDA / 'comparaciones_pareadas.csv').to_excel(writer, sheet_name='Comparaciones_Pareadas', index=False)
    if (DIR_SALIDA / 'costo_modelos.csv').exists():
        pd.read_csv(DIR_SALIDA / 'costo_modelos.csv').to_excel(writer, sheet_name='Costo_Modelos', index=False)
    if (DIR_SALIDA / 'telemetria_recursos.csv').exists():
        pd.read_csv(DIR_SALIDA / 'telemetria_recursos.csv').to_excel(writer, sheet_name='Telemetria_GPU', index=False)

print(f"Libro Excel consolidado generado en: {ruta_excel}")
"""))

    # =========================================================================
    # Celda 20: Markdown - Generacion de Figuras de Publicacion (Paleta Sobria)
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Generacion de Figuras de Publicacion (300 DPI, Paleta Sobria)
Todas las figuras se construyen **exclusivamente leyendo los archivos CSV generados**, sin valores codificados a mano ni conclusiones subjetivas preconcebidas.
* Paleta armonica sobria: Azul profesional (`#2563EB`), Verde esmeralda (`#059669`), Ambar tostado (`#D97706`), Carmesi (`#DC2626`) y Slate (`#475569`).
* Resolucion optima de 300 DPI con tipografia legible y bordes nítidos."""))

    # =========================================================================
    # Celda 21: Codigo - Generacion de las 6 Figuras
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Configuracion sobria de matplotlib
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'axes.edgecolor': '#94A3B8',
    'axes.linewidth': 0.8
})

c_azul = "#2563EB"
c_verde = "#059669"
c_ambar = "#D97706"
c_rojo = "#DC2626"
c_slate = "#475569"

# -------------------------------------------------------------------------
# FIGURA 1: Brecha Train-Val antes y despues en Modelos Clasicos
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'busqueda_clasicos.csv').exists() and (DIR_SALIDA / 'resumen_modelos.csv').exists():
    fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=300)
    df_res = pd.read_csv(DIR_SALIDA / 'resumen_modelos.csv')
    
    # Modelos clasicos a comparar
    mod_clasicos = [
        "TF-IDF + Regresion Logistica (v4.0)",
        "TF-IDF + Regresion Logistica (1-EE)",
        "TF-IDF + SVM lineal (1-EE)",
        "TF-IDF + Naive Bayes (1-EE)"
    ]
    mods_presentes = [m for m in mod_clasicos if m in df_res['modelo'].unique()]
    
    x_p = np.arange(len(mods_presentes))
    ancho = 0.32
    
    f1_tr_vals = []
    f1_vl_vals = []
    
    for m in mods_presentes:
        tr_val = df_res[(df_res['modelo'] == m) & (df_res['conjunto'] == 'train')]['f1_macro_media']
        vl_val = df_res[(df_res['modelo'] == m) & (df_res['conjunto'] == 'val')]['f1_macro_media']
        f1_tr_vals.append(tr_val.iloc[0] * 100 if len(tr_val) > 0 else 0)
        f1_vl_vals.append(vl_val.iloc[0] * 100 if len(vl_val) > 0 else 0)
        
    b1 = ax1.bar(x_p - ancho/2, f1_tr_vals, ancho, label='Entrenamiento (Train)', color=c_slate, alpha=0.9, edgecolor='#1E293B')
    b2 = ax1.bar(x_p + ancho/2, f1_vl_vals, ancho, label='Validacion CV (Val)', color=c_azul, alpha=0.9, edgecolor='#1E3A8A')
    
    # Anotar la brecha
    for i, (tr, vl) in enumerate(zip(f1_tr_vals, f1_vl_vals)):
        diff = tr - vl
        ax1.text(x_p[i], max(tr, vl) + 1.5, f"Δ={diff:.1f}%", ha='center', fontsize=9, fontweight='bold', color=c_rojo if diff > 10 else c_verde)
        
    ax1.set_ylabel('F1-Score Macro (%)')
    ax1.set_title('Control de Sobreajuste en Modelos Clasicos: Brecha Train vs Val')
    ax1.set_xticks(x_p)
    ax1.set_xticklabels([m.replace("TF-IDF + ", "") for m in mods_presentes], rotation=15, ha='right')
    ax1.set_ylim(0, 110)
    ax1.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1')
    ax1.legend(loc='lower right', frameon=True, facecolor='#F8FAFC')
    plt.tight_layout()
    ruta_fig1 = DIR_SALIDA / '01_brecha_train_val_clasicos.png'
    plt.savefig(ruta_fig1, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figura 1 guardada: {ruta_fig1.name}")

# -------------------------------------------------------------------------
# FIGURA 2: Curvas de Aprendizaje (RL v4.0 vs RL 1-EE)
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'curva_aprendizaje.csv').exists():
    fig, ax2 = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    df_curva = pd.read_csv(DIR_SALIDA / 'curva_aprendizaje.csv')
    
    modelos_c = df_curva['modelo'].unique()
    colores_c = [c_slate, c_azul]
    estilos_c = ['--', '-']
    
    for i, m in enumerate(modelos_c):
        sub_m = df_curva[df_curva['modelo'] == m]
        agg = sub_m.groupby('fraccion').agg({'f1_train': 'mean', 'f1_val': 'mean'}).reset_index()
        
        pct_x = agg['fraccion'] * 100
        ax2.plot(pct_x, agg['f1_train'] * 100, label=f"{m} (Train)", linestyle='--', color=colores_c[i % 2], marker='s', alpha=0.8)
        ax2.plot(pct_x, agg['f1_val'] * 100, label=f"{m} (Val)", linestyle='-', color=colores_c[i % 2], marker='o', linewidth=2)
        
    ax2.set_xlabel('Porcentaje de Datos de Entrenamiento (%)')
    ax2.set_ylabel('F1-Score Macro (%)')
    ax2.set_title('Curvas de Aprendizaje: Comportamiento de la Brecha al Incrementar Datos')
    ax2.grid(True, linestyle='--', alpha=0.5, color='#CBD5E1')
    ax2.legend(loc='lower right', frameon=True, facecolor='#F8FAFC')
    plt.tight_layout()
    ruta_fig2 = DIR_SALIDA / '02_curva_aprendizaje.png'
    plt.savefig(ruta_fig2, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figura 2 guardada: {ruta_fig2.name}")

# -------------------------------------------------------------------------
# FIGURA 3: F1 Val por Configuracion en Busqueda de Transformers
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'busqueda_transformer.csv').exists():
    fig, ax3 = plt.subplots(figsize=(9, 4.5), dpi=300)
    df_btf = pd.read_csv(DIR_SALIDA / 'busqueda_transformer.csv').sort_values(by='f1_val_media', ascending=True)
    
    y_pos = np.arange(len(df_btf))
    ax3.barh(y_pos, df_btf['f1_val_media'] * 100, xerr=df_btf['f1_val_std'] * 100, capsize=3, color=c_azul, alpha=0.85, edgecolor='#1E3A8A')
    
    ax3.set_xlabel('F1-Score Macro de Validacion (%)')
    ax3.set_title('Exploracion de Hiperparametros en all-MiniLM-L6-v2 (Etapa 1)')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(df_btf['config_id'], fontsize=8)
    ax3.grid(axis='x', linestyle='--', alpha=0.5, color='#CBD5E1')
    plt.tight_layout()
    ruta_fig3 = DIR_SALIDA / '03_busqueda_transformer_f1_val.png'
    plt.savefig(ruta_fig3, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figura 3 guardada: {ruta_fig3.name}")

# -------------------------------------------------------------------------
# FIGURA 4: Importancia de Hiperparametros en Transformers
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'importancia_hiperparametros.csv').exists():
    fig, ax4 = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    df_imp = pd.read_csv(DIR_SALIDA / 'importancia_hiperparametros.csv').sort_values(by='importancia', ascending=True)
    
    y_p = np.arange(len(df_imp))
    ax4.barh(y_p, df_imp['importancia'], color=c_verde, alpha=0.85, edgecolor='#065F46')
    ax4.set_xlabel('Importancia Relativa (Random Forest Regressor)')
    ax4.set_title('Importancia Relativa de Hiperparametros en Rendimiento de MiniLM')
    ax4.set_yticks(y_p)
    ax4.set_yticklabels(df_imp['hiperparametro'], fontsize=8.5)
    ax4.grid(axis='x', linestyle='--', alpha=0.5, color='#CBD5E1')
    plt.tight_layout()
    ruta_fig4 = DIR_SALIDA / '04_importancia_hiperparametros.png'
    plt.savefig(ruta_fig4, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figura 4 guardada: {ruta_fig4.name}")

# -------------------------------------------------------------------------
# FIGURA 5: Deltas de Hibridos Transformer + Espectral
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'comparaciones_pareadas.csv').exists():
    fig, ax5 = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    df_par = pd.read_csv(DIR_SALIDA / 'comparaciones_pareadas.csv')
    df_hib_p = df_par[df_par['bloque'] == 'Bloque C']
    
    if len(df_hib_p) > 0:
        x_h = np.arange(len(df_hib_p))
        d_vals = df_hib_p['delta_media'] * 100
        d_errs = df_hib_p['delta_std'] * 100
        
        colores_h = [c_verde if d >= 0 else c_rojo for d in d_vals]
        b_h = ax5.bar(x_h, d_vals, yerr=d_errs, capsize=4, color=colores_h, alpha=0.85, edgecolor='#1E293B')
        ax5.axhline(0, color='#0F172A', linewidth=1.2, linestyle='--')
        
        for bar, val in zip(b_h, d_vals):
            offset = 0.3 if val >= 0 else -0.8
            ax5.text(bar.get_x() + bar.get_width()/2., val + offset, f"{val:+.2f}%", ha='center', fontsize=9, fontweight='bold')
            
        ax5.set_ylabel('Δ F1-Score Macro (%) frente a Base')
        ax5.set_title('Aporte Marginal de Modelos Hibridos Transformer-Espectrales')
        ax5.set_xticks(x_h)
        ax5.set_xticklabels(df_hib_p['candidato'], rotation=15, ha='right')
        ax5.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1')
        plt.tight_layout()
        ruta_fig5 = DIR_SALIDA / '05_hibridos_deltas.png'
        plt.savefig(ruta_fig5, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Figura 5 guardada: {ruta_fig5.name}")

# -------------------------------------------------------------------------
# FIGURA 6: F1 Macro vs Latencia CPU
# -------------------------------------------------------------------------
if (DIR_SALIDA / 'costo_modelos.csv').exists() and (DIR_SALIDA / 'resumen_modelos.csv').exists():
    fig, ax6 = plt.subplots(figsize=(9, 4.8), dpi=300)
    df_costo = pd.read_csv(DIR_SALIDA / 'costo_modelos.csv')
    df_res_val = pd.read_csv(DIR_SALIDA / 'resumen_modelos.csv')
    df_res_val = df_res_val[df_res_val['conjunto'] == 'val']
    
    colores_tipo = {"Lexico": c_azul, "Transformer": c_verde, "Hibrido": c_ambar}
    marcadores_tipo = {"Lexico": 'o', "Transformer": '^', "Hibrido": 's'}
    
    puntos_graficados = 0
    for _, fila in df_costo.iterrows():
        nom = fila['modelo']
        tpo = fila['tipo']
        cid = str(fila.get('configuracion_id', ''))
        
        # Emparejar preferentemente por configuracion_id exacto, o por coincidencia de modelo
        sub_m = df_res_val[df_res_val['configuracion_id'] == cid]
        if len(sub_m) == 0:
            sub_m = df_res_val[df_res_val['modelo'] == nom]
        if len(sub_m) == 0:
            sub_m = df_res_val[df_res_val['modelo'].str.contains(nom[:10], regex=False)]
            
        if len(sub_m) == 0:
            print(f"Advertencia: Modelo {nom} ({cid}) no encontrado en resumen_modelos.csv para Figura 6.")
            continue
            
        f1_val = sub_m['f1_macro_media'].iloc[0] * 100
        lat_ms = fila['latencia_cpu_ms']
        
        ax6.scatter(lat_ms, f1_val, s=120, color=colores_tipo.get(tpo, c_slate),
                    marker=marcadores_tipo.get(tpo, 'o'), label=tpo, edgecolor='#1E293B', alpha=0.9)
        ax6.annotate(nom, (lat_ms, f1_val), textcoords="offset points", xytext=(8, 4), fontsize=8)
        puntos_graficados += 1
        
    # Eliminar etiquetas duplicadas en leyenda
    handles, labels = ax6.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax6.legend(by_label.values(), by_label.keys(), loc='lower right', frameon=True, facecolor='#F8FAFC')
    
    ax6.set_xlabel('Latencia de Inferencia en CPU (ms / resena)')
    ax6.set_ylabel('F1-Score Macro de Validacion (%)')
    ax6.set_title('Compromiso entre Rendimiento Predictivo y Latencia Computacional')
    ax6.grid(True, linestyle='--', alpha=0.5, color='#CBD5E1')
    plt.tight_layout()
    ruta_fig6 = DIR_SALIDA / '06_f1_vs_latencia_cpu.png'
    plt.savefig(ruta_fig6, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figura 6 guardada: {ruta_fig6.name}")
"""))

    # =========================================================================
    # Celda 22: Markdown - Conclusiones Experimentales Basadas en Métricas Medidas
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Conclusiones Metodologicas y Resumen de Hallazgos
* Las conclusiones y discusiones cuantitativas se fundamentan exclusivamente en las metricas registradas en `resumen_modelos.csv` y `comparaciones_pareadas.csv`.
* La regla 1-EE permite identificar de manera objetiva si existe una configuracion clasica que reduzca sustancialmente la brecha de sobreajuste ($F1_{train} - F1_{val}$) sin degradar la capacidad de discriminacion en validacion.
* La comparacion pareada con la correccion de Nadeau y Bengio y el ajuste de Holm proporciona el soporte estadistico formal para determinar si los modelos hibridos transformer-espectrales aportan una ganancia significativa frente al codificador base."""))

    nb.cells = celdas
    return nb


def verificar_ast_cuaderno(nb):
    print("Verificando sintaxis AST de todas las celdas de codigo...")
    for idx, celda in enumerate(nb.cells):
        if celda.cell_type == 'code':
            try:
                ast.parse(celda.source)
            except SyntaxError as e:
                print(f"Error de sintaxis AST en celda {idx}:\\n{e}")
                print(f"Codigo conflictivo:\\n{celda.source}")
                raise e
    print("Verificacion AST completada exitosamente. Todas las celdas tienen sintaxis valida.")


def main():
    raiz = Path(__file__).resolve().parents[2]
    dir_destino = raiz / "notebooks/05_ajuste_e_hibridos"
    dir_destino.mkdir(parents=True, exist_ok=True)
    
    ruta_nb = dir_destino / "experimento_colab_reunion_2026_10_14.ipynb"
    
    nb = crear_cuaderno()
    verificar_ast_cuaderno(nb)
    
    with open(ruta_nb, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
        
    print(f"Cuaderno generado exitosamente en: {ruta_nb}")
    print(f"Total de celdas creadas: {len(nb.cells)}")


if __name__ == "__main__":
    main()
