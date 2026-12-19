"""
Constructor del cuaderno de Google Colab y local para la tesis:
notebooks/04_transformers/experimento_colab_reunion_2026_10_07.ipynb

Implementa el protocolo acordado en la reunion del 7 de octubre de 2026:
- Mini-estudio de modelos pequenos (9 modelos en 3 familias: Lexico, Embeddings congelados, Ajuste fino).
- Contrato estricto anti-fuga:
  * Pseudoetiquetas: 57,181 casos provenientes del ensamble 7B-9B (Qwen2.5-7B + Llama3.1-8B + Gemma2-9B).
  * Split 80/20: 45,744 desarrollo y 11,437 prueba interna con semilla 42.
  * Estandar de oro humano (927 y 492 balanceado): solo para evaluar el pseudoetiquetado y como prueba externa ciega.
  * Exclusion del conjunto Gemini 999 por solapamiento con entrenamiento.
  * Manejo de 102 textos nulos (17 recuperados del JSON, 85 conservados como vacios).
- Validacion cruzada estratificada con ajuste in-fold estricto.
- Cache de embeddings congelados en disco (.npy).
- Medicion dinamica de parametros, tamano MB y latencia CPU (ms/resena).
- Modulo de ablacion espectral: SVD truncada, filtro pasa-bajas en grafo disperso de terminos y FFT2 token mixing estilo FNet.
- Exportacion a CSV utf-8-sig, Excel multi-hoja, manifiesto JSON y figuras de 300 DPI tramadas/escala de grises.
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
## Pipeline Experimental: Evaluacion de Modelos Compactos, Validacion Cruzada Estratificada (10 Folds) y Ablacion Espectral

* **Tesista:** Hugo Emiliano Vargas Briones
* **Directores:** Dr. Jose Lazaro Martinez Rodriguez y Dr. Melesio Crespo Sanchez
* **Fecha:** Octubre 2026
* **Entorno de ejecucion:** Google Colab (GPU) o Local (`conda activate data_mining`)

---

### Contrato Experimental y Marco Metodologico

1. **Fuente de Pseudoetiquetas:**
   * Las pseudoetiquetas provienen del ensamble mayoritario de estudiantes 7B-9B (`Qwen2.5-7B`, `Llama3.1-8B` y `Gemma2-9B`), almacenado en `datos/etiquetados/linea_base_estudiantes_7b_9b.csv` (`voto_ensamble_alumnos`).
   * Se excluyen rigurosamente las 927 resenas con consenso humano, dejando exactamente **57,181 pseudoetiquetas** para entrenamiento y evaluacion interna.
   * La particion estratificada 80/20 (semilla 42) produce **45,744 casos de desarrollo** y **11,437 casos de prueba interna**.
   * **Control de textos nulos:** Se identificaron 102 resenas con texto nulo en el archivo de estudiantes (todas con etiqueta `Neutral`). Se recuperaron 17 textos a partir de `resenas_llm_local_3clases.json` mediante concordancia por `idx`; los 85 casos restantes se conservan como cadenas vacias para no romper la dimensionalidad contractual del corpus (limitacion metodologica declarada).

2. **Aislamiento del Estandar de Oro Humano:**
   * El estandar de oro humano oficial consta de **927 resenas** (distribucion natural) y una muestra balanceada de **492 resenas** (164 por clase).
   * **Principio de no-fuga:** El estandar de oro se reserva exclusivamente para:
     * Evaluar la fidelidad del pseudoetiquetador frente al criterio humano (Seccion A).
     * Servir como prueba externa ciega informativa para los modelos entrenados (Seccion B), controlada por la bandera `REPORTAR_ORO_EN_MODELOS`.
     * **Nunca** se utiliza para entrenamiento, validacion cruzada, seleccion de hiperparametros, ajuste de vectorizadores ni calibracion de probabilidades.

3. **Exclusion del Estandar de Oro 999:**
   * El archivo historico `estandar_oro_999_balanceado.csv` queda **estrictamente excluido** debido a que fue generado sinteticamente mediante Gemini (no consenso humano) y 965 de sus 999 indices presentan solapamiento directo con el conjunto de entrenamiento de 57,181 resenas, lo que constituiria una grave fuga de datos.

4. **Condicion Linguistica:**
   * Se declara explicitamente que los formularios de anotacion humana presentaron las resenas tanto en espanol (traduccion) como en ingles (original), mientras que todos los modelos evaluados en este experimento procesan directamente el texto original en idioma ingles.

5. **Ajuste in-fold y Validacion Cruzada:**
   * Todo ajuste de representacion (TF-IDF, SVD, grafo disperso de terminos), normalizacion y ponderacion de clases se efectua **estrictamente dentro del conjunto de entrenamiento de cada fold**.
   * Se evalua la estabilidad fold a fold y la concordancia empírica entre validacion y prueba interna ($|\\text{Val} - \\text{Test}|$)."""))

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
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Drive montado exitosamente.")
    DIR_DRIVE_BASE = Path('/content/drive/MyDrive/Colab Notebooks')
    DIR_DATOS_DRIVE = DIR_DRIVE_BASE / 'Datasets'
    DIR_SALIDA = DIR_DRIVE_BASE / 'Resultados_Tesis_Octubre'
else:
    DIR_DATOS_DRIVE = RAIZ_PROYECTO / 'datos/etiquetados'
    DIR_SALIDA = RAIZ_PROYECTO / 'resultados/colab_octubre'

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
elif torch.backends.mps.is_available():
    dispositivo = torch.device('mps')
    print("Acelerador Apple Silicon MPS detectado.")
    usar_fp16 = False
else:
    dispositivo = torch.device('cpu')
    print("Ejecutando en CPU.")
    usar_fp16 = False
"""))

    # =========================================================================
    # Celda 2: Codigo - Dependencias e Importaciones
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Instalacion de dependencias solo si se ejecuta en Google Colab
if EN_COLAB:
    import subprocess
    paquetes_colab = [
        "transformers>=4.40.0",
        "datasets",
        "accelerate",
        "sentencepiece",
        "evaluate",
        "scikit-learn",
        "scipy",
        "openpyxl",
        "matplotlib"
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + paquetes_colab)
    print("Dependencias verificadas en Colab.")

import gc
import json
import random
import shutil
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import TruncatedSVD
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
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

warnings.filterwarnings('ignore')
print("Librerias importadas correctamente.")
"""))

    # =========================================================================
    # Celda 3: Codigo - Configuracion Experimental y Semillas
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Parametros globales y reproducibilidad
SEMILLA = 42
CLASES = ["Negativo", "Neutral", "Positivo"]
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

# Modo de ejecucion:
# 'PRUEBA': submuestra estratificada (~3,000 dev, ~800 test, oro completo), 2 folds,
#           pasos minimos de transformer, ejecucion rapida local.
# 'COMPLETO': corpus integro (45,744 dev, 11,437 test, oro completo), 10 folds.
MODO = "PRUEBA"  # Cambiar a 'COMPLETO' para ejecucion final en Colab GPU

REPORTAR_ORO_EN_MODELOS = True

if MODO == "PRUEBA":
    FOLDS = 2
    FOLDS_TRANSFORMER = 2
    MAX_LENGTH_TRANSFORMER = 64
    BATCH_SIZE_TRANSFORMER = 16
    MAX_STEPS_TRANSFORMER = 10
    DIR_SALIDA = DIR_SALIDA / 'prueba'
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    # En modo de prueba local, forzamos CPU si no hay CUDA para maxima estabilidad
    if not torch.cuda.is_available():
        dispositivo = torch.device('cpu')
        usar_fp16 = False
else:
    FOLDS = 10
    FOLDS_TRANSFORMER = 10  # Configurable: 10 en A100/L4, 3 en T4
    MAX_LENGTH_TRANSFORMER = 128
    BATCH_SIZE_TRANSFORMER = 32
    MAX_STEPS_TRANSFORMER = -1  # Entrena por epocas completas

def fijar_semillas(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(semilla)

fijar_semillas()
print(f"Configuracion activa:")
print(f"  Modo: {MODO}")
print(f"  Semilla: {SEMILLA}")
print(f"  Folds CV: {FOLDS} (Transformers: {FOLDS_TRANSFORMER})")
print(f"  Dispositivo de entrenamiento: {dispositivo} (fp16={usar_fp16})")
print(f"  Directorio de resultados: {DIR_SALIDA}")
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

Se comprueban rigurosamente los tamanos contractuales y la no-interseccion entre los conjuntos de entrenamiento y el estandar de oro."""))

    # =========================================================================
    # Celda 5: Codigo - Carga de Datos, Recuperacion de Textos y Particion 80/20
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Busqueda resiliente de archivos de datos (admite nombres descriptivos o canonicos)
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

# Aserciones contractuales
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

# Seleccion de submuestra en modo PRUEBA
if MODO == "PRUEBA":
    desarrollo_df, _ = train_test_split(desarrollo_full, train_size=3000, stratify=desarrollo_full['label'], random_state=SEMILLA)
    prueba_df, _ = train_test_split(prueba_full, train_size=800, stratify=prueba_full['label'], random_state=SEMILLA)
    print(f"MODO PRUEBA activo: submuestra desarrollo={len(desarrollo_df)}, prueba interna={len(prueba_df)}")
else:
    desarrollo_df = desarrollo_full.copy()
    prueba_df = prueba_full.copy()
    print(f"MODO COMPLETO activo: desarrollo={len(desarrollo_df)}, prueba interna={len(prueba_df)}")

desarrollo_df = desarrollo_df.reset_index(drop=True)
prueba_df = prueba_df.reset_index(drop=True)
gold_927 = gold_927.reset_index(drop=True)
gold_492 = gold_492.reset_index(drop=True)
"""))

    # =========================================================================
    # Celda 6: Markdown - Seccion A: Pseudoetiquetador vs Estandar de Oro
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Seccion A: Desempeno del Pseudoetiquetador frente al Estandar de Oro Humano
En esta seccion se mide la concordancia entre las etiquetas asignadas por el ensamble de estudiantes 7B-9B (`voto_ensamble_alumnos`) y el acuerdo humano consolidado (`voto_humano_final`).
* Se evalua sobre el **Estandar de Oro Oficial (927)** y sobre la **Muestra Balanceada (492)**.
* Se incluye como referencia historica el antiguo ensamble local 1.5B-4B (`voto_ensamble`).
* Se calculan intervalos de confianza al 95% mediante **Bootstrap no parametrico (1,000 replicas, semilla 42)**."""))

    # =========================================================================
    # Celda 7: Codigo - Seccion A: Metricas, Bootstrap 95% CI y Matriz de Confusion
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""def medir_metricas(y_true, y_pred):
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

def bootstrap_ci(y_true, y_pred, n_reps=1000, semilla=SEMILLA):
    rng = np.random.RandomState(semilla)
    n = len(y_true)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    etiquetas = [0, 1, 2] if np.issubdtype(y_true.dtype, np.integer) else CLASES
    
    b_acc, b_f1, b_kap = [], [], []
    for _ in range(n_reps):
        idx = rng.randint(0, n, size=n)
        yt_b, yp_b = y_true[idx], y_pred[idx]
        b_acc.append(accuracy_score(yt_b, yp_b))
        b_f1.append(f1_score(yt_b, yp_b, labels=etiquetas, average='macro', zero_division=0))
        b_kap.append(cohen_kappa_score(yt_b, yp_b, labels=etiquetas))
        
    return {
        "exactitud_ic_inf": float(np.percentile(b_acc, 2.5)),
        "exactitud_ic_sup": float(np.percentile(b_acc, 97.5)),
        "f1_macro_ic_inf": float(np.percentile(b_f1, 2.5)),
        "f1_macro_ic_sup": float(np.percentile(b_f1, 97.5)),
        "kappa_ic_inf": float(np.percentile(b_kap, 2.5)),
        "kappa_ic_sup": float(np.percentile(b_kap, 97.5)),
    }

# Evaluaciones Seccion A
filas_seccion_a = []

# 1. Ensamble 7B-9B sobre Oro 927
m_7b_927 = medir_metricas(gold_927['voto_humano_final'], gold_927['voto_ensamble_alumnos'])
ci_7b_927 = bootstrap_ci(gold_927['voto_humano_final'], gold_927['voto_ensamble_alumnos'])
filas_seccion_a.append({
    "pseudoetiquetador": "Ensamble 7B-9B (vigente)",
    "conjunto_oro": "Oro Oficial (927)",
    "n": len(gold_927),
    **m_7b_927,
    **ci_7b_927
})

# 2. Ensamble 7B-9B sobre Oro 492
m_7b_492 = medir_metricas(gold_492['voto_humano_final'], gold_492['voto_ensamble_alumnos'])
ci_7b_492 = bootstrap_ci(gold_492['voto_humano_final'], gold_492['voto_ensamble_alumnos'])
filas_seccion_a.append({
    "pseudoetiquetador": "Ensamble 7B-9B (vigente)",
    "conjunto_oro": "Oro Balanceado (492)",
    "n": len(gold_492),
    **m_7b_492,
    **ci_7b_492
})

# 3. Referencia historica: Ensamble local 1.5B-4B sobre Oro 927
if 'voto_ensamble' in gold_927.columns:
    m_hist_927 = medir_metricas(gold_927['voto_humano_final'], gold_927['voto_ensamble'])
    ci_hist_927 = bootstrap_ci(gold_927['voto_humano_final'], gold_927['voto_ensamble'])
    filas_seccion_a.append({
        "pseudoetiquetador": "Ensamble local 1.5B-4B (historico)",
        "conjunto_oro": "Oro Oficial (927)",
        "n": len(gold_927),
        **m_hist_927,
        **ci_hist_927
    })

# 4. Referencia historica: Ensamble local 1.5B-4B sobre Oro 492
if 'voto_ensamble' in gold_492.columns:
    m_hist_492 = medir_metricas(gold_492['voto_humano_final'], gold_492['voto_ensamble'])
    ci_hist_492 = bootstrap_ci(gold_492['voto_humano_final'], gold_492['voto_ensamble'])
    filas_seccion_a.append({
        "pseudoetiquetador": "Ensamble local 1.5B-4B (historico)",
        "conjunto_oro": "Oro Balanceado (492)",
        "n": len(gold_492),
        **m_hist_492,
        **ci_hist_492
    })

df_seccion_a = pd.DataFrame(filas_seccion_a)
ruta_csv_seccion_a = DIR_SALIDA / 'pseudoetiquetador_vs_oro.csv'
df_seccion_a.to_csv(ruta_csv_seccion_a, index=False, encoding='utf-8-sig')
print(f"Resultados Seccion A guardados en: {ruta_csv_seccion_a}")

# Matrices de confusion
cm_927 = confusion_matrix(gold_927['voto_humano_final'], gold_927['voto_ensamble_alumnos'], labels=CLASES)
cm_492 = confusion_matrix(gold_492['voto_humano_final'], gold_492['voto_ensamble_alumnos'], labels=CLASES)

print("\\nMatriz de Confusion (Ensamble 7B-9B vs Oro 927 Oficial) [Filas: Humano, Cols: Ensamble]:")
print(pd.DataFrame(cm_927, index=[f"Real_{c}" for c in CLASES], columns=[f"Pred_{c}" for c in CLASES]))

print("\\nMatriz de Confusion (Ensamble 7B-9B vs Oro 492 Balanceado) [Filas: Humano, Cols: Ensamble]:")
print(pd.DataFrame(cm_492, index=[f"Real_{c}" for c in CLASES], columns=[f"Pred_{c}" for c in CLASES]))
"""))

    # =========================================================================
    # Celda 8: Markdown - Seccion B: Mini-Estudio de Modelos Pequeños
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Seccion B: Mini-Estudio de Modelos Pequeños (9 modelos en 3 familias)
Se evaluan 9 modelos clasificados en 3 familias:
1. **Familia Lexica:**
   * TF-IDF + Naive Bayes (`MultinomialNB(alpha=1.0)`)
   * TF-IDF + Regresion Logistica (`LogisticRegression(C=4.0, class_weight='balanced')`, linea base v4.0)
   * TF-IDF + SVM lineal (`LinearSVC(C=1.0, class_weight='balanced')`)
2. **Familia Embeddings Congelados:**
   * `all-MiniLM-L6-v2` congelado + Regresion Logistica
   * `bge-small-en-v1.5` congelado + Regresion Logistica
   * `e5-small-v2` congelado + Regresion Logistica
3. **Familia Ajuste Fino (Fine-Tuning):**
   * `all-MiniLM-L6-v2` (22M params) con perdida ponderada por fold
   * `all-MiniLM-L12-v2` (33M params) con perdida ponderada por fold
   * `distilbert-base-uncased` (66M params) con perdida ponderada por fold

**Reglas de ejecucion:**
* Ajuste in-fold estricto: vectorizador, pesos de clase y modelos se entrenan exclusivamente en `train_idx`.
* Los embeddings congelados se calculan una sola vez sobre los textos y se almacenan en cache `.npy` en disco.
* Tolerancia a fallos: registro inmediato fold a fold en `metricas_por_fold.csv` con reanudacion automatica si el fold ya fue completado.
* Reentrenamiento final (`fold='final'`) de cada arquitectura sobre la totalidad de los 45,744 casos de desarrollo."""))

    # =========================================================================
    # Celda 9: Codigo - Seccion B.1: Encoders Congelados, Extraccion y Cache
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Utilidad para extraccion y cache de embeddings con PyTorch
def extraer_y_cachear_embeddings(textos, model_name, cache_file, disp, batch_size=64, max_len=128):
    if cache_file.exists():
        print(f"Cargando cache de embeddings: {cache_file.name}")
        return np.load(cache_file)
        
    print(f"Extrayendo embeddings para {model_name} ({len(textos)} textos)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    modelo = AutoModel.from_pretrained(model_name).to(disp)
    modelo.eval()
    
    lotes_embs = []
    with torch.no_grad():
        for i in range(0, len(textos), batch_size):
            lote = textos[i:i+batch_size]
            inputs = tokenizer(lote, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(disp)
            outputs = modelo(**inputs)
            token_embs = outputs.last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).expand(token_embs.size()).float()
            sum_embs = torch.sum(token_embs * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_embs / sum_mask
            normed = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
            lotes_embs.append(normed.cpu().numpy())
            
    res = np.vstack(lotes_embs)
    np.save(cache_file, res)
    print(f"Embeddings guardados en cache: {cache_file.name}")
    return res

# Extraccion especial de FFT2 token mixing estilo FNet sobre MiniLM (para Seccion C)
def extraer_y_cachear_fft2(textos, model_name, cache_file, disp, batch_size=64, max_len=128):
    if cache_file.exists():
        print(f"Cargando cache de FFT2: {cache_file.name}")
        return np.load(cache_file)
        
    print(f"Extrayendo representaciones FFT2 para {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    modelo = AutoModel.from_pretrained(model_name).to(disp)
    modelo.eval()
    
    lotes_embs = []
    with torch.no_grad():
        for i in range(0, len(textos), batch_size):
            lote = textos[i:i+batch_size]
            inputs = tokenizer(lote, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(disp)
            outputs = modelo(**inputs)
            hidden = outputs.last_hidden_state
            fft2 = torch.fft.fft2(hidden.float()).real
            mask = inputs['attention_mask'].unsqueeze(-1).expand(fft2.size()).float()
            sum_embs = torch.sum(fft2 * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = sum_embs / sum_mask
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            lotes_embs.append(normed.cpu().numpy())
            
    res = np.vstack(lotes_embs)
    np.save(cache_file, res)
    return res

# Lista de modelos segun MODO
if MODO == "PRUEBA":
    MODELOS_CONFIG = [
        {"nombre": "TF-IDF + Naive Bayes", "familia": "Lexico", "tipo": "lexico_nb"},
        {"nombre": "TF-IDF + Regresion Logistica (v4.0)", "familia": "Lexico", "tipo": "lexico_lr"},
        {"nombre": "TF-IDF + SVM lineal", "familia": "Lexico", "tipo": "lexico_svm"},
        {"nombre": "all-MiniLM-L6-v2 congelado + RL", "familia": "Embeddings congelados", "tipo": "frozen", "hf_tag": "sentence-transformers/all-MiniLM-L6-v2"},
        {"nombre": "all-MiniLM-L6-v2 (ajuste fino)", "familia": "Ajuste fino", "tipo": "finetune", "hf_tag": "sentence-transformers/all-MiniLM-L6-v2"}
    ]
else:
    MODELOS_CONFIG = [
        {"nombre": "TF-IDF + Naive Bayes", "familia": "Lexico", "tipo": "lexico_nb"},
        {"nombre": "TF-IDF + Regresion Logistica (v4.0)", "familia": "Lexico", "tipo": "lexico_lr"},
        {"nombre": "TF-IDF + SVM lineal", "familia": "Lexico", "tipo": "lexico_svm"},
        {"nombre": "all-MiniLM-L6-v2 congelado + RL", "familia": "Embeddings congelados", "tipo": "frozen", "hf_tag": "sentence-transformers/all-MiniLM-L6-v2"},
        {"nombre": "bge-small-en-v1.5 congelado + RL", "familia": "Embeddings congelados", "tipo": "frozen", "hf_tag": "BAAI/bge-small-en-v1.5"},
        {"nombre": "e5-small-v2 congelado + RL", "familia": "Embeddings congelados", "tipo": "frozen", "hf_tag": "intfloat/e5-small-v2"},
        {"nombre": "all-MiniLM-L6-v2 (ajuste fino)", "familia": "Ajuste fino", "tipo": "finetune", "hf_tag": "sentence-transformers/all-MiniLM-L6-v2"},
        {"nombre": "all-MiniLM-L12-v2 (ajuste fino)", "familia": "Ajuste fino", "tipo": "finetune", "hf_tag": "sentence-transformers/all-MiniLM-L12-v2"},
        {"nombre": "distilbert-base-uncased (ajuste fino)", "familia": "Ajuste fino", "tipo": "finetune", "hf_tag": "distilbert-base-uncased"}
    ]

# Precalculo y cache de embeddings congelados necesarios
dict_embeddings = {}
textos_desarrollo = desarrollo_df['text'].tolist()
textos_prueba = prueba_df['text'].tolist()
textos_oro_927 = gold_927['text'].tolist()
textos_oro_492 = gold_492['text'].tolist()

for cfg in MODELOS_CONFIG:
    if cfg["tipo"] == "frozen":
        tag = cfg["hf_tag"]
        tag_limpio = tag.replace('/', '_').replace('-', '_')
        dict_embeddings[tag] = {
            "dev": extraer_y_cachear_embeddings(textos_desarrollo, tag, DIR_SALIDA / f"emb_{tag_limpio}_dev.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER),
            "test": extraer_y_cachear_embeddings(textos_prueba, tag, DIR_SALIDA / f"emb_{tag_limpio}_test.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER),
            "oro_927": extraer_y_cachear_embeddings(textos_oro_927, tag, DIR_SALIDA / f"emb_{tag_limpio}_oro927.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER),
            "oro_492": extraer_y_cachear_embeddings(textos_oro_492, tag, DIR_SALIDA / f"emb_{tag_limpio}_oro492.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER),
        }

# Precalculo de FFT2 de MiniLM para Seccion C
minilm_tag = "sentence-transformers/all-MiniLM-L6-v2"
minilm_limpio = minilm_tag.replace('/', '_').replace('-', '_')
embs_fft2_dev = extraer_y_cachear_fft2(textos_desarrollo, minilm_tag, DIR_SALIDA / f"fft2_{minilm_limpio}_dev.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
embs_fft2_test = extraer_y_cachear_fft2(textos_prueba, minilm_tag, DIR_SALIDA / f"fft2_{minilm_limpio}_test.npy", dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
"""))

    # =========================================================================
    # Celda 10: Codigo - Seccion B.2: Bucle de Validacion Cruzada y Reentrenamiento
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Definicion de WeightedTrainer para Hugging Face
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def predecir_hf(modelo, tokenizer, textos, disp, batch_size=64, max_len=128):
    modelo.eval()
    modelo.to(disp)
    preds = []
    with torch.no_grad():
        for i in range(0, len(textos), batch_size):
            lote = textos[i:i+batch_size]
            inputs = tokenizer(lote, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(disp)
            logits = modelo(**inputs).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.array(preds)

# Carga o creacion del archivo de metricas por fold
ruta_metricas_folds = DIR_SALIDA / 'metricas_por_fold.csv'
if ruta_metricas_folds.exists():
    df_metricas_folds = pd.read_csv(ruta_metricas_folds)
    filas_folds = df_metricas_folds.to_dict('records')
    print(f"Reanudando: {len(filas_folds)} registros previos cargados.")
else:
    filas_folds = []

def fold_ya_procesado(nombre_modelo, fold_num):
    return any(f['modelo'] == nombre_modelo and f['fold'] == str(fold_num) and f['conjunto'] == 'val' for f in filas_folds)

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
y_desarrollo = desarrollo_df['label'].values

print(f"\\nIniciando bucle de evaluacion cruzada ({FOLDS} folds)...")

for cfg in MODELOS_CONFIG:
    nombre_m = cfg["nombre"]
    familia_m = cfg["familia"]
    tipo_m = cfg["tipo"]
    print(f"\\n=======================================================")
    print(f"Procesando: {nombre_m} [{familia_m}]")
    print(f"=======================================================")
    
    # 1. Evaluacion Fold a Fold
    for fold, (train_idx, val_idx) in enumerate(skf.split(desarrollo_df, y_desarrollo), 1):
        if fold_ya_procesado(nombre_m, fold):
            print(f"  Fold {fold}/{FOLDS}: ya calculado previamente, saltando.")
            continue
            
        if tipo_m == "finetune" and fold > FOLDS_TRANSFORMER:
            print(f"  Fold {fold}/{FOLDS}: limite FOLDS_TRANSFORMER={FOLDS_TRANSFORMER} alcanzado.")
            continue
            
        y_train_f = y_desarrollo[train_idx]
        y_val_f = y_desarrollo[val_idx]
        
        # Pesos balanceados calculados dentro del fold
        pesos_f = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_train_f)
        pesos_dict_f = {i: float(pesos_f[i]) for i in range(3)}
        pesos_tensor_f = torch.tensor(pesos_f, dtype=torch.float).to(dispositivo)
        
        # Ajuste segun tipo de modelo
        if tipo_m.startswith("lexico"):
            txt_tr = desarrollo_df['text'].iloc[train_idx].tolist()
            txt_vl = desarrollo_df['text'].iloc[val_idx].tolist()
            
            vec = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
            X_tr = vec.fit_transform(txt_tr)
            X_vl = vec.transform(txt_vl)
            X_te = vec.transform(textos_prueba)
            X_o927 = vec.transform(textos_oro_927) if REPORTAR_ORO_EN_MODELOS else None
            X_o492 = vec.transform(textos_oro_492) if REPORTAR_ORO_EN_MODELOS else None
            
            if tipo_m == "lexico_nb":
                clf = MultinomialNB(alpha=1.0)
            elif tipo_m == "lexico_lr":
                clf = LogisticRegression(C=4.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
            elif tipo_m == "lexico_svm":
                clf = LinearSVC(C=1.0, class_weight=pesos_dict_f, random_state=SEMILLA)
                
            clf.fit(X_tr, y_train_f)
            preds_tr = clf.predict(X_tr)
            preds_vl = clf.predict(X_vl)
            preds_te = clf.predict(X_te)
            preds_o927 = clf.predict(X_o927) if REPORTAR_ORO_EN_MODELOS else None
            preds_o492 = clf.predict(X_o492) if REPORTAR_ORO_EN_MODELOS else None
            
        elif tipo_m == "frozen":
            embs_m = dict_embeddings[cfg["hf_tag"]]
            X_tr = embs_m["dev"][train_idx]
            X_vl = embs_m["dev"][val_idx]
            X_te = embs_m["test"]
            X_o927 = embs_m["oro_927"] if REPORTAR_ORO_EN_MODELOS else None
            X_o492 = embs_m["oro_492"] if REPORTAR_ORO_EN_MODELOS else None
            
            clf = LogisticRegression(C=1.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
            clf.fit(X_tr, y_train_f)
            preds_tr = clf.predict(X_tr)
            preds_vl = clf.predict(X_vl)
            preds_te = clf.predict(X_te)
            preds_o927 = clf.predict(X_o927) if REPORTAR_ORO_EN_MODELOS else None
            preds_o492 = clf.predict(X_o492) if REPORTAR_ORO_EN_MODELOS else None
            
        elif tipo_m == "finetune":
            tok = AutoTokenizer.from_pretrained(cfg["hf_tag"])
            hf_model = AutoModelForSequenceClassification.from_pretrained(
                cfg["hf_tag"], num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
            )
            
            ds_tr = Dataset.from_dict({"text": desarrollo_df['text'].iloc[train_idx].tolist(), "label": y_train_f.tolist()})
            ds_tr_tok = ds_tr.map(lambda b: tok(b["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH_TRANSFORMER), batched=True, batch_size=500)
            ds_tr_tok.set_format("torch", columns=["input_ids", "attention_mask", "label"])
            
            chk_dir = DIR_SALIDA / f"chk_{cfg['hf_tag'].replace('/', '_')}_f{fold}"
            training_args = TrainingArguments(
                output_dir=str(chk_dir),
                eval_strategy="no",
                save_strategy="no",
                learning_rate=3e-5,
                per_device_train_batch_size=BATCH_SIZE_TRANSFORMER,
                max_steps=MAX_STEPS_TRANSFORMER if MAX_STEPS_TRANSFORMER > 0 else -1,
                num_train_epochs=2 if MAX_STEPS_TRANSFORMER <= 0 else 1,
                weight_decay=0.01,
                warmup_steps=10,
                logging_steps=50,
                fp16=usar_fp16,
                use_cpu=(dispositivo.type == 'cpu'),
                seed=SEMILLA,
                report_to="none"
            )
            trainer = WeightedTrainer(
                class_weights=pesos_tensor_f,
                model=hf_model,
                args=training_args,
                train_dataset=ds_tr_tok
            )
            trainer.train()
            
            txt_tr = desarrollo_df['text'].iloc[train_idx].tolist()
            txt_vl = desarrollo_df['text'].iloc[val_idx].tolist()
            preds_tr = predecir_hf(hf_model, tok, txt_tr, dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
            preds_vl = predecir_hf(hf_model, tok, txt_vl, dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
            preds_te = predecir_hf(hf_model, tok, textos_prueba, dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
            preds_o927 = predecir_hf(hf_model, tok, textos_oro_927, dispositivo, max_len=MAX_LENGTH_TRANSFORMER) if REPORTAR_ORO_EN_MODELOS else None
            preds_o492 = predecir_hf(hf_model, tok, textos_oro_492, dispositivo, max_len=MAX_LENGTH_TRANSFORMER) if REPORTAR_ORO_EN_MODELOS else None
            
            shutil.rmtree(chk_dir, ignore_errors=True)
            del hf_model, trainer
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()

        # Medir y guardar resultados del fold
        conjuntos_eval = [
            ("train", len(train_idx), y_train_f, preds_tr),
            ("val", len(val_idx), y_val_f, preds_vl),
            ("test", len(prueba_df), prueba_df['label'].values, preds_te),
        ]
        if REPORTAR_ORO_EN_MODELOS:
            conjuntos_eval.append(("oro_927", len(gold_927), gold_927['label'].values, preds_o927))
            conjuntos_eval.append(("oro_492", len(gold_492), gold_492['label'].values, preds_o492))
            
        for conj, n_c, yt_c, yp_c in conjuntos_eval:
            m = medir_metricas(yt_c, yp_c)
            filas_folds.append({
                "modelo": nombre_m,
                "familia": familia_m,
                "fold": str(fold),
                "conjunto": conj,
                "n": n_c,
                **m
            })
            
        pd.DataFrame(filas_folds).to_csv(ruta_metricas_folds, index=False, encoding='utf-8-sig')
        m_vl_log = medir_metricas(y_val_f, preds_vl)
        print(f"  Fold {fold:02d}/{FOLDS}: Val F1 Macro = {m_vl_log['f1_macro']:.4f} | Acc = {m_vl_log['exactitud']:.4f}")

    # 2. Reentrenamiento sobre todo el conjunto de desarrollo (fold='final')
    if not any(f['modelo'] == nombre_m and f['fold'] == 'final' for f in filas_folds):
        print(f"  Reentrenando modelo final sobre los {len(desarrollo_df)} casos de desarrollo...")
        pesos_final = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_desarrollo)
        pesos_dict_fin = {i: float(pesos_final[i]) for i in range(3)}
        pesos_tensor_fin = torch.tensor(pesos_final, dtype=torch.float).to(dispositivo)
        
        if tipo_m.startswith("lexico"):
            vec_fin = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
            X_dev_fin = vec_fin.fit_transform(textos_desarrollo)
            X_te_fin = vec_fin.transform(textos_prueba)
            X_o927_fin = vec_fin.transform(textos_oro_927) if REPORTAR_ORO_EN_MODELOS else None
            X_o492_fin = vec_fin.transform(textos_oro_492) if REPORTAR_ORO_EN_MODELOS else None
            
            if tipo_m == "lexico_nb":
                clf_fin = MultinomialNB(alpha=1.0)
            elif tipo_m == "lexico_lr":
                clf_fin = LogisticRegression(C=4.0, class_weight=pesos_dict_fin, max_iter=1000, random_state=SEMILLA)
            elif tipo_m == "lexico_svm":
                clf_fin = LinearSVC(C=1.0, class_weight=pesos_dict_fin, random_state=SEMILLA)
                
            clf_fin.fit(X_dev_fin, y_desarrollo)
            p_te_fin = clf_fin.predict(X_te_fin)
            p_o927_fin = clf_fin.predict(X_o927_fin) if REPORTAR_ORO_EN_MODELOS else None
            p_o492_fin = clf_fin.predict(X_o492_fin) if REPORTAR_ORO_EN_MODELOS else None
            
        elif tipo_m == "frozen":
            embs_m = dict_embeddings[cfg["hf_tag"]]
            clf_fin = LogisticRegression(C=1.0, class_weight=pesos_dict_fin, max_iter=1000, random_state=SEMILLA)
            clf_fin.fit(embs_m["dev"], y_desarrollo)
            p_te_fin = clf_fin.predict(embs_m["test"])
            p_o927_fin = clf_fin.predict(embs_m["oro_927"]) if REPORTAR_ORO_EN_MODELOS else None
            p_o492_fin = clf_fin.predict(embs_m["oro_492"]) if REPORTAR_ORO_EN_MODELOS else None
            
        elif tipo_m == "finetune":
            tok = AutoTokenizer.from_pretrained(cfg["hf_tag"])
            hf_fin = AutoModelForSequenceClassification.from_pretrained(
                cfg["hf_tag"], num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
            )
            ds_dev = Dataset.from_dict({"text": textos_desarrollo, "label": y_desarrollo.tolist()})
            ds_dev_tok = ds_dev.map(lambda b: tok(b["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH_TRANSFORMER), batched=True, batch_size=500)
            ds_dev_tok.set_format("torch", columns=["input_ids", "attention_mask", "label"])
            
            chk_fin = DIR_SALIDA / f"chk_{cfg['hf_tag'].replace('/', '_')}_final"
            args_fin = TrainingArguments(
                output_dir=str(chk_fin),
                eval_strategy="no",
                save_strategy="no",
                learning_rate=3e-5,
                per_device_train_batch_size=BATCH_SIZE_TRANSFORMER,
                max_steps=MAX_STEPS_TRANSFORMER if MAX_STEPS_TRANSFORMER > 0 else -1,
                num_train_epochs=2 if MAX_STEPS_TRANSFORMER <= 0 else 1,
                weight_decay=0.01,
                warmup_steps=10,
                fp16=usar_fp16,
                use_cpu=(dispositivo.type == 'cpu'),
                seed=SEMILLA,
                report_to="none"
            )
            trainer_fin = WeightedTrainer(
                class_weights=pesos_tensor_fin,
                model=hf_fin,
                args=args_fin,
                train_dataset=ds_dev_tok
            )
            trainer_fin.train()
            p_te_fin = predecir_hf(hf_fin, tok, textos_prueba, dispositivo, max_len=MAX_LENGTH_TRANSFORMER)
            p_o927_fin = predecir_hf(hf_fin, tok, textos_oro_927, dispositivo, max_len=MAX_LENGTH_TRANSFORMER) if REPORTAR_ORO_EN_MODELOS else None
            p_o492_fin = predecir_hf(hf_fin, tok, textos_oro_492, dispositivo, max_len=MAX_LENGTH_TRANSFORMER) if REPORTAR_ORO_EN_MODELOS else None
            
            shutil.rmtree(chk_fin, ignore_errors=True)
            del hf_fin, trainer_fin
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()

        eval_final = [("test", len(prueba_df), prueba_df['label'].values, p_te_fin)]
        if REPORTAR_ORO_EN_MODELOS:
            eval_final.append(("oro_927", len(gold_927), gold_927['label'].values, p_o927_fin))
            eval_final.append(("oro_492", len(gold_492), gold_492['label'].values, p_o492_fin))
            
        for conj, n_c, yt_c, yp_c in eval_final:
            m = medir_metricas(yt_c, yp_c)
            filas_folds.append({
                "modelo": nombre_m,
                "familia": familia_m,
                "fold": "final",
                "conjunto": conj,
                "n": n_c,
                **m
            })
        pd.DataFrame(filas_folds).to_csv(ruta_metricas_folds, index=False, encoding='utf-8-sig')

# Generacion de resumen_modelos.csv
df_mf = pd.DataFrame(filas_folds)
filas_resumen = []

for nombre_m in df_mf['modelo'].unique():
    df_mod = df_mf[df_mf['modelo'] == nombre_m]
    fam = df_mod['familia'].iloc[0]
    for conj in ['train', 'val', 'test', 'oro_927', 'oro_492']:
        sub_cv = df_mod[(df_mod['conjunto'] == conj) & (df_mod['fold'] != 'final')]
        sub_fin = df_mod[(df_mod['conjunto'] == conj) & (df_mod['fold'] == 'final')]
        if len(sub_cv) > 0:
            reg = {
                "modelo": nombre_m,
                "familia": fam,
                "conjunto": conj,
                "n": sub_cv['n'].iloc[0],
                "f1_macro_media": sub_cv['f1_macro'].mean(),
                "f1_macro_std": sub_cv['f1_macro'].std(),
                "exactitud_media": sub_cv['exactitud'].mean(),
                "exactitud_std": sub_cv['exactitud'].std(),
                "kappa_media": sub_cv['kappa'].mean(),
                "kappa_std": sub_cv['kappa'].std(),
                "f1_macro_final": sub_fin['f1_macro'].iloc[0] if len(sub_fin) > 0 else np.nan,
                "exactitud_final": sub_fin['exactitud'].iloc[0] if len(sub_fin) > 0 else np.nan,
                "kappa_final": sub_fin['kappa'].iloc[0] if len(sub_fin) > 0 else np.nan,
            }
            filas_resumen.append(reg)

df_resumen_modelos = pd.DataFrame(filas_resumen)
ruta_resumen = DIR_SALIDA / 'resumen_modelos.csv'
df_resumen_modelos.to_csv(ruta_resumen, index=False, encoding='utf-8-sig')
print(f"\\nResumen consolidado generado: {ruta_resumen}")
"""))

    # =========================================================================
    # Celda 11: Codigo - Seccion B.3: Medicion de Costo Computacional
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Medicion dinamica de costo computacional (Parametros, Tamano MB, Latencia CPU ms/resena)
print("Midiendo costos computacionales en CPU sobre 200 textos...")
textos_costo = prueba_df['text'].iloc[:200].tolist()

filas_costo = []
dir_tmp_costo = DIR_SALIDA / 'temp_medicion_costos'
dir_tmp_costo.mkdir(parents=True, exist_ok=True)

for cfg in MODELOS_CONFIG:
    nombre_m = cfg["nombre"]
    familia_m = cfg["familia"]
    tipo_m = cfg["tipo"]
    
    if tipo_m.startswith("lexico"):
        vec = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
        X_tr = vec.fit_transform(desarrollo_df['text'].iloc[:1000])
        if tipo_m == "lexico_nb":
            clf = MultinomialNB(alpha=1.0).fit(X_tr, y_desarrollo[:1000])
            n_params = clf.feature_log_prob_.size + clf.class_log_prior_.size
        elif tipo_m == "lexico_lr":
            clf = LogisticRegression(C=4.0, max_iter=1000).fit(X_tr, y_desarrollo[:1000])
            n_params = clf.coef_.size + clf.intercept_.size
        elif tipo_m == "lexico_svm":
            clf = LinearSVC(C=1.0).fit(X_tr, y_desarrollo[:1000])
            n_params = clf.coef_.size + clf.intercept_.size
            
        p_dump = dir_tmp_costo / f"{tipo_m}.joblib"
        joblib.dump((vec, clf), p_dump)
        tam_mb = p_dump.stat().st_size / (1024 * 1024)
        p_dump.unlink()
        
        # Latencia CPU
        _ = clf.predict(vec.transform(textos_costo[:5]))
        t0 = time.perf_counter()
        _ = clf.predict(vec.transform(textos_costo))
        t1 = time.perf_counter()
        lat_ms = ((t1 - t0) * 1000.0) / len(textos_costo)
        
    elif tipo_m == "frozen":
        hf_tag = cfg["hf_tag"]
        tok = AutoTokenizer.from_pretrained(hf_tag)
        mod_cpu = AutoModel.from_pretrained(hf_tag).to('cpu')
        mod_cpu.eval()
        
        clf_lr = LogisticRegression(C=1.0, max_iter=1000)
        X_dummy = np.random.randn(100, mod_cpu.config.hidden_size)
        clf_lr.fit(X_dummy, np.random.randint(0, 3, size=100))
        
        n_params = sum(p.numel() for p in mod_cpu.parameters()) + clf_lr.coef_.size + clf_lr.intercept_.size
        
        dir_mod = dir_tmp_costo / "mod_frozen"
        mod_cpu.save_pretrained(dir_mod)
        p_lr = dir_tmp_costo / "lr_frozen.joblib"
        joblib.dump(clf_lr, p_lr)
        tam_mb = (sum(f.stat().st_size for f in dir_mod.glob("**/*") if f.is_file()) + p_lr.stat().st_size) / (1024 * 1024)
        shutil.rmtree(dir_mod, ignore_errors=True)
        p_lr.unlink()
        
        # Latencia CPU completa (tokenizacion + encoder + LR)
        with torch.no_grad():
            inps = tok(textos_costo[:5], padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt')
            _ = mod_cpu(**inps)
            
            t0 = time.perf_counter()
            inps = tok(textos_costo, padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt')
            outs = mod_cpu(**inps)
            mask = inps['attention_mask'].unsqueeze(-1).expand(outs.last_hidden_state.size()).float()
            pooled = torch.sum(outs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()
            _ = clf_lr.predict(normed)
            t1 = time.perf_counter()
        lat_ms = ((t1 - t0) * 1000.0) / len(textos_costo)
        del mod_cpu
        
    elif tipo_m == "finetune":
        hf_tag = cfg["hf_tag"]
        tok = AutoTokenizer.from_pretrained(hf_tag)
        mod_cpu = AutoModelForSequenceClassification.from_pretrained(hf_tag, num_labels=3).to('cpu')
        mod_cpu.eval()
        
        n_params = sum(p.numel() for p in mod_cpu.parameters())
        dir_mod = dir_tmp_costo / "mod_ft"
        mod_cpu.save_pretrained(dir_mod)
        tam_mb = sum(f.stat().st_size for f in dir_mod.glob("**/*") if f.is_file()) / (1024 * 1024)
        shutil.rmtree(dir_mod, ignore_errors=True)
        
        with torch.no_grad():
            inps = tok(textos_costo[:5], padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt')
            _ = mod_cpu(**inps)
            t0 = time.perf_counter()
            inps = tok(textos_costo, padding=True, truncation=True, max_length=MAX_LENGTH_TRANSFORMER, return_tensors='pt')
            _ = mod_cpu(**inps)
            t1 = time.perf_counter()
        lat_ms = ((t1 - t0) * 1000.0) / len(textos_costo)
        del mod_cpu

    filas_costo.append({
        "modelo": nombre_m,
        "familia": familia_m,
        "parametros": int(n_params),
        "tamano_mb": round(tam_mb, 2),
        "latencia_cpu_ms": round(lat_ms, 3)
    })

shutil.rmtree(dir_tmp_costo, ignore_errors=True)
df_costo = pd.DataFrame(filas_costo)
ruta_costo = DIR_SALIDA / 'costo_modelos.csv'
df_costo.to_csv(ruta_costo, index=False, encoding='utf-8-sig')
print(f"Costos medidos guardados en: {ruta_costo}")
print(df_costo.to_string(index=False))
"""))

    # =========================================================================
    # Celda 12: Markdown - Seccion C: Ablacion de Transformacion Espectral
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Seccion C: Ablacion de Transformacion Espectral
Esta seccion responde cuantitativamente a la pregunta formulada por los directores de tesis:
*¿Realmente aporta una ganancia la transformacion espectral frente a la representacion base?*

Implementamos tres transformaciones espectrales ajustadas **estrictamente in-fold**:
1. **SVD Truncada (LSI/LSA):** Reduccion lineal optima con $k \\in \\{100, 300\\}$.
2. **Filtro Pasa-Bajas en Grafo Disperso de Terminos:**
   * Grafo kNN disperso ($k=10$) entre terminos usando sus vectores singulares SVD.
   * Laplaciano normalizado $\\tilde{L} = I - D^{-1/2} W D^{-1/2}$.
   * Filtro espectral pasa-bajas: $X' = X(I - \\alpha \\tilde{L})$ con $\\alpha \\in \\{0.3, 0.5\\}$, sin matrices densas.
3. **Mezclado de Fourier 2D (FFT2 Token Mixing estilo FNet):**
   * $\\text{Re}(\\text{FFT}_2)$ sobre tokens y dimensiones ocultas de `all-MiniLM-L6-v2` congelado vs *Mean Pooling* estandar.

Se calculan las diferencias pareadas $\\Delta = \\text{F1}_{\\text{espectral}} - \\text{F1}_{\\text{base}}$ fold a fold y la prueba de rangos con signo de Wilcoxon (si folds $\\ge 5$)."""))

    # =========================================================================
    # Celda 13: Codigo - Seccion C: Ejecucion de Ablacion Espectral y Wilcoxon
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Implementacion de la Ablacion Espectral in-fold
filas_ablacion = []

# Configuraciones de ablacion a comparar contra TF-IDF + LR (v4.0)
print(f"Ejecutando ablacion espectral en los {FOLDS} folds...")

for fold, (train_idx, val_idx) in enumerate(skf.split(desarrollo_df, y_desarrollo), 1):
    y_train_f = y_desarrollo[train_idx]
    y_val_f = y_desarrollo[val_idx]
    pesos_f = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_train_f)
    pesos_dict_f = {i: float(pesos_f[i]) for i in range(3)}
    
    txt_tr = desarrollo_df['text'].iloc[train_idx].tolist()
    txt_vl = desarrollo_df['text'].iloc[val_idx].tolist()
    
    # 0. Base: TF-IDF + LR C=4.0
    vec = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform(txt_tr)
    X_vl = vec.transform(txt_vl)
    
    clf_base = LogisticRegression(C=4.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
    clf_base.fit(X_tr, y_train_f)
    f1_base = f1_score(y_val_f, clf_base.predict(X_vl), average='macro', zero_division=0)
    
    n_feats = X_tr.shape[1]
    
    # 1. SVD Truncada k=100 y k=300
    for k_svd in [100, 300]:
        k_real = min(k_svd, n_feats - 1)
        svd = TruncatedSVD(n_components=k_real, random_state=SEMILLA)
        X_tr_svd = svd.fit_transform(X_tr)
        X_vl_svd = svd.transform(X_vl)
        
        clf_svd = LogisticRegression(C=4.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
        clf_svd.fit(X_tr_svd, y_train_f)
        f1_svd = f1_score(y_val_f, clf_svd.predict(X_vl_svd), average='macro', zero_division=0)
        
        filas_ablacion.append({
            "configuracion": f"SVD (k={k_svd}) + LR",
            "fold": fold,
            "f1_macro_base": f1_base,
            "f1_macro_espectral": f1_svd,
            "delta_f1": f1_svd - f1_base
        })
        
    # 2. Filtro Pasa-Bajas en Grafo Disperso de Terminos (alpha=0.3 y alpha=0.5)
    # Construccion in-fold usando vectores singulares de terminos
    k_term = min(100, n_feats - 1)
    svd_term = TruncatedSVD(n_components=k_term, random_state=SEMILLA)
    svd_term.fit(X_tr)
    term_vectors = svd_term.components_.T  # (n_features x k_term)
    
    n_vecinos = min(10, term_vectors.shape[0] - 1)
    nn = NearestNeighbors(n_neighbors=n_vecinos, metric='cosine', n_jobs=-1)
    nn.fit(term_vectors)
    A = nn.kneighbors_graph(mode='connectivity')
    W = 0.5 * (A + A.T)
    W.setdiag(0)
    W.eliminate_zeros()
    
    # Laplaciano normalizado disperso
    deg = np.array(W.sum(axis=1)).flatten()
    deg_inv_sqrt = np.zeros_like(deg)
    mask_d = deg > 0
    deg_inv_sqrt[mask_d] = 1.0 / np.sqrt(deg[mask_d])
    D_inv_sqrt = sp.diags(deg_inv_sqrt)
    L_norm = sp.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    
    for alpha in [0.3, 0.5]:
        H = sp.eye(W.shape[0]) - alpha * L_norm
        X_tr_filt = X_tr @ H
        X_vl_filt = X_vl @ H
        
        clf_filt = LogisticRegression(C=4.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
        clf_filt.fit(X_tr_filt, y_train_f)
        f1_filt = f1_score(y_val_f, clf_filt.predict(X_vl_filt), average='macro', zero_division=0)
        
        filas_ablacion.append({
            "configuracion": f"Grafo terminos (alpha={alpha}) + LR",
            "fold": fold,
            "f1_macro_base": f1_base,
            "f1_macro_espectral": f1_filt,
            "delta_f1": f1_filt - f1_base
        })
        
    # 3. MiniLM FFT2 vs Mean Pooling
    embs_mini_mean = dict_embeddings[minilm_tag]["dev"]
    clf_mean = LogisticRegression(C=1.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
    clf_mean.fit(embs_mini_mean[train_idx], y_train_f)
    f1_mean = f1_score(y_val_f, clf_mean.predict(embs_mini_mean[val_idx]), average='macro', zero_division=0)
    
    clf_fft2 = LogisticRegression(C=1.0, class_weight=pesos_dict_f, max_iter=1000, random_state=SEMILLA)
    clf_fft2.fit(embs_fft2_dev[train_idx], y_train_f)
    f1_fft2 = f1_score(y_val_f, clf_fft2.predict(embs_fft2_dev[val_idx]), average='macro', zero_division=0)
    
    filas_ablacion.append({
        "configuracion": "MiniLM FNet FFT2 vs Base Lexica",
        "fold": fold,
        "f1_macro_base": f1_base,
        "f1_macro_espectral": f1_fft2,
        "delta_f1": f1_fft2 - f1_base
    })
    filas_ablacion.append({
        "configuracion": "MiniLM FNet FFT2 vs MiniLM Mean Pooling",
        "fold": fold,
        "f1_macro_base": f1_mean,
        "f1_macro_espectral": f1_fft2,
        "delta_f1": f1_fft2 - f1_mean
    })

df_ablacion = pd.DataFrame(filas_ablacion)

# Resumen estadistico y prueba de Wilcoxon
resumen_ablacion = []
for config in df_ablacion['configuracion'].unique():
    sub = df_ablacion[df_ablacion['configuracion'] == config]
    deltas = sub['delta_f1'].values
    media_delta = np.mean(deltas)
    std_delta = np.std(deltas)
    
    if len(deltas) >= 5 and np.any(deltas != 0):
        try:
            stat_w, p_val = stats.wilcoxon(deltas, alternative='two-sided')
        except Exception:
            stat_w, p_val = np.nan, np.nan
    else:
        stat_w, p_val = np.nan, np.nan  # Muestra insuficiente para Wilcoxon (< 5 folds)
        
    resumen_ablacion.append({
        "configuracion": config,
        "n_folds": len(deltas),
        "f1_base_media": sub['f1_macro_base'].mean(),
        "f1_espectral_media": sub['f1_macro_espectral'].mean(),
        "delta_media": media_delta,
        "delta_std": std_delta,
        "wilcoxon_stat": stat_w,
        "wilcoxon_p_valor": p_val
    })

df_resumen_ablacion = pd.DataFrame(resumen_ablacion)
ruta_ablacion = DIR_SALIDA / 'ablacion_espectral.csv'
df_ablacion.to_csv(ruta_ablacion, index=False, encoding='utf-8-sig')

ruta_resumen_ablacion = DIR_SALIDA / 'resumen_ablacion_espectral.csv'
df_resumen_ablacion.to_csv(ruta_resumen_ablacion, index=False, encoding='utf-8-sig')
print(f"Resultados de ablacion guardados en: {ruta_ablacion}")
print("\\nResumen de Ablacion Espectral (Deltas y Wilcoxon):")
print(df_resumen_ablacion.to_string(index=False))
"""))

    # =========================================================================
    # Celda 14: Markdown - Seccion D: Analisis de Brecha Val vs Test
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Seccion D: Analisis de Brecha entre Validacion y Prueba Interna (Val vs Test)
El acuerdo de asesoria estipula analizar si la validacion cruzada predice adecuadamente el comportamiento en datos no vistos:
$$\\text{Brecha} = \\text{Media Val (F1 Macro)} - \\text{Test Final (F1 Macro)}$$
Un valor cercano a cero ($|\\text{Brecha}| < 0.02$) sugiere ausencia de sobreajuste de seleccion y alta fidelidad del esquema de validacion cruzada."""))

    # =========================================================================
    # Celda 15: Codigo - Seccion D: Tabla de Brecha Val vs Test
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Calculo de la brecha |Media Val - Test Final|
filas_brecha = []

for nombre_m in df_resumen_modelos['modelo'].unique():
    sub = df_resumen_modelos[df_resumen_modelos['modelo'] == nombre_m]
    fam = sub['familia'].iloc[0]
    
    val_row = sub[sub['conjunto'] == 'val']
    test_row = sub[sub['conjunto'] == 'test']
    
    if len(val_row) > 0 and len(test_row) > 0:
        val_f1 = val_row['f1_macro_media'].iloc[0]
        val_std = val_row['f1_macro_std'].iloc[0]
        test_f1 = test_row['f1_macro_final'].iloc[0]
        brecha = val_f1 - test_f1
        
        filas_brecha.append({
            "modelo": nombre_m,
            "familia": fam,
            "f1_macro_val_media": val_f1,
            "f1_macro_val_std": val_std,
            "f1_macro_test_final": test_f1,
            "brecha_val_test": brecha,
            "abs_brecha_val_test": abs(brecha)
        })

df_brecha = pd.DataFrame(filas_brecha).sort_values("abs_brecha_val_test")
ruta_brecha = DIR_SALIDA / 'brecha_val_test.csv'
df_brecha.to_csv(ruta_brecha, index=False, encoding='utf-8-sig')
print(f"Tabla de brecha Val vs Test guardada en: {ruta_brecha}")
print(df_brecha.to_string(index=False))
"""))

    # =========================================================================
    # Celda 16: Codigo - Manifiesto de Corrida y Consolidacion en Excel
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# 1. Generacion de Manifiesto JSON
import datetime

manifiesto = {
    "fecha_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "modo": MODO,
    "semilla": SEMILLA,
    "folds_cv": FOLDS,
    "folds_transformer": FOLDS_TRANSFORMER,
    "reportar_oro_en_modelos": REPORTAR_ORO_EN_MODELOS,
    "dispositivo": str(dispositivo),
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
        "oro_en_seleccion_modelo": False,
        "oro_en_vectorizador": False,
        "estandar_oro_999_excluido": True
    },
    "versiones_librerias": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": sys.modules['transformers'].__version__,
        "datasets": sys.modules['datasets'].__version__,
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
ruta_excel = DIR_SALIDA / 'reporte_consolidado_experimento_octubre.xlsx'
with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
    df_resumen_modelos.to_excel(writer, sheet_name='Resumen_Modelos', index=False)
    pd.DataFrame(filas_folds).to_excel(writer, sheet_name='Metricas_Por_Fold', index=False)
    df_seccion_a.to_excel(writer, sheet_name='Pseudoetiquetador_vs_Oro', index=False)
    df_costo.to_excel(writer, sheet_name='Costo_Modelos', index=False)
    df_resumen_ablacion.to_excel(writer, sheet_name='Ablacion_Espectral', index=False)
    df_brecha.to_excel(writer, sheet_name='Brecha_Val_Test', index=False)

print(f"Reporte consolidado Excel generado en: {ruta_excel}")
"""))

    # =========================================================================
    # Celda 17: Markdown - Generacion de Figuras de Publicacion
    # =========================================================================
    celdas.append(nbf.v4.new_markdown_cell("""### Generacion de Figuras de Publicacion (300 DPI, Tramadas y Escala de Grises)
Todas las figuras se construyen **exclusivamente leyendo los archivos CSV generados previamente**, garantizando total desacoplamiento y reproducibilidad.
* Formato optimizado para impresion monocromatica y escala de grises.
* Sin anotaciones subjetivas o conclusiones impuestas."""))

    # =========================================================================
    # Celda 18: Codigo - Generacion y Guardado de las 5 Figuras a 300 DPI
    # =========================================================================
    celdas.append(nbf.v4.new_code_cell("""# Configuracion global de matplotlib para escala de grises y tramado
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'figure.dpi': 300
})

# Carga de datos desde los CSVs generados
csv_resumen = pd.read_csv(DIR_SALIDA / 'resumen_modelos.csv')
csv_folds = pd.read_csv(DIR_SALIDA / 'metricas_por_fold.csv')
csv_costo = pd.read_csv(DIR_SALIDA / 'costo_modelos.csv')
csv_ablacion = pd.read_csv(DIR_SALIDA / 'ablacion_espectral.csv')

# -------------------------------------------------------------------------
# FIGURA 1: Mini-Estudio F1 Macro (Val con barras de error vs Test vs Oro)
# -------------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(10, 5), dpi=300)
modelos_unicos = csv_resumen['modelo'].unique()
x_pos = np.arange(len(modelos_unicos))
ancho = 0.25

val_means, val_stds, test_finals, oro_finals = [], [], [], []
for m in modelos_unicos:
    sub = csv_resumen[csv_resumen['modelo'] == m]
    v_row = sub[sub['conjunto'] == 'val']
    t_row = sub[sub['conjunto'] == 'test']
    o_row = sub[sub['conjunto'] == 'oro_927']
    
    val_means.append(v_row['f1_macro_media'].iloc[0] * 100 if len(v_row) > 0 else 0)
    val_stds.append(v_row['f1_macro_std'].iloc[0] * 100 if len(v_row) > 0 else 0)
    test_finals.append(t_row['f1_macro_final'].iloc[0] * 100 if len(t_row) > 0 else 0)
    oro_finals.append(o_row['f1_macro_final'].iloc[0] * 100 if len(o_row) > 0 and pd.notna(o_row['f1_macro_final'].iloc[0]) else 0)

b1 = ax1.bar(x_pos - ancho, val_means, ancho, yerr=val_stds, capsize=4, label='Validacion CV (media $\\pm$ DE)', color='#333333', edgecolor='black', hatch='//')
b2 = ax1.bar(x_pos, test_finals, ancho, label='Prueba Interna 20% (final)', color='#888888', edgecolor='black', hatch='\\\\')
if any(o > 0 for o in oro_finals):
    b3 = ax1.bar(x_pos + ancho, oro_finals, ancho, label='Oro 927 Externo (final)', color='#E0E0E0', edgecolor='black', hatch='xx')

ax1.set_ylabel('F1-Score Macro (%)')
ax1.set_title('Mini-Estudio de Modelos: Desempeno en Validacion, Prueba Interna y Estandar de Oro')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(modelos_unicos, rotation=20, ha='right')
ax1.set_ylim(0, 100)
ax1.grid(axis='y', linestyle=':', alpha=0.6)
ax1.legend(loc='lower right', frameon=True)
plt.tight_layout()
ruta_fig1 = DIR_SALIDA / '01_mini_estudio_f1_val_test_oro.png'
plt.savefig(ruta_fig1, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Figura 1 guardada: {ruta_fig1.name}")

# -------------------------------------------------------------------------
# FIGURA 2: Estabilidad de Validacion Fold a Fold (Lineas)
# -------------------------------------------------------------------------
fig, ax2 = plt.subplots(figsize=(9, 4.5), dpi=300)
val_folds = csv_folds[csv_folds['conjunto'] == 'val']
estilos = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]
marcadores = ['o', 's', '^', 'D', 'v', 'x', 'p', '*']

for i, m in enumerate(modelos_unicos):
    sub = val_folds[val_folds['modelo'] == m].sort_values(by='fold')
    if len(sub) > 0:
        folds_x = [int(f) for f in sub['fold']]
        f1_vals = sub['f1_macro'].values * 100
        ax2.plot(folds_x, f1_vals, label=m, linestyle=estilos[i % len(estilos)], marker=marcadores[i % len(marcadores)], color='#222222', alpha=0.85)

ax2.set_xlabel('Numero de Fold')
ax2.set_ylabel('F1-Score Macro en Validacion (%)')
ax2.set_title('Estabilidad y Varianza a Traves de los Folds de Validacion')
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True)
plt.tight_layout()
ruta_fig2 = DIR_SALIDA / '02_estabilidad_folds_f1_val.png'
plt.savefig(ruta_fig2, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Figura 2 guardada: {ruta_fig2.name}")

# -------------------------------------------------------------------------
# FIGURA 3: Generalizacion entre Particiones (Train vs Val vs Test vs Oro)
# -------------------------------------------------------------------------
fig, ax3 = plt.subplots(figsize=(10, 5), dpi=300)
conjuntos_orden = ['train', 'val', 'test', 'oro_927', 'oro_492']
etiquetas_conjuntos = ['Train (CV)', 'Val (CV)', 'Test (20%)', 'Oro 927', 'Oro 492']
patrones = ['', '//', '\\\\', 'xx', '..']
tonos_gris = ['#222222', '#555555', '#888888', '#BBBBBB', '#EEEEEE']

n_modelos = len(modelos_unicos)
n_conj = len(conjuntos_orden)
ancho_b = 0.15
x_indices = np.arange(n_modelos)

for j, (conj, etiq) in enumerate(zip(conjuntos_orden, etiquetas_conjuntos)):
    valores_c = []
    for m in modelos_unicos:
        sub = csv_resumen[(csv_resumen['modelo'] == m) & (csv_resumen['conjunto'] == conj)]
        if len(sub) > 0:
            val = sub['f1_macro_final'].iloc[0] if pd.notna(sub['f1_macro_final'].iloc[0]) else sub['f1_macro_media'].iloc[0]
            valores_c.append(val * 100)
        else:
            valores_c.append(0)
    pos = x_indices + (j - n_conj/2) * ancho_b + ancho_b/2
    ax3.bar(pos, valores_c, ancho_b, label=etiq, color=tonos_gris[j], edgecolor='black', hatch=patrones[j])

ax3.set_ylabel('F1-Score Macro (%)')
ax3.set_title('Generalizacion entre Particiones: Aprendizaje, Evaluacion Interna y Externa')
ax3.set_xticks(x_indices)
ax3.set_xticklabels(modelos_unicos, rotation=20, ha='right')
ax3.set_ylim(0, 100)
ax3.grid(axis='y', linestyle=':', alpha=0.6)
ax3.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True)
plt.tight_layout()
ruta_fig3 = DIR_SALIDA / '03_generalizacion_particiones.png'
plt.savefig(ruta_fig3, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Figura 3 guardada: {ruta_fig3.name}")

# -------------------------------------------------------------------------
# FIGURA 4: Deltas de Ablacion Espectral (Barras con DE)
# -------------------------------------------------------------------------
fig, ax4 = plt.subplots(figsize=(8, 4.5), dpi=300)
configs_esp = csv_ablacion['configuracion'].unique()
x_esp = np.arange(len(configs_esp))
deltas_media, deltas_std = [], []

for c in configs_esp:
    sub = csv_ablacion[csv_ablacion['configuracion'] == c]
    deltas_media.append(sub['delta_f1'].mean() * 100)
    deltas_std.append(sub['delta_f1'].std() * 100)

ax4.bar(x_esp, deltas_media, yerr=deltas_std, capsize=4, color='#666666', edgecolor='black', hatch='//')
ax4.axhline(0, color='black', linewidth=1, linestyle='--')
ax4.set_ylabel('$\\Delta$ F1-Score Macro (%) vs Base')
ax4.set_title('Ablacion Espectral: Ganancia / Perdida Frente a la Linea Base')
ax4.set_xticks(x_esp)
ax4.set_xticklabels(configs_esp, rotation=25, ha='right')
ax4.grid(axis='y', linestyle=':', alpha=0.6)
plt.tight_layout()
ruta_fig4 = DIR_SALIDA / '04_ablacion_espectral_deltas.png'
plt.savefig(ruta_fig4, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Figura 4 guardada: {ruta_fig4.name}")

# -------------------------------------------------------------------------
# FIGURA 5: Desempeno F1 Macro vs Latencia CPU (Diagrama de Dispersion)
# -------------------------------------------------------------------------
fig, ax5 = plt.subplots(figsize=(8, 5), dpi=300)
df_scatter = pd.merge(csv_costo, csv_resumen[csv_resumen['conjunto'] == 'test'], on='modelo')

for _, fila in df_scatter.iterrows():
    lat = fila['latencia_cpu_ms']
    f1 = fila['f1_macro_final'] * 100 if pd.notna(fila['f1_macro_final']) else fila['f1_macro_media'] * 100
    mod_name = fila['modelo']
    fam = fila['familia_x']
    
    m_marker = 'o' if fam == 'Lexico' else ('s' if fam == 'Embeddings congelados' else '^')
    ax5.scatter(lat, f1, s=90, marker=m_marker, color='#333333', edgecolor='black')
    ax5.annotate(mod_name, (lat, f1), xytext=(5, 4), textcoords='offset points', fontsize=8)

ax5.set_xscale('log')
ax5.set_xlabel('Latencia CPU (ms por resena, escala logaritmica)')
ax5.set_ylabel('F1-Score Macro en Prueba Interna (%)')
ax5.set_title('Compromiso Eficiencia vs Desempeno: F1 Macro vs Latencia CPU')
ax5.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
ruta_fig5 = DIR_SALIDA / '05_f1_vs_latencia_cpu.png'
plt.savefig(ruta_fig5, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Figura 5 guardada: {ruta_fig5.name}")
print("\\nTodas las figuras han sido generadas y guardadas exitosamente a 300 DPI.")
"""))

    nb.cells = celdas
    return nb


def validar_sintaxis_celdas(nb):
    errores = []
    for i, celda in enumerate(nb.cells):
        if celda.cell_type == 'code':
            codigo = celda.source
            try:
                ast.parse(codigo)
            except SyntaxError as e:
                errores.append((i, str(e)))
    return errores


def construir():
    print("Construyendo cuaderno de Colab...")
    cuaderno = crear_cuaderno()
    errores = validar_sintaxis_celdas(cuaderno)
    if errores:
        for idx, err in errores:
            print(f"Error de sintaxis en celda {idx}: {err}")
        raise ValueError("El cuaderno contiene celdas con errores de sintaxis AST.")
    else:
        print("Verificacion AST completada: todas las celdas de codigo son sintacticamente validas.")

    rutas = [
        Path("notebooks/04_transformers/cuaderno_experimento_colab_transformers_espectral.ipynb"),
        Path("notebooks/04_transformers/experimento_colab_reunion_2026_10_07.ipynb")
    ]
    for ruta_salida in rutas:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta_salida, "w", encoding="utf-8") as f:
            nbf.write(cuaderno, f)
        print(f"Cuaderno creado exitosamente en: {ruta_salida}")


if __name__ == "__main__":
    construir()
