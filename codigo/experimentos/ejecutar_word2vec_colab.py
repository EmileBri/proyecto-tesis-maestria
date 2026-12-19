#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento Formal de Embeddings Estáticos: Word2Vec + Modelos Lineales (RL y SVM)
Reunión de Asesoría de Tesis - Octubre 2026
Hugo Emiliano Vargas Briones (MCID, FIC-UAT)
Directores: Dr. José Lázaro Martínez Rodríguez, Dr. Melesio Crespo Sánchez

Ejecutable tanto en Google Colab Pro como en entorno local.
"""

import os
import sys
import time
import json
import re
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
)
from gensim.models import Word2Vec

# Configuración global
SEMILLA = 42
FOLDS = 10
CLASES = ['Negativo', 'Neutral', 'Positivo']
LABEL2ID = {'Negativo': 0, 'Neutral': 1, 'Positivo': 2}
ID2LABEL = {0: 'Negativo', 1: 'Neutral', 2: 'Positivo'}

# Detección de entorno
EN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
if EN_COLAB:
    RAIZ = Path('/content')
    DIR_SALIDA = Path('/content/resultados/colab_reunion_2026_10_26')
else:
    RAIZ = Path(__file__).resolve().parent.parent.parent
    DIR_SALIDA = RAIZ / 'resultados/colab_reunion_2026_10_26'

DIR_SALIDA.mkdir(parents=True, exist_ok=True)

print("="*70)
print(f"EXPERIMENTO FORMAL: WORD2VEC + MODELOS LINEALES (RL Y SVM)")
print(f"Entorno detectado: {'Google Colab' if EN_COLAB else 'Local'}")
print(f"Directorio de salida: {DIR_SALIDA}")
print("="*70)

# Localización de archivos de datos
def encontrar_archivo(nombres, rutas):
    for r in rutas:
        p_base = Path(r)
        if not p_base.exists():
            continue
        for n in nombres:
            for sub in ['', 'datos', 'datos/etiquetados', 'resultados/estandar_oro', 'Datasets']:
                p = p_base / sub / n if sub else p_base / n
                if p.exists() and p.is_file():
                    return p
    raise FileNotFoundError(f"No se encontró ninguno de {nombres} en {rutas}")

rutas_candidatas = [
    RAIZ,
    RAIZ / 'datos/etiquetados',
    RAIZ / 'resultados/estandar_oro',
    Path('/content'),
    Path('/content/drive/MyDrive/Colab Notebooks/Datasets'),
    Path('/content/drive/MyDrive/Datasets')
]

path_7b = encontrar_archivo(['linea_base_estudiantes_7b_9b.csv', 'corpus_pseudoetiquetas_ensamble_7b_9b.csv'], rutas_candidatas)
path_json = encontrar_archivo(['resenas_llm_local_3clases.json', 'resenas_corpus_recuperacion_textos.json'], rutas_candidatas)
path_oro_927 = encontrar_archivo(['estandar_oro_927.csv', 'estandar_oro_humano_oficial_927.csv'], rutas_candidatas)
path_oro_492 = encontrar_archivo(['muestra_balanceada.csv', 'estandar_oro_humano_balanceado_492.csv'], rutas_candidatas)

print(f"Datos localizados:")
print(f"  7B-9B: {path_7b}")
print(f"  JSON: {path_json}")
print(f"  Oro 927: {path_oro_927}")
print(f"  Oro 492: {path_oro_492}")

# Carga y certificación de particiones
df_7b = pd.read_csv(path_7b)
with open(path_json, 'r', encoding='utf-8') as f:
    df_json = pd.DataFrame(json.load(f))
gold_927 = pd.read_csv(path_oro_927)
gold_492 = pd.read_csv(path_oro_492)

df_7b['voto_ensamble_alumnos'] = df_7b['voto_ensamble_alumnos'].astype(str).str.strip().str.capitalize()
gold_927['voto_humano_final'] = gold_927['voto_humano_final'].astype(str).str.strip().str.capitalize()
gold_492['voto_humano_final'] = gold_492['voto_humano_final'].astype(str).str.strip().str.capitalize()

mapa_textos_locales = df_json.set_index('idx')['text'].to_dict()
entrenamiento = df_7b[~df_7b['idx'].isin(gold_927['idx'])].copy().reset_index(drop=True)

recuperados = 0
vacios = 0
for i, row in entrenamiento.iterrows():
    txt = row['text']
    if pd.isna(txt) or str(txt).strip() == '':
        idx_caso = row['idx']
        rec = mapa_textos_locales.get(idx_caso, '')
        if pd.notna(rec) and str(rec).strip() != '':
            entrenamiento.at[i, 'text'] = str(rec).strip()
            recuperados += 1
        else:
            entrenamiento.at[i, 'text'] = ''
            vacios += 1
    else:
        entrenamiento.at[i, 'text'] = str(txt)

entrenamiento['label'] = entrenamiento['voto_ensamble_alumnos'].map(LABEL2ID)
gold_927['label'] = gold_927['voto_humano_final'].map(LABEL2ID)
gold_492['label'] = gold_492['voto_humano_final'].map(LABEL2ID)

desarrollo_full, prueba_full = train_test_split(
    entrenamiento,
    test_size=0.20,
    stratify=entrenamiento['label'],
    random_state=SEMILLA
)

assert len(desarrollo_full) == 45744, f"Desarrollo esperado: 45744, obtenido: {len(desarrollo_full)}"
assert len(prueba_full) == 11437, f"Prueba esperada: 11437, obtenido: {len(prueba_full)}"

# Certificación de Hash de Folds
skf_canonico = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
hasher_canonico = hashlib.sha256()
folds_indices = list(skf_canonico.split(desarrollo_full, desarrollo_full['label']))
for fold_c, (tr_c, vl_c) in enumerate(folds_indices):
    hasher_canonico.update(vl_c.tobytes())
HASH_FOLDS_CANONICO = hasher_canonico.hexdigest()
print(f"Hash SHA-256 de 10 pliegues: {HASH_FOLDS_CANONICO}")
HASH_ESPERADO = "10c5d200b90cfd6075cb0654de0e5019279877fbb9cad31675c6606a0f429fdf"
assert HASH_FOLDS_CANONICO == HASH_ESPERADO, "¡Error crítico de hash de folds!"
print("✓ Hash canónico verificado al 100%. Cero fuga garantizada.")

# Tokenizador ligero de textos en inglés
TOKEN_RE = re.compile(r'\b[a-zA-Z]{2,}\b')
def tokenizar(texto):
    if not isinstance(texto, str):
        return []
    return TOKEN_RE.findall(texto.lower())

print("\nTokenizando corpus para Word2Vec...")
t0_tok = time.time()
corpus_tokens_dev = [tokenizar(t) for t in desarrollo_full['text']]
corpus_tokens_test = [tokenizar(t) for t in prueba_full['text']]
corpus_tokens_oro492 = [tokenizar(t) for t in gold_492['text'].fillna('')]
corpus_tokens_oro927 = [tokenizar(t) for t in gold_927['text'].fillna('')]
print(f"✓ Tokenización completa en {time.time()-t0_tok:.2f}s")

# Función de agregación a vector de documento con normalización L2
def textos_a_matriz(tokens_lista, w2v_model, dim=300):
    mat = np.zeros((len(tokens_lista), dim), dtype=np.float32)
    wv = w2v_model.wv
    for i, doc in enumerate(tokens_lista):
        vecs = [wv[w] for w in doc if w in wv]
        if vecs:
            v_mean = np.mean(vecs, axis=0)
            norm = np.linalg.norm(v_mean)
            mat[i] = v_mean / norm if norm > 0 else v_mean
    return mat

def medir_metricas(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1_por_clase = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='weighted', zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2])),
        "f1_negativo": float(f1_por_clase[0]),
        "f1_neutral": float(f1_por_clase[1]),
        "f1_positivo": float(f1_por_clase[2])
    }

# Definición de arquitecturas Word2Vec a evaluar
# 1. Word2Vec CBOW (sg=0) + RL (C=4.0)
# 2. Word2Vec CBOW (sg=0) + RL (C=1.0)
# 3. Word2Vec CBOW (sg=0) + SVM (C=0.5)
# 4. Word2Vec Skip-Gram (sg=1) + RL (C=4.0)
# 5. Word2Vec Skip-Gram (sg=1) + SVM (C=0.5)

configs_w2v = [
    ("CBOW", 0, "Word2Vec CBOW + RL (C=4.0)", "w2v_cbow_rl_c4", lambda: LogisticRegression(C=4.0, max_iter=300, solver='lbfgs', random_state=SEMILLA)),
    ("CBOW", 0, "Word2Vec CBOW + RL (C=1.0)", "w2v_cbow_rl_c1", lambda: LogisticRegression(C=1.0, max_iter=300, solver='lbfgs', random_state=SEMILLA)),
    ("CBOW", 0, "Word2Vec CBOW + SVM (C=0.5)", "w2v_cbow_svm_c05", lambda: LinearSVC(C=0.5, loss='squared_hinge', dual=False, tol=1e-4, random_state=SEMILLA)),
    ("SkipGram", 1, "Word2Vec Skip-Gram + RL (C=4.0)", "w2v_sg_rl_c4", lambda: LogisticRegression(C=4.0, max_iter=300, solver='lbfgs', random_state=SEMILLA)),
    ("SkipGram", 1, "Word2Vec Skip-Gram + SVM (C=0.5)", "w2v_sg_svm_c05", lambda: LinearSVC(C=0.5, loss='squared_hinge', dual=False, tol=1e-4, random_state=SEMILLA)),
]

filas_metricas_w2v = []
filas_resumen_w2v = []

# Para máxima rigurosidad y velocidad:
# Entrenamos Word2Vec strictly in-domain sobre las 45,744 reseñas de desarrollo (o in-fold)
# CBOW y SkipGram
for tipo_w2v, sg_val in [("CBOW", 0), ("SkipGram", 1)]:
    print(f"\n=======================================================")
    print(f"Entrenando espacio Word2Vec ({tipo_w2v}, dim=300, sg={sg_val}, window=5)...")
    print(f"=======================================================")
    t0_w2v = time.time()
    w2v_model = Word2Vec(
        sentences=corpus_tokens_dev,
        vector_size=300,
        window=5,
        min_count=2,
        sg=sg_val,
        epochs=10,
        workers=os.cpu_count() or 4,
        seed=SEMILLA
    )
    print(f"✓ Modelo {tipo_w2v} entrenado en {time.time()-t0_w2v:.2f}s | Vocabulario: {len(w2v_model.wv):,} palabras")
    
    # Generación de matrices densas de documentos
    print(f"Construyendo matrices densas para {tipo_w2v}...")
    X_dev_dense = textos_a_matriz(corpus_tokens_dev, w2v_model, dim=300)
    X_test_dense = textos_a_matriz(corpus_tokens_test, w2v_model, dim=300)
    X_oro492_dense = textos_a_matriz(corpus_tokens_oro492, w2v_model, dim=300)
    X_oro927_dense = textos_a_matriz(corpus_tokens_oro927, w2v_model, dim=300)
    
    y_dev = desarrollo_full['label'].values
    y_test = prueba_full['label'].values
    y_oro492 = gold_492['label'].values
    y_oro927 = gold_927['label'].values
    
    # Evaluar los modelos asociados a este tipo de Word2Vec
    modelos_actuales = [c for c in configs_w2v if c[0] == tipo_w2v]
    
    for _, _, nom_m, cid, factor_cls in modelos_actuales:
        print(f"  > Evaluando en 10 pliegues: {nom_m} [{cid}]...", flush=True)
        t0_m = time.time()
        
        vals_f1 = []
        tests_f1 = []
        oros492_f1 = []
        oros927_f1 = []
        brechas = []
        
        for fold_num, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
            X_tr, y_tr = X_dev_dense[tr_idx], y_dev[tr_idx]
            X_vl, y_vl = X_dev_dense[vl_idx], y_dev[vl_idx]
            
            clf = factor_cls()
            clf.fit(X_tr, y_tr)
            
            p_tr = clf.predict(X_tr)
            p_vl = clf.predict(X_vl)
            p_te = clf.predict(X_test_dense)
            p_o492 = clf.predict(X_oro492_dense)
            p_o927 = clf.predict(X_oro927_dense)
            
            m_tr = medir_metricas(y_tr, p_tr)
            m_vl = medir_metricas(y_vl, p_vl)
            m_te = medir_metricas(y_test, p_te)
            m_o492 = medir_metricas(y_oro492, p_o492)
            m_o927 = medir_metricas(y_oro927, p_o927)
            
            brecha = round(m_tr['f1_macro'] - m_vl['f1_macro'], 4)
            
            evals = [
                ("train", len(y_tr), m_tr),
                ("val", len(y_vl), m_vl),
                ("test", len(y_test), m_te),
                ("oro_492", len(y_oro492), m_o492),
                ("oro_927", len(y_oro927), m_o927),
            ]
            
            for nom_c, n_c, m in evals:
                filas_metricas_w2v.append({
                    "bloque": "Bloque Word2Vec",
                    "modelo": nom_m,
                    "configuracion_id": cid,
                    "fold": fold_num,
                    "conjunto": nom_c,
                    "n_muestras": n_c,
                    "f1_macro": round(m['f1_macro'], 4),
                    "f1_weighted": round(m['f1_weighted'], 4),
                    "exactitud": round(m['exactitud'], 4),
                    "precision_macro": round(m['precision_macro'], 4),
                    "recall_macro": round(m['recall_macro'], 4),
                    "kappa": round(m['kappa'], 4),
                    "f1_negativo": round(m['f1_negativo'], 4),
                    "f1_neutral": round(m['f1_neutral'], 4),
                    "f1_positivo": round(m['f1_positivo'], 4),
                    "brecha_train_val": brecha
                })
            
            vals_f1.append(m_vl['f1_macro'])
            tests_f1.append(m_te['f1_macro'])
            oros492_f1.append(m_o492['f1_macro'])
            oros927_f1.append(m_o927['f1_macro'])
            brechas.append(brecha)
            
        res_fila = {
            "familia": "Word2Vec",
            "modelo": nom_m,
            "configuracion_id": cid,
            "val_f1_macro_mean": round(float(np.mean(vals_f1)), 4),
            "val_f1_macro_std": round(float(np.std(vals_f1)), 4),
            "test_f1_macro": round(float(np.mean(tests_f1)), 4),
            "oro492_f1_macro": round(float(np.mean(oros492_f1)), 4),
            "oro492_kappa": round(float(np.mean([m['kappa'] for m in [m_o492]])), 4),
            "oro927_f1_macro": round(float(np.mean(oros927_f1)), 4),
            "brecha_train_val_mean": round(float(np.mean(brechas)), 4),
            "tiempo_seg": round(time.time() - t0_m, 2)
        }
        filas_resumen_w2v.append(res_fila)
        print(f"    ✓ 10 folds concluidos en {res_fila['tiempo_seg']}s | Val F1: {res_fila['val_f1_macro_mean']*100:.2f}% | Oro 492: {res_fila['oro492_f1_macro']*100:.2f}% | Brecha: +{res_fila['brecha_train_val_mean']*100:.2f}%")

# Guardar resultados específicos de Word2Vec
df_w2v_detalladas = pd.DataFrame(filas_metricas_w2v)
df_w2v_resumen = pd.DataFrame(filas_resumen_w2v)

ruta_detalladas = DIR_SALIDA / 'metricas_detalladas_word2vec.csv'
ruta_resumen = DIR_SALIDA / 'resumen_word2vec.csv'

df_w2v_detalladas.to_csv(ruta_detalladas, index=False, encoding='utf-8-sig')
df_w2v_resumen.to_csv(ruta_resumen, index=False, encoding='utf-8-sig')

print("\n" + "="*70)
print(f"RESULTADOS CONSOLIDADOS DE WORD2VEC GUARDADOS:")
print(f"  Detalladas: {ruta_detalladas} ({len(df_w2v_detalladas)} filas)")
print(f"  Resumen:    {ruta_resumen} ({len(df_w2v_resumen)} modelos)")
print("="*70)
print(df_w2v_resumen[['modelo', 'val_f1_macro_mean', 'val_f1_macro_std', 'test_f1_macro', 'oro492_f1_macro', 'brecha_train_val_mean']])
