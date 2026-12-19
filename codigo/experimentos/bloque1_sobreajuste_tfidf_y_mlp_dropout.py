#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE 1 (Parte A y B Local - Reanudación con Checkpoint):
1. Si `rejilla_bidimensional_tfidf_dim_vs_regularizacion.csv` (156 configs) ya existe, la conserva intacta.
2. Ejecuta de forma optimizada (1 vectorización por fold y par min_df/max_df) la poda léxica `poda_lexica_mindf_maxdf_tfidf.csv`.
3. Evalúa Dropout neuronal (p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]) sobre:
   - `TF-IDF (SVD-128) + MLP con Dropout`
   - `Word2Vec (Skip-Gram 300D) + MLP con Dropout`
en los 10 pliegues canónicos (Hash SHA-256: 10c5d200b90cfd6075cb0654de0e5019279877fbb9cad31675c6606a0f429fdf).
"""

import os
import sys
import re
import time
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

SEMILLA = 42
FOLDS = 10
LABEL2ID = {'Negativo': 0, 'Neutral': 1, 'Positivo': 2}

RAIZ = Path(__file__).resolve().parent.parent
DIR_OUT = RAIZ / "resultados/bloque1_sobreajuste_y_dropout"
DIR_OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("BLOQUE 1 (REANUDACIÓN LOCAL): PODA LÉXICA TF-IDF Y DROPOUT EN MLP (TF-IDF SVD Y WORD2VEC)")
print("=" * 80)

# 1. Cargar datos y certificar el hash canónico de los 10 pliegues
df_7b = pd.read_csv(RAIZ / "datos/etiquetados/linea_base_estudiantes_7b_9b.csv")
with open(RAIZ / "datos/etiquetados/resenas_llm_local_3clases.json", "r", encoding="utf-8") as f:
    df_json = pd.DataFrame(json.load(f))
gold_927 = pd.read_csv(RAIZ / "resultados/estandar_oro/estandar_oro_927.csv")
gold_492 = pd.read_csv(RAIZ / "resultados/estandar_oro/muestra_balanceada.csv")

df_7b['voto_ensamble_alumnos'] = df_7b['voto_ensamble_alumnos'].astype(str).str.strip().str.capitalize()
gold_927['voto_humano_final'] = gold_927['voto_humano_final'].astype(str).str.strip().str.capitalize()
gold_492['voto_humano_final'] = gold_492['voto_humano_final'].astype(str).str.strip().str.capitalize()

mapa_textos = df_json.set_index('idx')['text'].to_dict()
entrenamiento = df_7b[~df_7b['idx'].isin(gold_927['idx'])].copy().reset_index(drop=True)

for i, row in entrenamiento.iterrows():
    txt = row['text']
    if pd.isna(txt) or str(txt).strip() == '':
        rec = mapa_textos.get(row['idx'], '')
        entrenamiento.at[i, 'text'] = str(rec).strip() if (pd.notna(rec) and str(rec).strip() != '') else ''
    else:
        entrenamiento.at[i, 'text'] = str(txt)

entrenamiento['label'] = entrenamiento['voto_ensamble_alumnos'].map(LABEL2ID)
gold_927['label'] = gold_927['voto_humano_final'].map(LABEL2ID)
gold_492['label'] = gold_492['voto_humano_final'].map(LABEL2ID)

desarrollo_df, prueba_df = train_test_split(
    entrenamiento, test_size=0.20, stratify=entrenamiento['label'], random_state=SEMILLA
)
assert len(desarrollo_df) == 45744 and len(prueba_df) == 11437

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
hasher = hashlib.sha256()
folds_indices = list(skf.split(desarrollo_df, desarrollo_df['label']))
for _, (_, vl_idx) in enumerate(folds_indices):
    hasher.update(vl_idx.tobytes())
HASH_OBTENIDO = hasher.hexdigest()
assert HASH_OBTENIDO == "10c5d200b90cfd6075cb0654de0e5019279877fbb9cad31675c6606a0f429fdf"
print(f"✓ Hash SHA-256 verificado: {HASH_OBTENIDO}")

textos_dev = desarrollo_df['text'].values
y_dev = desarrollo_df['label'].values
textos_test = prueba_df['text'].values
y_test = prueba_df['label'].values
textos_o492 = gold_492['text'].fillna('').values
y_o492 = gold_492['label'].values
textos_o927 = gold_927['text'].fillna('').values
y_o927 = gold_927['label'].values

ruta_grid = DIR_OUT / "rejilla_bidimensional_tfidf_dim_vs_regularizacion.csv"
if ruta_grid.exists():
    df_g = pd.read_csv(ruta_grid)
    print(f"[1/3] ✓ Checkpoint detectado: {ruta_grid.name} ({len(df_g)} configuraciones ya completadas).")

# ------------------------------------------------------------------------------
# PARTE 2: EXPERIMENTO DE PODA LÉXICA (min_df y max_df) OPTIMIZADO POR PLIEGUE
# ------------------------------------------------------------------------------
print("\n[2/3] Evaluando efecto de poda léxica (min_df y max_df) sobre el vocabulario completo TF-IDF...")
t0_poda = time.time()
pares_poda = [(2, 1.0), (5, 1.0), (10, 1.0), (20, 1.0), (35, 1.0), (50, 1.0), (5, 0.90), (15, 0.90), (30, 0.90)]
configs_clf = [(4.0, "balanced"), (1.0, "balanced"), (0.5, "balanced"), (0.25, "balanced"), (1.0, None), (0.25, None)]

acum_poda = {(md, mxd, c_v, str(cw_v)): [] for (md, mxd) in pares_poda for (c_v, cw_v) in configs_clf}

for (min_df_v, max_df_v) in pares_poda:
    for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
        vec = TfidfVectorizer(max_features=None, ngram_range=(1, 2), min_df=min_df_v, max_df=max_df_v, sublinear_tf=True)
        X_tr = vec.fit_transform(textos_dev[tr_idx])
        X_vl = vec.transform(textos_dev[vl_idx])
        X_te = vec.transform(textos_test)
        X_492 = vec.transform(textos_o492)
        X_927 = vec.transform(textos_o927)
        dim_ef = X_tr.shape[1]

        for (c_val, cw_val) in configs_clf:
            clf = LogisticRegression(C=c_val, class_weight=cw_val, max_iter=600, random_state=SEMILLA)
            clf.fit(X_tr, y_dev[tr_idx])
            acum_poda[(min_df_v, max_df_v, c_val, str(cw_val))].append((
                dim_ef,
                f1_score(y_dev[tr_idx], clf.predict(X_tr), average='macro'),
                f1_score(y_dev[vl_idx], clf.predict(X_vl), average='macro'),
                f1_score(y_test, clf.predict(X_te), average='macro'),
                f1_score(y_o492, clf.predict(X_492), average='macro'),
                f1_score(y_o927, clf.predict(X_927), average='macro'),
            ))
    print(f"  ✓ Poda min_df={min_df_v}, max_df={max_df_v} completada en 10 folds ({time.time()-t0_poda:.1f}s)")

registros_poda = []
for (min_df_v, max_df_v, c_val, cw_str), vals_f in acum_poda.items():
    arr = np.array(vals_f)
    registros_poda.append({
        "min_df": min_df_v,
        "max_df": max_df_v,
        "C": c_val,
        "class_weight": cw_str,
        "dim_efectiva": int(np.mean(arr[:, 0])),
        "train_f1_macro": np.mean(arr[:, 1]),
        "val_f1_macro": np.mean(arr[:, 2]),
        "val_f1_std": np.std(arr[:, 2], ddof=1),
        "test_f1_macro": np.mean(arr[:, 3]),
        "test_f1_std": np.std(arr[:, 3], ddof=1),
        "oro492_f1_macro": np.mean(arr[:, 4]),
        "oro927_f1_macro": np.mean(arr[:, 5]),
        "brecha_train_val": np.mean(arr[:, 1] - arr[:, 2]),
        "brecha_train_test": np.mean(arr[:, 1] - arr[:, 3]),
    })

df_poda = pd.DataFrame(registros_poda)
df_poda.to_csv(DIR_OUT / "poda_lexica_mindf_maxdf_tfidf.csv", index=False, encoding="utf-8-sig")
print(f"✓ Guardado: poda_lexica_mindf_maxdf_tfidf.csv ({len(df_poda)} configuraciones)")

# ------------------------------------------------------------------------------
# PARTE 3: EVALUACIÓN DE DROPOUT NEURONAL SOBRE TF-IDF (SVD-128 + MLP) Y WORD2VEC (300D + MLP)
# ------------------------------------------------------------------------------
print("\n[3/3] Evaluando Dropout neuronal (p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]) sobre TF-IDF (SVD-128 + MLP) y Word2Vec (300D + MLP)...")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(SEMILLA)
np.random.seed(SEMILLA)

class MLPClasificadorDropout(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=256, num_classes=3, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    def forward(self, x):
        return self.net(x)

TOKEN_RE = re.compile(r'\b[a-zA-Z]{2,}\b')
def tokenizar(txt):
    return TOKEN_RE.findall(txt.lower()) if isinstance(txt, str) else []

tokens_dev = [tokenizar(t) for t in textos_dev]
tokens_test = [tokenizar(t) for t in textos_test]
tokens_o492 = [tokenizar(t) for t in textos_o492]
tokens_o927 = [tokenizar(t) for t in textos_o927]

def tokens_a_w2v_mat(lista_tok, w2v_mod, dim=300):
    kv = w2v_mod.wv
    mat = np.zeros((len(lista_tok), dim), dtype=np.float32)
    for idx_d, toks in enumerate(lista_tok):
        vecs = [kv[w] for w in toks if w in kv]
        if vecs:
            v = np.mean(vecs, axis=0)
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                v = v / norm
            mat[idx_d] = v
    return mat

niveles_dropout = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
acum_mlp_tfidf = {p: [] for p in niveles_dropout}
acum_mlp_w2v = {p: [] for p in niveles_dropout}

for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
    # A. Representación TF-IDF -> SVD-128 dentro del pliegue
    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    X_tr_sp = vec.fit_transform(textos_dev[tr_idx])
    X_vl_sp = vec.transform(textos_dev[vl_idx])
    X_te_sp = vec.transform(textos_test)
    X_492_sp = vec.transform(textos_o492)
    X_927_sp = vec.transform(textos_o927)

    svd = TruncatedSVD(n_components=128, random_state=SEMILLA)
    Z_tr = torch.tensor(svd.fit_transform(X_tr_sp), dtype=torch.float32, device=device)
    Z_vl = torch.tensor(svd.transform(X_vl_sp), dtype=torch.float32, device=device)
    Z_te = torch.tensor(svd.transform(X_te_sp), dtype=torch.float32, device=device)
    Z_492 = torch.tensor(svd.transform(X_492_sp), dtype=torch.float32, device=device)
    Z_927 = torch.tensor(svd.transform(X_927_sp), dtype=torch.float32, device=device)

    # B. Representación Word2Vec Skip-Gram 300D dentro del pliegue
    w2v = Word2Vec(
        sentences=[tokens_dev[idx_t] for idx_t in tr_idx],
        vector_size=300, window=5, min_count=5, sg=1, workers=6, epochs=7, seed=SEMILLA + fold_i
    )
    W_tr = torch.tensor(tokens_a_w2v_mat([tokens_dev[idx_t] for idx_t in tr_idx], w2v), dtype=torch.float32, device=device)
    W_vl = torch.tensor(tokens_a_w2v_mat([tokens_dev[idx_v] for idx_v in vl_idx], w2v), dtype=torch.float32, device=device)
    W_te = torch.tensor(tokens_a_w2v_mat(tokens_test, w2v), dtype=torch.float32, device=device)
    W_492 = torch.tensor(tokens_a_w2v_mat(tokens_o492, w2v), dtype=torch.float32, device=device)
    W_927 = torch.tensor(tokens_a_w2v_mat(tokens_o927, w2v), dtype=torch.float32, device=device)

    y_tr_t = torch.tensor(y_dev[tr_idx], dtype=torch.long, device=device)

    for p_drop in niveles_dropout:
        # 1. Entrenar TF-IDF SVD-128 + MLP
        torch.manual_seed(SEMILLA + fold_i)
        m_tfidf = MLPClasificadorDropout(in_dim=128, hidden_dim=256, num_classes=3, dropout_p=p_drop).to(device)
        opt1 = torch.optim.AdamW(m_tfidf.parameters(), lr=1.8e-3, weight_decay=0.02)
        crit = nn.CrossEntropyLoss()
        n_tr = Z_tr.size(0)
        m_tfidf.train()
        for ep in range(16):
            perm = torch.randperm(n_tr, device=device)
            for b_s in range(0, n_tr, 512):
                b_idx = perm[b_s:b_s + 512]
                opt1.zero_grad()
                loss = crit(m_tfidf(Z_tr[b_idx]), y_tr_t[b_idx])
                loss.backward()
                opt1.step()
        m_tfidf.eval()
        with torch.no_grad():
            acum_mlp_tfidf[p_drop].append((
                f1_score(y_dev[tr_idx], m_tfidf(Z_tr).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_dev[vl_idx], m_tfidf(Z_vl).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_test, m_tfidf(Z_te).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_o492, m_tfidf(Z_492).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_o927, m_tfidf(Z_927).argmax(dim=-1).cpu().numpy(), average='macro'),
            ))

        # 2. Entrenar Word2Vec 300D + MLP
        torch.manual_seed(SEMILLA + fold_i)
        m_w2v = MLPClasificadorDropout(in_dim=300, hidden_dim=256, num_classes=3, dropout_p=p_drop).to(device)
        opt2 = torch.optim.AdamW(m_w2v.parameters(), lr=1.8e-3, weight_decay=0.02)
        m_w2v.train()
        for ep in range(16):
            perm = torch.randperm(n_tr, device=device)
            for b_s in range(0, n_tr, 512):
                b_idx = perm[b_s:b_s + 512]
                opt2.zero_grad()
                loss = crit(m_w2v(W_tr[b_idx]), y_tr_t[b_idx])
                loss.backward()
                opt2.step()
        m_w2v.eval()
        with torch.no_grad():
            acum_mlp_w2v[p_drop].append((
                f1_score(y_dev[tr_idx], m_w2v(W_tr).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_dev[vl_idx], m_w2v(W_vl).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_test, m_w2v(W_te).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_o492, m_w2v(W_492).argmax(dim=-1).cpu().numpy(), average='macro'),
                f1_score(y_o927, m_w2v(W_927).argmax(dim=-1).cpu().numpy(), average='macro'),
            ))
    print(f"  ✓ Fold {fold_i}/10 completado para TF-IDF SVD-128 + MLP y Word2Vec 300D + MLP (6 niveles de Dropout).")

registros_mlp = []
for familia_mlp, dic_acum in [("TF-IDF (SVD-128) + MLP", acum_mlp_tfidf), ("Word2Vec (Skip-Gram 300D) + MLP", acum_mlp_w2v)]:
    for p_drop, lista_m in dic_acum.items():
        arr = np.array(lista_m)
        registros_mlp.append({
            "familia": familia_mlp,
            "modelo": f"{familia_mlp} (Dropout={p_drop:.2f})",
            "dropout_p": p_drop,
            "train_f1_macro": np.mean(arr[:, 0]),
            "val_f1_macro": np.mean(arr[:, 1]),
            "val_f1_std": np.std(arr[:, 1], ddof=1),
            "test_f1_macro": np.mean(arr[:, 2]),
            "test_f1_std": np.std(arr[:, 2], ddof=1),
            "oro492_f1_macro": np.mean(arr[:, 3]),
            "oro927_f1_macro": np.mean(arr[:, 4]),
            "brecha_train_val": np.mean(arr[:, 0] - arr[:, 1]),
            "brecha_train_test": np.mean(arr[:, 0] - arr[:, 2]),
        })

df_mlp = pd.DataFrame(registros_mlp)
df_mlp.to_csv(DIR_OUT / "dropout_mlp_tfidf_y_word2vec.csv", index=False, encoding="utf-8-sig")
print("✓ Guardado: dropout_mlp_tfidf_y_word2vec.csv")
print("=" * 80)
