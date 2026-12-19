#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Barrido fino de hiperparámetros (Sweet Spot: equilibrio entre sobreajuste y subajuste)
en Google Colab Pro (A100 High-RAM) sobre los 10 pliegues canónicos (Semilla 42).

Resuelve dos brechas detectadas en el Bloque 1 previo:
1. TF-IDF 2D (C x max_features): elimina la fila duplicada 50k/None y explora la zona
   fina de equilibrio para RL_L2_balanced y LinearSVC_L2_balanced.
2. Transformers y H2 Fourier 1D (Dropout x Kc): aísla dropout_p (sin apilar cambios
   bruscos de freeze/wd/label_smoothing) y evalúa Train sobre el 100% de los 41,170
   casos del pliegue para eliminar sesgo muestral y detectar exactamente dónde inicia
   el subajuste (Test > Train).

Regla metodológica: Los conjuntos de Oro Humano (927 y 492) se evalúan
únicamente post-hoc; nunca intervienen en entrenamiento ni en selección del punto óptimo.
"""

import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup

SEMILLA = 42
FOLDS = 10
MAX_LEN = 128
HASH_CANONICO = "10c5d200b90cfd6075cb0654de0e5019279877fbb9cad31675c6606a0f429fdf"
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}

EN_COLAB = os.path.exists("/content")
RAIZ = Path("/content") if EN_COLAB else Path(__file__).resolve().parent.parent
DIR_OUT = RAIZ / "resultados" / "sweetspot_hiperparametros"
DIR_OUT.mkdir(parents=True, exist_ok=True)


def localizar(nombre_rel, alt_nombre):
    bases = [
        RAIZ,
        Path("/content"),
        Path("/content/datos"),
        Path("/content/drive/MyDrive/Colab Notebooks/Datasets"),
    ]
    for base in bases:
        for cand in (base / nombre_rel, base / alt_nombre):
            if cand.exists():
                return cand
    raise FileNotFoundError(f"No se encontró {nombre_rel} ni {alt_nombre} en rutas conocidas.")


def cargar_datos_canonicos():
    p_7b = localizar("datos/etiquetados/linea_base_estudiantes_7b_9b.csv", "linea_base_estudiantes_7b_9b.csv")
    p_json = localizar("datos/etiquetados/resenas_llm_local_3clases.json", "resenas_llm_local_3clases.json")
    p_o927 = localizar("resultados/estandar_oro/estandar_oro_927.csv", "estandar_oro_927.csv")
    p_o492 = localizar("resultados/estandar_oro/muestra_balanceada.csv", "muestra_balanceada.csv")

    df_7b = pd.read_csv(p_7b)
    with open(p_json, "r", encoding="utf-8") as f:
        df_json = pd.DataFrame(json.load(f))
    gold_927 = pd.read_csv(p_o927)
    gold_492 = pd.read_csv(p_o492)

    df_7b["voto_ensamble_alumnos"] = df_7b["voto_ensamble_alumnos"].astype(str).str.strip().str.capitalize()
    gold_927["voto_humano_final"] = gold_927["voto_humano_final"].astype(str).str.strip().str.capitalize()
    gold_492["voto_humano_final"] = gold_492["voto_humano_final"].astype(str).str.strip().str.capitalize()

    mapa_textos = df_json.set_index("idx")["text"].to_dict()
    entrenamiento = df_7b[~df_7b["idx"].isin(gold_927["idx"])].copy().reset_index(drop=True)

    # Recuperar los 17 textos nulos presentes en el JSON local y conservar los 85 vacíos
    mask_vacio = entrenamiento["text"].isna() | (entrenamiento["text"].astype(str).str.strip() == "")
    if mask_vacio.any():
        rec = entrenamiento.loc[mask_vacio, "idx"].map(mapa_textos).fillna("")
        entrenamiento.loc[mask_vacio, "text"] = rec.astype(str).str.strip()
    entrenamiento["text"] = entrenamiento["text"].fillna("").astype(str)

    entrenamiento["label"] = entrenamiento["voto_ensamble_alumnos"].map(LABEL2ID)
    gold_927["label"] = gold_927["voto_humano_final"].map(LABEL2ID)
    gold_492["label"] = gold_492["voto_humano_final"].map(LABEL2ID)

    desarrollo_df, prueba_df = train_test_split(
        entrenamiento, test_size=0.20, stratify=entrenamiento["label"], random_state=SEMILLA
    )
    assert len(desarrollo_df) == 45744 and len(prueba_df) == 11437
    assert set(desarrollo_df["idx"]).isdisjoint(set(gold_927["idx"]))

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
    folds_indices = list(skf.split(desarrollo_df, desarrollo_df["label"]))
    hasher = hashlib.sha256()
    for _, vl_idx in folds_indices:
        hasher.update(vl_idx.tobytes())
    assert hasher.hexdigest() == HASH_CANONICO, "Hash SHA-256 canónico no coincide."

    return desarrollo_df, prueba_df, gold_492, gold_927, folds_indices


class TransformerControlado(nn.Module):
    def __init__(self, hf_tag, dropout_p=0.15, num_clases=3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_tag)
        for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob", "dropout", "attention_dropout"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, dropout_p)
        self.encoder = AutoModel.from_pretrained(hf_tag, config=cfg)
        self.head_drop = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(cfg.hidden_size, num_clases)

    def forward(self, in_ids, att_mask):
        hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_drop(pooled))


class H2FourierControlado(nn.Module):
    def __init__(self, hf_tag, dropout_p=0.15, spectral_dropout_p=0.0, cutoff_kc=128, num_clases=3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_tag)
        cfg.hidden_dropout_prob = dropout_p
        cfg.attention_probs_dropout_prob = dropout_p
        self.encoder = AutoModel.from_pretrained(hf_tag, config=cfg)
        h_dim = cfg.hidden_size
        self.cutoff_kc = cutoff_kc
        self.spec_drop = nn.Dropout(spectral_dropout_p) if spectral_dropout_p > 0 else nn.Identity()

        freq_mask = torch.ones((1, MAX_LEN, 1), dtype=torch.float32)
        if cutoff_kc < MAX_LEN:
            freq_mask[:, cutoff_kc:, :] = 0.0
        self.register_buffer("freq_mask", freq_mask)

        self.norm1 = nn.LayerNorm(h_dim)
        self.ffn = nn.Sequential(
            nn.Linear(h_dim, h_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(h_dim * 2, h_dim),
            nn.Dropout(dropout_p),
        )
        self.norm2 = nn.LayerNorm(h_dim)
        self.head_drop = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(h_dim, num_clases)

    def forward(self, in_ids, att_mask):
        hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        fft_c = torch.fft.fft((hidden * mask).float(), dim=1)
        if self.cutoff_kc < MAX_LEN:
            fft_c = fft_c * self.freq_mask
        fft_real = self.spec_drop(fft_c.real).to(hidden.dtype)
        h_res = self.norm1(hidden + fft_real)
        h_out = self.norm2(h_res + self.ffn(h_res))
        pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_drop(pooled))


@torch.no_grad()
def evaluar_gpu(model, ids_t, mask_t, amp_dtype, batch_size=1024, idx_sub=None):
    model.eval()
    if idx_sub is not None:
        ids_t = ids_t[idx_sub]
        mask_t = mask_t[idx_sub]
    preds = []
    use_amp = ids_t.device.type == "cuda"
    for i in range(0, ids_t.size(0), batch_size):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(ids_t[i : i + batch_size], mask_t[i : i + batch_size])
        else:
            logits = model(ids_t[i : i + batch_size], mask_t[i : i + batch_size])
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def ejecutar_tfidf_sweetspot(desarrollo_df, prueba_df, gold_492, gold_927, folds_indices):
    print("\n" + "=" * 80)
    print("PARTE A: BARRIDO FINO 2D TF-IDF (max_features x C) PARA RL Y LINEARSVC")
    print("=" * 80)
    ruta_out = DIR_OUT / "tfidf_sweetspot_2d.csv"
    ruta_folds = DIR_OUT / "tfidf_sweetspot_2d_folds.csv"

    textos_dev = desarrollo_df["text"].values
    y_dev = desarrollo_df["label"].values
    textos_test = prueba_df["text"].values
    y_test = prueba_df["label"].values
    textos_o492 = gold_492["text"].fillna("").values
    y_o492 = gold_492["label"].values
    textos_o927 = gold_927["text"].fillna("").values
    y_o927 = gold_927["label"].values

    max_features_list = [2500, 5000, 8000, 10000, 14000, 18000, 25000, 32000, None]
    rl_cs = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00, 1.50, 2.50, 4.00]
    svc_cs = [0.01, 0.03, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00, 2.00]

    modelos_cfg = [("RL_L2_balanced", c) for c in rl_cs] + [("LinearSVC_L2_balanced", c) for c in svc_cs]

    filas_res, registros_folds, mf_completos = [], [], set()
    if ruta_out.exists() and ruta_folds.exists():
        df_ro = pd.read_csv(ruta_out)
        df_rf = pd.read_csv(ruta_folds)
        filas_res = df_ro.to_dict(orient="records")
        registros_folds = df_rf.to_dict(orient="records")
        mf_completos = set(df_ro["max_features_config"].astype(str).tolist())
        print(f"✓ Checkpoint TF-IDF cargado: {len(mf_completos)} configuraciones max_features ya guardadas.")

    def _correr_fold(mf, fold_i, tr_idx, vl_idx):
        vec = TfidfVectorizer(max_features=mf, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        X_tr = vec.fit_transform(textos_dev[tr_idx])
        X_vl = vec.transform(textos_dev[vl_idx])
        X_te = vec.transform(textos_test)
        X_492 = vec.transform(textos_o492)
        X_927 = vec.transform(textos_o927)
        dim_ef = X_tr.shape[1]

        res_fold = []
        with threadpool_limits(limits=1):
            for clf_nom, c_val in modelos_cfg:
                if clf_nom == "RL_L2_balanced":
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=800, random_state=SEMILLA)
                else:
                    clf = LinearSVC(C=c_val, class_weight="balanced", max_iter=2000, random_state=SEMILLA)
                clf.fit(X_tr, y_dev[tr_idx])

                tr_f1 = f1_score(y_dev[tr_idx], clf.predict(X_tr), average="macro")
                vl_f1 = f1_score(y_dev[vl_idx], clf.predict(X_vl), average="macro")
                te_f1 = f1_score(y_test, clf.predict(X_te), average="macro")
                o492_f1 = f1_score(y_o492, clf.predict(X_492), average="macro")
                o927_f1 = f1_score(y_o927, clf.predict(X_927), average="macro")
                res_fold.append((clf_nom, c_val, fold_i, dim_ef, tr_f1, vl_f1, te_f1, o492_f1, o927_f1))
        return res_fold

    n_jobs = min(FOLDS, os.cpu_count() or 1)
    t0 = time.time()
    for mf in max_features_list:
        mf_nom = "Full" if mf is None else str(mf)
        if mf_nom in mf_completos:
            print(f"  -> Saltando max_features={mf_nom} (checkpoint)")
            continue
        t_mf = time.time()
        salidas_folds = Parallel(n_jobs=n_jobs)(
            delayed(_correr_fold)(mf, fold_i, tr_idx, vl_idx)
            for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1)
        )

        acum_mf = {(clf_nom, c_val): [] for (clf_nom, c_val) in modelos_cfg}
        for res_fold in salidas_folds:
            for clf_nom, c_val, fold_i, dim_ef, tr_f1, vl_f1, te_f1, o492_f1, o927_f1 in res_fold:
                acum_mf[(clf_nom, c_val)].append((dim_ef, tr_f1, vl_f1, te_f1, o492_f1, o927_f1))
                registros_folds.append({
                    "clasificador": clf_nom,
                    "max_features_config": mf_nom,
                    "dim_efectiva": dim_ef,
                    "C": c_val,
                    "fold": fold_i,
                    "train_f1_macro": tr_f1,
                    "val_f1_macro": vl_f1,
                    "test_f1_macro": te_f1,
                    "oro492_f1_macro": o492_f1,
                    "oro927_f1_macro": o927_f1,
                    "brecha_train_val": tr_f1 - vl_f1,
                    "brecha_train_test": tr_f1 - te_f1,
                })

        for (clf_nom, c_val), vals in acum_mf.items():
            arr = np.array(vals)
            filas_res.append({
                "clasificador": clf_nom,
                "max_features_config": mf_nom,
                "dim_efectiva": int(round(np.mean(arr[:, 0]))),
                "C": c_val,
                "train_f1_macro": float(np.mean(arr[:, 1])),
                "val_f1_macro": float(np.mean(arr[:, 2])),
                "val_f1_std": float(np.std(arr[:, 2], ddof=1)),
                "test_f1_macro": float(np.mean(arr[:, 3])),
                "test_f1_std": float(np.std(arr[:, 3], ddof=1)),
                "oro492_f1_macro": float(np.mean(arr[:, 4])),
                "oro927_f1_macro": float(np.mean(arr[:, 5])),
                "brecha_train_val": float(np.mean(arr[:, 1] - arr[:, 2])),
                "brecha_train_test": float(np.mean(arr[:, 1] - arr[:, 3])),
            })

        pd.DataFrame(filas_res).to_csv(ruta_out, index=False, encoding="utf-8-sig")
        pd.DataFrame(registros_folds).to_csv(ruta_folds, index=False, encoding="utf-8-sig")
        print(f"  ✓ max_features={mf_nom} completado en 10 folds ({time.time()-t_mf:.1f}s) [guardado]")

    print(f"✓ PARTE A completada en {(time.time()-t0)/60:.2f} min -> {ruta_out}")


def ejecutar_gpu_sweetspot(
    desarrollo_df,
    prueba_df,
    gold_492,
    gold_927,
    folds_indices,
    inicio=1,
    fin=None,
    reversa=False,
    sufijo="",
):
    assert torch.cuda.is_available(), "Se requiere GPU CUDA para la Parte B."
    dispositivo = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print("\n" + "=" * 80)
    print(f"PARTE B: BARRIDO FINO DE DROPOUT Y Kc (GPU: {torch.cuda.get_device_name(0)}, AMP={amp_dtype})")
    print("=" * 80)

    y_dev_np = desarrollo_df["label"].values
    y_test_np = prueba_df["label"].values
    y_o492_np = gold_492["label"].values
    y_o927_np = gold_927["label"].values
    y_dev_gpu = torch.tensor(y_dev_np, dtype=torch.long, device=dispositivo)

    def tokenizar_a_gpu(hf_tag):
        tok = AutoTokenizer.from_pretrained(hf_tag)
        def _enc(textos):
            enc = tok(list(textos), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
            return enc["input_ids"].to(dispositivo), enc["attention_mask"].to(dispositivo)
        return (
            _enc(desarrollo_df["text"].tolist()),
            _enc(prueba_df["text"].tolist()),
            _enc(gold_492["text"].fillna("").tolist()),
            _enc(gold_927["text"].fillna("").tolist()),
        )

    print("Pre-tokenizando corpus en VRAM...")
    # MiniLM-L6, MiniLM-L12 y H2 comparten el vocabulario WordPiece de all-MiniLM-L6-v2
    tok_minilm = tokenizar_a_gpu("sentence-transformers/all-MiniLM-L6-v2")
    tok_distil = tokenizar_a_gpu("distilbert-base-uncased")
    print("✓ Tensores cargados en VRAM.")

    # Cachear pesos base una sola vez en disco para evitar 490 consultas HTTP a HuggingFace Hub
    hf_tags = [
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "distilbert-base-uncased",
    ]
    hf_cache_dir = Path("/tmp/hf_local_cache")
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    hf_local = {}
    for tag in hf_tags:
        d_tag = hf_cache_dir / tag.replace("/", "__")
        if not (d_tag / "config.json").exists():
            AutoConfig.from_pretrained(tag).save_pretrained(d_tag)
            AutoModel.from_pretrained(tag).save_pretrained(d_tag)
        hf_local[tag] = str(d_tag)
    print("✓ Pesos base cacheados localmente.")

    # Hiperparámetros aislados: wd=0.01, freeze=0, label_smoothing=0.05 fijos
    experimentos = []
    for fam, tag in [
        ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2"),
        ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2"),
        ("DistilBERT", "distilbert-base-uncased"),
    ]:
        for dp in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
            experimentos.append((fam, tag, "transformer", dp, 0.00, 128))

    # H2 Fourier 1D: rejilla 2D Kc x Dropout sin spectral_dropout + 4 puntos con spectral_dropout suave
    for kc in [128, 96, 64]:
        for dp in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
            experimentos.append(("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", dp, 0.00, kc))
    for kc in [128, 96]:
        for sp in [0.05, 0.10]:
            experimentos.append(("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.20, sp, kc))

    ruta_res = DIR_OUT / f"sweetspot_dropout_resumen{sufijo}.csv"
    ruta_fld = DIR_OUT / f"sweetspot_dropout_10folds{sufijo}.csv"

    registros_res, registros_fld, completados = [], [], set()
    if ruta_res.exists() and ruta_fld.exists():
        df_rp = pd.read_csv(ruta_res)
        df_fp = pd.read_csv(ruta_fld)
        registros_res = df_rp.to_dict(orient="records")
        registros_fld = df_fp.to_dict(orient="records")
        completados = set(df_rp["configuracion"].tolist())
        print(f"✓ Checkpoint cargado: {len(completados)} configuraciones ya completadas.")

    t_global = time.time()
    n_tot = len(experimentos)
    sub_exps = list(enumerate(experimentos, 1))[inicio - 1 : fin]
    if reversa:
        sub_exps = list(reversed(sub_exps))
    print(f"Cola GPU activa: {len(sub_exps)}/{n_tot} configs (inicio={inicio}, fin={fin or n_tot}, reversa={reversa}, sufijo='{sufijo}')")

    for idx_e, (fam, hf_tag, arq, dp, sp, kc) in sub_exps:
        cfg_nom = (
            f"{fam} (drop={dp:.2f}, spec={sp:.2f}, Kc={kc})"
            if arq == "fourier"
            else f"{fam} (drop={dp:.2f})"
        )
        if cfg_nom in completados:
            print(f"[{idx_e}/{n_tot}] Saltando checkpoint: {cfg_nom}", flush=True)
            continue

        tok_pack = tok_distil if "distilbert" in hf_tag else tok_minilm
        (dev_ids, dev_mask), (te_ids, te_mask), (o492_ids, o492_mask), (o927_ids, o927_mask) = tok_pack

        t_exp = time.time()
        metricas_10f = []
        for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
            torch.manual_seed(SEMILLA + fold_i)
            np.random.seed(SEMILLA + fold_i)

            if arq == "fourier":
                model = H2FourierControlado(hf_local[hf_tag], dropout_p=dp, spectral_dropout_p=sp, cutoff_kc=kc).to(dispositivo)
            else:
                model = TransformerControlado(hf_local[hf_tag], dropout_p=dp).to(dispositivo)

            opt = torch.optim.AdamW(model.parameters(), lr=8.1e-5, weight_decay=0.01, fused=True)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)

            batch_sz = 128
            epochs = 2
            tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=dispositivo)
            vl_idx_t = torch.tensor(vl_idx, dtype=torch.long, device=dispositivo)
            n_tr = len(tr_idx)
            steps = ((n_tr + batch_sz - 1) // batch_sz) * epochs
            sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(steps * 0.08), num_training_steps=steps)

            model.train()
            for _ in range(epochs):
                perm = tr_idx_t[torch.randperm(n_tr, device=dispositivo)]
                for i in range(0, n_tr, batch_sz):
                    b = perm[i : i + batch_sz]
                    opt.zero_grad()
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(dev_ids[b], dev_mask[b])
                        loss = crit(logits, y_dev_gpu[b])
                    loss.backward()
                    opt.step()
                    sch.step()

            # Evaluación exacta sobre el 100% de Train (sin muestreo parcial)
            p_tr = evaluar_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=tr_idx_t)
            p_vl = evaluar_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=vl_idx_t)
            p_te = evaluar_gpu(model, te_ids, te_mask, amp_dtype)
            p_492 = evaluar_gpu(model, o492_ids, o492_mask, amp_dtype)
            p_927 = evaluar_gpu(model, o927_ids, o927_mask, amp_dtype)

            tr_f1 = f1_score(y_dev_np[tr_idx], p_tr, average="macro")
            vl_f1 = f1_score(y_dev_np[vl_idx], p_vl, average="macro")
            te_f1 = f1_score(y_test_np, p_te, average="macro")
            o492_f1 = f1_score(y_o492_np, p_492, average="macro")
            o927_f1 = f1_score(y_o927_np, p_927, average="macro")

            metricas_10f.append((tr_f1, vl_f1, te_f1, o492_f1, o927_f1))
            registros_fld.append({
                "familia": fam,
                "configuracion": cfg_nom,
                "dropout_p": dp,
                "spectral_dropout_p": sp,
                "cutoff_kc": kc,
                "fold": fold_i,
                "train_f1_macro": tr_f1,
                "val_f1_macro": vl_f1,
                "test_f1_macro": te_f1,
                "oro492_f1_macro": o492_f1,
                "oro927_f1_macro": o927_f1,
                "brecha_train_val": tr_f1 - vl_f1,
                "brecha_train_test": tr_f1 - te_f1,
            })
            del model, opt, sch
        torch.cuda.empty_cache()

        arr = np.array(metricas_10f)
        res_row = {
            "familia": fam,
            "configuracion": cfg_nom,
            "dropout_p": dp,
            "spectral_dropout_p": sp,
            "cutoff_kc": kc,
            "train_f1_macro": float(np.mean(arr[:, 0])),
            "val_f1_macro": float(np.mean(arr[:, 1])),
            "val_f1_std": float(np.std(arr[:, 1], ddof=1)),
            "test_f1_macro": float(np.mean(arr[:, 2])),
            "test_f1_std": float(np.std(arr[:, 2], ddof=1)),
            "oro492_f1_macro": float(np.mean(arr[:, 3])),
            "oro927_f1_macro": float(np.mean(arr[:, 4])),
            "brecha_train_val": float(np.mean(arr[:, 0] - arr[:, 1])),
            "brecha_train_test": float(np.mean(arr[:, 0] - arr[:, 2])),
            "tiempo_seg": round(time.time() - t_exp, 1),
        }
        registros_res.append(res_row)
        print(
            f"[{idx_e}/{n_tot}] {cfg_nom} ({res_row['tiempo_seg']}s) -> "
            f"Tr={res_row['train_f1_macro']*100:.2f}% | Val={res_row['val_f1_macro']*100:.2f}% | "
            f"Te={res_row['test_f1_macro']*100:.2f}% | Oro927={res_row['oro927_f1_macro']*100:.2f}% | "
            f"Brecha={res_row['brecha_train_test']*100:+.2f}%",
            flush=True,
        )
        pd.DataFrame(registros_res).to_csv(ruta_res, index=False, encoding="utf-8-sig")
        pd.DataFrame(registros_fld).to_csv(ruta_fld, index=False, encoding="utf-8-sig")

    print(f"✓ PARTE B completada en {(time.time()-t_global)/60:.2f} min.")


def self_test():
    """Autoprueba rápida local sin costo GPU: verifica datos, hash SHA-256 y paso forward FFT."""
    dev_df, test_df, g492, g927, folds = cargar_datos_canonicos()
    assert len(folds) == 10 and len(g927) == 927 and len(g492) == 492
    x = torch.randn(2, MAX_LEN, 16)
    mask = torch.ones(2, MAX_LEN)
    fft_c = torch.fft.fft(x, dim=1)
    freq_mask = torch.ones((1, MAX_LEN, 1))
    freq_mask[:, 64:, :] = 0.0
    out = (fft_c * freq_mask).real
    assert out.shape == (2, MAX_LEN, 16)
    print(f"SELF-TEST OK: Hash={HASH_CANONICO[:12]}... | Dev={len(dev_df)} | Test={len(test_df)} | Oro={len(g927)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parte", choices=["all", "tfidf", "gpu"], default="all")
    parser.add_argument("--inicio", type=int, default=1)
    parser.add_argument("--fin", type=int, default=None)
    parser.add_argument("--reversa", action="store_true")
    parser.add_argument("--sufijo", type=str, default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    dev_df, test_df, g492, g927, folds = cargar_datos_canonicos()
    if args.parte in ("all", "gpu"):
        ejecutar_gpu_sweetspot(
            dev_df,
            test_df,
            g492,
            g927,
            folds,
            inicio=args.inicio,
            fin=args.fin,
            reversa=args.reversa,
            sufijo=args.sufijo,
        )
    if args.parte in ("all", "tfidf"):
        ejecutar_tfidf_sweetspot(dev_df, test_df, g492, g927, folds)
    print("\n=== EJECUCIÓN SWEET-SPOT COMPLETADA ===")


if __name__ == "__main__":
    main()
