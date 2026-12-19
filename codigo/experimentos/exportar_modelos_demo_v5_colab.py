#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrena y exporta 1 sola vez los 3 modelos vigentes Sweet Spot sobre las 57,181
pseudoetiquetas del ensamble maestro 7B-9B (sin tocar Oro 927 ni Oro 492) para
la plataforma web local v5.0 (`codigo/demo_sentimientos_agricolas/`).

Modelos exportados:
1. H2: Fourier FNet 1D (Kc=64, drop=0.15, spec=0.00) -> h2_fourier_kc64_p015.pt
2. MiniLM-L12 (drop=0.25) -> minilm_l12_p025.pt
3. TF-IDF + LinearSVC (max_features=10000, C=0.1) -> tfidf_linearsvc_10k_c01.joblib

Oro 927 y Oro 492 se evalúan estrictamente post-hoc para reportar métricas reales.
"""

import argparse
import json
import os
import tarfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.svm import LinearSVC
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


SEMILLA = 42
MAX_LEN = 128
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

EN_COLAB = os.path.exists("/content")
RAIZ = Path("/content") if EN_COLAB else Path(__file__).resolve().parent.parent
DIR_EXPORT = RAIZ / "export_demo_v5"
DIR_EXPORT.mkdir(parents=True, exist_ok=True)


def localizar(nombre_rel, alt_nombre):
    for base in (RAIZ, Path("/content"), Path("/content/datos")):
        for cand in (base / nombre_rel, base / alt_nombre):
            if cand.exists():
                return cand
    raise FileNotFoundError(f"No se encontró {nombre_rel} ni {alt_nombre}.")


def cargar_corpus_completo():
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
    train_df = df_7b[~df_7b["idx"].isin(gold_927["idx"])].copy().reset_index(drop=True)

    mask_vacio = train_df["text"].isna() | (train_df["text"].astype(str).str.strip() == "")
    if mask_vacio.any():
        rec = train_df.loc[mask_vacio, "idx"].map(mapa_textos).fillna("")
        train_df.loc[mask_vacio, "text"] = rec.astype(str).str.strip()
    train_df["text"] = train_df["text"].fillna("").astype(str)

    train_df["label"] = train_df["voto_ensamble_alumnos"].map(LABEL2ID)
    gold_927["label"] = gold_927["voto_humano_final"].map(LABEL2ID)
    gold_492["label"] = gold_492["voto_humano_final"].map(LABEL2ID)

    assert len(train_df) == 57181 and len(gold_927) == 927 and len(gold_492) == 492
    assert set(train_df["idx"]).isdisjoint(set(gold_927["idx"]))
    return train_df, gold_492, gold_927


class TransformerControlado(nn.Module):
    def __init__(self, hf_tag, dropout_p=0.25, num_clases=3):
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
    def __init__(self, hf_tag, dropout_p=0.15, spectral_dropout_p=0.0, cutoff_kc=64, num_clases=3):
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
def predecir_gpu(model, ids_t, mask_t, amp_dtype, batch_size=512):
    model.eval()
    preds = []
    for i in range(0, ids_t.size(0), batch_size):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(ids_t[i : i + batch_size], mask_t[i : i + batch_size])
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def metricas_posthoc(y_true, y_pred):
    return {
        "exactitud": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
    }


def entrenar_y_exportar():
    assert torch.cuda.is_available(), "Se requiere GPU CUDA en Colab A100."
    dev = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU activa: {torch.cuda.get_device_name(0)} | AMP={amp_dtype}")

    train_df, gold_492, gold_927 = cargar_corpus_completo()
    y_tr_np = train_df["label"].values
    y_492_np = gold_492["label"].values
    y_927_np = gold_927["label"].values

    metadatos = {
        "version": "5.0",
        "semilla": SEMILLA,
        "entrenamiento_n": int(len(train_df)),
        "ensamble_docente": "Qwen2.5-7B + Llama-3.1-8B + Gemma-2-9B (57,181 pseudoetiquetas)",
        "oro_927_n": int(len(gold_927)),
        "oro_492_n": int(len(gold_492)),
        "modelos": {},
    }

    # 1. TF-IDF + LinearSVC Sweet Spot (max_features=10000, C=0.1)
    t0 = time.time()
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    X_tr = vec.fit_transform(train_df["text"].values)
    clf = LinearSVC(C=0.1, class_weight="balanced", max_iter=2000, random_state=SEMILLA)
    clf.fit(X_tr, y_tr_np)
    p927 = clf.predict(vec.transform(gold_927["text"].fillna("").values))
    p492 = clf.predict(vec.transform(gold_492["text"].fillna("").values))
    joblib.dump({"vectorizer": vec, "classifier": clf, "etiquetas": ["Negativo", "Neutral", "Positivo"]}, DIR_EXPORT / "tfidf_linearsvc_10k_c01.joblib")
    metadatos["modelos"]["tfidf_linearsvc"] = {
        "nombre": "TF-IDF + LinearSVC (10k, C=0.1)",
        "archivo": "tfidf_linearsvc_10k_c01.joblib",
        "tipo": "sklearn_linearsvc",
        "oro_927_reajuste": metricas_posthoc(y_927_np, p927),
        "oro_492_reajuste": metricas_posthoc(y_492_np, p492),
        "cv10_sweetspot": {"val_f1": 0.7873, "test_f1": 0.7895, "oro927_f1": 0.6360, "brecha_tr_te": 0.0696},
        "tiempo_seg": round(time.time() - t0, 1),
    }
    print("✓ TF-IDF LinearSVC exportado:", metadatos["modelos"]["tfidf_linearsvc"]["oro_927_reajuste"])

    # Pre-tokenizar para MiniLM (compartido por H2 y MiniLM-L12)
    hf_l6 = "sentence-transformers/all-MiniLM-L6-v2"
    hf_l12 = "sentence-transformers/all-MiniLM-L12-v2"
    tok = AutoTokenizer.from_pretrained(hf_l6)

    def enc_gpu(textos):
        e = tok(list(textos), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
        return e["input_ids"].to(dev), e["attention_mask"].to(dev)

    tr_ids, tr_mask = enc_gpu(train_df["text"].tolist())
    o492_ids, o492_mask = enc_gpu(gold_492["text"].fillna("").tolist())
    o927_ids, o927_mask = enc_gpu(gold_927["text"].fillna("").tolist())
    y_tr_gpu = torch.tensor(y_tr_np, dtype=torch.long, device=dev)

    def entrenar_neural(clave, nombre, modelo, fname, cv_info, cfg_extra):
        t_m = time.time()
        torch.manual_seed(SEMILLA)
        np.random.seed(SEMILLA)
        modelo = modelo.to(dev)
        opt = torch.optim.AdamW(modelo.parameters(), lr=8.1e-5, weight_decay=0.01, fused=True)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        batch_sz = 128
        epochs = 2
        n_tr = len(y_tr_np)
        steps = ((n_tr + batch_sz - 1) // batch_sz) * epochs
        sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(steps * 0.08), num_training_steps=steps)

        modelo.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for i in range(0, n_tr, batch_sz):
                b = perm[i : i + batch_sz]
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = modelo(tr_ids[b], tr_mask[b])
                    loss = crit(logits, y_tr_gpu[b])
                loss.backward()
                opt.step()
                sch.step()

        p927 = predecir_gpu(modelo, o927_ids, o927_mask, amp_dtype)
        p492 = predecir_gpu(modelo, o492_ids, o492_mask, amp_dtype)

        state_cpu = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in modelo.state_dict().items()}
        torch.save({"state_dict": state_cpu, "config": cfg_extra}, DIR_EXPORT / fname)

        metadatos["modelos"][clave] = {
            "nombre": nombre,
            "archivo": fname,
            "tipo": cfg_extra["arquitectura"],
            "oro_927_reajuste": metricas_posthoc(y_927_np, p927),
            "oro_492_reajuste": metricas_posthoc(y_492_np, p492),
            "cv10_sweetspot": cv_info,
            "tiempo_seg": round(time.time() - t_m, 1),
        }
        print(f"✓ {nombre} exportado ({metadatos['modelos'][clave]['tiempo_seg']}s):", metadatos["modelos"][clave]["oro_927_reajuste"])
        del modelo, opt, sch
        torch.cuda.empty_cache()

    # 2. H2: Fourier FNet 1D (Kc=64, drop=0.15)
    entrenar_neural(
        "h2_fourier_kc64",
        "H2: Fourier FNet 1D (Kc=64, p=0.15)",
        H2FourierControlado(hf_l6, dropout_p=0.15, spectral_dropout_p=0.0, cutoff_kc=64),
        "h2_fourier_kc64_p015.pt",
        {"val_f1": 0.8378, "test_f1": 0.8420, "oro927_f1": 0.6818, "brecha_tr_te": 0.0441},
        {"arquitectura": "h2_fourier", "hf_tag": hf_l6, "dropout_p": 0.15, "spectral_dropout_p": 0.0, "cutoff_kc": 64, "max_len": MAX_LEN},
    )

    # 3. MiniLM-L12 (drop=0.25)
    entrenar_neural(
        "minilm_l12",
        "Transformer MiniLM-L12 (p=0.25)",
        TransformerControlado(hf_l12, dropout_p=0.25),
        "minilm_l12_p025.pt",
        {"val_f1": 0.8503, "test_f1": 0.8516, "oro927_f1": 0.6828, "brecha_tr_te": 0.0350},
        {"arquitectura": "transformer", "hf_tag": hf_l12, "dropout_p": 0.25, "max_len": MAX_LEN},
    )

    with open(DIR_EXPORT / "metadatos_v5.json", "w", encoding="utf-8") as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=2)

    tar_out = RAIZ / "modelos_demo_v5.tar.gz"
    with tarfile.open(tar_out, "w:gz") as tar:
        for p in sorted(DIR_EXPORT.iterdir()):
            tar.add(p, arcname=p.name)
    print(f"=== EXPORTACIÓN DEMO V5 COMPLETADA -> {tar_out} ({tar_out.stat().st_size/1e6:.1f} MB) ===")


def self_test():
    tr, g492, g927 = cargar_corpus_completo()
    assert len(tr) == 57181 and len(g492) == 492 and len(g927) == 927
    print(f"SELF-TEST EXPORT V5 OK: Train={len(tr)} | Oro492={len(g492)} | Oro927={len(g927)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        entrenar_y_exportar()
