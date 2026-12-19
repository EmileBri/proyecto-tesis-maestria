#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE 1 (Parte GPU A100): Mitigación del Sobreajuste mediante Dropout Multicapa y Espectral
en Transformers (all-MiniLM-L12-v2, all-MiniLM-L6-v2, distilbert-base-uncased) y en H2: Fourier FNet 1D.

Evalúa en los 10 pliegues canónicos (Hash SHA-256: 10c5d200b90cfd6075cb0654de0e5019279877fbb9cad31675c6606a0f429fdf):
- Entrenamiento (Train, N=41,170 / fold)
- Validación Cruzada (Val 10-CV, N=45,744)
- Prueba Interna Independiente (Test, N=11,437)
- Estándar de Oro Balanceado (N=492) y Oficial Completo (N=927)
- Brecha Train-Val y Brecha Train-Test en función de la tasa de Dropout p in [0.10, 0.20, 0.30, 0.40, 0.50]
  y Spectral Dropout en H2: Fourier.
"""

import os
import sys
import gc
import time
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup

SEMILLA = 42
FOLDS = 10
MAX_LEN = 128
LABEL2ID = {'Negativo': 0, 'Neutral': 1, 'Positivo': 2}

EN_COLAB = os.path.exists('/content')
RAIZ = Path('/content') if EN_COLAB else Path(__file__).resolve().parent.parent
DIR_OUT = RAIZ / "resultados/bloque1_sobreajuste_y_dropout"
DIR_OUT.mkdir(parents=True, exist_ok=True)

dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

print("=" * 80)
print(f"BLOQUE 1 (GPU A100): MITIGACIÓN DE SOBREAJUSTE CON DROPOUT EN TRANSFORMERS Y H2: FOURIER")
print(f"Dispositivo: {dispositivo} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | AMP: {AMP_DTYPE}")
print("=" * 80)

# 1. Localizar y cargar datasets canónicos
def localizar(nombre_rel, alt_nombre):
    for base in [RAIZ, Path('/content'), Path('/content/datos'), Path('/content/drive/MyDrive/Colab Notebooks/Datasets')]:
        for cand in [base / nombre_rel, base / alt_nombre]:
            if cand.exists():
                return cand
    raise FileNotFoundError(f"No se encontró {nombre_rel}")

p_7b = localizar("datos/etiquetados/linea_base_estudiantes_7b_9b.csv", "linea_base_estudiantes_7b_9b.csv")
p_json = localizar("datos/etiquetados/resenas_llm_local_3clases.json", "resenas_llm_local_3clases.json")
p_o927 = localizar("resultados/estandar_oro/estandar_oro_927.csv", "estandar_oro_927.csv")
p_o492 = localizar("resultados/estandar_oro/muestra_balanceada.csv", "muestra_balanceada.csv")

df_7b = pd.read_csv(p_7b)
with open(p_json, "r", encoding="utf-8") as f:
    df_json = pd.DataFrame(json.load(f))
gold_927 = pd.read_csv(p_o927)
gold_492 = pd.read_csv(p_o492)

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

y_dev_np = desarrollo_df['label'].values
y_test_np = prueba_df['label'].values
y_o492_np = gold_492['label'].values
y_o927_np = gold_927['label'].values
y_dev_gpu = torch.tensor(y_dev_np, dtype=torch.long, device=dispositivo)

# Pre-tokenizar para MiniLM y DistilBERT en GPU
def tokenizar_a_gpu(hf_tag):
    tok = AutoTokenizer.from_pretrained(hf_tag)
    def _enc(textos):
        enc = tok(list(textos), padding='max_length', truncation=True, max_length=MAX_LEN, return_tensors='pt')
        return enc['input_ids'].to(dispositivo), enc['attention_mask'].to(dispositivo)
    return (
        _enc(desarrollo_df['text'].tolist()),
        _enc(prueba_df['text'].tolist()),
        _enc(gold_492['text'].fillna('').tolist()),
        _enc(gold_927['text'].fillna('').tolist()),
    )

print("Pre-tokenizando corpus en VRAM HBM2e de la A100...")
tok_minilm = tokenizar_a_gpu("sentence-transformers/all-MiniLM-L6-v2")
tok_distil = tokenizar_a_gpu("distilbert-base-uncased")
print("✓ Tensores cargados en VRAM.")

# Definición de Arquitecturas con Control Explícito de Dropout Multicapa y Espectral
class TransformerConDropoutControlado(nn.Module):
    def __init__(self, hf_tag, dropout_p=0.2, num_clases=3, freeze_layers=0):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_tag)
        # Inyectar dropout en todas las capas internas de atención y FFN del Transformer
        if hasattr(cfg, 'hidden_dropout_prob'):
            cfg.hidden_dropout_prob = dropout_p
        if hasattr(cfg, 'attention_probs_dropout_prob'):
            cfg.attention_probs_dropout_prob = dropout_p
        if hasattr(cfg, 'dropout'):
            cfg.dropout = dropout_p
        if hasattr(cfg, 'attention_dropout'):
            cfg.attention_dropout = dropout_p

        self.encoder = AutoModel.from_pretrained(hf_tag, config=cfg)
        h_dim = cfg.hidden_size

        if freeze_layers > 0:
            layers = None
            if hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'layer'):
                layers = self.encoder.encoder.layer
            elif hasattr(self.encoder, 'transformer') and hasattr(self.encoder.transformer, 'layer'):
                layers = self.encoder.transformer.layer
            if layers is not None:
                for l_idx in range(min(freeze_layers, len(layers))):
                    for param in layers[l_idx].parameters():
                        param.requires_grad = False

        self.head_dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(h_dim, num_clases)

    def forward(self, in_ids, att_mask):
        out = self.encoder(input_ids=in_ids, attention_mask=att_mask)
        hidden = out.last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_dropout(pooled))


class H2FourierConDropoutEspectral(nn.Module):
    def __init__(self, hf_tag, dropout_p=0.2, spectral_dropout_p=0.0, cutoff_kc=128, num_clases=3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_tag)
        cfg.hidden_dropout_prob = dropout_p
        cfg.attention_probs_dropout_prob = dropout_p
        self.encoder = AutoModel.from_pretrained(hf_tag, config=cfg)
        h_dim = cfg.hidden_size
        self.cutoff_kc = cutoff_kc
        self.spec_drop = nn.Dropout(spectral_dropout_p) if spectral_dropout_p > 0 else nn.Identity()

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
        out = self.encoder(input_ids=in_ids, attention_mask=att_mask)
        hidden = out.last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        hidden_masked = hidden * mask

        # Transformada Rápida de Fourier 1D sobre secuencia (L=128)
        fft_c = torch.fft.fft(hidden_masked.float(), dim=1)
        if self.cutoff_kc < MAX_LEN:
            # Filtro Pasa-Bajas Espectral: conservar las primeras cutoff_kc frecuencias
            freq_mask = torch.zeros((1, MAX_LEN, 1), dtype=torch.float32, device=hidden.device)
            freq_mask[:, :self.cutoff_kc, :] = 1.0
            fft_c = fft_c * freq_mask

        fft_real = self.spec_drop(fft_c.real).to(hidden.dtype)
        h_res = self.norm1(hidden + fft_real)
        h_ffn = self.ffn(h_res)
        h_out = self.norm2(h_res + h_ffn)

        pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_drop(pooled))


@torch.no_grad()
def evaluar_rapido(model, ids_t, mask_t, batch_size=512, idx_sub=None):
    model.eval()
    if idx_sub is not None:
        ids_t = ids_t[idx_sub]
        mask_t = mask_t[idx_sub]
    preds = []
    n = ids_t.size(0)
    for i in range(0, n, batch_size):
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            logits = model(ids_t[i:i+batch_size], mask_t[i:i+batch_size])
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


# Configuraciones del experimento de mitigación de sobreajuste con Dropout
experimentos = [
    # 1. all-MiniLM-L12-v2 con 5 niveles de Dropout + Weight Decay progresivo
    ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.10, 0.0, 128, 0.01, 0, 0.05),
    ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.20, 0.0, 128, 0.02, 0, 0.10),
    ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.30, 0.0, 128, 0.05, 2, 0.12),
    ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.40, 0.0, 128, 0.08, 4, 0.15),
    ("MiniLM-L12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.50, 0.0, 128, 0.10, 4, 0.15),

    # 2. all-MiniLM-L6-v2 con 5 niveles de Dropout
    ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.10, 0.0, 128, 0.01, 0, 0.05),
    ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.20, 0.0, 128, 0.02, 0, 0.10),
    ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.30, 0.0, 128, 0.05, 1, 0.12),
    ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.40, 0.0, 128, 0.08, 2, 0.15),
    ("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.50, 0.0, 128, 0.10, 2, 0.15),

    # 3. H2: Fourier FNet 1D con Dropout estándar y Spectral Dropout + Filtro Pasa-Bajas Kc
    ("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.10, 0.00, 128, 0.01, 0, 0.05),
    ("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.20, 0.10, 128, 0.02, 0, 0.10),
    ("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.30, 0.20,  64, 0.05, 0, 0.12),
    ("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.40, 0.25,  64, 0.08, 0, 0.15),
    ("H2: Fourier FNet 1D", "sentence-transformers/all-MiniLM-L6-v2", "fourier", 0.50, 0.30,  32, 0.10, 0, 0.15),

    # 4. DistilBERT con 4 niveles de Dropout
    ("DistilBERT", "distilbert-base-uncased", "transformer", 0.10, 0.0, 128, 0.01, 0, 0.05),
    ("DistilBERT", "distilbert-base-uncased", "transformer", 0.20, 0.0, 128, 0.02, 0, 0.10),
    ("DistilBERT", "distilbert-base-uncased", "transformer", 0.35, 0.0, 128, 0.06, 2, 0.12),
    ("DistilBERT", "distilbert-base-uncased", "transformer", 0.50, 0.0, 128, 0.10, 3, 0.15),
]

registros_resumen = []
registros_folds = []
ya_completados = set()

ruta_res_prev = DIR_OUT / "dropout_transformers_y_fourier_resumen.csv"
ruta_fld_prev = DIR_OUT / "dropout_transformers_y_fourier_10folds.csv"
if ruta_res_prev.exists() and ruta_fld_prev.exists():
    df_r_prev = pd.read_csv(ruta_res_prev)
    df_f_prev = pd.read_csv(ruta_fld_prev)
    registros_resumen = df_r_prev.to_dict(orient="records")
    registros_folds = df_f_prev.to_dict(orient="records")
    ya_completados = set(df_r_prev["configuracion"].tolist())
    print(f"✓ Checkpoint cargado: {len(ya_completados)} configuraciones ya completadas previamente.")

t_global = time.time()

for idx_exp, (familia_nom, hf_tag, arq_tipo, p_drop, p_spec, kc_val, w_decay, n_freeze, lbl_smooth) in enumerate(experimentos, 1):
    tok_pack = tok_distil if "distilbert" in hf_tag else tok_minilm
    (dev_ids, dev_mask), (te_ids, te_mask), (o492_ids, o492_mask), (o927_ids, o927_mask) = tok_pack

    etiqueta_cfg = f"{familia_nom} (dropout={p_drop:.2f}" + (f", spec_drop={p_spec:.2f}, Kc={kc_val})" if arq_tipo == "fourier" else f", wd={w_decay:.2f}, freeze={n_freeze})")
    if etiqueta_cfg in ya_completados:
        print(f"[{idx_exp}/{len(experimentos)}] Saltando (ya en checkpoint): {etiqueta_cfg}")
        continue
    print(f"\n[{idx_exp}/{len(experimentos)}] Evaluando 10 folds: {etiqueta_cfg}...")
    t_exp = time.time()

    metricas_10f = []
    for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
        torch.manual_seed(SEMILLA + fold_i)
        np.random.seed(SEMILLA + fold_i)

        if arq_tipo == "fourier":
            model = H2FourierConDropoutEspectral(hf_tag, dropout_p=p_drop, spectral_dropout_p=p_spec, cutoff_kc=kc_val).to(dispositivo)
        else:
            model = TransformerConDropoutControlado(hf_tag, dropout_p=p_drop, freeze_layers=n_freeze).to(dispositivo)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=8.1e-5, weight_decay=w_decay, fused=True
        )
        crit = nn.CrossEntropyLoss(label_smoothing=lbl_smooth)

        batch_sz = 128
        epochs = 2
        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=dispositivo)
        vl_idx_t = torch.tensor(vl_idx, dtype=torch.long, device=dispositivo)
        n_tr = len(tr_idx)
        total_steps = ((n_tr + batch_sz - 1) // batch_sz) * epochs
        sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(total_steps * 0.08), num_training_steps=total_steps)

        model.train()
        for ep in range(epochs):
            perm = tr_idx_t[torch.randperm(n_tr, device=dispositivo)]
            for i in range(0, n_tr, batch_sz):
                b_idx = perm[i:i+batch_sz]
                opt.zero_grad()
                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                    logits = model(dev_ids[b_idx], dev_mask[b_idx])
                    loss = crit(logits, y_dev_gpu[b_idx])
                loss.backward()
                opt.step()
                sch.step()

        # Evaluación en Train (muestra estratificada fija de 4000 casos del fold), Val, Test 11,437, Oro 492 y Oro 927
        sub_tr_eval = tr_idx[:4000]
        sub_tr_eval_t = torch.tensor(sub_tr_eval, dtype=torch.long, device=dispositivo)
        p_tr = evaluar_rapido(model, dev_ids, dev_mask, idx_sub=sub_tr_eval_t)
        p_vl = evaluar_rapido(model, dev_ids, dev_mask, idx_sub=vl_idx_t)
        p_te = evaluar_rapido(model, te_ids, te_mask)
        p_492 = evaluar_rapido(model, o492_ids, o492_mask)
        p_927 = evaluar_rapido(model, o927_ids, o927_mask)

        tr_f1 = f1_score(y_dev_np[sub_tr_eval], p_tr, average='macro')
        vl_f1 = f1_score(y_dev_np[vl_idx], p_vl, average='macro')
        te_f1 = f1_score(y_test_np, p_te, average='macro')
        o492_f1 = f1_score(y_o492_np, p_492, average='macro')
        o927_f1 = f1_score(y_o927_np, p_927, average='macro')

        metricas_10f.append((tr_f1, vl_f1, te_f1, o492_f1, o927_f1))
        registros_folds.append({
            "familia": familia_nom,
            "configuracion": etiqueta_cfg,
            "dropout_p": p_drop,
            "spectral_dropout_p": p_spec,
            "cutoff_kc": kc_val,
            "weight_decay": w_decay,
            "freeze_layers": n_freeze,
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
        "familia": familia_nom,
        "configuracion": etiqueta_cfg,
        "dropout_p": p_drop,
        "spectral_dropout_p": p_spec,
        "cutoff_kc": kc_val,
        "weight_decay": w_decay,
        "freeze_layers": n_freeze,
        "train_f1_macro": float(np.mean(arr[:, 0])),
        "val_f1_macro": float(np.mean(arr[:, 1])),
        "val_f1_std": float(np.std(arr[:, 1], ddof=1)),
        "test_f1_macro": float(np.mean(arr[:, 2])),
        "test_f1_std": float(np.std(arr[:, 2], ddof=1)),
        "oro492_f1_macro": float(np.mean(arr[:, 3])),
        "oro927_f1_macro": float(np.mean(arr[:, 4])),
        "brecha_train_val": float(np.mean(arr[:, 0] - arr[:, 1])),
        "brecha_train_test": float(np.mean(arr[:, 0] - arr[:, 2])),
    }
    registros_resumen.append(res_row)
    print(
        f"  ✓ {etiqueta_cfg} ({time.time()-t_exp:.1f}s) -> "
        f"Train={res_row['train_f1_macro']*100:.2f}% | Val={res_row['val_f1_macro']*100:.2f}% | "
        f"Test={res_row['test_f1_macro']*100:.2f}% | Oro492={res_row['oro492_f1_macro']*100:.2f}% | "
        f"Oro927={res_row['oro927_f1_macro']*100:.2f}% | Brecha Tr-Test=+{res_row['brecha_train_test']*100:.2f}%"
    )

    # Guardado incremental tras cada configuración
    pd.DataFrame(registros_resumen).to_csv(DIR_OUT / "dropout_transformers_y_fourier_resumen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(registros_folds).to_csv(DIR_OUT / "dropout_transformers_y_fourier_10folds.csv", index=False, encoding="utf-8-sig")

print("=" * 80)
print(f"¡Experimento GPU A100 de Dropout completado en {(time.time()-t_global)/60:.2f} min!")
print("=" * 80)
