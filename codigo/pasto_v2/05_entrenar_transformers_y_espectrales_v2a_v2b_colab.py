#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 3B (Pasto v2 - Colab GPU A100 / L4 / T4):
Entrena en 10 pliegues estratificados los 6 modelos neurales y espectrales sobre la
partición canónica de Pasto v2 en DOS regímenes:
  - v2a_desbalanceada: muestra natural (~37,931 train/fold, bs=128, 2 épocas)
  - v2b_balanceada:    muestra balanceada 1:1:1 al mínimo por clase min_c dinámico por fold
                       (bs=64, 3 épocas para igualar presupuesto de pasos de optimización)

Modelos (12 configuraciones x 10 folds = 120 entrenamientos):
  1) MiniLM-L12 (p=0.25)
  2) DistilBERT (p=0.30)
  3) MiniLM-L6 (p=0.20)
  4) Fourier FNet 1D (V2, Kc=64, p=0.15)
  5) Wavelet Haar 1D (V9, sin d1, 0 params extra, p=0.15)
  6) FFT+IFFT Aprendible (V6, Kc=64, p=0.15, lr_spectral=1e-2 en grupo separado)

Guarda checkpoint tras cada configuración completada y exporta:
  - 05_neurales_10folds_v2a_v2b.csv
  - 05_neurales_resumen_v2a_v2b.csv
  - 05_neurales_predicciones_oro927.csv
  - 05_neurales_predicciones_ood4000.csv
"""

import gc
import math
import os
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SEMILLA = 42
FOLDS = 10
MAX_LEN = 128
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

DIR_IN = Path("/content/pasto_v2_fase3_in")
DIR_OUT = Path("/content/pasto_v2_fase3_out")
DIR_IN.mkdir(parents=True, exist_ok=True)
DIR_OUT.mkdir(parents=True, exist_ok=True)


def leer_telemetria_gpu():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip().splitlines()[0]
        u, t, p, mu, mt = [x.strip() for x in out.split(",")]
        p_str = f" {p}W" if p and "N/A" not in p else ""
        return f" | GPU {u}% {t}°C{p_str} VRAM {float(mu)/1024:.1f}/{float(mt)/1024:.1f}GB"
    except Exception:
        return ""


class TransformerControlado(nn.Module):
    def __init__(self, hf_dir, dropout_p=0.20, num_clases=3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_dir)
        for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob", "dropout", "attention_dropout"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, dropout_p)
        self.encoder = AutoModel.from_pretrained(hf_dir, config=cfg)
        self.head_drop = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(cfg.hidden_size, num_clases)

    def forward(self, in_ids, att_mask):
        hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_drop(pooled))


class HibridoEspectralControlado(nn.Module):
    """Arquitectura espectral unificada sobre MiniLM-L6 para V2 (FFT), V9 (Haar) y V6 (FFT+IFFT aprendible)."""

    def __init__(self, hf_dir, variante, dropout_p=0.15, cutoff_kc=64, num_clases=3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_dir)
        cfg.hidden_dropout_prob = dropout_p
        cfg.attention_probs_dropout_prob = dropout_p
        self.encoder = AutoModel.from_pretrained(hf_dir, config=cfg)
        h_dim = cfg.hidden_size
        self.variante = variante
        self.cutoff_kc = cutoff_kc
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        if variante == "V2_FFT1D_Re_Kc64":
            freq_mask = torch.ones((1, MAX_LEN, 1), dtype=torch.float32)
            freq_mask[:, cutoff_kc:, :] = 0.0
            self.register_buffer("freq_mask", freq_mask)
        elif variante == "V6_FFT1D_IFFT_Aprendible_Kc64":
            self.modes_kc = cutoff_kc
            self.spec_weight_real = nn.Parameter(torch.ones(cutoff_kc, h_dim, dtype=torch.float32))
            self.spec_weight_imag = nn.Parameter(torch.zeros(cutoff_kc, h_dim, dtype=torch.float32))
        elif variante == "V9_Wavelet_Haar_1D":
            pass
        else:
            raise ValueError(f"Variante espectral desconocida: {variante}")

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

    def _aplicar_espectral(self, hidden, mask):
        x = (hidden * mask).float()
        if self.variante == "V2_FFT1D_Re_Kc64":
            fft_c = torch.fft.fft(x, dim=1) * self.freq_mask
            return fft_c.real.to(hidden.dtype)
        if self.variante == "V9_Wavelet_Haar_1D":
            details = []
            approx = x
            for _ in range(3):
                even, odd = approx[:, 0::2, :], approx[:, 1::2, :]
                details.append((even - odd) * self.inv_sqrt2)
                approx = (even + odd) * self.inv_sqrt2
            details[0] = torch.zeros_like(details[0])
            out = torch.cat([approx] + list(reversed(details)), dim=1)
            return out.to(hidden.dtype)
        # V6_FFT1D_IFFT_Aprendible_Kc64
        x_ft = torch.fft.rfft(x, dim=1, norm="ortho")
        out_ft = torch.zeros_like(x_ft)
        w_c = torch.complex(self.spec_weight_real, self.spec_weight_imag).unsqueeze(0)
        out_ft[:, : self.modes_kc, :] = x_ft[:, : self.modes_kc, :] * w_c
        out = torch.fft.irfft(out_ft, n=MAX_LEN, dim=1, norm="ortho")
        return out.to(hidden.dtype)

    def forward(self, in_ids, att_mask):
        hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
        mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
        spec = self._aplicar_espectral(hidden, mask)
        h_res = self.norm1(hidden + spec)
        h_out = self.norm2(h_res + self.ffn(h_res))
        pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(self.head_drop(pooled))


def submuestrear_balanceado_indices(tr_idx: np.ndarray, y_dev: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    y_tr = y_dev[tr_idx]
    grupos = [tr_idx[y_tr == c] for c in (0, 1, 2)]
    min_c = min(len(g) for g in grupos)
    sel = [rng.choice(g, size=min_c, replace=False) for g in grupos]
    out = np.concatenate(sel)
    rng.shuffle(out)
    return out, int(min_c)


@torch.no_grad()
def evaluar_probs_gpu(model, ids_t, mask_t, amp_dtype, batch_size=512, idx_sub=None):
    model.eval()
    if idx_sub is not None:
        ids_t = ids_t[idx_sub]
        mask_t = mask_t[idx_sub]
    probs_all = []
    for i in range(0, ids_t.size(0), batch_size):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(ids_t[i : i + batch_size], mask_t[i : i + batch_size])
        probs_all.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs_all, axis=0)


def main():
    assert torch.cuda.is_available(), "Se requiere GPU CUDA."
    dev_gpu = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"=== FASE 3B PASTO v2 (NEURALES Y ESPECTRALES v2a + v2b) | GPU: {gpu_name} | AMP={amp_dtype} ===", flush=True)

    bundle = Path("/content/fase3_gpu_bundle.tar.gz")
    if not (DIR_IN / "particion_pasto_v2.csv").exists():
        assert bundle.exists(), f"No existe {bundle}"
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall(DIR_IN)

    part = pd.read_csv(DIR_IN / "particion_pasto_v2.csv")
    oro = pd.read_csv(DIR_IN / "oro_927_con_contexto.csv")
    ood = pd.read_csv(DIR_IN / "ood_4000_limpio.csv")

    dev_df = part[part["split"] == "dev"].reset_index(drop=True)
    test_df = part[part["split"] == "test"].reset_index(drop=True)
    assert len(dev_df) == 42146 and len(test_df) == 10537, f"Split inesperado: {len(dev_df)} / {len(test_df)}"

    y_dev_np = dev_df["label"].values.astype(np.int64)
    y_test_np = test_df["label"].values.astype(np.int64)
    oro["voto_humano_final"] = oro["voto_humano_final"].astype(str).str.strip().str.capitalize()
    y_o927_np = oro["voto_humano_final"].map(LABEL2ID).values.astype(np.int64)
    mask_492 = oro["es_492_balanceado"].astype(bool).values
    y_o492_np = y_o927_np[mask_492]
    y_ood_np = ood["label"].values.astype(np.int64)
    mask_ood3 = (ood["tipo_dominio"] == "OOD").values
    y_dev_gpu = torch.tensor(y_dev_np, dtype=torch.long, device=dev_gpu)

    folds_indices = []
    for fi in range(1, FOLDS + 1):
        vl_idx = np.where(dev_df["fold"].values == fi)[0]
        tr_idx = np.where(dev_df["fold"].values != fi)[0]
        folds_indices.append((tr_idx, vl_idx))

    # Pre-tokenizar una sola vez en VRAM
    def tokenizar_a_gpu(hf_tag):
        tok = AutoTokenizer.from_pretrained(hf_tag)
        def _enc(textos):
            enc = tok(list(textos), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
            return enc["input_ids"].to(dev_gpu), enc["attention_mask"].to(dev_gpu)
        return (
            _enc(dev_df["text_limpio"].fillna("").astype(str).tolist()),
            _enc(test_df["text_limpio"].fillna("").astype(str).tolist()),
            _enc(oro["text_limpio"].fillna("").astype(str).tolist()),
            _enc(ood["text_limpio"].fillna("").astype(str).tolist()),
        )

    print("Pre-tokenizando corpus en VRAM...", flush=True)
    tok_minilm = tokenizar_a_gpu("sentence-transformers/all-MiniLM-L6-v2")
    tok_distil = tokenizar_a_gpu("distilbert-base-uncased")
    print("✓ Tensores en VRAM.", flush=True)

    # Cache local en disco para los 3 backbones
    hf_cache = Path("/tmp/hf_local_pasto_v2")
    hf_cache.mkdir(parents=True, exist_ok=True)
    hf_local = {}
    for tag in [
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "distilbert-base-uncased",
    ]:
        d_tag = hf_cache / tag.replace("/", "__")
        if not (d_tag / "config.json").exists():
            AutoConfig.from_pretrained(tag).save_pretrained(d_tag)
            AutoModel.from_pretrained(tag).save_pretrained(d_tag)
        hf_local[tag] = str(d_tag)
    print("✓ Backbones cacheados en disco.", flush=True)

    # 6 modelos x 2 regímenes = 12 configuraciones
    # (nombre_modelo, slug_base, hf_tag, arq, dropout_p, lr_spec)
    modelos_spec = [
        ("MiniLM-L12 (p=0.25)", "minilm_l12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.25, None),
        ("DistilBERT (p=0.30)", "distilbert", "distilbert-base-uncased", "transformer", 0.30, None),
        ("MiniLM-L6 (p=0.20)", "minilm_l6", "sentence-transformers/all-MiniLM-L6-v2", "transformer", 0.20, None),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "fourier_v2", "sentence-transformers/all-MiniLM-L6-v2", "V2_FFT1D_Re_Kc64", 0.15, None),
        ("Wavelet Haar 1D (V9, p=0.15)", "haar_v9", "sentence-transformers/all-MiniLM-L6-v2", "V9_Wavelet_Haar_1D", 0.15, None),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "fft_ifft_v6", "sentence-transformers/all-MiniLM-L6-v2", "V6_FFT1D_IFFT_Aprendible_Kc64", 0.15, 1e-2),
    ]
    regimenes = [
        ("v2a_desbalanceada", 128, 2),
        ("v2b_balanceada", 64, 3),
    ]

    path_flds = DIR_OUT / "05_neurales_10folds_v2a_v2b.csv"
    path_res = DIR_OUT / "05_neurales_resumen_v2a_v2b.csv"
    path_o927 = DIR_OUT / "05_neurales_predicciones_oro927.csv"
    path_ood = DIR_OUT / "05_neurales_predicciones_ood4000.csv"

    flds_list = pd.read_csv(path_flds).to_dict("records") if path_flds.exists() else []
    res_list = pd.read_csv(path_res).to_dict("records") if path_res.exists() else []
    preds_oro = pd.read_csv(path_o927) if path_o927.exists() else oro[["idx", "pos", "voto_humano_final", "es_492_balanceado"]].copy()
    preds_ood = pd.read_csv(path_ood) if path_ood.exists() else ood[["ood_id", "familia_corta", "tipo_dominio", "voto_ensamble_7b9b"]].copy()
    hechos_slugs = {r["slug"] for r in res_list if f"pred_{r['slug']}" in preds_ood.columns}
    flds_list = [r for r in flds_list if r["slug"] in hechos_slugs]
    res_list = [r for r in res_list if r["slug"] in hechos_slugs]

    t_global = time.perf_counter()
    cola = [(reg, bs, ep, m) for reg, bs, ep in regimenes for m in modelos_spec]
    max_cfgs = int(os.environ.get("MAX_CFGS_POR_LLAMADA", "1"))
    hechas_en_llamada = 0
    for ci, (reg, batch_sz, epochs, (nom_m, slug_b, hf_tag, arq, dp, lr_spec)) in enumerate(cola, 1):
        slug = f"{reg}_{slug_b}"
        if slug in hechos_slugs:
            print(f"[{ci}/{len(cola)}] ✓ Saltando checkpoint: {slug}", flush=True)
            continue

        tok_pack = tok_distil if "distilbert" in hf_tag else tok_minilm
        (dev_ids, dev_mask), (te_ids, te_mask), (o927_ids, o927_mask), (ood_ids, ood_mask) = tok_pack

        t_cfg = time.perf_counter()
        metricas_f = []
        probs_927_folds = []
        probs_ood_folds = []
        v6_mag_stats = []

        for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
            torch.manual_seed(SEMILLA + fold_i)
            np.random.seed(SEMILLA + fold_i)

            if reg == "v2b_balanceada":
                tr_use, _ = submuestrear_balanceado_indices(tr_idx, y_dev_np, seed=SEMILLA + fold_i)
            else:
                tr_use = tr_idx

            if arq == "transformer":
                model = TransformerControlado(hf_local[hf_tag], dropout_p=dp).to(dev_gpu)
            else:
                model = HibridoEspectralControlado(hf_local[hf_tag], variante=arq, dropout_p=dp, cutoff_kc=64).to(dev_gpu)

            if lr_spec is not None:
                spec_params = [p for n, p in model.named_parameters() if "spec_weight_" in n]
                base_params = [p for n, p in model.named_parameters() if "spec_weight_" not in n]
                opt = torch.optim.AdamW(
                    [
                        {"params": base_params, "lr": 8.1e-5, "weight_decay": 0.01},
                        {"params": spec_params, "lr": lr_spec, "weight_decay": 0.0},
                    ],
                    fused=True,
                )
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=8.1e-5, weight_decay=0.01, fused=True)

            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
            tr_idx_t = torch.tensor(tr_use, dtype=torch.long, device=dev_gpu)
            vl_idx_t = torch.tensor(vl_idx, dtype=torch.long, device=dev_gpu)
            n_tr = len(tr_use)
            steps = ((n_tr + batch_sz - 1) // batch_sz) * epochs
            sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(steps * 0.08), num_training_steps=steps)

            model.train()
            for _ in range(epochs):
                perm = tr_idx_t[torch.randperm(n_tr, device=dev_gpu)]
                for i in range(0, n_tr, batch_sz):
                    b = perm[i : i + batch_sz]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(dev_ids[b], dev_mask[b])
                        loss = crit(logits, y_dev_gpu[b])
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    sch.step()

            if lr_spec is not None:
                with torch.no_grad():
                    mag = torch.sqrt(model.spec_weight_real**2 + model.spec_weight_imag**2)
                    v6_mag_stats.append((float(mag.mean()), float(mag.std()), float(mag.min()), float(mag.max())))

            pr_tr = evaluar_probs_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=tr_idx_t)
            pr_vl = evaluar_probs_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=vl_idx_t)
            pr_te = evaluar_probs_gpu(model, te_ids, te_mask, amp_dtype)
            pr_927 = evaluar_probs_gpu(model, o927_ids, o927_mask, amp_dtype)
            pr_ood = evaluar_probs_gpu(model, ood_ids, ood_mask, amp_dtype)

            p_tr, p_vl, p_te, p_927, p_ood = (
                pr_tr.argmax(1), pr_vl.argmax(1), pr_te.argmax(1), pr_927.argmax(1), pr_ood.argmax(1)
            )
            tr_f1 = float(f1_score(y_dev_np[tr_use], p_tr, average="macro"))
            vl_f1 = float(f1_score(y_dev_np[vl_idx], p_vl, average="macro"))
            te_f1 = float(f1_score(y_test_np, p_te, average="macro"))
            o492_f1 = float(f1_score(y_o492_np, p_927[mask_492], average="macro"))
            o927_f1 = float(f1_score(y_o927_np, p_927, average="macro"))
            o927_acc = float(accuracy_score(y_o927_np, p_927))
            ood3_f1 = float(f1_score(y_ood_np[mask_ood3], p_ood[mask_ood3], average="macro"))

            probs_927_folds.append(pr_927)
            probs_ood_folds.append(pr_ood)
            metricas_f.append((n_tr, tr_f1, vl_f1, te_f1, o492_f1, o927_f1, o927_acc, ood3_f1))
            flds_list.append({
                "regimen": reg,
                "modelo": nom_m,
                "slug": slug,
                "fold": fold_i,
                "n_train": n_tr,
                "train_f1_macro": tr_f1,
                "val_f1_macro": vl_f1,
                "test_f1_macro": te_f1,
                "oro492_f1_macro": o492_f1,
                "oro927_f1_macro": o927_f1,
                "oro927_acc": o927_acc,
                "ood3_f1_macro": ood3_f1,
                "brecha_train_val": tr_f1 - vl_f1,
            })
            print(
                f"    [{slug}] fold {fold_i:2d}/{FOLDS} | Val={vl_f1*100:.2f}% | "
                f"Oro927={o927_f1*100:.2f}%{leer_telemetria_gpu()}",
                flush=True,
            )

            del model, opt, sch
        gc.collect()
        torch.cuda.empty_cache()

        arr = np.array(metricas_f)
        p927_ens = np.mean(probs_927_folds, axis=0)
        pood_ens = np.mean(probs_ood_folds, axis=0)
        y927_ens = p927_ens.argmax(1)
        yood_ens = pood_ens.argmax(1)

        preds_oro[f"pred_{slug}"] = [ID2LABEL[i] for i in y927_ens]
        preds_oro[f"conf_{slug}"] = np.round(p927_ens.max(1), 5)
        preds_oro[f"pneg_{slug}"] = np.round(p927_ens[:, 0], 5)
        preds_oro[f"pneu_{slug}"] = np.round(p927_ens[:, 1], 5)
        preds_oro[f"ppos_{slug}"] = np.round(p927_ens[:, 2], 5)
        preds_ood[f"pred_{slug}"] = [ID2LABEL[i] for i in yood_ens]

        ens_927_f1 = float(f1_score(y_o927_np, y927_ens, average="macro"))
        ens_927_acc = float(accuracy_score(y_o927_np, y927_ens))
        ens_927_kap = float(cohen_kappa_score(y_o927_np, y927_ens))
        ens_492_f1 = float(f1_score(y_o492_np, y927_ens[mask_492], average="macro"))
        ens_ood3_f1 = float(f1_score(y_ood_np[mask_ood3], yood_ens[mask_ood3], average="macro"))

        dt_cfg = time.perf_counter() - t_cfg
        res_row = {
            "regimen": reg,
            "modelo": nom_m,
            "slug": slug,
            "n_train_fold": int(round(arr[:, 0].mean())),
            "train_f1_macro": round(float(arr[:, 1].mean()) * 100, 2),
            "val_f1_macro": round(float(arr[:, 2].mean()) * 100, 2),
            "val_f1_std": round(float(arr[:, 2].std(ddof=1)) * 100, 2),
            "test_f1_macro": round(float(arr[:, 3].mean()) * 100, 2),
            "oro492_f1_medio": round(float(arr[:, 4].mean()) * 100, 2),
            "oro492_f1_ensamble10": round(ens_492_f1 * 100, 2),
            "oro927_f1_medio": round(float(arr[:, 5].mean()) * 100, 2),
            "oro927_f1_ensamble10": round(ens_927_f1 * 100, 2),
            "oro927_acc_ensamble10": round(ens_927_acc * 100, 2),
            "oro927_kappa_ensamble10": round(ens_927_kap, 4),
            "ood3_f1_ensamble10": round(ens_ood3_f1 * 100, 2),
            "brecha_train_val": round(float((arr[:, 1] - arr[:, 2]).mean()) * 100, 2),
            "tiempo_seg": round(dt_cfg, 1),
            "v6_mag_std_media": round(float(np.mean([s[1] for s in v6_mag_stats])), 4) if v6_mag_stats else np.nan,
        }
        res_list.append(res_row)
        hechos_slugs.add(slug)

        pd.DataFrame(flds_list).to_csv(path_flds, index=False, encoding="utf-8-sig")
        pd.DataFrame(res_list).to_csv(path_res, index=False, encoding="utf-8-sig")
        preds_oro.to_csv(path_o927, index=False, encoding="utf-8-sig")
        preds_ood.to_csv(path_ood, index=False, encoding="utf-8-sig")

        extra = f" | |W_c| std={res_row['v6_mag_std_media']:.4f}" if v6_mag_stats else ""
        print(
            f"[{ci:2d}/{len(cola)}] ✓ {slug:30s} ({dt_cfg:5.1f}s) | Val={res_row['val_f1_macro']:5.2f}% | "
            f"Test={res_row['test_f1_macro']:5.2f}% | Oro927(10F)={res_row['oro927_f1_ensamble10']:5.2f}% "
            f"(Acc={res_row['oro927_acc_ensamble10']:5.2f}%) | Oro492(10F)={res_row['oro492_f1_ensamble10']:5.2f}% | "
            f"OOD3={res_row['ood3_f1_ensamble10']:5.2f}%{extra}",
            flush=True,
        )
        hechas_en_llamada += 1
        if max_cfgs > 0 and hechas_en_llamada >= max_cfgs and len(hechos_slugs) < len(cola):
            print(f"PROGRESS_CFG_DONE completadas={len(hechos_slugs)}/{len(cola)}", flush=True)
            return

    print(f"\n=== FASE 3B COMPLETADA 100% EN {(time.perf_counter()-t_global)/60:.2f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
