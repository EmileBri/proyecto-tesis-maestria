#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fase 4B (Pasto v2 — Colab GPU A100/L4): Ablación controlada de contexto en entrada.

Entrena en los mismos 10 pliegues canónicos de pasto_v2 los 3 modelos insignia x 2 regímenes:
  - MiniLM-L12 (p=0.25): v2a_ctx, v2b_ctx
  - Wavelet Haar 1D (V9, p=0.15): v2a_ctx, v2b_ctx
  - FFT+IFFT Aprendible (V6, lr_spec=1e-2): v2a_ctx, v2b_ctx

Entrada tokenizada en pares HuggingFace:
  tok(text=reseña_limpia, text_pair=ctx_corto, max_length=128, truncation="longest_first")
Evalúa en inferencia tanto con contexto como sin contexto sobre Oro 927 y Oro 492.
"""

from __future__ import annotations

import gc
import math
import os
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

DIR_IN = Path("/content/pasto_v2_ctx_in")
DIR_OUT = Path("/content/pasto_v2_ctx_out")
DIR_IN.mkdir(parents=True, exist_ok=True)
DIR_OUT.mkdir(parents=True, exist_ok=True)


class TransformerControlado(nn.Module):
    def __init__(self, hf_dir: str, dropout_p: float = 0.25, num_clases: int = 3):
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
    def __init__(self, hf_dir: str, variante: str, dropout_p: float = 0.15, cutoff_kc: int = 64, num_clases: int = 3):
        super().__init__()
        cfg = AutoConfig.from_pretrained(hf_dir)
        cfg.hidden_dropout_prob = dropout_p
        cfg.attention_probs_dropout_prob = dropout_p
        self.encoder = AutoModel.from_pretrained(hf_dir, config=cfg)
        h_dim = cfg.hidden_size
        self.variante = variante
        self.cutoff_kc = cutoff_kc
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        if variante == "V6_FFT1D_IFFT_Aprendible_Kc64":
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
def evaluar_probs_gpu(model, ids_t, mask_t, amp_dtype, batch_size: int = 512, idx_sub=None):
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
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"=== FASE 4B ABLACIÓN CONTEXTO ENTRADA | GPU: {gpu_name} (sm_{cc_major}{cc_minor}) | AMP={amp_dtype} ===", flush=True)

    bundle = Path("/content/fase4_ctx_gpu_bundle.tar.gz")
    if not (DIR_IN / "particion_pasto_v2_ctx.csv").exists():
        assert bundle.exists(), f"No existe {bundle}"
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall(DIR_IN)

    part = pd.read_csv(DIR_IN / "particion_pasto_v2_ctx.csv")
    oro = pd.read_csv(DIR_IN / "oro_927_ctx_eval.csv")

    dev_df = part[part["split"] == "dev"].reset_index(drop=True)
    test_df = part[part["split"] == "test"].reset_index(drop=True)
    assert len(dev_df) == 42146 and len(test_df) == 10537

    y_dev_np = dev_df["label"].values.astype(np.int64)
    y_test_np = test_df["label"].values.astype(np.int64)
    y_o927_np = oro["voto_humano_final"].map(LABEL2ID).values.astype(np.int64)
    mask_492 = oro["es_492_balanceado"].astype(bool).values
    y_o492_np = y_o927_np[mask_492]
    y_dev_gpu = torch.tensor(y_dev_np, dtype=torch.long, device=dev_gpu)

    folds_indices = [
        (np.where(dev_df["fold"].values != fi)[0], np.where(dev_df["fold"].values == fi)[0])
        for fi in range(1, FOLDS + 1)
    ]

    # Tokenizador compartido MiniLM (L6 y L12 comparten exacto vocabulario WordPiece)
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    def _enc_pair(textos, ctxs=None):
        t_list = list(pd.Series(textos).fillna("").astype(str))
        if ctxs is None:
            enc = tok(t_list, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
        else:
            c_list = list(pd.Series(ctxs).fillna("").astype(str))
            enc = tok(t_list, text_pair=c_list, padding="max_length", truncation="longest_first", max_length=MAX_LEN, return_tensors="pt")
        return enc["input_ids"].to(dev_gpu), enc["attention_mask"].to(dev_gpu)

    print("Pre-tokenizando pares (reseña, ctx_corto) en VRAM...", flush=True)
    dev_ids, dev_mask = _enc_pair(dev_df["text_limpio"], dev_df["ctx_corto"])
    te_ids, te_mask = _enc_pair(test_df["text_limpio"], test_df["ctx_corto"])
    o_ctx_ids, o_ctx_mask = _enc_pair(oro["text_limpio"], oro["ctx_corto"])
    o_sin_ids, o_sin_mask = _enc_pair(oro["text_limpio"], None)
    print("✓ Tensores en VRAM listos.", flush=True)

    hf_cache = Path("/tmp/hf_local_pasto_v2_ctx")
    hf_cache.mkdir(parents=True, exist_ok=True)
    hf_local = {}
    for tag in ("sentence-transformers/all-MiniLM-L12-v2", "sentence-transformers/all-MiniLM-L6-v2"):
        d_tag = hf_cache / tag.replace("/", "__")
        if not (d_tag / "config.json").exists():
            AutoConfig.from_pretrained(tag).save_pretrained(d_tag)
            AutoModel.from_pretrained(tag).save_pretrained(d_tag)
        hf_local[tag] = str(d_tag)

    modelos_spec = [
        ("MiniLM-L12 (p=0.25)", "minilm_l12", "sentence-transformers/all-MiniLM-L12-v2", "transformer", 0.25, None),
        ("Wavelet Haar 1D (V9, p=0.15)", "haar_v9", "sentence-transformers/all-MiniLM-L6-v2", "V9_Wavelet_Haar_1D", 0.15, None),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "fft_ifft_v6", "sentence-transformers/all-MiniLM-L6-v2", "V6_FFT1D_IFFT_Aprendible_Kc64", 0.15, 1e-2),
    ]
    regimenes = [
        ("v2a_ctx", 128, 2),
        ("v2b_ctx", 64, 3),
    ]

    path_flds = DIR_OUT / "07_ablation_contexto_entrada_10folds.csv"
    path_res = DIR_OUT / "07_ablation_contexto_entrada_resumen.csv"
    path_o927 = DIR_OUT / "07_ablation_contexto_entrada_oro927_preds.csv"

    flds_list = pd.read_csv(path_flds).to_dict("records") if path_flds.exists() else []
    res_list = pd.read_csv(path_res).to_dict("records") if path_res.exists() else []
    preds_oro = (
        pd.read_csv(path_o927)
        if path_o927.exists()
        else oro[["idx", "pos", "voto_humano_final", "es_492_balanceado"]].copy()
    )
    hechos_slugs = {r["slug"] for r in res_list if f"pred_{r['slug']}_ctx" in preds_oro.columns}
    flds_list = [r for r in flds_list if r["slug"] in hechos_slugs]
    res_list = [r for r in res_list if r["slug"] in hechos_slugs]

    default_max = "6" if "A100" in gpu_name else ("2" if "L4" in gpu_name else "1")
    max_cfgs = int(os.environ.get("MAX_CFGS_POR_LLAMADA", default_max))
    cola = [(reg, bs, ep, m) for reg, bs, ep in regimenes for m in modelos_spec]
    hechas_en_llamada = 0

    for ci, (reg, batch_sz, epochs, (nom_m, slug_b, hf_tag, arq, dp, lr_spec)) in enumerate(cola, 1):
        slug = f"{reg}_{slug_b}"
        if slug in hechos_slugs:
            print(f"[{ci}/{len(cola)}] ✓ Saltando checkpoint: {slug}", flush=True)
            continue

        t_cfg = time.perf_counter()
        metricas_f = []
        probs_ctx_folds, probs_sin_folds = [], []
        v6_mag_stats = []

        for fold_i, (tr_idx, vl_idx) in enumerate(folds_indices, 1):
            torch.manual_seed(SEMILLA + fold_i)
            np.random.seed(SEMILLA + fold_i)

            if reg == "v2b_ctx":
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
            for ep_i in range(epochs):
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
                print(f".", end="", flush=True)

            if lr_spec is not None:
                with torch.no_grad():
                    mag = torch.sqrt(model.spec_weight_real**2 + model.spec_weight_imag**2)
                    v6_mag_stats.append(float(mag.std()))

            pr_tr = evaluar_probs_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=tr_idx_t)
            pr_vl = evaluar_probs_gpu(model, dev_ids, dev_mask, amp_dtype, idx_sub=vl_idx_t)
            pr_te = evaluar_probs_gpu(model, te_ids, te_mask, amp_dtype)
            pr_o_ctx = evaluar_probs_gpu(model, o_ctx_ids, o_ctx_mask, amp_dtype)
            pr_o_sin = evaluar_probs_gpu(model, o_sin_ids, o_sin_mask, amp_dtype)

            p_tr, p_vl, p_te = pr_tr.argmax(1), pr_vl.argmax(1), pr_te.argmax(1)
            p_ctx, p_sin = pr_o_ctx.argmax(1), pr_o_sin.argmax(1)

            tr_f1 = float(f1_score(y_dev_np[tr_use], p_tr, average="macro"))
            vl_f1 = float(f1_score(y_dev_np[vl_idx], p_vl, average="macro"))
            te_f1 = float(f1_score(y_test_np, p_te, average="macro"))
            o927_ctx_f1 = float(f1_score(y_o927_np, p_ctx, average="macro"))
            o927_ctx_acc = float(accuracy_score(y_o927_np, p_ctx))
            o492_ctx_f1 = float(f1_score(y_o492_np, p_ctx[mask_492], average="macro"))
            o927_sin_f1 = float(f1_score(y_o927_np, p_sin, average="macro"))
            o927_sin_acc = float(accuracy_score(y_o927_np, p_sin))
            o492_sin_f1 = float(f1_score(y_o492_np, p_sin[mask_492], average="macro"))

            probs_ctx_folds.append(pr_o_ctx)
            probs_sin_folds.append(pr_o_sin)
            metricas_f.append((n_tr, tr_f1, vl_f1, te_f1, o927_ctx_f1, o927_ctx_acc, o492_ctx_f1, o927_sin_f1, o927_sin_acc, o492_sin_f1))
            flds_list.append({
                "regimen": reg,
                "modelo": nom_m,
                "slug": slug,
                "fold": fold_i,
                "n_train": n_tr,
                "train_f1_macro": tr_f1,
                "val_f1_macro": vl_f1,
                "test_f1_macro": te_f1,
                "oro927_ctx_f1": o927_ctx_f1,
                "oro927_ctx_acc": o927_ctx_acc,
                "oro492_ctx_f1": o492_ctx_f1,
                "oro927_sin_ctx_f1": o927_sin_f1,
                "oro927_sin_ctx_acc": o927_sin_acc,
                "oro492_sin_ctx_f1": o492_sin_f1,
                "brecha_train_val": tr_f1 - vl_f1,
            })
            print(f"    [{slug}] fold {fold_i:2d}/{FOLDS} | Val={vl_f1*100:.2f}% | Oro927(ctx)={o927_ctx_f1*100:.2f}% | Oro927(sin)={o927_sin_f1*100:.2f}%", flush=True)
            del model, opt, sch

        gc.collect()
        torch.cuda.empty_cache()

        arr = np.array(metricas_f)
        p_ctx_ens = np.mean(probs_ctx_folds, axis=0)
        p_sin_ens = np.mean(probs_sin_folds, axis=0)
        y_ctx_ens = p_ctx_ens.argmax(1)
        y_sin_ens = p_sin_ens.argmax(1)

        preds_oro[f"pred_{slug}_ctx"] = [ID2LABEL[i] for i in y_ctx_ens]
        preds_oro[f"conf_{slug}_ctx"] = np.round(p_ctx_ens.max(1), 5)
        preds_oro[f"pred_{slug}_sinctx"] = [ID2LABEL[i] for i in y_sin_ens]
        preds_oro[f"conf_{slug}_sinctx"] = np.round(p_sin_ens.max(1), 5)

        dt_cfg = time.perf_counter() - t_cfg
        res_row = {
            "regimen": reg,
            "modelo": nom_m,
            "slug": slug,
            "n_train_fold": int(round(arr[:, 0].mean())),
            "train_f1_macro": round(float(arr[:, 1].mean()) * 100.0, 2),
            "val_f1_macro": round(float(arr[:, 2].mean()) * 100.0, 2),
            "val_f1_std": round(float(arr[:, 2].std(ddof=1)) * 100.0, 2),
            "test_f1_macro": round(float(arr[:, 3].mean()) * 100.0, 2),
            "oro927_ctx_f1_medio": round(float(arr[:, 4].mean()) * 100.0, 2),
            "oro927_ctx_f1_ens10": round(float(f1_score(y_o927_np, y_ctx_ens, average="macro")) * 100.0, 2),
            "oro927_ctx_acc_ens10": round(float(accuracy_score(y_o927_np, y_ctx_ens)) * 100.0, 2),
            "oro927_ctx_kappa_ens10": round(float(cohen_kappa_score(y_o927_np, y_ctx_ens)), 4),
            "oro492_ctx_f1_ens10": round(float(f1_score(y_o492_np, y_ctx_ens[mask_492], average="macro")) * 100.0, 2),
            "oro927_sin_ctx_f1_ens10": round(float(f1_score(y_o927_np, y_sin_ens, average="macro")) * 100.0, 2),
            "oro927_sin_ctx_acc_ens10": round(float(accuracy_score(y_o927_np, y_sin_ens)) * 100.0, 2),
            "oro492_sin_ctx_f1_ens10": round(float(f1_score(y_o492_np, y_sin_ens[mask_492], average="macro")) * 100.0, 2),
            "brecha_train_val": round(float((arr[:, 1] - arr[:, 2]).mean()) * 100.0, 2),
            "tiempo_seg": round(dt_cfg, 1),
            "v6_mag_std_media": round(float(np.mean(v6_mag_stats)), 4) if v6_mag_stats else np.nan,
        }
        res_list.append(res_row)
        hechos_slugs.add(slug)

        pd.DataFrame(flds_list).to_csv(path_flds, index=False, encoding="utf-8-sig")
        pd.DataFrame(res_list).to_csv(path_res, index=False, encoding="utf-8-sig")
        preds_oro.to_csv(path_o927, index=False, encoding="utf-8-sig")

        print(
            f"[{ci}/{len(cola)}] ✓ {slug} ({dt_cfg:.1f}s) | Val={res_row['val_f1_macro']:.2f}% | "
            f"Oro927(ctx)={res_row['oro927_ctx_f1_ens10']:.2f}% (Acc={res_row['oro927_ctx_acc_ens10']:.2f}%) | "
            f"Oro927(sin)={res_row['oro927_sin_ctx_f1_ens10']:.2f}% | Oro492(ctx)={res_row['oro492_ctx_f1_ens10']:.2f}%",
            flush=True,
        )
        hechas_en_llamada += 1
        if max_cfgs > 0 and hechas_en_llamada >= max_cfgs and len(hechos_slugs) < len(cola):
            print(f"PROGRESS_CFG_DONE completadas={len(hechos_slugs)}/{len(cola)}", flush=True)
            return

    print("=== FASE 4B ABLACIÓN CONTEXTO COMPLETADA 100% ===", flush=True)


if __name__ == "__main__":
    main()
