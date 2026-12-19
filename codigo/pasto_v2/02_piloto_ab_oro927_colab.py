#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 2A (Pasto v2 — Gate rápido sobre el Estándar de Oro humano n=927 en Colab GPU):
Evalúa el ensamble docente 7B-9B (Qwen2.5-7B + Llama-3.1-8B + Gemma-2-9B) sobre las
927 reseñas humanas oficiales de Seeds - Grasses en dos condiciones limpias:
  1) v2_sin_ctx: solo reseña limpia (HTML saneado, sin ficha de producto)
  2) v2_con_ctx: título + descripción larga del producto + reseña limpia
para contrastarlas directamente contra v1 (sin contexto / texto original) y contra
la verdad humana real (Oro 927 y Oro balanceado 492) antes de lanzar las 52,683 reseñas.
"""

import gc
import os
import subprocess
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    logging as hf_logging,
)

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_IN = "/content/oro_927_con_contexto.csv"
RUTA_OUT = "/content/piloto_ab_oro927_pasto_v2.csv"

CLASES = ["Positivo", "Neutral", "Negativo"]

INSTR_SIN_CTX = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Classify the customer review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)

INSTR_CON_CTX = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Use the Product Title and Product Description as agronomic context to understand what was purchased "
    "(e.g., grass seed mix, germination window, sun or shade tolerance, turf type, coverage) and classify "
    "the customer's sentiment in the Review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)

# (repo_bf16, repo_4bit, prefijo, attn_impl, bs_a100, bs_l4, bs_t4)
MODELOS_7B9B = [
    ("Qwen/Qwen2.5-7B-Instruct", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "qwen_7b", "sdpa", 128, 64, 32),
    ("unsloth/Meta-Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "llama_8b", "sdpa", 128, 64, 32),
    ("unsloth/gemma-2-9b-it", "unsloth/gemma-2-9b-it-bnb-4bit", "gemma_9b", "eager", 64, 24, 16),
]


def asegurar_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        print(">>> Instalando bitsandbytes y accelerate para modo 4-bit...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"])


def obtener_token_ids(tokenizer):
    id_map = {}
    usados = set()
    for c in CLASES:
        ids = set()
        for variante in (c, " " + c, c.lower(), " " + c.lower()):
            enc = tokenizer.encode(variante, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
        assert not (ids & usados), f"Colisión de token IDs para clase {c}: {ids & usados}"
        usados |= ids
        id_map[c] = sorted(ids)
    return id_map


def construir_prompt(tokenizer, model_id, instruccion, contenido_user):
    if "gemma" in model_id.lower():
        msg = [{"role": "user", "content": f"{instruccion}\n\n{contenido_user}"}]
    else:
        msg = [
            {"role": "system", "content": instruccion},
            {"role": "user", "content": contenido_user},
        ]
    return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def cargar_modelo_llm(repo_bf16, repo_4bit, attn_impl, usar_4bit, dtype):
    model_id = repo_4bit if usar_4bit else repo_bf16
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if usar_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        try:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float16,
                quantization_config=bnb_cfg,
                attn_implementation=attn_impl,
                device_map="auto",
            )
        except Exception:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float16,
                attn_implementation=attn_impl,
                device_map="auto",
            )
        for m in mod.modules():
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = torch.float16
            if hasattr(m, "weight") and hasattr(m.weight, "quant_state") and m.weight.quant_state is not None:
                m.weight.quant_state.dtype = torch.float16
        for p in mod.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float16)
        for b in mod.buffers():
            if b.dtype == torch.bfloat16:
                b.data = b.data.to(torch.float16)
    else:
        mod = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation=attn_impl,
            device_map="cuda",
        )

    if hasattr(mod, "generation_config") and mod.generation_config is not None:
        mod.generation_config.max_length = None
    mod.eval()
    return model_id, mod, tok


def clasificar_single_forward(model, tokenizer, prompts, batch_size=32, max_length=512, dtype=torch.bfloat16, etiqueta="clf"):
    n = len(prompts)
    id_map = obtener_token_ids(tokenizer)
    orden = np.argsort([len(p) for p in prompts])

    preds = [""] * n
    p_pos = np.zeros(n, dtype=np.float32)
    p_neu = np.zeros(n, dtype=np.float32)
    p_neg = np.zeros(n, dtype=np.float32)

    usa_ltk = True
    t0 = time.perf_counter()
    n_lotes = (n + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, n, batch_size), start=1):
        idxs = orden[start : start + batch_size]
        lote_p = [prompts[i] for i in idxs]
        enc = tokenizer(lote_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
            if usa_ltk:
                try:
                    out = model(**enc, use_cache=False, logits_to_keep=1)
                except TypeError:
                    usa_ltk = False
                    out = model(**enc, use_cache=False)
            else:
                out = model(**enc, use_cache=False)
            logits_last = out.logits[:, -1, :].float()

        l_pos = torch.stack([logits_last[:, tid] for tid in id_map["Positivo"]], dim=-1).max(dim=-1).values
        l_neu = torch.stack([logits_last[:, tid] for tid in id_map["Neutral"]], dim=-1).max(dim=-1).values
        l_neg = torch.stack([logits_last[:, tid] for tid in id_map["Negativo"]], dim=-1).max(dim=-1).values

        triple = torch.stack([l_pos, l_neu, l_neg], dim=-1)
        probs = F.softmax(triple, dim=-1).cpu().numpy()
        cls_idx = np.argmax(probs, axis=-1)

        for k_pos, orig_i in enumerate(idxs):
            preds[orig_i] = CLASES[int(cls_idx[k_pos])]
            p_pos[orig_i] = probs[k_pos, 0]
            p_neu[orig_i] = probs[k_pos, 1]
            p_neg[orig_i] = probs[k_pos, 2]

        if b_idx % 10 == 0 or b_idx == n_lotes:
            el = time.perf_counter() - t0
            hechos = min(start + batch_size, n)
            print(f"  [{etiqueta}] Lote {b_idx}/{n_lotes} ({hechos}/{n}) — {el:.1f}s ({hechos/max(el,1e-3):.1f} res/s)", flush=True)

    return preds, np.round(p_pos, 5), np.round(p_neu, 5), np.round(p_neg, 5)


def resolver_ensamble(q, l, g):
    mc = Counter([q, l, g]).most_common()
    if mc[0][1] == 3:
        return mc[0][0], "3/3"
    if mc[0][1] == 2:
        return mc[0][0], "2/3"
    return "Neutral", "empate_3vias"


def main():
    assert torch.cuda.is_available(), "No se detectó GPU CUDA."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    usar_4bit = vram_gb < 20.0
    es_a100 = vram_gb >= 40.0
    dtype = torch.bfloat16 if (torch.cuda.is_bf16_supported() and not usar_4bit) else torch.float16
    modo_gpu = "A100 BF16" if es_a100 else ("T4 NF4-4bit FP16" if usar_4bit else "L4 BF16")
    print(f"=== FASE 2A PASTO v2 (ORO 927) | GPU: {gpu_name} ({vram_gb:.1f} GB) | {modo_gpu} ===", flush=True)

    if usar_4bit:
        asegurar_bitsandbytes()

    df = pd.read_csv(RUTA_IN)
    assert len(df) == 927, f"Esperadas 927 filas, obtenidas {len(df)}"

    textos = df["text_limpio"].fillna("").astype(str).tolist()
    titulos = df["titulo_producto_en"].fillna("").astype(str).tolist()
    descs = df["descripcion_larga_en"].fillna("").astype(str).tolist()

    contenidos_sin = [f"Review: {t[:1200]}" for t in textos]
    contenidos_con = [
        f"Product Title: {ti[:250]}\nProduct Description: {de[:800]}\nReview: {t[:1200]}"
        for ti, de, t in zip(titulos, descs, textos)
    ]

    t_all = time.perf_counter()
    for repo_bf16, repo_4bit, pref, attn_impl, bs_a100, bs_l4, bs_t4 in MODELOS_7B9B:
        bs = bs_a100 if es_a100 else (bs_t4 if usar_4bit else bs_l4)
        print(f"\n>>> Cargando {pref} ({'4-bit' if usar_4bit else 'BF16'}, bs={bs})...", flush=True)
        t0 = time.perf_counter()
        model_id, mod, tok = cargar_modelo_llm(repo_bf16, repo_4bit, attn_impl, usar_4bit, dtype)
        print(f"✓ Cargado {model_id} en {time.perf_counter()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        p_sin = [construir_prompt(tok, model_id, INSTR_SIN_CTX, c) for c in contenidos_sin]
        p_con = [construir_prompt(tok, model_id, INSTR_CON_CTX, c) for c in contenidos_con]

        pr_s, pp_s, pn_s, pg_s = clasificar_single_forward(mod, tok, p_sin, batch_size=bs, max_length=384, dtype=dtype, etiqueta=f"{pref}_sin")
        pr_c, pp_c, pn_c, pg_c = clasificar_single_forward(mod, tok, p_con, batch_size=max(8, bs // 2), max_length=576, dtype=dtype, etiqueta=f"{pref}_con")

        df[f"v2sin_{pref}"] = pr_s
        df[f"v2sin_{pref}_ppos"] = pp_s
        df[f"v2sin_{pref}_pneu"] = pn_s
        df[f"v2sin_{pref}_pneg"] = pg_s

        df[f"v2con_{pref}"] = pr_c
        df[f"v2con_{pref}_ppos"] = pp_c
        df[f"v2con_{pref}_pneu"] = pn_c
        df[f"v2con_{pref}_pneg"] = pg_c
        df[f"{pref}_modo_gpu"] = modo_gpu

        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    for pref_c in ("v2sin", "v2con"):
        votos, concs = [], []
        for q, l, g in zip(df[f"{pref_c}_qwen_7b"], df[f"{pref_c}_llama_8b"], df[f"{pref_c}_gemma_9b"]):
            v, c = resolver_ensamble(q, l, g)
            votos.append(v)
            concs.append(c)
        df[f"{pref_c}_voto_ensamble"] = votos
        df[f"{pref_c}_concordancia"] = concs

    df.to_csv(RUTA_OUT, index=False, encoding="utf-8-sig")
    print(f"\n✓ FASE 2A COMPLETADA en {(time.perf_counter()-t_all)/60:.2f} min -> {RUTA_OUT}", flush=True)


if __name__ == "__main__":
    main()
