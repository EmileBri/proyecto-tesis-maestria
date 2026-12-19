#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 2A (Colab GPU - adaptable A100 / L4 / T4):
  1) Traducción al español natural de los 2,738 productos únicos (título + descripción breve)
     y las 5,000 reseñas del Estándar de Oro mediante facebook/nllb-200-distilled-1.3B
     (Seq2Seq NMT dedicado en FP16/BF16, lotes ordenados por longitud, ~2-3 min en T4).
  2) Piloto A/B científico sobre las 5,000 reseñas del Estándar de Oro:
     Ensamble 7B-9B (Qwen2.5-7B + Llama-3.1-8B + Gemma-2-9B) comparando
     SIN contexto (solo reseña) frente a CON contexto (título + descripción larga + reseña),
     usando un solo paso forward exacto (logits_to_keep=1, sin decodificación autorregresiva)
     para máxima velocidad, bajo consumo de VRAM y probabilidades calibradas.
"""

import gc
import os
import subprocess
import sys
import tarfile
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    logging as hf_logging,
)

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_PRODS = "/content/veg_inputs/productos_unicos_oro_para_traducir.csv"
RUTA_ORO = "/content/veg_inputs/muestra_oro_5000_en.csv"
OUT_TRAD_PRODS = "/content/traducciones_productos_oro.csv"
OUT_TRAD_REV = "/content/traducciones_resenas_oro_5000.csv"
OUT_PILOTO_AB = "/content/piloto_ab_contexto_oro_5000_7b9b.csv"

MODELO_TRAD = "facebook/nllb-200-distilled-1.3B"
CLASES = ["Positivo", "Neutral", "Negativo"]

INSTR_SIN_CTX = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Classify the customer review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)

INSTR_CON_CTX = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Use the Product Title and Product Description as agronomic context to understand what was purchased "
    "(e.g., vegetable seeds vs. live plants, expected germination time, variety) and classify the customer's "
    "sentiment in the Review as Positivo, Neutral, or Negativo. "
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
        print(">>> Instalando bitsandbytes y accelerate para T4 4-bit NF4...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"])


def traducir_nllb(model, tokenizer, bos_id, textos, batch_size=64, max_new_tokens=180, etiqueta="trad"):
    n = len(textos)
    textos_rec = [" ".join(str(t).strip().split())[:850] for t in textos]
    orden = np.argsort([len(t) for t in textos_rec])
    salidas = [""] * n

    t0 = time.perf_counter()
    n_lotes = (n + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, n, batch_size), start=1):
        idxs = orden[start : start + batch_size]
        lote_t = [textos_rec[i] for i in idxs]
        max_pal = max(len(t.split()) for t in lote_t)
        batch_max_new = min(max_new_tokens, max(40, int(max_pal * 2.0) + 24))

        enc = tokenizer(lote_t, return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                forced_bos_token_id=bos_id,
                max_new_tokens=batch_max_new,
                num_beams=1,
                do_sample=False,
            )
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for orig_i, txt_es in zip(idxs, decoded):
            salidas[orig_i] = " ".join(txt_es.strip().split())

        if b_idx % 10 == 0 or b_idx == n_lotes:
            el = time.perf_counter() - t0
            hechos = min(start + batch_size, n)
            rate = hechos / max(el, 1e-3)
            eta = (n - hechos) / max(rate, 1e-3)
            print(
                f"  [{etiqueta}] Lote {b_idx}/{n_lotes} ({hechos}/{n}) - "
                f"{el:.1f}s ({rate:.1f} txt/s | ETA {eta/60:.1f} min)",
                flush=True,
            )

    print(f"  [{etiqueta}] Muestra de verificación (3 ejemplos):", flush=True)
    for k in range(min(3, n)):
        print(f"    EN: {textos_rec[k][:100]}", flush=True)
        print(f"    ES: {salidas[k][:120]}", flush=True)
    return salidas


def ejecutar_traducciones(df_prods, df_oro, es_a100, dtype):
    necesita_prods = not os.path.exists(OUT_TRAD_PRODS)
    necesita_rev = not os.path.exists(OUT_TRAD_REV)
    if not necesita_prods and not necesita_rev:
        print("✓ Traducciones al español ya existen. Saltando.", flush=True)
        return

    gc.collect()
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    print(f"\n>>> Cargando traductor neural dedicado {MODELO_TRAD} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODELO_TRAD, src_lang="eng_Latn")
    bos_id = tok.convert_tokens_to_ids("spa_Latn")
    assert isinstance(bos_id, int) and bos_id != tok.unk_token_id, f"spa_Latn inválido: {bos_id}"

    mod = AutoModelForSeq2SeqLM.from_pretrained(MODELO_TRAD, dtype=dtype).to("cuda")
    mod.eval()
    bs_tr = 128 if es_a100 else 64
    print(f"✓ NLLB-1.3B cargado en {time.perf_counter()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB | bs={bs_tr}", flush=True)

    if necesita_prods:
        print("\n--- [TRADUCCIÓN ES 1/2] Títulos y descripciones breves (2,738 productos) ---", flush=True)
        df_prods["titulo_producto_es"] = traducir_nllb(
            mod, tok, bos_id, df_prods["titulo_producto_en"].tolist(),
            batch_size=bs_tr, max_new_tokens=96, etiqueta="trad_titulos"
        )
        df_prods["descripcion_breve_es"] = traducir_nllb(
            mod, tok, bos_id, df_prods["descripcion_breve_en"].tolist(),
            batch_size=bs_tr, max_new_tokens=110, etiqueta="trad_desc_breve"
        )
        df_prods.to_csv(OUT_TRAD_PRODS, index=False, encoding="utf-8-sig")
        print(f"✓ Guardado: {OUT_TRAD_PRODS}", flush=True)

    if necesita_rev:
        print("\n--- [TRADUCCIÓN ES 2/2] Reseñas del Estándar de Oro (5,000) ---", flush=True)
        df_rev_tr = df_oro[["veg_id", "formulario_id", "pregunta_num"]].copy()
        df_rev_tr["comentario_traduccion_es"] = traducir_nllb(
            mod, tok, bos_id, df_oro["text_limpio"].tolist(),
            batch_size=bs_tr, max_new_tokens=220, etiqueta="trad_resenas_5k"
        )
        df_rev_tr.to_csv(OUT_TRAD_REV, index=False, encoding="utf-8-sig")
        print(f"✓ Guardado: {OUT_TRAD_REV}", flush=True)

    print(f"✓ Traducción total completada en {(time.perf_counter()-t0)/60:.2f} min.", flush=True)
    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()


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
        except Exception as exc:
            print(f"  [aviso] fallback carga 4-bit nativa ({exc})", flush=True)
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float16,
                attn_implementation=attn_impl,
                device_map="auto",
            )
        # Forzar FP16 nativo en Tensor Cores T4 (evitar emulación BF16 de config.json)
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


def clasificar_single_forward(model, tokenizer, prompts, batch_size=32, max_length=480, dtype=torch.float16, etiqueta="clf"):
    """Clasificación exacta de 1 paso forward (logits_to_keep=1) con lotes ordenados por longitud."""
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

        if b_idx % 15 == 0 or b_idx == n_lotes:
            el = time.perf_counter() - t0
            hechos = min(start + batch_size, n)
            rate = hechos / max(el, 1e-3)
            eta = (n - hechos) / max(rate, 1e-3)
            print(
                f"  [{etiqueta}] Lote {b_idx}/{n_lotes} ({hechos}/{n}) - "
                f"{el:.1f}s ({rate:.1f} res/s | ETA {eta/60:.1f} min)",
                flush=True,
            )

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
    print(f"=== FASE 2A VEGETALES | GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Modo: {modo_gpu} ===", flush=True)

    if not os.path.exists(RUTA_PRODS) and os.path.exists("/content/veg_inputs.tar.gz"):
        os.makedirs("/content/veg_inputs", exist_ok=True)
        with tarfile.open("/content/veg_inputs.tar.gz") as tf:
            tf.extractall("/content/veg_inputs")
        print("✓ Descomprimido /content/veg_inputs.tar.gz", flush=True)

    df_prods = pd.read_csv(RUTA_PRODS)
    df_oro = pd.read_csv(RUTA_ORO)
    print(f"Productos únicos Oro: {len(df_prods):,} | Reseñas Oro: {len(df_oro):,}", flush=True)

    t_glob = time.perf_counter()

    # PASO 1: Traducción rápida al español con NLLB-200-distilled-1.3B (FP16/BF16)
    ejecutar_traducciones(df_prods, df_oro, es_a100, dtype)

    if os.environ.get("SOLO_TRADUCCION", "0") == "1":
        print(f"\n=== SOLO TRADUCCIÓN COMPLETADA EN {(time.perf_counter()-t_glob)/60:.2f} min ===", flush=True)
        return

    # PASO 2: Piloto A/B científico (SIN contexto vs CON contexto) con Ensamble 7B-9B
    if usar_4bit:
        asegurar_bitsandbytes()

    df_ab = (
        pd.read_csv(OUT_PILOTO_AB)
        if os.path.exists(OUT_PILOTO_AB)
        else df_oro[["veg_id", "formulario_id", "pregunta_num", "parent_asin", "rating", "estrato_estrella"]].copy()
    )

    for repo_bf16, repo_4bit, pref, attn_impl, bs_a100, bs_l4, bs_t4 in MODELOS_7B9B:
        bs_clf = bs_a100 if es_a100 else (bs_t4 if usar_4bit else bs_l4)
        necesita_ab = (f"{pref}_sin_ctx" not in df_ab.columns) or (f"{pref}_con_ctx" not in df_ab.columns)
        if not necesita_ab:
            print(f"✓ {pref} ya completado en Piloto A/B. Saltando.", flush=True)
            continue

        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        print(f"\n>>> Cargando {repo_4bit if usar_4bit else repo_bf16} ({attn_impl}, {modo_gpu}, bs={bs_clf})...", flush=True)
        model_id, mod, tok = cargar_modelo_llm(repo_bf16, repo_4bit, attn_impl, usar_4bit, dtype)
        print(f"✓ Cargado en {time.perf_counter()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        print(f"\n--- [PILOTO A/B 5,000] {pref}: SIN contexto vs CON contexto ---", flush=True)
        prompts_sin = [
            construir_prompt(tok, model_id, INSTR_SIN_CTX, f"Review: {str(t)[:500].strip()}\nSentiment:")
            for t in df_oro["text_limpio"].tolist()
        ]
        prompts_con = [
            construir_prompt(
                tok,
                model_id,
                INSTR_CON_CTX,
                f"Product Title: {str(tit)[:220].strip()}\n"
                f"Product Description: {str(desc)[:700].strip()}\n"
                f"Review: {str(rev)[:500].strip()}\nSentiment:",
            )
            for tit, desc, rev in zip(
                df_oro["titulo_producto_en"].tolist(),
                df_oro["descripcion_larga_en"].tolist(),
                df_oro["text_limpio"].tolist(),
            )
        ]

        pr_s, pp_s, pu_s, pn_s = clasificar_single_forward(
            mod, tok, prompts_sin, batch_size=bs_clf, max_length=320, dtype=dtype, etiqueta=f"{pref}_sin_ctx"
        )
        pr_c, pp_c, pu_c, pn_c = clasificar_single_forward(
            mod, tok, prompts_con, batch_size=bs_clf, max_length=480, dtype=dtype, etiqueta=f"{pref}_con_ctx"
        )

        df_ab[f"{pref}_sin_ctx"] = pr_s
        df_ab[f"{pref}_sin_p_pos"] = pp_s
        df_ab[f"{pref}_sin_p_neu"] = pu_s
        df_ab[f"{pref}_sin_p_neg"] = pn_s

        df_ab[f"{pref}_con_ctx"] = pr_c
        df_ab[f"{pref}_con_p_pos"] = pp_c
        df_ab[f"{pref}_con_p_neu"] = pu_c
        df_ab[f"{pref}_con_p_neg"] = pn_c
        df_ab["precision_inferencia"] = modo_gpu
        df_ab.to_csv(OUT_PILOTO_AB, index=False, encoding="utf-8-sig")

        cambio = np.mean(np.array(pr_s) != np.array(pr_c)) * 100.0
        print(f"  ✓ {pref} completado | Cambios al agregar contexto: {cambio:.2f}%", flush=True)

        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    res_sin = [resolver_ensamble(q, l, g) for q, l, g in zip(df_ab["qwen_7b_sin_ctx"], df_ab["llama_8b_sin_ctx"], df_ab["gemma_9b_sin_ctx"])]
    res_con = [resolver_ensamble(q, l, g) for q, l, g in zip(df_ab["qwen_7b_con_ctx"], df_ab["llama_8b_con_ctx"], df_ab["gemma_9b_con_ctx"])]

    df_ab["ensamble_sin_ctx"] = [r[0] for r in res_sin]
    df_ab["concordancia_sin_ctx"] = [r[1] for r in res_sin]
    df_ab["ensamble_con_ctx"] = [r[0] for r in res_con]
    df_ab["concordancia_con_ctx"] = [r[1] for r in res_con]
    df_ab["cambio_con_contexto"] = df_ab["ensamble_sin_ctx"] != df_ab["ensamble_con_ctx"]
    df_ab.to_csv(OUT_PILOTO_AB, index=False, encoding="utf-8-sig")

    u_sin = (df_ab["concordancia_sin_ctx"] == "3/3").mean() * 100
    u_con = (df_ab["concordancia_con_ctx"] == "3/3").mean() * 100
    e_sin = (df_ab["concordancia_sin_ctx"] == "empate_3vias").sum()
    e_con = (df_ab["concordancia_con_ctx"] == "empate_3vias").sum()
    flip = df_ab["cambio_con_contexto"].mean() * 100
    print(f"\n=== FASE 2A COMPLETADA EN {(time.perf_counter()-t_glob)/60:.2f} min ===", flush=True)
    print(f"  Unanimidad 3/3 SIN contexto: {u_sin:.2f}% (empates: {e_sin})", flush=True)
    print(f"  Unanimidad 3/3 CON contexto: {u_con:.2f}% (empates: {e_con})", flush=True)
    print(f"  Reseñas que cambiaron polaridad al agregar contexto: {flip:.2f}% ({int(df_ab['cambio_con_contexto'].sum())}/5,000)", flush=True)


if __name__ == "__main__":
    main()
