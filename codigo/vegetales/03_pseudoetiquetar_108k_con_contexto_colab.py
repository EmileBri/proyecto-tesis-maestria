#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 2B (Colab GPU - adaptable A100 / L4 / T4 con reanudación por bloques):
Pseudoetiquetado masivo CON CONTEXTO DE PRODUCTO (Título + Descripción larga + Reseña)
sobre las 108,867 reseñas limpias de 'Seeds - Vegetables' (excluyendo los 5,000 del Oro)
con el Ensamble Maestro 7B-9B (Qwen2.5-7B + Llama-3.1-8B + Gemma-2-9B).

Soporta MAX_FILAS_POR_LLAMADA (ej. 30,000 en L4) para evitar el reciclaje de WebSocket
a las 2 horas de colab-cli, manteniendo caché local de pesos entre bloques del mismo modelo
y limpiando disco automáticamente al completar cada modelo.
"""

import gc
import os
import shutil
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
from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_PSEUDO = "/content/veg_inputs/corpus_para_etiquetar_vegetales.csv"
OUT_CKPT = "/content/vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz"

CLASES = ["Positivo", "Neutral", "Negativo"]
INSTR_CON_CTX = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Use the Product Title and Product Description as agronomic context to understand what was purchased "
    "(e.g., vegetable seeds vs. live plants, expected germination time, variety) and classify the customer's "
    "sentiment in the Review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)

# (repo_bf16, repo_4bit, prefijo, attn_impl, bs_a100, bs_l4, bs_t4)
MODELOS_7B9B = [
    ("Qwen/Qwen2.5-7B-Instruct", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "qwen_7b", "sdpa", 128, 48, 32),
    ("unsloth/Meta-Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "llama_8b", "sdpa", 128, 48, 32),
    ("unsloth/gemma-2-9b-it", "unsloth/gemma-2-9b-it-bnb-4bit", "gemma_9b", "eager", 64, 16, 16),
]


def asegurar_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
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


def construir_prompt(tokenizer, model_id, contenido_user):
    if "gemma" in model_id.lower():
        msg = [{"role": "user", "content": f"{INSTR_CON_CTX}\n\n{contenido_user}"}]
    else:
        msg = [
            {"role": "system", "content": INSTR_CON_CTX},
            {"role": "user", "content": contenido_user},
        ]
    return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def cargar_modelo(repo_bf16, repo_4bit, attn_impl, usar_4bit, dtype):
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
                model_id, dtype=torch.float16, quantization_config=bnb_cfg,
                attn_implementation=attn_impl, device_map="auto",
            )
        except Exception:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.float16, attn_implementation=attn_impl, device_map="auto",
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
            model_id, dtype=dtype, attn_implementation=attn_impl, device_map="cuda",
        )

    if hasattr(mod, "generation_config") and mod.generation_config is not None:
        mod.generation_config.max_length = None
    mod.eval()
    return model_id, mod, tok


def inferir_bloque_modelo(df_src, df_out, repo_bf16, repo_4bit, pref, attn_impl, batch_size, usar_4bit, dtype, modo_gpu, max_filas):
    col_et = f"{pref}_etiqueta"
    if col_et not in df_out.columns:
        df_out[col_et] = pd.Series([pd.NA] * len(df_out), dtype="object")
        df_out[f"{pref}_prob_positivo"] = np.nan
        df_out[f"{pref}_prob_neutral"] = np.nan
        df_out[f"{pref}_prob_negativo"] = np.nan
        df_out[f"{pref}_modo_gpu"] = ""

    pend_mask = df_out[col_et].isna().values
    pend_idxs = np.where(pend_mask)[0]
    if len(pend_idxs) == 0:
        print(f"✓ {pref} ya completado ({len(df_out):,} filas). Saltando.", flush=True)
        return df_out, False

    gc.collect()
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    print(f"\n=======================================================", flush=True)
    print(f">>> {pref} | Pendientes: {len(pend_idxs):,}/{len(df_out):,} | {modo_gpu}, bs={batch_size}...", flush=True)
    print(f"=======================================================", flush=True)

    model_id, mod, tok = cargar_modelo(repo_bf16, repo_4bit, attn_impl, usar_4bit, dtype)
    print(f"✓ Cargado en {time.perf_counter()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Construir prompts solo para índices pendientes y ordenar por longitud
    t_pr = time.perf_counter()
    tits = df_src["titulo_producto_en"].values
    descs = df_src["descripcion_larga_en"].values
    revs = df_src["text_limpio"].values

    prompts_pend = [
        construir_prompt(
            tok,
            model_id,
            f"Product Title: {str(tits[i])[:220].strip()}\n"
            f"Product Description: {str(descs[i])[:700].strip()}\n"
            f"Review: {str(revs[i])[:500].strip()}\nSentiment:",
        )
        for i in pend_idxs
    ]
    # Si es gemma_9b y ya existen qwen_7b + llama_8b, priorizar primero los desacuerdos (desempate exacto)
    if (
        pref == "gemma_9b"
        and "qwen_7b_etiqueta" in df_out.columns
        and "llama_8b_etiqueta" in df_out.columns
    ):
        desac_mask = (df_out["qwen_7b_etiqueta"].values != df_out["llama_8b_etiqueta"].values)
        es_desac_pend = [bool(desac_mask[i]) for i in pend_idxs]
        ord_local = np.array(
            sorted(range(len(prompts_pend)), key=lambda li: (0 if es_desac_pend[li] else 1, len(prompts_pend[li]))),
            dtype=np.int64,
        )
    else:
        ord_local = np.argsort([len(p) for p in prompts_pend])

    # Recortar a max_filas en esta llamada para mantener cada ejecución < 50 min
    if max_filas > 0 and len(ord_local) > max_filas:
        ord_bloque = ord_local[:max_filas]
        quedan_en_modelo = len(ord_local) - max_filas
    else:
        ord_bloque = ord_local
        quedan_en_modelo = 0

    n_b = len(ord_bloque)
    id_map = obtener_token_ids(tok)
    print(f"  Bloque actual: {n_b:,} reseñas (quedarán {quedan_en_modelo:,}) | Prompts listos en {time.perf_counter()-t_pr:.1f}s", flush=True)

    et_col = df_out[col_et].values.copy()
    pp_col = df_out[f"{pref}_prob_positivo"].values.astype(np.float64, copy=True)
    pu_col = df_out[f"{pref}_prob_neutral"].values.astype(np.float64, copy=True)
    pn_col = df_out[f"{pref}_prob_negativo"].values.astype(np.float64, copy=True)
    mg_col = df_out[f"{pref}_modo_gpu"].astype(str).values.copy()

    usa_ltk = True
    t_inf = time.perf_counter()
    n_lotes = (n_b + batch_size - 1) // batch_size

    def _forward_chunk(sub_local_idxs):
        nonlocal usa_ltk
        lote_p = [prompts_pend[li] for li in sub_local_idxs]
        enc = tok(lote_p, return_tensors="pt", padding=True, truncation=True, max_length=480).to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
            if usa_ltk:
                try:
                    out = mod(**enc, use_cache=False, logits_to_keep=1)
                except TypeError:
                    usa_ltk = False
                    out = mod(**enc, use_cache=False)
            else:
                out = mod(**enc, use_cache=False)
            logits_last = out.logits[:, -1, :].float()
        l_pos = torch.stack([logits_last[:, tid] for tid in id_map["Positivo"]], dim=-1).max(dim=-1).values
        l_neu = torch.stack([logits_last[:, tid] for tid in id_map["Neutral"]], dim=-1).max(dim=-1).values
        l_neg = torch.stack([logits_last[:, tid] for tid in id_map["Negativo"]], dim=-1).max(dim=-1).values
        triple = torch.stack([l_pos, l_neu, l_neg], dim=-1)
        probs = F.softmax(triple, dim=-1).cpu().numpy()
        cls_idx = np.argmax(probs, axis=-1)
        for k_pos, li in enumerate(sub_local_idxs):
            orig_i = int(pend_idxs[li])
            et_col[orig_i] = CLASES[int(cls_idx[k_pos])]
            pp_col[orig_i] = round(float(probs[k_pos, 0]), 5)
            pu_col[orig_i] = round(float(probs[k_pos, 1]), 5)
            pn_col[orig_i] = round(float(probs[k_pos, 2]), 5)
            mg_col[orig_i] = modo_gpu

    for b_idx, start in enumerate(range(0, n_b, batch_size), start=1):
        sub_li = ord_bloque[start : start + batch_size]
        try:
            _forward_chunk(sub_li)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            mid = max(1, len(sub_li) // 2)
            for part in (sub_li[:mid], sub_li[mid:]):
                if len(part) > 0:
                    _forward_chunk(part)

        if b_idx % 40 == 0 or b_idx == n_lotes:
            el = time.perf_counter() - t_inf
            hechos = min(start + batch_size, n_b)
            rate = hechos / max(el, 1e-3)
            eta = (n_b - hechos) / max(rate, 1e-3)
            print(
                f"  [{pref}] Lote {b_idx}/{n_lotes} ({hechos:,}/{n_b:,}) - "
                f"{el:.1f}s ({rate:.1f} res/s | ETA {eta/60:.1f} min)",
                flush=True,
            )

    df_out[col_et] = et_col
    df_out[f"{pref}_prob_positivo"] = pp_col
    df_out[f"{pref}_prob_neutral"] = pu_col
    df_out[f"{pref}_prob_negativo"] = pn_col
    df_out[f"{pref}_modo_gpu"] = mg_col

    df_out.to_csv(OUT_CKPT, index=False, encoding="utf-8-sig", compression="gzip")
    hechos_tot = int(df_out[col_et].notna().sum())
    print(f"✓ Checkpoint guardado: {pref} = {hechos_tot:,}/{len(df_out):,} en {(time.perf_counter()-t_inf)/60:.2f} min", flush=True)

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()

    if quedan_en_modelo == 0:
        print(f"✓ {pref} 100% COMPLETADO:", df_out[col_et].value_counts().to_dict(), flush=True)
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
        # Devolver True para refrescar WebSocket también entre modelos
        return df_out, True

    print(f"PROGRESS_CHUNK_DONE pref={pref} hechos={hechos_tot} restantes={quedan_en_modelo}", flush=True)
    return df_out, True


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

    # En A100 corre modelo completo en ~25 min; en L4 corre bloques de 18,000 (~25-35 min) para nunca tocar límite WebSocket
    default_chunk = 0 if es_a100 else 18000
    max_filas = int(os.environ.get("MAX_FILAS_POR_LLAMADA", str(default_chunk)))
    print(f"=== FASE 2B VEGETALES (108k) | GPU: {gpu_name} ({vram_gb:.1f} GB) | {modo_gpu} | chunk={max_filas} ===", flush=True)

    if usar_4bit:
        asegurar_bitsandbytes()

    if not os.path.exists(RUTA_PSEUDO) and os.path.exists("/content/veg_inputs.tar.gz"):
        os.makedirs("/content/veg_inputs", exist_ok=True)
        with tarfile.open("/content/veg_inputs.tar.gz") as tf:
            tf.extractall("/content/veg_inputs")
        print("✓ Descomprimido /content/veg_inputs.tar.gz", flush=True)

    df_src = pd.read_csv(RUTA_PSEUDO)
    if os.path.exists(OUT_CKPT):
        df_out = pd.read_csv(OUT_CKPT)
        print(f"Reanudando checkpoint: {len(df_out):,} filas | cols={list(df_out.columns)}", flush=True)
    else:
        df_out = df_src[["veg_id", "parent_asin", "rating", "estrato_estrella"]].copy()
        print(f"Iniciando pseudoetiquetado de {len(df_out):,} reseñas...", flush=True)

    for repo_bf16, repo_4bit, pref, attn_impl, bs_a100, bs_l4, bs_t4 in MODELOS_7B9B:
        bs_eff = bs_a100 if es_a100 else (bs_t4 if usar_4bit else bs_l4)
        df_out, hizo_bloque = inferir_bloque_modelo(
            df_src, df_out, repo_bf16, repo_4bit, pref, attn_impl, bs_eff, usar_4bit, dtype, modo_gpu, max_filas
        )
        if hizo_bloque:
            # Revisar si ya los 3 modelos están 100% completos; si no, salir limpio para descargar respaldo y abrir WebSocket nuevo
            todos_ok = all(
                (f"{p}_etiqueta" in df_out.columns) and df_out[f"{p}_etiqueta"].notna().all()
                for _, _, p, _, _, _, _ in MODELOS_7B9B
            )
            if not todos_ok:
                print("CHUNK_CYCLE_EXIT (reanudable con WebSocket fresco)", flush=True)
                return

    # Consolidación final al completar los 3 modelos 100%
    res = [
        resolver_ensamble(q, l, g)
        for q, l, g in zip(df_out["qwen_7b_etiqueta"], df_out["llama_8b_etiqueta"], df_out["gemma_9b_etiqueta"])
    ]
    df_out["voto_ensamble_7b9b"] = [r[0] for r in res]
    df_out["concordancia_7b9b"] = [r[1] for r in res]
    df_out.to_csv(OUT_CKPT, index=False, encoding="utf-8-sig", compression="gzip")

    print("\n=== ALL_3_MODELS_100PCT_DONE ===", flush=True)
    print("Distribución voto_ensamble_7b9b:", df_out["voto_ensamble_7b9b"].value_counts().to_dict(), flush=True)
    print("Concordancia 7B-9B (%):", (df_out["concordancia_7b9b"].value_counts(normalize=True) * 100).round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
