#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Punto 4A (Fase 2 - Colab A100): Etiquetado de referencia con el Ensamble Maestro 7B-9B
(Qwen2.5-7B-Instruct + Meta-Llama-3.1-8B-Instruct + Gemma-2-9B-It) sobre las 4,000
reseñas de evaluación fuera de dominio (OOD) con el protocolo exacto del proyecto.
"""

import gc
import os
import time
import warnings
from collections import Counter

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_ENTRADA = "/content/muestra_ood_4000_para_colab.csv"
RUTA_SALIDA = "/content/muestra_ood_4000_ensamble_7b9b.csv"

CLASES = ["Positivo", "Neutral", "Negativo"]
INSTRUCCION = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Classify the review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)

MODELOS = [
    ("Qwen/Qwen2.5-7B-Instruct", "qwen_7b", 128),
    ("unsloth/Meta-Llama-3.1-8B-Instruct", "llama_8b", 128),
    ("unsloth/gemma-2-9b-it", "gemma_9b", 96),
]


def obtener_token_ids(tokenizer):
    id_map = {}
    for c in CLASES:
        t_sp = tokenizer.encode(" " + c, add_special_tokens=False)[0]
        t_no = tokenizer.encode(c, add_special_tokens=False)[0]
        id_map[c] = (t_sp, t_no)
    return id_map


def inferir_modelo(df, model_id, prefix_col, batch_size):
    col_et = f"{prefix_col}_etiqueta"
    if col_et in df.columns and df[col_et].notna().all() and (df[col_et] != "Pendiente").all():
        print(f"✓ {prefix_col} ya calculado. Saltando.")
        return df

    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    print(f"\n=======================================================")
    print(f">>> Cargando {model_id} en BF16 + SDPA (Batch={batch_size})...")
    print(f"=======================================================")

    hf_token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    attn_impl = "eager" if "gemma" in model_id.lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        device_map="cuda",
        token=hf_token,
    )
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    model.eval()
    print(f"✓ Cargado en {time.perf_counter() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    id_map = obtener_token_ids(tokenizer)
    textos = df["text"].fillna("").astype(str).tolist()
    predicciones, prob_pos, prob_neu, prob_neg = [], [], [], []

    t_inf = time.perf_counter()
    n_lotes = (len(textos) + batch_size - 1) // batch_size
    for b_num, i in enumerate(range(0, len(textos), batch_size), start=1):
        lote_textos = textos[i : i + batch_size]
        lote_prompts = []
        for t in lote_textos:
            t_limpio = t[:450].strip()
            if "gemma" in model_id.lower():
                msg = [{"role": "user", "content": f"{INSTRUCCION}\n\nReview: {t_limpio}\nSentiment:"}]
            else:
                msg = [
                    {"role": "system", "content": INSTRUCCION},
                    {"role": "user", "content": f"Review: {t_limpio}\nSentiment:"},
                ]
            lote_prompts.append(tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

        inputs = tokenizer(lote_prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if outputs.scores:
            first_step = outputs.scores[0]
            for b_idx in range(len(lote_textos)):
                lp = max(first_step[b_idx, id_map["Positivo"][0]].item(), first_step[b_idx, id_map["Positivo"][1]].item())
                lu = max(first_step[b_idx, id_map["Neutral"][0]].item(), first_step[b_idx, id_map["Neutral"][1]].item())
                ln = max(first_step[b_idx, id_map["Negativo"][0]].item(), first_step[b_idx, id_map["Negativo"][1]].item())
                probs = F.softmax(torch.tensor([lp, lu, ln]), dim=-1).tolist()
                prob_pos.append(round(probs[0], 6))
                prob_neu.append(round(probs[1], 6))
                prob_neg.append(round(probs[2], 6))

        for out in outputs.sequences:
            gen = tokenizer.decode(out[input_len:], skip_special_tokens=True).strip().capitalize()
            if "Posit" in gen:
                predicciones.append("Positivo")
            elif "Negat" in gen:
                predicciones.append("Negativo")
            else:
                predicciones.append("Neutral")

        if b_num % 8 == 0 or b_num == n_lotes:
            elapsed = time.perf_counter() - t_inf
            print(f"  [{prefix_col}] Lote {b_num}/{n_lotes} ({len(predicciones)}/4000) - {elapsed:.1f}s")

    df[col_et] = predicciones
    df[f"{prefix_col}_prob_positivo"] = prob_pos
    df[f"{prefix_col}_prob_neutral"] = prob_neu
    df[f"{prefix_col}_prob_negativo"] = prob_neg
    df.to_csv(RUTA_SALIDA, index=False, encoding="utf-8-sig")
    print(f"✓ {prefix_col} completado en {time.perf_counter() - t_inf:.1f}s:")
    print(df[col_et].value_counts().to_dict())

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return df


def resolver_ensamble(fila):
    votos = [fila["qwen_7b_etiqueta"], fila["llama_8b_etiqueta"], fila["gemma_9b_etiqueta"]]
    mas_comun = Counter(votos).most_common()
    if mas_comun[0][1] >= 2:
        acuerdo = "3/3" if mas_comun[0][1] == 3 else "2/3"
        return mas_comun[0][0], acuerdo
    return "Neutral", "empate_3vias"


def main():
    assert torch.cuda.is_available(), "No se detectó GPU CUDA."
    print(f"GPU activa: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    if os.path.exists(RUTA_SALIDA):
        df = pd.read_csv(RUTA_SALIDA)
        print(f"Reanudando desde {RUTA_SALIDA} ({len(df)} filas)")
    else:
        df = pd.read_csv(RUTA_ENTRADA)
        print(f"Cargando {RUTA_ENTRADA} ({len(df)} filas)")

    t_global = time.perf_counter()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    for model_id, prefix_col, bs in MODELOS:
        bs_eff = bs if vram_gb >= 40 else (24 if "gemma" in model_id.lower() else 48)
        df = inferir_modelo(df, model_id, prefix_col, bs_eff)

    res = df.apply(resolver_ensamble, axis=1)
    df["voto_ensamble_7b9b"] = [r[0] for r in res]
    df["concordancia_7b9b"] = [r[1] for r in res]

    # Guardar solo columnas ligeras sin repetir texto innecesariamente pesado (conservando ood_id)
    cols_keep = [
        "ood_id", "familia_corta", "categoria_tesis",
        "qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta",
        "voto_ensamble_7b9b", "concordancia_7b9b",
        "qwen_7b_prob_positivo", "qwen_7b_prob_neutral", "qwen_7b_prob_negativo",
        "llama_8b_prob_positivo", "llama_8b_prob_neutral", "llama_8b_prob_negativo",
        "gemma_9b_prob_positivo", "gemma_9b_prob_neutral", "gemma_9b_prob_negativo",
    ]
    df[cols_keep].to_csv(RUTA_SALIDA, index=False, encoding="utf-8-sig")

    print("\n=== CONSOLIDACIÓN ENSAMBLE MAESTRO 7B-9B SOBRE 4,000 RESEÑAS OOD ===")
    print(df.groupby("familia_corta")["voto_ensamble_7b9b"].value_counts(normalize=True).unstack().round(4) * 100)
    print("\nConcordancia 3/3 por familia:")
    print(df.groupby("familia_corta")["concordancia_7b9b"].value_counts(normalize=True).unstack().round(4) * 100)
    print(f"\n✓ COMPLETADO TODO EN {time.perf_counter() - t_global:.1f}s -> {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
