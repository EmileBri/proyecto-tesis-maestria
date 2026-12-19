#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Completa el tercer votante del Ensamble Maestro 7B-9B (Gemma-2-9B-It) sobre las
4,000 reseñas OOD (donde Qwen2.5-7B y Llama-3.1-8B ya están calculados en BF16/A100)
usando cuantización NF4 de 4 bits (unsloth/gemma-2-9b-it-bnb-4bit) optimizada
para GPU T4 (16 GB VRAM) y consolidando el voto mayoritario 3/3, 2/3 y empates.
"""

import gc
import subprocess
import sys
import time
import warnings
from collections import Counter

try:
    import bitsandbytes  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"])

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_CSV = "/content/muestra_ood_4000_ensamble_7b9b.csv"
MODEL_ID = "unsloth/gemma-2-9b-it-bnb-4bit"
CLASES = ["Positivo", "Neutral", "Negativo"]
INSTRUCCION = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Classify the review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)


def obtener_token_ids(tokenizer):
    id_map = {}
    for c in CLASES:
        t_sp = tokenizer.encode(" " + c, add_special_tokens=False)[0]
        t_no = tokenizer.encode(c, add_special_tokens=False)[0]
        id_map[c] = (t_sp, t_no)
    return id_map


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

    df = pd.read_csv(RUTA_CSV)
    assert len(df) == 4000
    assert df["qwen_7b_etiqueta"].notna().all() and df["llama_8b_etiqueta"].notna().all()

    t0 = time.perf_counter()
    print(f">>> Cargando {MODEL_ID} (NF4 4-bit + eager attention)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        attn_implementation="eager",
        device_map="auto",
    )
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    model.eval()
    print(f"✓ Modelo cargado en {time.perf_counter() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    id_map = obtener_token_ids(tokenizer)
    textos = df["text"].fillna("").astype(str).tolist()
    batch_size = 32
    predicciones, prob_pos, prob_neu, prob_neg = [], [], [], []

    t_inf = time.perf_counter()
    n_lotes = (len(textos) + batch_size - 1) // batch_size
    for b_num, i in enumerate(range(0, len(textos), batch_size), start=1):
        lote_textos = textos[i : i + batch_size]
        lote_prompts = []
        for t in lote_textos:
            msg = [{"role": "user", "content": f"{INSTRUCCION}\n\nReview: {t[:450].strip()}\nSentiment:"}]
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
                probs = F.softmax(torch.tensor([lp, lu, ln], dtype=torch.float32), dim=-1).tolist()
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

        if b_num % 15 == 0 or b_num == n_lotes:
            elapsed = time.perf_counter() - t_inf
            rate = len(predicciones) / max(elapsed, 1e-3)
            print(f"  [gemma_9b] Lote {b_num}/{n_lotes} ({len(predicciones)}/4000) - {elapsed:.1f}s ({rate:.1f} res/s)")

    df["gemma_9b_etiqueta"] = predicciones
    df["gemma_9b_prob_positivo"] = prob_pos
    df["gemma_9b_prob_neutral"] = prob_neu
    df["gemma_9b_prob_negativo"] = prob_neg

    res = df.apply(resolver_ensamble, axis=1)
    df["voto_ensamble_7b9b"] = [r[0] for r in res]
    df["concordancia_7b9b"] = [r[1] for r in res]

    cols_keep = [
        "ood_id", "familia_corta", "categoria_tesis",
        "qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta",
        "voto_ensamble_7b9b", "concordancia_7b9b",
        "qwen_7b_prob_positivo", "qwen_7b_prob_neutral", "qwen_7b_prob_negativo",
        "llama_8b_prob_positivo", "llama_8b_prob_neutral", "llama_8b_prob_negativo",
        "gemma_9b_prob_positivo", "gemma_9b_prob_neutral", "gemma_9b_prob_negativo",
    ]
    df[cols_keep].to_csv(RUTA_CSV, index=False, encoding="utf-8-sig")

    print("\n=== DISTRIBUCIÓN GEMMA-2-9B ===")
    print(df["gemma_9b_etiqueta"].value_counts().to_dict())
    print("\n=== CONSOLIDACIÓN ENSAMBLE MAESTRO 7B-9B (4,000 OOD) ===")
    print(df.groupby("familia_corta")["concordancia_7b9b"].value_counts(normalize=True).unstack().round(4) * 100)
    print(f"\n✓ COMPLETADO EN {time.perf_counter() - t0:.1f}s -> {RUTA_CSV}")


if __name__ == "__main__":
    main()
