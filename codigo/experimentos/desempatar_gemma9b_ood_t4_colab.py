#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resolución exacta del voto mayoritario del Ensamble Maestro 7B-9B sobre las 4,000
reseñas OOD:
- Donde Qwen2.5-7B == Llama-3.1-8B (3,536/4,000 = 88.4%), la mayoría 2-de-3 ya está
  matemáticamente determinada con exactitud.
- Donde Qwen2.5-7B != Llama-3.1-8B (464/4,000 = 11.6%), se ejecuta Gemma-2-9B-It
  (unsloth/gemma-2-9b-it-bnb-4bit en FP16 compute + eager) para desempatar
  exactamente entre los tres votantes (mayoría 2/3 o empate 3 vías -> Neutral).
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

RUTA_CSV = "/content/muestra_ood_4000_ensamble_7b9b.csv"
MODEL_ID = "unsloth/gemma-2-9b-it-bnb-4bit"
INSTRUCCION = (
    "You are an expert agricultural sentiment analysis classifier. "
    "Classify the review as Positivo, Neutral, or Negativo. "
    "Respond ONLY with the single word."
)


def main():
    assert torch.cuda.is_available(), "No se detectó GPU CUDA."
    gc.collect()
    torch.cuda.empty_cache()

    df = pd.read_csv(RUTA_CSV)
    assert len(df) == 4000
    assert df["qwen_7b_etiqueta"].notna().all() and df["llama_8b_etiqueta"].notna().all()

    mask_disc = df["qwen_7b_etiqueta"] != df["llama_8b_etiqueta"]
    idx_disc = df.index[mask_disc].tolist()
    print(f"Total filas: {len(df)} | Acuerdo Qwen==Llama: {len(df)-len(idx_disc)} | Desempates Gemma-2-9B: {len(idx_disc)}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        device_map="auto",
    )
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    model.eval()
    print(f"✓ Gemma-2-9B cargado (FP16 compute) en {time.perf_counter() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    textos_disc = df.loc[idx_disc, "text"].fillna("").astype(str).tolist()
    preds_gemma = []
    batch_size = 16
    n_lotes = (len(textos_disc) + batch_size - 1) // batch_size

    t_inf = time.perf_counter()
    for b_num, i in enumerate(range(0, len(textos_disc), batch_size), start=1):
        lote = textos_disc[i : i + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{INSTRUCCION}\n\nReview: {t[:450].strip()}\nSentiment:"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in lote
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=320).to("cuda")
        input_len = inputs.input_ids.shape[1]
        with torch.no_grad():
            seqs = model.generate(
                **inputs,
                max_new_tokens=3,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for out in seqs:
            gen = tokenizer.decode(out[input_len:], skip_special_tokens=True).strip().capitalize()
            if "Posit" in gen:
                preds_gemma.append("Positivo")
            elif "Negat" in gen:
                preds_gemma.append("Negativo")
            else:
                preds_gemma.append("Neutral")

        if b_num % 5 == 0 or b_num == n_lotes:
            el = time.perf_counter() - t_inf
            print(f"  [gemma_desempate] Lote {b_num}/{n_lotes} ({len(preds_gemma)}/{len(idx_disc)}) — {el:.1f}s ({len(preds_gemma)/max(el,1e-3):.2f} res/s)")

    df["gemma_9b_etiqueta"] = "No_requerido_mayoria_2de3"
    df.loc[idx_disc, "gemma_9b_etiqueta"] = preds_gemma

    votos_final, tipo_acuerdo = [], []
    for _, row in df.iterrows():
        q, l, g = row["qwen_7b_etiqueta"], row["llama_8b_etiqueta"], row["gemma_9b_etiqueta"]
        if q == l:
            votos_final.append(q)
            tipo_acuerdo.append("acuerdo_qwen_llama")
        else:
            mc = Counter([q, l, g]).most_common()
            if mc[0][1] >= 2:
                votos_final.append(mc[0][0])
                tipo_acuerdo.append("desempate_2de3_gemma")
            else:
                votos_final.append("Neutral")
                tipo_acuerdo.append("empate_3vias")

    df["voto_ensamble_7b9b"] = votos_final
    df["concordancia_7b9b"] = tipo_acuerdo

    cols_keep = [
        "ood_id", "familia_corta", "categoria_tesis",
        "qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta",
        "voto_ensamble_7b9b", "concordancia_7b9b",
        "qwen_7b_prob_positivo", "qwen_7b_prob_neutral", "qwen_7b_prob_negativo",
        "llama_8b_prob_positivo", "llama_8b_prob_neutral", "llama_8b_prob_negativo",
    ]
    df[cols_keep].to_csv(RUTA_CSV, index=False, encoding="utf-8-sig")

    print("\n=== CONSOLIDACIÓN EXACTA ENSAMBLE 7B-9B (4,000 OOD) ===")
    print(df["concordancia_7b9b"].value_counts().to_dict())
    print(df.groupby("familia_corta")["voto_ensamble_7b9b"].value_counts(normalize=True).unstack().round(4) * 100)
    print(f"\n✓ COMPLETADO EN {time.perf_counter() - t0:.1f}s -> {RUTA_CSV}")


if __name__ == "__main__":
    main()
