#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Punto 4A (Fase 1 - Local): Muestreo canónico OOD (4 familias agrícolas x 1,000 reseñas = 4,000)
e inferencia local con los tres motores v5.0 (Fourier FNet 1D, MiniLM-L12, TF-IDF + LinearSVC)
más la línea base v4.0 para trazabilidad exacta con la prueba exploratoria del 12 de noviembre.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "codigo" / "demo_sentimientos_agricolas"))
from motor_v5 import MotorSentimientosV5

OUT_DIR = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "03_EVALUACION_OOD_4FAMILIAS"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FAMILIAS = [
    ("1. Semillas de Césped (In-Domain)", "Semillas de Césped", "Seeds - Grasses", "In-Domain"),
    ("2. Fertilizantes y Nutrientes (OOD)", "Fertilizantes y Nutrientes", "Fertilizers & Plant Food", "OOD"),
    ("3. Tierras, Compost y Sustratos (OOD)", "Tierras, Compost y Sustratos", "Garden Soil", "OOD"),
    ("4. Control de Plagas y Repelentes (OOD)", "Control de Plagas y Repelentes", "Pest Control - Repellents", "OOD"),
]


def mapear_estrellas(rating):
    r = float(rating)
    if r <= 2.0:
        return "Negativo"
    if r == 3.0:
        return "Neutral"
    return "Positivo"


def main():
    t0 = time.perf_counter()
    print("=== PUNTO 4A (FASE 1): MUESTREO OOD 4,000 RESEÑAS + INFERENCIA LOCAL 3 MOTORES V5.0 ===")

    ruta_dataset = RAIZ / "datos" / "procesados" / "dataset_tesis.csv"
    df = pd.read_csv(ruta_dataset, usecols=["categoria_tesis", "rating", "text"])
    df = df.dropna(subset=["text", "rating", "categoria_tesis"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 10]

    partes = []
    conteos_corpus = {}
    for nombre_largo, nombre_corto, cat_str, dominio in FAMILIAS:
        sub = df[df["categoria_tesis"] == cat_str]
        n_disp = len(sub)
        conteos_corpus[cat_str] = int(n_disp)
        muestra = sub.sample(n=1000, random_state=42).copy()
        muestra["familia_larga"] = nombre_largo
        muestra["familia_corta"] = nombre_corto
        muestra["tipo_dominio"] = dominio
        muestra["total_en_corpus"] = n_disp
        muestra["polaridad_proxy"] = muestra["rating"].apply(mapear_estrellas)
        partes.append(muestra)
        print(f"  ✓ {nombre_largo:44s} | Corpus: {n_disp:>7,} | Muestra: 1,000")

    df_ood = pd.concat(partes, ignore_index=True)
    df_ood.insert(0, "ood_id", np.arange(len(df_ood), dtype=int))
    assert len(df_ood) == 4000

    # Guardar archivo liviano para Colab (etiquetado con Ensamble Maestro 7B-9B)
    ruta_colab = OUT_DIR / "muestra_ood_4000_para_colab.csv"
    df_ood[["ood_id", "familia_corta", "categoria_tesis", "text"]].to_csv(
        ruta_colab, index=False, encoding="utf-8-sig"
    )
    print(f"  ✓ Archivo liviano para Colab guardado: {ruta_colab.name} ({ruta_colab.stat().st_size / 1e6:.2f} MB)")

    # Inferencia local con v5.0 (Fourier 1D, MiniLM-L12, LinearSVC) + v4.0 histórico
    textos = df_ood["text"].tolist()
    motor = MotorSentimientosV5()
    assert motor.es_v5

    tiempos = {}
    motores_v5 = [
        ("h2_fourier_kc64", "pred_fourier_1d", "conf_fourier_1d", "Fourier FNet 1D (Kc=64, p=0.15)"),
        ("minilm_l12", "pred_minilm_l12", "conf_minilm_l12", "MiniLM-L12 (p=0.25)"),
        ("tfidf_linearsvc", "pred_linearsvc", "conf_linearsvc", "TF-IDF + LinearSVC (10k, C=0.1)"),
    ]

    for clave, col_pred, col_conf, nombre in motores_v5:
        # Precargar antes de cronometrar inferencia pura
        motor._cargar(clave)
        ti = time.perf_counter()
        res = motor.predecir(textos, clave=clave)
        dt = time.perf_counter() - ti
        df_ood[col_pred] = [r["prediccion"] for r in res]
        df_ood[col_conf] = [round(r["confianza"], 4) for r in res]
        ms_por_res = (dt / len(textos)) * 1000.0
        tiempos[clave] = {
            "nombre": nombre,
            "tiempo_total_seg_4000": round(dt, 3),
            "ms_por_resena_lote64_cpu": round(ms_por_res, 3),
            "resenas_por_seg_cpu": round(len(textos) / dt, 1),
        }
        print(f"  ✓ {nombre:34s} | 4,000 reseñas en {dt:.2f}s ({ms_por_res:.2f} ms/res en lote 64 CPU)")

    # También correr v4.0 histórico para verificar trazabilidad exacta con la tabla del 12 nov
    art_v4 = joblib.load(RAIZ / "codigo" / "demo_sentimientos_agricolas" / "modelo" / "tfidf_regresion_logistica.joblib")
    ti = time.perf_counter()
    df_ood["pred_tfidf_rl_v4"] = art_v4["modelo"].predict(textos)
    dt_v4 = time.perf_counter() - ti
    tiempos["tfidf_rl_v4"] = {
        "nombre": "TF-IDF + RL (v4.0 histórico)",
        "tiempo_total_seg_4000": round(dt_v4, 3),
        "ms_por_resena_lote64_cpu": round((dt_v4 / len(textos)) * 1000.0, 3),
        "resenas_por_seg_cpu": round(len(textos) / dt_v4, 1),
    }

    ruta_local = OUT_DIR / "muestra_ood_4000_local.csv"
    df_ood.to_csv(ruta_local, index=False, encoding="utf-8-sig")

    with open(OUT_DIR / "metadatos_ood_local.json", "w", encoding="utf-8") as f:
        json.dump(
            {"conteos_corpus": conteos_corpus, "tiempos_inferencia_local": tiempos, "tiempo_total_seg": round(time.perf_counter() - t0, 2)},
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Resumen rápido vs estrellas y acuerdo Fourier vs MiniLM
    print("\n=== VERIFICACIÓN RÁPIDA LOCAL (ACUERDO CON ESTRELLAS Y FOURIER vs MINILM) ===")
    for _, nombre_corto, _, _ in FAMILIAS:
        sub = df_ood[df_ood["familia_corta"] == nombre_corto]
        a_f = (sub["pred_fourier_1d"] == sub["polaridad_proxy"]).mean() * 100
        a_m = (sub["pred_minilm_l12"] == sub["polaridad_proxy"]).mean() * 100
        a_s = (sub["pred_linearsvc"] == sub["polaridad_proxy"]).mean() * 100
        a_v4 = (sub["pred_tfidf_rl_v4"] == sub["polaridad_proxy"]).mean() * 100
        agree_fm = (sub["pred_fourier_1d"] == sub["pred_minilm_l12"]).mean() * 100
        print(f"  {nombre_corto:32s} | Estrellas -> F1D:{a_f:5.2f}% | ML12:{a_m:5.2f}% | SVC:{a_s:5.2f}% | v4:{a_v4:5.2f}% || F1D==ML12: {agree_fm:5.2f}%")

    print(f"\n✓ Fase 1 OOD local completada en {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
