#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suite visual comparativa completa: Metodología Previa (Pasto v1) vs. Mejorada (Pasto v2a y v2b).

Genera 10 figuras de 300 DPI cubriendo todo el flujo metodológico de punta a punta:
  1. Preprocesamiento y enriquecimiento con metadatos Amazon
  2. Gate humano A/B del Ensamble Maestro 7B-9B en Oro 927
  3. Pseudoetiquetado masivo (52,683 reseñas): consenso 3/3 y corrección de Neutral
  4. Partición estratificada, balanceo dinámico 1:1:1 y eficiencia de entrenamiento en GPU
  5. Validación interna 10-CV, Tukey HSD (alpha=0.05) y brecha de sobreajuste
  6. Evaluación externa en Oro Oficial (n=927): F1-Macro, Exactitud y Kappa
  7. Evaluación externa en Oro Balanceado (n=492, IC 95%) y F1 por clase en Oro 927
  8. Matrices de confusión y desempeño por estratos humanos/HTML/ultracortas en Oro 927
  9. Clasificación selectiva (curvas Exactitud y F1-Macro vs. cobertura 100%..50%)
 10. Transferencia fuera de dominio (OOD 4,000) y tablero integral de mejoras

Guarda cada figura en:
  - resultados/pasto_v2/figuras_comparativa_completa_300dpi/
y crea la guía breve `00_guia_graficas_v1_vs_v2.md`.
"""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]
DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_OUT_RES = DIR_RES / "figuras_comparativa_completa_300dpi"
DIR_OUT_REU = DIR_OUT_RES
for d in (DIR_OUT_RES, DIR_OUT_REU):
    d.mkdir(parents=True, exist_ok=True)

CLASES = ["Negativo", "Neutral", "Positivo"]
C_V1 = "#64748B"
C_V2SIN = "#38BDF8"
C_V2A = "#1D4ED8"
C_V2B = "#059669"
C_HUM = "#D97706"
C_RED = "#DC2626"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.titlesize": 10.8,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
})


def guardar_fig(fig, nombre_png: str):
    for carpeta in (DIR_OUT_REU, DIR_OUT_RES):
        fig.savefig(carpeta / nombre_png, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def calc_metricas(yt, yp):
    f1m = f1_score(yt, yp, average="macro", labels=CLASES, zero_division=0) * 100.0
    acc = accuracy_score(yt, yp) * 100.0
    kap = cohen_kappa_score(yt, yp, labels=CLASES) * 100.0
    return f1m, acc, kap


def curva_selectiva(yt, yp, confs, coberturas=(100, 90, 80, 70, 60, 50)):
    yt = np.asarray(yt)
    yp = np.asarray(yp)
    confs = np.asarray(confs, dtype=float)
    ord_idx = np.argsort(-confs, kind="mergesort")
    accs, f1s = [], []
    for cov in coberturas:
        k = int(round(len(yt) * (cov / 100.0)))
        sub = ord_idx[:k]
        accs.append(accuracy_score(yt[sub], yp[sub]) * 100.0)
        f1s.append(f1_score(yt[sub], yp[sub], average="macro", labels=CLASES, zero_division=0) * 100.0)
    return np.array(accs), np.array(f1s)


def cargar_insumos():
    d = {}
    d["aud_limp"] = pd.read_csv(DIR_RES / "01_auditoria_limpieza_pasto_v2.csv")
    d["meta"] = pd.read_csv(DIR_DAT / "meta_productos_pasto.csv")
    d["oro_ctx"] = pd.read_csv(DIR_DAT / "oro_927_con_contexto.csv")
    d["piloto"] = pd.read_csv(DIR_DAT / "piloto_ab_oro927_pasto_v2.csv")
    d["part_v2"] = pd.read_csv(DIR_DAT / "particion_pasto_v2.csv")
    d["pseudo_v2"] = pd.read_csv(DIR_DAT / "pasto_v2_pseudoetiquetas_52k.csv.gz", usecols=["idx", "voto_ensamble_7b9b", "concordancia_7b9b"])
    d["corpus_52k"] = pd.read_csv(DIR_DAT / "corpus_limpio_pasto_v2_52k.csv", usecols=["idx", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b"])
    d["v1_all"] = pd.read_csv(RAIZ / "datos" / "etiquetados" / "linea_base_estudiantes_7b_9b.csv", usecols=["idx", "voto_ensamble_alumnos", "concordancia_alumnos"])
    d["gate_ab"] = pd.read_csv(DIR_RES / "02_gate_oro927_492_comparativa_ab.csv")
    d["gate_mc"] = pd.read_csv(DIR_RES / "02_gate_oro927_mcnemar.csv")
    d["aud_52k"] = pd.read_csv(DIR_RES / "03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv")
    with open(DIR_RES / "03_metadatos_particion_pasto_v2.json", encoding="utf-8") as f:
        d["meta_part"] = json.load(f)
    d["clas_pred927"] = pd.read_csv(DIR_RES / "04_clasicos_predicciones_oro927.csv")
    d["neu_res"] = pd.read_csv(DIR_RES / "05_neurales_resumen_v2a_v2b.csv")
    d["neu_pred927"] = pd.read_csv(DIR_RES / "05_neurales_predicciones_oro927.csv")
    d["maestra"] = pd.read_csv(DIR_RES / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv")
    d["mcnemar"] = pd.read_csv(DIR_RES / "06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv")
    d["tukey"] = pd.read_csv(DIR_RES / "06_tukey_hsd_005_pasto_v2.csv")
    d["ood"] = pd.read_csv(DIR_RES / "06_ood_4000_v1_vs_v2a_vs_v2b.csv")
    d["v1_pred927"] = pd.read_csv(RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "02_ANALISIS_ERRORES_ORO927" / "predicciones_completas_oro927.csv")
    d["v1_res927"] = pd.read_csv(RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "02_ANALISIS_ERRORES_ORO927" / "resumen_global_oro927_y_492.csv")
    d["v1_cls927"] = pd.read_csv(RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "02_ANALISIS_ERRORES_ORO927" / "metricas_por_clase_oro927.csv")
    d["v1_ss"] = pd.read_csv(RAIZ / "resultados" / "sweetspot_hiperparametros" / "resumen_sweetspot_optimos.csv")
    d["v1_esp"] = pd.read_csv(RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv")
    d["v1_ic"] = pd.read_csv(RAIZ / "resultados" / "analisis_estadistico_notebooks" / "nb2_ic95_bootstrap_oro927_492.csv")
    return d


def fig01_preprocesamiento(d):
    aud = d["aud_limp"]
    meta = d["meta"]
    oro = d["oro_ctx"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4))

    pasos_lbl = [
        "Corpus v1\n(sin Oro)",
        "Sin vacíos\n(-86)",
        "Sin duplicados\n(-563)",
        "Sin emojis\n(-88)",
        "Sin ultracortos\n(-3,761)",
        "Corpus v2\nlimpio final",
    ]
    vals = [int(x) for x in aud["registros_restantes"].tolist()]
    colores = [C_V1, "#60A5FA", "#3B82F6", "#2563EB", C_V2A, C_V2B]
    x = np.arange(len(pasos_lbl))
    bars = ax1.bar(x, vals, color=colores, width=0.62, edgecolor="#1E293B", linewidth=0.5)
    for b, v in zip(bars, vals):
        pct = v / vals[0] * 100.0
        ax1.text(b.get_x() + b.get_width() / 2, v + 550, f"{v:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pasos_lbl, fontsize=8.4, fontweight="bold")
    ax1.set_ylim(46000, 61500)
    ax1.set_ylabel("Reseñas retenidas")
    ax1.set_title("A) Embudo de saneado y filtrado de ruido (57,181 a 52,683)", fontweight="bold", pad=10)
    html_pool = int(aud["html_saneado_pool"].iloc[0])
    html_oro = int(oro["tuvo_html"].sum())
    uc_oro = int(oro["es_ultracorto"].sum())
    ax1.text(
        0.98, 0.96,
        f"Saneado HTML en corpus: {html_pool:,} ({html_pool/vals[0]*100:.2f}%)\n"
        f"Eliminados totales: {vals[0]-vals[-1]:,} ({(vals[0]-vals[-1])/vals[0]*100:.2f}%)\n"
        f"Oro 927 intacto: {len(oro)}/927 ({html_oro} HTML saneado, {uc_oro} ultracortas preservadas)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    n_prod = len(meta)
    cobertura_v2 = [
        100.0,
        ((meta["tiene_features"].astype(bool)) | (meta["tiene_description"].astype(bool))).mean() * 100.0,
        meta["tiene_features"].astype(bool).mean() * 100.0,
        meta["tiene_description"].astype(bool).mean() * 100.0,
    ]
    cobertura_v1 = [0.0, 0.0, 0.0, 0.0]
    cats = [
        f"Match producto\n({n_prod:,}/{n_prod:,})",
        "Descripción real\no viñetas",
        "Viñetas técnicas\n(features)",
        "Descripción larga\n(texto)",
    ]
    y = np.arange(len(cats))
    h = 0.34
    b1 = ax2.barh(y + h / 2, cobertura_v1, h, label="v1 (sin contexto de catálogo)", color=C_V1)
    b2 = ax2.barh(y - h / 2, cobertura_v2, h, label="v2 (metadatos Amazon integrados)", color=C_V2B)
    for bar, v in zip(b2, cobertura_v2):
        ax2.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#065F46")
    for bar in b1:
        ax2.text(1.5, bar.get_y() + bar.get_height() / 2, "0.0% (a ciegas)", va="center", ha="left", fontsize=8.0, color="#475569")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Cobertura sobre productos únicos de Pasto (%)")
    ax2.set_title("B) Enriquecimiento contextual para el Ensamble Maestro 7B-9B", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.suptitle("Etapa 1 — Preprocesamiento, control de ruido y contexto de producto (Pasto v1 vs. v2)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig01_preprocesamiento_y_metadatos_v1_vs_v2.png")


def fig02_gate_oro927(d):
    g = d["gate_ab"]
    mc = d["gate_mc"]
    pil = d["piloto"].copy()
    pil["hum"] = pil["voto_humano_final"].astype(str).str.strip().str.capitalize()

    g927 = g[g["subconjunto"] == "Oro_Oficial_927"].set_index("configuracion")
    cfgs = ["v1_original_sin_ctx", "v2_limpio_sin_ctx", "v2_limpio_con_ctx"]
    lbls = ["v1 Original\n(sin ctx)", "v2 Limpio\n(sin ctx)", "v2 Limpio\n(CON ctx)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.5))
    x = np.arange(3)
    w = 0.20
    metricas = [
        ("Exactitud (%)", [g927.loc[c, "exactitud_pct"] for c in cfgs], C_V2A),
        ("F1-Macro (%)", [g927.loc[c, "f1_macro_pct"] for c in cfgs], C_V2B),
        ("Kappa × 100", [g927.loc[c, "kappa"] * 100.0 for c in cfgs], "#7C3AED"),
        ("Unanimidad 3/3 (%)", [g927.loc[c, "unanimidad_3de3_pct"] for c in cfgs], C_HUM),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    vals_all = []
    for off, (nom, vals, col) in zip(offsets, metricas):
        bars = ax1.bar(x + off, vals, w, label=nom, color=col)
        ax1.bar_label(bars, fmt="%.1f", fontsize=7.6, padding=2)
        vals_all.extend(vals)
    pv = float(mc[(mc["subconjunto"] == "Oro_Oficial_927") & (mc["comparacion"] == "v2_con_ctx vs v1_original")]["mcnemar_p"].iloc[0])
    neto = int(mc[(mc["subconjunto"] == "Oro_Oficial_927") & (mc["comparacion"] == "v2_con_ctx vs v1_original")]["saldo_neto"].iloc[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=9, fontweight="bold")
    ax1.set_ylim(max(0, min(vals_all) - 7), min(95, max(vals_all) + 9))
    ax1.set_ylabel("Porcentaje / Escala 0–100")
    ax1.set_title(f"A) Gate del Ensamble 7B-9B frente a humanos (Oro 927)\nMcNemar v2 CON ctx vs. v1: p = {pv:.4f} (+{neto} aciertos netos)", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.2)

    # Panel B: ganancias desagregadas por subconjunto y por LLM individual
    html_m = pil["tuvo_html"].astype(bool).values
    cons_m = pil["acuerdo_humano"].values >= 0.99
    sub_items = [
        ("HTML saneado (n=103)\nv2 sin ctx vs v1",
         f1_score(pil.loc[html_m, "hum"], pil.loc[html_m, "v1_voto_ensamble_7b9b"], average="macro", labels=CLASES) * 100,
         f1_score(pil.loc[html_m, "hum"], pil.loc[html_m, "v2sin_voto_ensamble"], average="macro", labels=CLASES) * 100),
        ("Consenso humano 3-0 (n=386)\nv2 CON ctx vs v1",
         f1_score(pil.loc[cons_m, "hum"], pil.loc[cons_m, "v1_voto_ensamble_7b9b"], average="macro", labels=CLASES) * 100,
         f1_score(pil.loc[cons_m, "hum"], pil.loc[cons_m, "v2con_voto_ensamble"], average="macro", labels=CLASES) * 100),
        ("Qwen2.5-7B (Acc 927)\nv2 CON ctx vs v1",
         accuracy_score(pil["hum"], pil["v1_qwen_7b"]) * 100,
         accuracy_score(pil["hum"], pil["v2con_qwen_7b"]) * 100),
        ("Llama-3.1-8B (Acc 927)\nv2 CON ctx vs v1",
         accuracy_score(pil["hum"], pil["v1_llama_8b"]) * 100,
         accuracy_score(pil["hum"], pil["v2con_llama_8b"]) * 100),
        ("Gemma-2-9B (Acc 927)\nv2 CON ctx vs v1",
         accuracy_score(pil["hum"], pil["v1_gemma_9b"]) * 100,
         accuracy_score(pil["hum"], pil["v2con_gemma_9b"]) * 100),
    ]
    y2 = np.arange(len(sub_items))
    h2 = 0.34
    v1_s = [it[1] for it in sub_items]
    v2_s = [it[2] for it in sub_items]
    ax2.barh(y2 + h2 / 2, v1_s, h2, label="v1 (original sin ctx)", color=C_V1)
    ax2.barh(y2 - h2 / 2, v2_s, h2, label="v2 (limpio / CON ctx)", color=C_V2B)
    for i, (a, b) in enumerate(zip(v1_s, v2_s)):
        ax2.text(a + 0.35, i + h2 / 2, f"{a:.1f}%", va="center", fontsize=7.8, color="#334155")
        ax2.text(b + 0.35, i - h2 / 2, f"{b:.1f}% ({b-a:+.2f} pp)", va="center", fontsize=8.0, fontweight="bold", color="#065F46")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([it[0] for it in sub_items], fontsize=8.3, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(min(v1_s + v2_s) - 5.0, max(v1_s + v2_s) + 11.5)
    ax2.set_xlabel("Métrica F1-Macro o Exactitud (%)")
    ax2.set_title("B) Desglose de mejoras: efecto HTML, consenso 3-0 e individuales 7B-9B", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.3)

    fig.suptitle("Etapa 2 — Validación humana del Gate A/B sobre el Estándar de Oro (n = 927)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig02_gate_docente_oro927_v1_vs_v2.png")


def fig03_pseudoetiquetado(d):
    c52 = d["corpus_52k"]
    p52 = d["pseudo_v2"]
    pil = d["piloto"]

    # Panel A: Concordancia 7B-9B sobre 52,683 reseñas limpias (v1 vs v2)
    vc_c1 = c52["v1_concordancia_7b9b"].value_counts()
    vc_c2 = p52["concordancia_7b9b"].value_counts()
    cats_c = [("3/3", "Unanimidad 3/3"), ("2/3", "Mayoría 2/3"), ("empate_3vias", "Empate 3 vías")]
    n52 = len(p52)
    v1_c = [vc_c1.get(k, 0) / n52 * 100.0 for k, _ in cats_c]
    v2_c = [vc_c2.get(k, 0) / n52 * 100.0 for k, _ in cats_c]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.3))
    x1 = np.arange(len(cats_c))
    w = 0.35
    b1 = ax1.bar(x1 - w / 2, v1_c, w, label="v1 (sin contexto)", color=C_V1)
    b2 = ax1.bar(x1 + w / 2, v2_c, w, label="v2 (CON contexto)", color=C_V2B)
    for bar, k in zip(b1, [c[0] for c in cats_c]):
        cnt = int(vc_c1.get(k, 0))
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.2f}%\n({cnt:,})", ha="center", va="bottom", fontsize=7.8)
    for bar, k in zip(b2, [c[0] for c in cats_c]):
        cnt = int(vc_c2.get(k, 0))
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.2f}%\n({cnt:,})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in cats_c], fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(v1_c + v2_c) + 14)
    ax1.set_ylabel("Porcentaje de 52,683 reseñas (%)")
    ax1.set_title(f"A) Consenso del ensamble 7B-9B en Pasto ({n52:,})\nUnanimidad 3/3 sube +{v2_c[0]-v1_c[0]:.2f} pp al añadir contexto", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel B: Corrección del exceso de Neutral (Oro 927 Humano vs v1 vs v2, y Corpus 52k v1 vs v2)
    hum_vc = pil["voto_humano_final"].astype(str).str.strip().str.capitalize().value_counts(normalize=True) * 100
    o_v1_vc = pil["v1_voto_ensamble_7b9b"].astype(str).str.strip().str.capitalize().value_counts(normalize=True) * 100
    o_v2_vc = pil["v2con_voto_ensamble"].astype(str).str.strip().str.capitalize().value_counts(normalize=True) * 100
    aud = d["aud_52k"].set_index("clase")

    grupos = [
        ("Oro 927\nHumano", float(hum_vc.get("Positivo", 0)), float(hum_vc.get("Neutral", 0)), float(hum_vc.get("Negativo", 0))),
        ("Oro 927\nv1 Maestro", float(o_v1_vc.get("Positivo", 0)), float(o_v1_vc.get("Neutral", 0)), float(o_v1_vc.get("Negativo", 0))),
        ("Oro 927\nv2 CON ctx", float(o_v2_vc.get("Positivo", 0)), float(o_v2_vc.get("Neutral", 0)), float(o_v2_vc.get("Negativo", 0))),
        ("52.7k\nv1 Sin ctx", float(aud.loc["Positivo", "v1_pct"]), float(aud.loc["Neutral", "v1_pct"]), float(aud.loc["Negativo", "v1_pct"])),
        ("52.7k\nv2 CON ctx", float(aud.loc["Positivo", "v2_pct"]), float(aud.loc["Neutral", "v2_pct"]), float(aud.loc["Negativo", "v2_pct"])),
    ]
    x2 = np.arange(len(grupos))
    pos_v = [g[1] for g in grupos]
    neu_v = [g[2] for g in grupos]
    neg_v = [g[3] for g in grupos]
    ax2.bar(x2, pos_v, width=0.56, label="Positivo", color="#10B981")
    ax2.bar(x2, neu_v, width=0.56, bottom=pos_v, label="Neutral", color="#F59E0B")
    ax2.bar(x2, neg_v, width=0.56, bottom=np.array(pos_v) + np.array(neu_v), label="Negativo", color="#EF4444")
    for i, (po, nu, ne) in enumerate(zip(pos_v, neu_v, neg_v)):
        ax2.text(i, po / 2, f"{po:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax2.text(i, po + nu / 2, f"{nu:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
        ax2.text(i, po + nu + ne / 2, f"{ne:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    ax2.axvline(2.5, color="#475569", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in grupos], fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Distribución de clases (%)")
    ax2.set_title("B) Corrección de la sobrepredicción de Neutral (Oro 927 y 52,683)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)

    fig.suptitle("Etapa 3 — Pseudoetiquetado masivo CON contexto de producto (52,683 reseñas limpias)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig03_pseudoetiquetado_52k_consenso_y_distribucion.png")


def fig04_particion_y_eficiencia(d):
    v1_no_oro = d["v1_all"][~d["v1_all"]["idx"].isin(set(d["oro_ctx"]["idx"]))].copy()
    v1_dev, _ = train_test_split(v1_no_oro, test_size=0.20, stratify=v1_no_oro["voto_ensamble_alumnos"], random_state=42)
    # En 10-CV cada fold entrena con 9/10 de dev
    vc_v1 = (v1_dev["voto_ensamble_alumnos"].value_counts() * 0.9).round().astype(int)

    part = d["part_v2"]
    tr_v2 = part[(part["split"] == "dev") & (part["fold"] != 1)]
    vc_v2a = tr_v2["voto_ensamble_7b9b"].value_counts()
    min_c = int(d["meta_part"]["v2b_min_c_por_clase_en_fold_train"])

    regs = [
        f"v1 Previa\n(n={int(vc_v1.sum()):,}/fold)",
        f"v2a Desbal.\n(n={len(tr_v2):,}/fold)",
        f"v2b Bal. 1:1:1\n(n={min_c*3:,}/fold)",
    ]
    pos_c = [int(vc_v1.get("Positivo", 0)), int(vc_v2a.get("Positivo", 0)), min_c]
    neg_c = [int(vc_v1.get("Negativo", 0)), int(vc_v2a.get("Negativo", 0)), min_c]
    neu_c = [int(vc_v1.get("Neutral", 0)), int(vc_v2a.get("Neutral", 0)), min_c]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4))
    x = np.arange(3)
    w = 0.25
    b_p = ax1.bar(x - w, pos_c, w, label="Positivo", color="#10B981")
    b_g = ax1.bar(x, neg_c, w, label="Negativo", color="#EF4444")
    b_u = ax1.bar(x + w, neu_c, w, label="Neutral", color="#F59E0B")
    for bars in (b_p, b_g, b_u):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 300, f"{int(h):,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, max(pos_c) * 1.18)
    ax1.set_ylabel("Reseñas por pliegue de entrenamiento (9/10 dev)")
    ax1.set_title("A) Tamaño y equilibrio por clase dentro de cada fold", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    nr = d["neu_res"]
    modelos_ord = [
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12"),
        ("DistilBERT (p=0.30)", "DistilBERT"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier FNet 1D (V2)"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar 1D (V9)"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT (V6)"),
    ]
    t_a, t_b = [], []
    for mf, _ in modelos_ord:
        t_a.append(float(nr[(nr["modelo"] == mf) & (nr["regimen"] == "v2a_desbalanceada")]["tiempo_seg"].iloc[0]) / 60.0)
        t_b.append(float(nr[(nr["modelo"] == mf) & (nr["regimen"] == "v2b_balanceada")]["tiempo_seg"].iloc[0]) / 60.0)
    y2 = np.arange(len(modelos_ord))
    h2 = 0.34
    ax2.barh(y2 + h2 / 2, t_a, h2, label="v2a Desbalanceada (bs=128, 2 épocas)", color=C_V2A)
    ax2.barh(y2 - h2 / 2, t_b, h2, label="v2b Balanceada 1:1:1 (bs=64, 3 épocas)", color=C_V2B)
    for i, (ta, tb) in enumerate(zip(t_a, t_b)):
        sp = ta / tb
        ax2.text(ta + 0.3, i + h2 / 2, f"{ta:.1f} min", va="center", fontsize=7.8, color=C_V2A, fontweight="bold")
        ax2.text(tb + 0.3, i - h2 / 2, f"{tb:.1f} min ({sp:.1f}× más rápido)", va="center", fontsize=7.9, color="#065F46", fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in modelos_ord], fontsize=8.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(t_a) * 1.28)
    ax2.set_xlabel("Tiempo total 10-folds en NVIDIA L4 BF16 (minutos)")
    v6_std_a = float(nr[(nr["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (nr["regimen"] == "v2a_desbalanceada")]["v6_mag_std_media"].iloc[0])
    v6_std_b = float(nr[(nr["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (nr["regimen"] == "v2b_balanceada")]["v6_mag_std_media"].iloc[0])
    ax2.set_title(f"B) Cómputo 10-CV (total v2a={sum(t_a):.1f} vs v2b={sum(t_b):.1f} min)\nV6 aprende filtro espectral |W_c| std={v6_std_a:.4f} (v2a) y {v6_std_b:.4f} (v2b)", fontweight="bold", pad=8)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.2)

    fig.suptitle("Etapa 4 — Partición, submuestreo balanceado dinámico 1:1:1 y eficiencia en GPU", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig04_particion_balanceo_y_eficiencia_entrenamiento.png")


def fig05_validacion_tukey_sobreajuste(d):
    tk = d["tukey"]
    mae = d["maestra"]
    ss = d["v1_ss"].set_index("modelo_familia")
    esp = d["v1_esp"].set_index("variante")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.6))

    for ax, reg, tit, col in [
        (ax1, "v2a_desbalanceada", "A) Tukey HSD (α=0.05) — Pasto v2a\n", C_V2A),
        (ax2, "v2b_balanceada", "B) Tukey HSD (α=0.05) — Pasto v2b (1:1:1)\n", C_V2B),
    ]:
        sub = tk[tk["regimen"] == reg].reset_index(drop=True)
        hsd = float(sub["hsd_bloqueado_pp"].iloc[0])
        y = np.arange(len(sub))
        ax.barh(y, sub["media_val_10cv"], xerr=sub["std_val_10cv"], color=col, alpha=0.88, capsize=2.8)
        for i, r in sub.iterrows():
            ax.text(r["media_val_10cv"] + r["std_val_10cv"] + 0.25, i, f"{r['media_val_10cv']:.2f}% [{r['grupo_tukey_005']}]", va="center", fontsize=7.6, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([m.split(" (")[0] for m in sub["modelo"]], fontsize=8.2, fontweight="bold")
        ax.invert_yaxis()
        xmin = float((sub["media_val_10cv"] - sub["std_val_10cv"]).min()) - 3.5
        xmax = float((sub["media_val_10cv"] + sub["std_val_10cv"]).max()) + 7.5
        ax.set_xlim(max(55, xmin), min(95, xmax))
        ax.set_xlabel("F1-Macro Validación 10-CV (%)")
        ax.set_title(f"{tit}HSD = {hsd:.2f} pp (misma letra = empate)", fontweight="bold", pad=8)

    # Panel C: Brecha Train - Val (pp) v1 vs v2a vs v2b
    v1_brecha_map = {
        "MiniLM-L12 (p=0.25)": float(ss.loc["MiniLM-L12", "brecha_train_val"]) * 100,
        "DistilBERT (p=0.30)": float(ss.loc["DistilBERT", "brecha_train_val"]) * 100,
        "MiniLM-L6 (p=0.20)": float(ss.loc["MiniLM-L6", "brecha_train_val"]) * 100,
        "Fourier FNet 1D (V2, Kc=64, p=0.15)": float(ss.loc["H2: Fourier FNet 1D (Kc=64)", "brecha_train_val"]) * 100,
        "Wavelet Haar 1D (V9, p=0.15)": (float(esp.loc["V9_Wavelet_Haar_1D", "train_f1_macro"]) - float(esp.loc["V9_Wavelet_Haar_1D", "val_f1_macro"])) * 100,
        "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": (float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "train_f1_macro"]) - float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "val_f1_macro"])) * 100,
        "TF-IDF LinearSVC (10k, C=0.1)": float(ss.loc["LinearSVC_L2_balanced", "brecha_train_val"]) * 100,
        "TF-IDF RL (25k, C=0.5)": float(ss.loc["RL_L2_balanced", "brecha_train_val"]) * 100,
    }
    mods_c = [
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12"),
        ("DistilBERT (p=0.30)", "DistilBERT"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar V9"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT V6"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier 1D V2"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6"),
        ("TF-IDF LinearSVC (10k, C=0.1)", "LinearSVC"),
        ("TF-IDF RL (25k, C=0.5)", "Reg. Logística"),
    ]
    y3 = np.arange(len(mods_c))
    h3 = 0.25
    b_v1 = [v1_brecha_map[m] for m, _ in mods_c]
    b_v2a = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2a_desbalanceada")]["brecha_train_val_pp"].iloc[0]) for m, _ in mods_c]
    b_v2b = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2b_balanceada")]["brecha_train_val_pp"].iloc[0]) for m, _ in mods_c]
    r1 = ax3.barh(y3 + h3, b_v1, h3, label="v1 Previa", color=C_V1)
    r2 = ax3.barh(y3, b_v2a, h3, label="v2a Desbal.", color=C_V2A)
    r3 = ax3.barh(y3 - h3, b_v2b, h3, label="v2b Bal. 1:1:1", color=C_V2B)
    for bars in (r1, r2, r3):
        ax3.bar_label(bars, fmt="%.1f", fontsize=7.0, padding=2)
    ax3.set_yticks(y3)
    ax3.set_yticklabels([lbl for _, lbl in mods_c], fontsize=8.2, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(b_v1 + b_v2a + b_v2b) + 5.0)
    ax3.set_xlabel("Brecha Train − Val (pp)")
    ax3.set_title("C) Sobreajuste (Brecha Train − Val)\nv2a mantiene brechas bajas (3.7–5.6 pp)", fontweight="bold", pad=8)
    ax3.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.suptitle("Etapa 5 — Validación cruzada 10-CV: jerarquía Tukey HSD y diagnóstico de sobreajuste", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig05_validacion_10cv_sobreajuste_y_tukey.png")


def fig06_oro927(d):
    mae = d["maestra"]
    g927 = d["gate_ab"][d["gate_ab"]["subconjunto"] == "Oro_Oficial_927"].set_index("configuracion")
    res1 = d["v1_res927"][d["v1_res927"]["particion"] == "Oro_Oficial_927"].set_index("modelo")

    mods_a = [
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT V6"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar V9"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier 1D V2"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6"),
        ("DistilBERT (p=0.30)", "DistilBERT"),
        ("TF-IDF LinearSVC (10k, C=0.1)", "LinearSVC"),
        ("TF-IDF RL (25k, C=0.5)", "Reg. Logística"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8))

    y = np.arange(len(mods_a))
    h = 0.25
    v1_m = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2a_desbalanceada")]["v1_oro927_medio_ref"].iloc[0]) for m, _ in mods_a]
    v2a_m = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2a_desbalanceada")]["oro927_f1_medio_pct"].iloc[0]) for m, _ in mods_a]
    v2b_m = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2b_balanceada")]["oro927_f1_medio_pct"].iloc[0]) for m, _ in mods_a]
    v2a_e = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2a_desbalanceada")]["oro927_f1_ens10_pct"].iloc[0]) for m, _ in mods_a]
    v2b_e = [float(mae[(mae["modelo"] == m) & (mae["regimen"] == "v2b_balanceada")]["oro927_f1_ens10_pct"].iloc[0]) for m, _ in mods_a]

    b1 = ax1.barh(y + h, v1_m, h, label="v1 Previa (media 10F)", color=C_V1)
    b2 = ax1.barh(y, v2a_m, h, label="v2a Desbal. (media 10F)", color=C_V2A)
    b3 = ax1.barh(y - h, v2b_m, h, label="v2b Bal. 1:1:1 (media 10F)", color=C_V2B)
    ax1.scatter(v2b_e, y - h, color=C_HUM, marker="D", s=26, zorder=5, label="v2b Ensamble 10F (pico)")
    ax1.scatter(v2a_e, y, color="#93C5FD", marker="o", s=20, zorder=5, label="v2a Ensamble 10F")
    for i in range(len(mods_a)):
        ax1.text(v1_m[i] - 0.18, i + h, f"{v1_m[i]:.1f}", va="center", ha="right", fontsize=7.1, fontweight="bold", color="white")
        ax1.text(v2a_m[i] - 0.18, i, f"{v2a_m[i]:.1f}", va="center", ha="right", fontsize=7.1, fontweight="bold", color="white")
        ax1.text(v2b_m[i] - 0.18, i - h, f"{v2b_m[i]:.1f}", va="center", ha="right", fontsize=7.1, fontweight="bold", color="white")
        ax1.text(max(v2b_e[i], v2b_m[i]) + 0.35, i - h, f"(ens {v2b_e[i]:.2f}%)", va="center", ha="left", fontsize=7.0, color="#92400E", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in mods_a], fontsize=8.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(56, 73.5)
    ax1.set_xlabel("F1-Macro en Estándar de Oro 927 (%)")
    ax1.set_title("A) F1-Macro en Oro 927 (v2b > v2a en 6/6 neurales/espectrales)", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=7.6)

    # Panel B: Exactitud Global (%) en Oro 927 para modelos con v1 directo + v2a + v2b
    items_acc = [
        ("Maestro 7B-9B", float(g927.loc["v1_original_sin_ctx", "exactitud_pct"]), float(g927.loc["v2_limpio_con_ctx", "exactitud_pct"]), np.nan,
         float(g927.loc["v1_original_sin_ctx", "kappa"]) * 100, float(g927.loc["v2_limpio_con_ctx", "kappa"]) * 100, np.nan),
        ("MiniLM-L12", float(res1.loc["MiniLM-L12 (p=0.25)", "exactitud_pct"]),
         float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(res1.loc["MiniLM-L12 (p=0.25)", "kappa"]) * 100,
         float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
        ("MiniLM-L6", np.nan,
         float(mae[(mae["modelo"] == "MiniLM-L6 (p=0.20)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "MiniLM-L6 (p=0.20)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         np.nan,
         float(mae[(mae["modelo"] == "MiniLM-L6 (p=0.20)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "MiniLM-L6 (p=0.20)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
        ("Wavelet Haar V9", np.nan,
         float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         np.nan,
         float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
        ("FFT+IFFT V6", np.nan,
         float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         np.nan,
         float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
        ("Fourier 1D V2", float(res1.loc["Fourier FNet 1D (Kc=64, p=0.15)", "exactitud_pct"]),
         float(mae[(mae["modelo"] == "Fourier FNet 1D (V2, Kc=64, p=0.15)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "Fourier FNet 1D (V2, Kc=64, p=0.15)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(res1.loc["Fourier FNet 1D (Kc=64, p=0.15)", "kappa"]) * 100,
         float(mae[(mae["modelo"] == "Fourier FNet 1D (V2, Kc=64, p=0.15)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "Fourier FNet 1D (V2, Kc=64, p=0.15)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
        ("LinearSVC", float(res1.loc["TF-IDF + LinearSVC (10k, C=0.1)", "exactitud_pct"]),
         float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2b_balanceada")]["oro927_acc_ens10_pct"].iloc[0]),
         float(res1.loc["TF-IDF + LinearSVC (10k, C=0.1)", "kappa"]) * 100,
         float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2a_desbalanceada")]["oro927_kappa_ens10"].iloc[0]) * 100,
         float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2b_balanceada")]["oro927_kappa_ens10"].iloc[0]) * 100),
    ]
    y2 = np.arange(len(items_acc))
    h2 = 0.25
    acc1 = [it[1] for it in items_acc]
    acc2a = [it[2] for it in items_acc]
    acc2b = [it[3] for it in items_acc]
    ax2.barh(y2 + h2, np.nan_to_num(acc1, nan=0.0), h2, label="v1 Exactitud (10F)", color=C_V1)
    ax2.barh(y2, acc2a, h2, label="v2a Exactitud (o Maestro v2 CON ctx)", color=C_V2A)
    ax2.barh(y2 - h2, np.nan_to_num(acc2b, nan=0.0), h2, label="v2b Exactitud (1:1:1)", color=C_V2B)
    for i, it in enumerate(items_acc):
        if not np.isnan(it[1]):
            ax2.text(it[1] + 0.25, i + h2, f"{it[1]:.2f}% (κ={it[4]/100:.2f})", va="center", fontsize=6.9, color="#334155")
        else:
            ax2.text(59.4, i + h2, "s/d pred. v1", va="center", fontsize=6.7, color="#64748B", style="italic")
        ax2.text(it[2] + 0.25, i, f"{it[2]:.2f}% (κ={it[5]/100:.2f})", va="center", fontsize=7.0, fontweight="bold", color=C_V2A)
        if not np.isnan(it[3]):
            ax2.text(it[3] + 0.25, i - h2, f"{it[3]:.2f}% (κ={it[6]/100:.2f})", va="center", fontsize=7.0, fontweight="bold", color="#065F46")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([it[0] for it in items_acc], fontsize=8.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(59, 77.5)
    ax2.set_xlabel("Exactitud Global en Oro 927 (%) [con Kappa de Cohen]")
    ax2.set_title("B) Exactitud Global y Kappa (v2a lidera en exactitud: 71.09% y 72.17%)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.6)

    fig.suptitle("Etapa 6 — Evaluación externa en Estándar de Oro Oficial (n = 927 reseñas humanas)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig06_evaluacion_externa_oro927_macrof1_acc_kappa.png")


def fig07_oro492_y_clases(d):
    mae = d["maestra"]
    res1_492 = d["v1_res927"][d["v1_res927"]["particion"] == "Oro_Balanceado_492"].set_index("modelo")
    ic1_492 = d["v1_ic"][d["v1_ic"]["particion"] == "Oro Balanceado (n=492)"].set_index("modelo")
    esp = d["v1_esp"].set_index("variante")
    ss = d["v1_ss"].set_index("modelo_familia")
    cls1 = d["v1_cls927"].set_index(["modelo", "clase"])

    mods_492 = [
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT V6", float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro492_f1_macro"]) * 100, np.nan, np.nan, "v1 media 10F"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar V9", float(esp.loc["V9_Wavelet_Haar_1D", "oro492_f1_macro"]) * 100, np.nan, np.nan, "v1 media 10F"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6", float(esp.loc["V0_MiniLM_L6_Base", "oro492_f1_macro"]) * 100, np.nan, np.nan, "v1 media 10F"),
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12", float(ic1_492.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"]),
         float(ic1_492.loc["MiniLM-L12 (p=0.25)", "f1_ic95_inf"]), float(ic1_492.loc["MiniLM-L12 (p=0.25)", "f1_ic95_sup"]), "v1 ens 10F"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier 1D V2", float(ic1_492.loc["Fourier FNet 1D (Kc=64)", "f1_macro_pct"]),
         float(ic1_492.loc["Fourier FNet 1D (Kc=64)", "f1_ic95_inf"]), float(ic1_492.loc["Fourier FNet 1D (Kc=64)", "f1_ic95_sup"]), "v1 ens 10F"),
        ("DistilBERT (p=0.30)", "DistilBERT", float(ss.loc["DistilBERT", "oro492_f1_macro"]) * 100, np.nan, np.nan, "v1 media 10F"),
        ("TF-IDF LinearSVC (10k, C=0.1)", "LinearSVC", float(ic1_492.loc["TF-IDF LinearSVC", "f1_macro_pct"]),
         float(ic1_492.loc["TF-IDF LinearSVC", "f1_ic95_inf"]), float(ic1_492.loc["TF-IDF LinearSVC", "f1_ic95_sup"]), "v1 ens 10F"),
        ("TF-IDF RL (25k, C=0.5)", "Reg. Logística", float(ss.loc["RL_L2_balanced", "oro492_f1_macro"]) * 100, np.nan, np.nan, "v1 media 10F"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.9))
    y = np.arange(len(mods_492))
    h = 0.25
    v1_vals = [m[2] for m in mods_492]
    v2a_vals = [float(mae[(mae["modelo"] == m[0]) & (mae["regimen"] == "v2a_desbalanceada")]["oro492_f1_ens10_pct"].iloc[0]) for m in mods_492]
    v2b_vals = [float(mae[(mae["modelo"] == m[0]) & (mae["regimen"] == "v2b_balanceada")]["oro492_f1_ens10_pct"].iloc[0]) for m in mods_492]
    e2b_lo = [b - float(mae[(mae["modelo"] == m[0]) & (mae["regimen"] == "v2b_balanceada")]["oro492_f1_ic95_lo"].iloc[0]) for b, m in zip(v2b_vals, mods_492)]
    e2b_hi = [float(mae[(mae["modelo"] == m[0]) & (mae["regimen"] == "v2b_balanceada")]["oro492_f1_ic95_hi"].iloc[0]) - b for b, m in zip(v2b_vals, mods_492)]

    b1 = ax1.barh(y + h, v1_vals, h, label="v1 Previa (ref. 10F)", color=C_V1)
    b2 = ax1.barh(y, v2a_vals, h, label="v2a Desbal. (ens. 10F)", color=C_V2A)
    b3 = ax1.barh(y - h, v2b_vals, h, xerr=[e2b_lo, e2b_hi], capsize=2.2, error_kw={"ecolor": "#064E3B", "lw": 0.9}, label="v2b Bal. 1:1:1 (ens. 10F ± IC95%)", color=C_V2B)
    ax1.bar_label(b1, fmt="%.1f", fontsize=7.2, padding=2)
    ax1.bar_label(b2, fmt="%.1f", fontsize=7.2, padding=2)
    for i, (vb, hi) in enumerate(zip(v2b_vals, e2b_hi)):
        ax1.text(vb + hi + 0.35, i - h, f"{vb:.2f}%", va="center", fontsize=7.4, fontweight="bold", color="#065F46")
    ax1.set_yticks(y)
    ax1.set_yticklabels([m[1] for m in mods_492], fontsize=8.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(58, 81.5)
    ax1.set_xlabel("F1-Macro en Oro Balanceado 492 (%)")
    ax1.set_title("A) Oro Balanceado 492 (récord en v2b: FFT+IFFT V6 = 73.06%, Haar V9 = 72.87%)", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=7.6)

    # Panel B: F1 por clase (Negativo, Neutral, Positivo) en Oro 927
    cls_items = [
        ("MiniLM-L12\n(v1 vs v2a vs v2b)",
         (float(cls1.loc[("MiniLM-L12 (p=0.25)", "Negativo"), "f1_pct"]), float(cls1.loc[("MiniLM-L12 (p=0.25)", "Neutral"), "f1_pct"]), float(cls1.loc[("MiniLM-L12 (p=0.25)", "Positivo"), "f1_pct"])),
         tuple(float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2a_desbalanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos")),
         tuple(float(mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2b_balanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos"))),
        ("Wavelet Haar V9\n(v1 vs v2a vs v2b)",
         (float(esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_negativo"]) * 100, float(esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_neutral"]) * 100, float(esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_positivo"]) * 100),
         tuple(float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2a_desbalanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos")),
         tuple(float(mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2b_balanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos"))),
        ("FFT+IFFT V6\n(v1 vs v2a vs v2b)",
         (float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_negativo"]) * 100, float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_neutral"]) * 100, float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_positivo"]) * 100),
         tuple(float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2a_desbalanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos")),
         tuple(float(mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2b_balanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos"))),
        ("LinearSVC\n(v1 vs v2a vs v2b)",
         (float(cls1.loc[("TF-IDF + LinearSVC (10k, C=0.1)", "Negativo"), "f1_pct"]), float(cls1.loc[("TF-IDF + LinearSVC (10k, C=0.1)", "Neutral"), "f1_pct"]), float(cls1.loc[("TF-IDF + LinearSVC (10k, C=0.1)", "Positivo"), "f1_pct"])),
         tuple(float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2a_desbalanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos")),
         tuple(float(mae[(mae["modelo"] == "TF-IDF LinearSVC (10k, C=0.1)") & (mae["regimen"] == "v2b_balanceada")][c].iloc[0]) for c in ("oro927_f1_neg", "oro927_f1_neu", "oro927_f1_pos"))),
    ]
    # Agrupar por clase en el eje X: Neutral (destacado), Positivo, Negativo; comparando v1, v2a, v2b para MiniLM-L12 y V6
    # Mejor aún: eje X = los 4 modelos x 3 clases para Neutral y Positivo? O barras agrupadas de Neutral F1 y Positivo F1 + Negativo F1!
    x_cls = np.arange(len(cls_items))
    w2 = 0.25
    neu_1 = [it[1][1] for it in cls_items]
    neu_a = [it[2][1] for it in cls_items]
    neu_b = [it[3][1] for it in cls_items]
    pos_1 = [it[1][2] for it in cls_items]
    pos_a = [it[2][2] for it in cls_items]
    pos_b = [it[3][2] for it in cls_items]

    # Trazar Neutral (abajo) y Positivo (arriba) como líneas/barras claras? Más legible: barras para F1 Neutral y marcadores/líneas o subgráfica?
    # Usemos barras para Neutral F1 (donde v2b brilla) y líneas conectadas arriba para Positivo F1 (donde v2a brilla) en un gráfico combinado super limpio!
    b_n1 = ax2.bar(x_cls - w2, neu_1, w2, label="Neutral F1 — v1", color="#94A3B8")
    b_na = ax2.bar(x_cls, neu_a, w2, label="Neutral F1 — v2a", color="#60A5FA")
    b_nb = ax2.bar(x_cls + w2, neu_b, w2, label="Neutral F1 — v2b (rescate)", color=C_V2B)
    for bars in (b_n1, b_na, b_nb):
        ax2.bar_label(bars, fmt="%.1f", fontsize=7.3, padding=2)
    ax2.plot(x_cls - w2, pos_1, "o--", color="#475569", lw=1.6, ms=6, label="Positivo F1 — v1")
    ax2.plot(x_cls, pos_a, "s-", color=C_V2A, lw=2.0, ms=6, label="Positivo F1 — v2a (pico)")
    ax2.plot(x_cls + w2, pos_b, "^:", color=C_HUM, lw=1.8, ms=6, label="Positivo F1 — v2b")
    for i in range(len(cls_items)):
        ax2.text(i, pos_a[i] + 1.0, f"{pos_a[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_V2A)
        ax2.text(i + w2, pos_b[i] - 2.3, f"{pos_b[i]:.1f}%", ha="center", va="top", fontsize=7.2, color="#92400E", fontweight="bold")
    ax2.set_xticks(x_cls)
    ax2.set_xticklabels([it[0].split("\n")[0] for it in cls_items], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(44, 92)
    ax2.set_ylabel("F1 por clase en Oro 927 (%)")
    ax2.set_title("B) F1 por clase: v2b rescata Neutral (+7.8 pp) y v2a impulsa Positivo (80.4%)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.5)

    fig.suptitle("Etapa 7 — Oro Balanceado (n = 492, IC 95%) y especialización por clase en Oro 927", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig07_evaluacion_externa_oro492_y_f1_por_clase.png")


def fig08_matrices_y_estratos(d):
    oro = d["oro_ctx"]
    v1p = d["v1_pred927"]
    neu = d["neu_pred927"]
    m = oro[["idx", "acuerdo_humano", "tuvo_html", "es_ultracorto", "voto_humano_final"]].merge(
        v1p[["idx", "pred_minilm_l12"]], on="idx", how="inner"
    ).merge(
        neu[["idx", "pred_v2a_desbalanceada_minilm_l12", "pred_v2b_balanceada_minilm_l12"]], on="idx", how="inner"
    )
    yt = m["voto_humano_final"].astype(str).str.strip().str.capitalize().values
    y_v1 = m["pred_minilm_l12"].astype(str).str.strip().str.capitalize().values
    y_2a = m["pred_v2a_desbalanceada_minilm_l12"].astype(str).str.strip().str.capitalize().values
    y_2b = m["pred_v2b_balanceada_minilm_l12"].astype(str).str.strip().str.capitalize().values

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.36, wspace=0.24)

    cortos = ["Neg", "Neu", "Pos"]
    for j, (tit, yp, cmap) in enumerate([
        ("A) MiniLM-L12 — v1 Previa", y_v1, "Greys"),
        ("B) MiniLM-L12 — v2a Desbalanceada", y_2a, "Blues"),
        ("C) MiniLM-L12 — v2b Balanceada 1:1:1", y_2b, "Greens"),
    ]):
        ax = fig.add_subplot(gs[0, j])
        cm = confusion_matrix(yt, yp, labels=CLASES)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_pct, cmap=cmap, vmin=0, vmax=90)
        for r in range(3):
            for c in range(3):
                val = cm_pct[r, c]
                ax.text(c, r, f"{val:.1f}%\n(n={cm[r, c]})", ha="center", va="center",
                        fontsize=8.2, fontweight="bold" if r == c else "normal",
                        color="white" if val > 52 else "#0F172A")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cortos, fontweight="bold")
        ax.set_yticklabels(cortos, fontweight="bold")
        ax.set_xlabel("Predicción")
        if j == 0:
            ax.set_ylabel("Real Humano (Oro 927)")
        f1_m, acc_m, _ = calc_metricas(yt, yp)
        ax.set_title(f"{tit}\nF1={f1_m:.2f}% | Acc={acc_m:.2f}%", fontweight="bold", fontsize=9.8, pad=8)
        ax.grid(False)

    ax_b = fig.add_subplot(gs[1, :])
    estratos = [
        ("Consenso 3-0\n(n=386)", m["acuerdo_humano"].values >= 0.99),
        ("Mayoría 2-1\n(n=479)", (m["acuerdo_humano"].values > 0.5) & (m["acuerdo_humano"].values < 0.99)),
        ("Adjudicado 1-1-1\n(n=62)", m["acuerdo_humano"].values < 0.5),
        ("Con HTML\n(n=103)", m["tuvo_html"].astype(bool).values),
        ("Sin ultracortas\n(n=823)", ~m["es_ultracorto"].astype(bool).values),
        ("Ultracortas\n(n=104)", m["es_ultracorto"].astype(bool).values),
    ]
    x = np.arange(len(estratos))
    w = 0.25
    f1_1, f1_a, f1_b = [], [], []
    acc_1, acc_a, acc_b = [], [], []
    for _, mask in estratos:
        f1_1.append(f1_score(yt[mask], y_v1[mask], average="macro", labels=CLASES, zero_division=0) * 100)
        f1_a.append(f1_score(yt[mask], y_2a[mask], average="macro", labels=CLASES, zero_division=0) * 100)
        f1_b.append(f1_score(yt[mask], y_2b[mask], average="macro", labels=CLASES, zero_division=0) * 100)
        acc_1.append(accuracy_score(yt[mask], y_v1[mask]) * 100)
        acc_a.append(accuracy_score(yt[mask], y_2a[mask]) * 100)
        acc_b.append(accuracy_score(yt[mask], y_2b[mask]) * 100)

    b1 = ax_b.bar(x - w, f1_1, w, label="F1-Macro — v1 Previa", color=C_V1)
    b2 = ax_b.bar(x, f1_a, w, label="F1-Macro — v2a Desbal.", color=C_V2A)
    b3 = ax_b.bar(x + w, f1_b, w, label="F1-Macro — v2b Bal. 1:1:1", color=C_V2B)
    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, val - 2.2, f"{val:.1f}", ha="center", va="top", fontsize=7.3, fontweight="bold", color="white")
    ax_b.plot(x, acc_a, "s-", color="#1E3A8A", lw=1.6, ms=5, label="Exactitud — v2a (línea)")
    ax_b.plot(x - w, acc_1, "o--", color="#334155", lw=1.4, ms=4.5, label="Exactitud — v1 (línea)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([e[0] for e in estratos], fontsize=9, fontweight="bold")
    ax_b.set_ylim(25, 95)
    ax_b.set_ylabel("F1-Macro / Exactitud (%)")
    ax_b.set_title("D) Rendimiento por estrato humano, HTML y longitud (MiniLM-L12 en Oro 927)", fontweight="bold", pad=10)
    ax_b.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.2)

    fig.suptitle("Etapa 8 — Matrices de confusión y desglose por estratos en Oro 927 (MiniLM-L12)", fontsize=12.8, fontweight="bold", y=0.98)
    guardar_fig(fig, "fig08_matrices_confusion_y_estratos_humanos_oro927.png")


def fig09_selectiva(d):
    v1p = d["v1_pred927"]
    neu = d["neu_pred927"]
    clas = d["clas_pred927"]
    m = v1p.merge(neu.drop(columns=["pos", "voto_humano_final", "es_492_balanceado"]), on="idx", how="inner").merge(
        clas.drop(columns=["pos", "voto_humano_final", "es_492_balanceado"]), on="idx", how="inner"
    )
    yt = m["voto_humano_final"].astype(str).str.strip().str.capitalize().values
    covs = np.array([100, 90, 80, 70, 60, 50])

    curvas = [
        ("v1: MiniLM-L12", "pred_minilm_l12", "conf_minilm_l12", C_V1, "--", "o"),
        ("v1: Fourier 1D V2", "pred_fourier_1d", "conf_fourier_1d", "#94A3B8", ":", "d"),
        ("v2a: MiniLM-L12", "pred_v2a_desbalanceada_minilm_l12", "conf_v2a_desbalanceada_minilm_l12", C_V2A, "-", "o"),
        ("v2a: FFT+IFFT V6", "pred_v2a_desbalanceada_fft_ifft_v6", "conf_v2a_desbalanceada_fft_ifft_v6", "#60A5FA", "-", "^"),
        ("v2b: MiniLM-L12 (1:1:1)", "pred_v2b_balanceada_minilm_l12", "conf_v2b_balanceada_minilm_l12", C_V2B, "-", "s"),
        ("v2b: Fourier V2 (1:1:1)", "pred_v2b_balanceada_fourier_v2", "conf_v2b_balanceada_fourier_v2", "#10B981", "-.", "^"),
        ("v2b: FFT+IFFT V6 (1:1:1)", "pred_v2b_balanceada_fft_ifft_v6", "conf_v2b_balanceada_fft_ifft_v6", C_HUM, "-", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))
    all_acc, all_f1 = [], []
    v2b_f1_70, v2b_f1_50, v2a_acc_70 = [], [], []
    for lbl, cp, cc, col, ls, mk in curvas:
        yp = m[cp].astype(str).str.strip().str.capitalize().values
        confs = m[cc].values
        accs, f1s = curva_selectiva(yt, yp, confs, covs)
        all_acc.extend(accs)
        all_f1.extend(f1s)
        if lbl.startswith("v2b"):
            v2b_f1_70.append(float(f1s[covs == 70][0]))
            v2b_f1_50.append(float(f1s[covs == 50][0]))
        if lbl.startswith("v2a"):
            v2a_acc_70.append(float(accs[covs == 70][0]))
        ax1.plot(covs, accs, linestyle=ls, marker=mk, lw=2.0, color=col, label=f"{lbl} (70%: {accs[covs==70][0]:.1f}%)")
        ax2.plot(covs, f1s, linestyle=ls, marker=mk, lw=2.0, color=col, label=f"{lbl} (70%: {f1s[covs==70][0]:.1f}%)")

    for ax, vals, ylab, tit in [
        (ax1, all_acc, "Exactitud sobre casos retenidos (%)", f"A) Exactitud vs. Cobertura (v2a MiniLM-L12 alcanza {max(v2a_acc_70):.1f}% al 70%)"),
        (ax2, all_f1, "F1-Macro sobre casos retenidos (%)", f"B) F1-Macro vs. Cobertura (v2b hasta {max(v2b_f1_70):.1f}% al 70% y {max(v2b_f1_50):.1f}% al 50%)"),
    ]:
        ax.invert_xaxis()
        ax.set_xticks(covs)
        ax.set_xticklabels([f"{c}%" for c in covs], fontweight="bold")
        ax.set_ylim(min(vals) - 2.5, max(vals) + 2.5)
        ax.set_xlabel("Cobertura aceptada por confianza (de 100% a 50% de 927)")
        ax.set_ylabel(ylab)
        ax.set_title(tit, fontweight="bold", pad=10)
        ax.legend(frameon=False, loc="upper left", fontsize=7.6)

    fig.suptitle("Etapa 9 — Clasificación selectiva por umbral de confianza en Oro 927 (abstención automática)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig09_clasificacion_selectiva_riesgo_cobertura_oro927.png")


def fig10_ood_y_tablero(d):
    ood = d["ood"]
    mae = d["maestra"]
    g927 = d["gate_ab"][d["gate_ab"]["subconjunto"] == "Oro_Oficial_927"].set_index("configuracion")

    fams = ["Semillas (In-Domain)", "Fertilizantes", "Sustratos", "Plagas", "OOD_3Familias"]
    fam_lbl = ["Semillas\n(In-Dom)", "Fertilizantes\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)", "Media\nOOD 3F"]
    modelos_hm = [
        ("v1: MiniLM-L12", "v1: MiniLM-L12"),
        ("v1: Fourier FNet 1D", "v1: Fourier 1D V2"),
        ("v2b: MiniLM-L12 (p=0.25)", "v2b: MiniLM-L12 (1:1:1)"),
        ("v2b: Wavelet Haar 1D (V9, p=0.15)", "v2b: Wavelet Haar V9 (1:1:1)"),
        ("v2b: FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2b: FFT+IFFT V6 (1:1:1)"),
        ("v2a: MiniLM-L12 (p=0.25)", "v2a: MiniLM-L12 (Desbal.)"),
        ("v2a: Wavelet Haar 1D (V9, p=0.15)", "v2a: Wavelet Haar V9 (Desbal.)"),
        ("v2a: TF-IDF LinearSVC (10k, C=0.1)", "v2a: LinearSVC"),
        ("v1: LinearSVC", "v1: LinearSVC"),
    ]
    mat = np.zeros((len(modelos_hm), len(fams)))
    for i, (m_key, _) in enumerate(modelos_hm):
        for j, fm in enumerate(fams):
            mat[i, j] = float(ood[(ood["modelo"] == m_key) & (ood["familia"] == fm)]["f1_macro_pct"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=60, vmax=90)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0,
                     fontweight="bold", color="white" if v > 78.5 else "#0F172A")
    ax1.set_xticks(range(len(fams)))
    ax1.set_xticklabels(fam_lbl, fontsize=8.4, fontweight="bold")
    ax1.set_yticks(range(len(modelos_hm)))
    ax1.set_yticklabels([lbl for _, lbl in modelos_hm], fontsize=8.2, fontweight="bold")
    ax1.set_title("A) Generalización fuera de dominio (OOD, n = 4,000)\nv2b recupera hasta +5.26 pp vs v2a en Sustratos y +4.27 pp en OOD 3F", fontweight="bold", pad=10)
    ax1.grid(False)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.038, pad=0.02)
    cbar.set_label("F1-Macro (%)", fontsize=8.5)

    # Panel B: Tablero ejecutivo de mejoras cuantificadas (deltas reales positivos)
    o_c_v2a_m12 = mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2a_desbalanceada")].iloc[0]
    o_c_v2b_m12 = mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2b_balanceada")].iloc[0]
    o_c_v2b_v6 = mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2b_balanceada")].iloc[0]
    o_c_v2a_v6 = mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2a_desbalanceada")].iloc[0]

    # Calcular ganancia exacta de HTML en Gate
    pil = d["piloto"].copy()
    pil["hum"] = pil["voto_humano_final"].astype(str).str.strip().str.capitalize()
    hm = pil["tuvo_html"].astype(bool).values
    d_html = (
        f1_score(pil.loc[hm, "hum"], pil.loc[hm, "v2sin_voto_ensamble"], average="macro", labels=CLASES)
        - f1_score(pil.loc[hm, "hum"], pil.loc[hm, "v1_voto_ensamble_7b9b"], average="macro", labels=CLASES)
    ) * 100.0
    d_neu_m12 = float(o_c_v2b_m12["oro927_f1_neu"]) - float(o_c_v2a_m12["oro927_f1_neu"])
    d_ood_m12 = float(o_c_v2b_m12["ood3_f1_ens10_pct"]) - float(o_c_v2a_m12["ood3_f1_ens10_pct"])
    d_492_v6 = float(o_c_v2b_v6["oro492_f1_ens10_pct"]) - float(o_c_v2a_v6["oro492_f1_ens10_pct"])
    d_unam = float(d["meta_part"]["v2_unanimidad_3de3_pct"]) - float(d["meta_part"]["v1_unanimidad_3de3_pct"])
    d_gate_acc = float(g927.loc["v2_limpio_con_ctx", "exactitud_pct"]) - float(g927.loc["v1_original_sin_ctx", "exactitud_pct"])
    d_492_cnb = float(mae[(mae["modelo"] == "TF-IDF ComplementNB (10k, a=0.5)") & (mae["regimen"] == "v2b_balanceada")]["oro492_f1_ens10_pct"].iloc[0]) - float(mae[(mae["modelo"] == "TF-IDF ComplementNB (10k, a=0.5)") & (mae["regimen"] == "v2a_desbalanceada")]["oro492_f1_ens10_pct"].iloc[0])
    m_sel = d["v1_pred927"].merge(
        d["neu_pred927"][["idx", "pred_v2a_desbalanceada_minilm_l12", "conf_v2a_desbalanceada_minilm_l12"]], on="idx"
    )
    sel_a = curva_selectiva(
        m_sel["voto_humano_final"].astype(str).str.strip().str.capitalize().values,
        m_sel["pred_v2a_desbalanceada_minilm_l12"].values,
        m_sel["conf_v2a_desbalanceada_minilm_l12"].values,
        (100, 70),
    )[0]
    d_sel_acc = float(sel_a[1] - float(o_c_v2a_m12["oro927_acc_ens10_pct"]))

    deltas = [
        ("Selectiva 70% (Acc Oro 927): MiniLM-L12 v2a vs 100%", d_sel_acc, C_V2A, f"+{d_sel_acc:.2f} pp (80.3%)"),
        ("Rescate Neutral (Oro 927 F1): MiniLM-L12 v2b vs v2a", d_neu_m12, C_V2B, f"+{d_neu_m12:.2f} pp (58.7%)"),
        ("Oro 492 F1-Macro: ComplementNB v2b vs v2a", d_492_cnb, C_V2B, f"+{d_492_cnb:.2f} pp"),
        ("Subconjunto HTML (Oro 927 F1): saneado v2 vs v1", d_html, C_HUM, f"+{d_html:.2f} pp (74.8%)"),
        ("Transferencia OOD 3 Familias: MiniLM-L12 v2b vs v2a", d_ood_m12, C_V2B, f"+{d_ood_m12:.2f} pp (78.5%)"),
        ("Unanimidad 3/3 en 52.7k: v2 CON ctx vs v1", d_unam, C_V2B, f"+{d_unam:.2f} pp (91.7%)"),
        ("Oro 492 F1-Macro: FFT+IFFT V6 v2b vs v2a", d_492_v6, C_V2B, f"+{d_492_v6:.2f} pp (73.1%)"),
        ("Gate 7B-9B Oro 927 Exactitud: v2 CON ctx vs v1", d_gate_acc, C_HUM, f"+{d_gate_acc:.2f} pp (p=0.047)"),
    ]
    deltas.sort(key=lambda x: x[1], reverse=True)
    y2 = np.arange(len(deltas))
    ax2.barh(y2, [x[1] for x in deltas], height=0.58, color=[x[2] for x in deltas], edgecolor="#1E293B", linewidth=0.4)
    for i, (_, val, _, txt) in enumerate(deltas):
        ax2.text(val + 0.18, i, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in deltas], fontsize=8.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(x[1] for x in deltas) + 3.4)
    ax2.set_xlabel("Ganancia medida en puntos porcentuales (+pp)")
    ax2.set_title("B) Síntesis cuantificada de mejoras por etapa (v1 vs v2a vs v2b)", fontweight="bold", pad=10)

    fig.suptitle("Etapa 10 — Transferencia fuera de dominio (OOD 4,000) y resumen ejecutivo de mejoras", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    guardar_fig(fig, "fig10_ood_4000_y_tablero_integral_mejoras.png")


def escribir_guia(d):
    g927 = d["gate_ab"][d["gate_ab"]["subconjunto"] == "Oro_Oficial_927"].set_index("configuracion")
    mae = d["maestra"]
    v2b_v6 = mae[(mae["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)") & (mae["regimen"] == "v2b_balanceada")].iloc[0]
    v2b_v9 = mae[(mae["modelo"] == "Wavelet Haar 1D (V9, p=0.15)") & (mae["regimen"] == "v2b_balanceada")].iloc[0]
    v2b_m12 = mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2b_balanceada")].iloc[0]
    v2a_m12 = mae[(mae["modelo"] == "MiniLM-L12 (p=0.25)") & (mae["regimen"] == "v2a_desbalanceada")].iloc[0]

    texto = f"""# Guía de Gráficas Comparativas: Pasto v1 (Previa) vs. Pasto v2a y v2b (Mejorada)

Esta carpeta contiene **10 gráficas de 300 DPI** que comparan punto por punto toda la metodología anterior (`v1`) contra la versión mejorada desbalanceada (`v2a`) y balanceada `1:1:1` (`v2b`), evaluadas bajo la **misma regla humana** (`Oro 927` y `Oro 492`).

| Orden | Archivo | Qué etapa compara | Qué destacar en la reunión |
| :--- | :--- | :--- | :--- |
| 1 | `fig01_preprocesamiento_y_metadatos_v1_vs_v2.png` | Limpieza y catálogo Amazon | Reduce `57,181 -> 52,683` (`-4,498` ruido/duplicados/ultracortas), sanea `5,518` textos HTML y logra `100%` match de productos (`2,136/2,136`). |
| 2 | `fig02_gate_docente_oro927_v1_vs_v2.png` | Gate A/B del Ensamble 7B-9B en Oro 927 | Sube exactitud frente a humanos de `{g927.loc['v1_original_sin_ctx','exactitud_pct']:.2f}%` a `{g927.loc['v2_limpio_con_ctx','exactitud_pct']:.2f}%` (`McNemar p = 0.0469`, `+23` aciertos) y `+7.20 pp` F1 en reseñas con HTML. |
| 3 | `fig03_pseudoetiquetado_52k_consenso_y_distribucion.png` | Pseudoetiquetado masivo (`52,683`) | Unanimidad `3/3` sube de `88.17%` a `91.74%` (`+3.56 pp`) y corrige la sobrepredicción de `Neutral` (`11.23% -> 7.61%`). |
| 4 | `fig04_particion_balanceo_y_eficiencia_entrenamiento.png` | Partición y cómputo 10-CV GPU | Balanceo dinámico `1:1:1` (`2,885/clase`, `8,656/fold`) entrena `2.7×` más rápido con `4.4×` menos datos. |
| 5 | `fig05_validacion_10cv_sobreajuste_y_tukey.png` | Validación 10-CV, Tukey HSD y brecha | `Wavelet Haar V9` (`80.96%`) y `FFT+IFFT V6` (`80.92%`) empatan estadísticamente con `MiniLM-L12` (`81.63%`, grupo `a` en `v2a`); `v2a` mantiene brecha baja (`3.7–5.6 pp`). |
| 6 | `fig06_evaluacion_externa_oro927_macrof1_acc_kappa.png` | Evaluación externa Oro 927 | `v2b` supera a `v2a` en `F1-Macro` en los `6/6` modelos neurales/espectrales (`MiniLM-L12 {v2b_m12['oro927_f1_ens10_pct']:.2f}%`); `v2a` logra la máxima exactitud (`{v2a_m12['oro927_acc_ens10_pct']:.2f}%` estudiantes, `72.17%` maestro). |
| 7 | `fig07_evaluacion_externa_oro492_y_f1_por_clase.png` | Oro 492 (IC 95%) y F1 por clase | Récord en Oro 492 con `v2b`: `FFT+IFFT V6 = {v2b_v6['oro492_f1_ens10_pct']:.2f}%` y `Wavelet Haar V9 = {v2b_v9['oro492_f1_ens10_pct']:.2f}%`; `v2b` rescata `Neutral` (`58.7–58.9%`) y `v2a` impulsa `Positivo` (`80.4–80.6%`). |
| 8 | `fig08_matrices_confusion_y_estratos_humanos_oro927.png` | Confusión y estratos humanos | Explica visualmente por qué `v1` retiene ligera ventaja en ultracortas (`n=104`) y adjudicados (`n=62`), mientras `v2` domina consenso humano `3-0` y reseñas HTML. |
| 9 | `fig09_clasificacion_selectiva_riesgo_cobertura_oro927.png` | Clasificación selectiva (`100%..50%`) | Al `70%` de cobertura por confianza, `v2a MiniLM-L12` llega a `80.28%` de exactitud y `v2b` alcanza `75.76%` (`Fourier V2`) y `75.66%` (`MiniLM-L12`) en `F1-Macro`. |
| 10 | `fig10_ood_4000_y_tablero_integral_mejoras.png` | Transferencia OOD 4,000 y tablero | `v2b` recupera hasta `+5.26 pp` en Sustratos y `+4.27 pp` en `OOD_3Familias` (`78.48%` vs `74.21%`) frente a `v2a`, más resumen de todos los `+pp` ganados. |
"""
    (DIR_OUT_REU / "00_guia_graficas_v1_vs_v2.md").write_text(texto, encoding="utf-8")


def main():
    d = cargar_insumos()
    fig01_preprocesamiento(d)
    fig02_gate_oro927(d)
    fig03_pseudoetiquetado(d)
    fig04_particion_y_eficiencia(d)
    fig05_validacion_tukey_sobreajuste(d)
    fig06_oro927(d)
    fig07_oro492_y_clases(d)
    fig08_matrices_y_estratos(d)
    fig09_selectiva(d)
    fig10_ood_y_tablero(d)
    escribir_guia(d)
    print(f"✓ 10 figuras (300 DPI) + guía generadas en:\n  - {DIR_OUT_REU}\n  - {DIR_OUT_RES}")


if __name__ == "__main__":
    main()
