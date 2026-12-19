#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suite complementaria de 10 gráficas comparativas (fig11 a fig20, 300 DPI)
siguiendo el estándar completo de reunion_2026-11-04 para Pasto v2a, v2b y v1:
  11. Multipartición interna (Train / Validación 10-CV / Test Interno) en v2a y v2b
  12. Multipartición completa con Estándar de Oro (Train / Val / Test / Oro 927 / Oro 492)
  13. Comparativa multipartición por familias (Transformers / Espectrales / Clásicos: v1 vs v2a vs v2b)
  14. Estabilidad inter-pliegue (boxplots 10-folds + Test) y secuencia horizontal con brecha
  15. Ranking global de los 18 modelos ordenado por Prueba Interna (Test N=10,537)
  16. Ranking global de los 18 modelos ordenado por Estándar de Oro Humano (Oro 927 y Oro 492)
  17. Auditoría integral de los 10 pliegues en Pasto v2 (F1, longitud léxica, certeza 3/3 y regresión)
  18. Certeza docente por clase (3/3 vs 2/3 vs empate) comparando Pasto v1 vs Pasto v2
  19. Diagrama de Diferencia Crítica de Nemenyi y matriz pareada Wilcoxon+Holm / Delta de Cliff
  20. Análisis Bayesiano con ROPE (±0.5 pp, Nadeau-Bengio) en decisiones arquitectónicas y de balanceo
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, linregress, rankdata, studentized_range, t as t_dist, wilcoxon

RAIZ = Path(__file__).resolve().parents[2]
DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_OUT_RES = DIR_RES / "figuras_comparativa_completa_300dpi"
DIR_OUT_REU = DIR_OUT_RES
for d in (DIR_OUT_RES, DIR_OUT_REU):
    d.mkdir(parents=True, exist_ok=True)

C_TRAIN = "#94A3B8"
C_VAL = "#2563EB"
C_TEST = "#EA580C"
C_ORO927 = "#047857"
C_ORO492 = "#6EE7B7"
C_V1 = "#64748B"
C_V2A = "#1D4ED8"
C_V2B = "#059669"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
})

ORDEN_MODELOS = [
    ("TF-IDF ComplementNB (10k, a=0.5)", "TF-IDF\nComplementNB"),
    ("TF-IDF RL (25k, C=0.5)", "TF-IDF\nReg. Logística"),
    ("TF-IDF LinearSVC (10k, C=0.1)", "TF-IDF\nLinearSVC"),
    ("MiniLM-L6 (p=0.20)", "MiniLM-L6\n(Control)"),
    ("DistilBERT (p=0.30)", "DistilBERT\n(p=0.30)"),
    ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier 1D\n(V2, Kc=64)"),
    ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar\n(V9, 0 params)"),
    ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT\n(V6, lr_spec)"),
    ("MiniLM-L12 (p=0.25)", "MiniLM-L12\n(Líder)"),
]

NOMBRES_CORTOS = {m: c.replace("\n", " ") for m, c in ORDEN_MODELOS}


def guardar_fig(fig, nombre_png: str):
    for carpeta in (DIR_OUT_REU, DIR_OUT_RES):
        fig.savefig(carpeta / nombre_png, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def cargar_todo():
    c_f = pd.read_csv(DIR_RES / "04_clasicos_10folds_v2a_v2b.csv")
    n_f = pd.read_csv(DIR_RES / "05_neurales_10folds_v2a_v2b.csv")
    c_f["slug"] = c_f["regimen"] + "_" + c_f["modelo"].map({
        "TF-IDF LinearSVC (10k, C=0.1)": "svc",
        "TF-IDF RL (25k, C=0.5)": "rl",
        "TF-IDF ComplementNB (10k, a=0.5)": "cnb",
    })
    folds = pd.concat([c_f, n_f], ignore_index=True)

    c_r = pd.read_csv(DIR_RES / "04_clasicos_resumen_v2a_v2b.csv")
    n_r = pd.read_csv(DIR_RES / "05_neurales_resumen_v2a_v2b.csv")
    resumen = pd.concat([c_r, n_r], ignore_index=True)
    resumen["brecha_train_test"] = (resumen["train_f1_macro"] - resumen["test_f1_macro"]).round(2)

    maestra = pd.read_csv(DIR_RES / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv")
    part_v2 = pd.read_csv(DIR_DAT / "particion_pasto_v2.csv")
    c52 = pd.read_csv(DIR_DAT / "corpus_limpio_pasto_v2_52k.csv", usecols=["idx", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b"])
    p52 = pd.read_csv(DIR_DAT / "pasto_v2_pseudoetiquetas_52k.csv.gz", usecols=["idx", "voto_ensamble_7b9b", "concordancia_7b9b"])
    v1_ss = pd.read_csv(RAIZ / "resultados" / "sweetspot_hiperparametros" / "resumen_sweetspot_optimos.csv").set_index("modelo_familia")
    v1_esp = pd.read_csv(RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv").set_index("variante")

    return {
        "folds": folds,
        "resumen": resumen,
        "maestra": maestra,
        "part_v2": part_v2,
        "c52": c52,
        "p52": p52,
        "v1_ss": v1_ss,
        "v1_esp": v1_esp,
    }


def fig11_multiparticion_interna(d):
    res = d["resumen"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.4, 10.2), sharex=False)

    for ax, reg, tit in [
        (ax1, "v2a_desbalanceada", "A) Régimen Pasto v2a (Desbalanceada natural: 37,931 train/fold | 42,146 val | 10,537 test)"),
        (ax2, "v2b_balanceada", "B) Régimen Pasto v2b (Balanceada dinámica 1:1:1 a min_c=2,885/clase: 8,656 train/fold | 10,537 test)"),
    ]:
        sub = res[res["regimen"] == reg].set_index("modelo")
        x = np.arange(len(ORDEN_MODELOS))
        w = 0.25
        tr = [float(sub.loc[m, "train_f1_macro"]) for m, _ in ORDEN_MODELOS]
        vl = [float(sub.loc[m, "val_f1_macro"]) for m, _ in ORDEN_MODELOS]
        te = [float(sub.loc[m, "test_f1_macro"]) for m, _ in ORDEN_MODELOS]

        b1 = ax.bar(x - w, tr, w, label="1. Entrenamiento (Train)", color=C_TRAIN, edgecolor="#334155", linewidth=0.4)
        b2 = ax.bar(x, vl, w, label="2. Validación Cruzada (10-CV)", color=C_VAL, edgecolor="#1E3A8A", linewidth=0.4)
        b3 = ax.bar(x + w, te, w, label="3. Prueba Interna (Test N=10,537)", color=C_TEST, edgecolor="#9A3412", linewidth=0.4)

        for bar, val in list(zip(b1, tr)) + list(zip(b2, vl)) + list(zip(b3, te)):
            ax.text(bar.get_x() + bar.get_width() / 2, val - 1.2, f"{val:.1f}%", ha="center", va="top",
                    rotation=90, fontsize=7.6, fontweight="bold", color="white")

        for i in range(len(ORDEN_MODELOS)):
            top = max(tr[i], vl[i], te[i])
            delta = tr[i] - te[i]
            ax.text(i, top + 1.4, f"Δ(Tr−Te)\n+{delta:.1f} pp", ha="center", va="bottom", fontsize=7.4,
                    fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

        ax.set_xticks(x)
        ax.set_xticklabels([c for _, c in ORDEN_MODELOS], fontsize=8.6, fontweight="bold")
        ax.set_ylim(54, 104)
        ax.set_ylabel("F1-Score Macro (%)")
        ax.set_title(tit, fontweight="bold", pad=10)
        ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.8)

    fig.suptitle("Comparativa Multipartición Interna (Entrenamiento, Validación 10-CV y Prueba Interna) — Pasto v2a vs. v2b",
                 fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig11_multiparticion_interna_train_val_test_v2a_v2b.png")


def fig12_multiparticion_con_oro(d):
    res = d["resumen"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.0, 10.6))

    for ax, reg, tit in [
        (ax1, "v2a_desbalanceada", "A) Pasto v2a Desbalanceada — De Entrenamiento Interno hasta Estándar de Oro Humano (N=927 y N=492)"),
        (ax2, "v2b_balanceada", "B) Pasto v2b Balanceada (1:1:1) — De Entrenamiento Interno hasta Estándar de Oro Humano (N=927 y N=492)"),
    ]:
        sub = res[res["regimen"] == reg].set_index("modelo")
        x = np.arange(len(ORDEN_MODELOS))
        w = 0.165
        tr = [float(sub.loc[m, "train_f1_macro"]) for m, _ in ORDEN_MODELOS]
        vl = [float(sub.loc[m, "val_f1_macro"]) for m, _ in ORDEN_MODELOS]
        te = [float(sub.loc[m, "test_f1_macro"]) for m, _ in ORDEN_MODELOS]
        o927 = [float(sub.loc[m, "oro927_f1_ensamble10"]) for m, _ in ORDEN_MODELOS]
        o492 = [float(sub.loc[m, "oro492_f1_ensamble10"]) for m, _ in ORDEN_MODELOS]

        b1 = ax.bar(x - 2 * w, tr, w, label="1. Entrenamiento (Train)", color=C_TRAIN, edgecolor="#334155", linewidth=0.35)
        b2 = ax.bar(x - w, vl, w, label="2. Validación Cruzada (10-CV)", color=C_VAL, edgecolor="#1E3A8A", linewidth=0.35)
        b3 = ax.bar(x, te, w, label="3. Prueba Interna (Test N=10,537)", color=C_TEST, edgecolor="#9A3412", linewidth=0.35)
        b4 = ax.bar(x + w, o927, w, label="4. Estándar Oro Oficial (N=927, ens. 10F)", color=C_ORO927, edgecolor="#064E3B", linewidth=0.35)
        b5 = ax.bar(x + 2 * w, o492, w, label="5. Muestra Balanceada Oro (N=492, ens. 10F)", color=C_ORO492, edgecolor="#047857", linewidth=0.35)

        for bars, col_t in [(b3, "#7C2D12"), (b4, "#065F46"), (b5, "#047857")]:
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom",
                        rotation=90, fontsize=7.0, fontweight="bold", color=col_t)

        for i in range(len(ORDEN_MODELOS)):
            top = max(tr[i], vl[i], te[i])
            ax.text(i, top + 1.5, f"Δ(Tr−Te)\n+{tr[i]-te[i]:.1f} pp", ha="center", va="bottom", fontsize=7.2,
                    fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5" if tr[i]-te[i] < 6 else "#FFF7ED", edgecolor="#CBD5E1"))

        ax.set_xticks(x)
        ax.set_xticklabels([c for _, c in ORDEN_MODELOS], fontsize=8.6, fontweight="bold")
        ax.set_ylim(45, 108)
        ax.set_ylabel("F1-Score Macro (%)")
        ax.set_title(tit, fontweight="bold", pad=10)
        ax.legend(frameon=False, loc="upper left", ncol=5, fontsize=8.0)

    fig.suptitle("Comparativa Multipartición Completa (Interno + Estándar de Oro Humano) — Estilo reunion_2026-11-04",
                 fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig12_multiparticion_completa_con_oro_v2a_v2b.png")


def fig13_por_familias(d):
    res = d["resumen"]
    ss = d["v1_ss"]
    esp = d["v1_esp"]

    # Construir diccionario v1 (Train, Val, Test, Oro927, Oro492)
    v1_ref = {
        "MiniLM-L12 (p=0.25)": tuple(float(ss.loc["MiniLM-L12", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "DistilBERT (p=0.30)": tuple(float(ss.loc["DistilBERT", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "MiniLM-L6 (p=0.20)": tuple(float(ss.loc["MiniLM-L6", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "Wavelet Haar 1D (V9, p=0.15)": tuple(float(esp.loc["V9_Wavelet_Haar_1D", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": tuple(float(esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "Fourier FNet 1D (V2, Kc=64, p=0.15)": tuple(float(ss.loc["H2: Fourier FNet 1D (Kc=64)", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "TF-IDF LinearSVC (10k, C=0.1)": tuple(float(ss.loc["LinearSVC_L2_balanced", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "TF-IDF RL (25k, C=0.5)": tuple(float(ss.loc["RL_L2_balanced", c]) * 100 for c in ("train_f1_macro", "val_f1_macro", "test_f1_macro", "oro927_f1_macro", "oro492_f1_macro")),
        "TF-IDF ComplementNB (10k, a=0.5)": (np.nan, np.nan, np.nan, np.nan, np.nan),
    }

    grid_modelos = [
        ("Transformers", "MiniLM-L12 (p=0.25)", "MiniLM-L12 (p=0.25)"),
        ("Transformers", "DistilBERT (p=0.30)", "DistilBERT (p=0.30)"),
        ("Transformers", "MiniLM-L6 (p=0.20)", "MiniLM-L6 (p=0.20)"),
        ("Híbridos Espectrales", "Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar 1D (V9)"),
        ("Híbridos Espectrales", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT Aprendible (V6)"),
        ("Híbridos Espectrales", "Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier FNet 1D (V2)"),
        ("Clásicos TF-IDF", "TF-IDF LinearSVC (10k, C=0.1)", "TF-IDF LinearSVC (10k, C=0.1)"),
        ("Clásicos TF-IDF", "TF-IDF RL (25k, C=0.5)", "TF-IDF RL (25k, C=0.5)"),
        ("Clásicos TF-IDF", "TF-IDF ComplementNB (10k, a=0.5)", "TF-IDF ComplementNB (10k)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.4), sharey=True)
    etapas = ["Train", "Val\n10-CV", "Test\nInt.", "Oro\n927", "Oro\n492"]
    x = np.arange(len(etapas))
    w = 0.25

    for idx_m, (fam, m_key, tit_m) in enumerate(grid_modelos):
        r, c = divmod(idx_m, 3)
        ax = axes[r, c]
        ra = res[(res["modelo"] == m_key) & (res["regimen"] == "v2a_desbalanceada")].iloc[0]
        rb = res[(res["modelo"] == m_key) & (res["regimen"] == "v2b_balanceada")].iloc[0]

        vals_v1 = list(v1_ref[m_key])
        vals_2a = [float(ra["train_f1_macro"]), float(ra["val_f1_macro"]), float(ra["test_f1_macro"]), float(ra["oro927_f1_medio"]), float(ra["oro492_f1_medio"])]
        vals_2b = [float(rb["train_f1_macro"]), float(rb["val_f1_macro"]), float(rb["test_f1_macro"]), float(rb["oro927_f1_medio"]), float(rb["oro492_f1_medio"])]

        b1 = ax.bar(x - w, np.nan_to_num(vals_v1, nan=0.0), w, label="v1 Previa (media 10F)", color=C_V1)
        b2 = ax.bar(x, vals_2a, w, label="v2a Desbal. (media 10F)", color=C_V2A)
        b3 = ax.bar(x + w, vals_2b, w, label="v2b Bal. 1:1:1 (media 10F)", color=C_V2B)

        for i in range(len(etapas)):
            if not np.isnan(vals_v1[i]):
                ax.text(i - w, vals_v1[i] + 0.6, f"{vals_v1[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=6.5, color="#334155")
            ax.text(i, vals_2a[i] + 0.6, f"{vals_2a[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=6.6, fontweight="bold", color=C_V2A)
            ax.text(i + w, vals_2b[i] + 0.6, f"{vals_2b[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=6.6, fontweight="bold", color="#065F46")

        ax.set_xticks(x)
        ax.set_xticklabels(etapas, fontsize=8.0, fontweight="bold")
        ax.set_ylim(48, 102)
        if c == 0:
            ax.set_ylabel(f"[{fam}]\nF1-Macro (%)", fontsize=8.8, fontweight="bold")
        ax.set_title(tit_m, fontsize=9.8, fontweight="bold", pad=6)
        if idx_m == 0:
            ax.legend(frameon=False, loc="upper right", fontsize=7.4)

    fig.suptitle("Comparativa Completa por Familia y Arquitectura (Train -> Val -> Test -> Oro 927 -> Oro 492 | v1 vs. v2a vs. v2b)",
                 fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig13_multiparticion_por_familias_v1_vs_v2a_vs_v2b.png")


def fig14_boxplots_10folds(d):
    folds = d["folds"]
    res = d["resumen"]

    orden_df = res.sort_values("val_f1_macro", ascending=True).reset_index(drop=True)
    slugs = orden_df["slug"].tolist()
    labels_y = [
        f"{'v2a' if r['regimen']=='v2a_desbalanceada' else 'v2b'}: {NOMBRES_CORTOS[r['modelo']]}"
        for _, r in orden_df.iterrows()
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 9.6), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15]})
    y = np.arange(len(slugs))

    datos_box = []
    for sl in slugs:
        datos_box.append(folds[folds["slug"] == sl]["val_f1_macro"].values * 100.0)

    bp = ax1.boxplot(datos_box, positions=y, orientation="horizontal", widths=0.52, patch_artist=True, showfliers=False,
                     medianprops={"color": "#0F172A", "linewidth": 1.6},
                     whiskerprops={"color": "#475569", "linewidth": 1.0},
                     capprops={"color": "#475569", "linewidth": 1.0})
    for patch, (_, r) in zip(bp["boxes"], orden_df.iterrows()):
        patch.set_facecolor("#93C5FD" if r["regimen"] == "v2a_desbalanceada" else "#6EE7B7")
        patch.set_alpha(0.78)
        patch.set_edgecolor("#1E293B")

    rng = np.random.default_rng(42)
    for idx_y, vals_f in enumerate(datos_box):
        jit = rng.uniform(-0.14, 0.14, size=len(vals_f))
        ax1.scatter(vals_f, np.full_like(vals_f, idx_y) + jit, color="#334155", s=11, alpha=0.65, zorder=4)

    tests_v = orden_df["test_f1_macro"].values
    ax1.scatter(tests_v, y, color="#DC2626", marker="D", s=34, zorder=6, label="Prueba Interna (Test N=10,537)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_y, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(66.5, 85.0)
    ax1.set_xlabel("F1-Score Macro en Validación 10-Folds y Test (%)")
    ax1.set_title("A) Estabilidad 10-Folds vs. Prueba Interna (Test N=10,537)", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.4)

    # Panel B: Secuencia horizontal Train, Val, Test, Oro 927, Oro 492
    h = 0.14
    offs = [2 * h, h, 0.0, -h, -2 * h]
    cols_seq = [
        ("1. Train", "train_f1_macro", C_TRAIN),
        ("2. Val 10-CV", "val_f1_macro", C_VAL),
        ("3. Test (10,537)", "test_f1_macro", C_TEST),
        ("4. Oro 927 (ens. 10F)", "oro927_f1_ensamble10", C_ORO927),
        ("5. Oro 492 (ens. 10F)", "oro492_f1_ensamble10", C_ORO492),
    ]
    for off, (lbl_c, col_k, color_b) in zip(offs, cols_seq):
        ax2.barh(y + off, orden_df[col_k].values, height=h, color=color_b, label=lbl_c)
    for idx_y, (_, r) in enumerate(orden_df.iterrows()):
        mx = max(float(r["train_f1_macro"]), float(r["val_f1_macro"]), float(r["test_f1_macro"]))
        br = float(r["brecha_train_test"])
        ax2.text(mx + 0.6, idx_y, f"Δ(Tr−Te): +{br:.1f} pp", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#0F172A")
    ax2.set_xlim(50, 104)
    ax2.set_xlabel("F1-Score Macro por Partición (%)")
    ax2.set_title("B) Secuencia Multipartición Completa (Train -> Val -> Test -> Oro 927 -> Oro 492)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right", ncol=2, fontsize=8.0)

    fig.suptitle("Estabilidad Inter-Pliegue y Secuencia Multipartición de los 18 Modelos (Pasto v2a y v2b)", fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig14_estabilidad_10folds_boxplots_v2a_y_v2b.png")


def fig15_ranking_test(d):
    res = d["resumen"].sort_values("test_f1_macro", ascending=True).reset_index(drop=True)
    y = np.arange(len(res))
    h = 0.26
    labels_y = [
        f"#{len(res)-i}  {'v2a' if r['regimen']=='v2a_desbalanceada' else 'v2b'}: {NOMBRES_CORTOS[r['modelo']]}"
        for i, (_, r) in enumerate(res.iterrows())
    ]

    fig, ax = plt.subplots(figsize=(15.6, 10.6))
    ax.barh(y - h, res["val_f1_macro"], h, label="Validación Cruzada 10-CV (N=42,146)", color=C_VAL)
    ax.barh(y, res["test_f1_macro"], h, label="Prueba Interna Independiente (Test N=10,537) [Orden]", color=C_TEST)
    ax.barh(y + h, res["oro927_f1_ensamble10"], h, label="Estándar de Oro Humano Oficial (N=927, ens. 10F)", color=C_ORO927)

    for i, (_, r) in enumerate(res.iterrows()):
        mx = max(float(r["val_f1_macro"]), float(r["test_f1_macro"]), float(r["oro927_f1_ensamble10"]))
        txt = f"Test: {r['test_f1_macro']:.2f}%  |  Val: {r['val_f1_macro']:.2f}%  |  Oro 927: {r['oro927_f1_ensamble10']:.2f}%  |  Brecha Δ(Tr−Te): +{r['brecha_train_test']:.2f} pp"
        ax.text(mx + 0.45, i, txt, va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0F172A")

    ax.set_yticks(y)
    ax.set_yticklabels(labels_y, fontsize=8.4, fontweight="bold")
    ax.set_xlim(50, 109.5)
    ax.set_xlabel("F1-Score Macro (%)")
    ax.set_title("Ranking Global de los 18 Modelos Pasto v2 (Ordenado por Prueba Interna Test N=10,537)", fontsize=12.2, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.065), ncol=3, fontsize=8.8)

    plt.tight_layout()
    guardar_fig(fig, "fig15_ranking_global_18modelos_por_test_interno.png")


def fig16_ranking_oro(d):
    res = d["resumen"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 10.2))

    # Panel A: Ordenado por Oro 927 (ensamble 10F)
    r927 = res.sort_values(["oro927_f1_ensamble10", "oro492_f1_ensamble10"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(r927))
    h = 0.25
    lbl1 = [f"#{len(r927)-i} {'v2a' if r['regimen']=='v2a_desbalanceada' else 'v2b'}: {NOMBRES_CORTOS[r['modelo']]}" for i, (_, r) in enumerate(r927.iterrows())]
    ax1.barh(y - h, r927["oro927_f1_ensamble10"], h, label="Oro Oficial 927 (ens. 10F) [Orden]", color=C_ORO927)
    ax1.barh(y, r927["test_f1_macro"], h, label="Prueba Interna (Test 10,537)", color=C_TEST)
    ax1.barh(y + h, r927["val_f1_macro"], h, label="Validación 10-CV", color=C_VAL)
    for i, (_, r) in enumerate(r927.iterrows()):
        mx = max(float(r["oro927_f1_ensamble10"]), float(r["test_f1_macro"]), float(r["val_f1_macro"]))
        ax1.text(mx + 0.4, i, f"Oro927: {r['oro927_f1_ensamble10']:.2f}% | Test: {r['test_f1_macro']:.2f}%", va="center", fontsize=7.2, fontweight="bold", color="#064E3B")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbl1, fontsize=8.0, fontweight="bold")
    ax1.set_xlim(50, 99.5)
    ax1.set_xlabel("F1-Score Macro (%)")
    ax1.set_title("A) Ordenado por Oro Humano Oficial (N=927)\nTop 5 dominado por v2b Balanceada 1:1:1", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.06), ncol=3, fontsize=7.6)

    # Panel B: Ordenado por Oro 492 Balanceado (ensamble 10F)
    r492 = res.sort_values(["oro492_f1_ensamble10", "oro927_f1_ensamble10"], ascending=[True, True]).reset_index(drop=True)
    lbl2 = [f"#{len(r492)-i} {'v2a' if r['regimen']=='v2a_desbalanceada' else 'v2b'}: {NOMBRES_CORTOS[r['modelo']]}" for i, (_, r) in enumerate(r492.iterrows())]
    ax2.barh(y - h, r492["oro492_f1_ensamble10"], h, label="Oro Balanceado 492 (ens. 10F) [Orden]", color=C_V2B)
    ax2.barh(y, r492["oro927_f1_ensamble10"], h, label="Oro Oficial 927 (ens. 10F)", color=C_ORO927)
    ax2.barh(y + h, r492["test_f1_macro"], h, label="Prueba Interna (Test 10,537)", color=C_TEST)
    for i, (_, r) in enumerate(r492.iterrows()):
        mx = max(float(r["oro492_f1_ensamble10"]), float(r["oro927_f1_ensamble10"]), float(r["test_f1_macro"]))
        ax2.text(mx + 0.4, i, f"Oro492: {r['oro492_f1_ensamble10']:.2f}% | Oro927: {r['oro927_f1_ensamble10']:.2f}%", va="center", fontsize=7.2, fontweight="bold", color="#065F46")
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbl2, fontsize=8.0, fontweight="bold")
    ax2.set_xlim(50, 100.5)
    ax2.set_xlabel("F1-Score Macro (%)")
    ax2.set_title("B) Ordenado por Oro Balanceado (N=492)\nPodio: #1 v2b FFT+IFFT V6 (73.06%), #2 v2b Haar V9 (72.87%)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.06), ncol=3, fontsize=7.6)

    fig.suptitle("Ranking Global de Generalización Humana de los 18 Modelos (Oro Oficial N=927 y Oro Balanceado N=492)", fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig16_ranking_global_18modelos_por_oro_humano.png")


def fig17_auditoria_folds(d):
    flds = d["folds"]
    dev = d["part_v2"][d["part_v2"]["split"] == "dev"].copy()
    dev["n_pal"] = dev["text_limpio"].fillna("").astype(str).str.split().str.len()
    dev["es_corta15"] = dev["n_pal"] < 15

    xs = np.arange(1, 11)
    m12_a = [float(flds[(flds["slug"] == "v2a_desbalanceada_minilm_l12") & (flds["fold"] == fi)]["val_f1_macro"].iloc[0]) * 100 for fi in xs]
    v9_a = [float(flds[(flds["slug"] == "v2a_desbalanceada_haar_v9") & (flds["fold"] == fi)]["val_f1_macro"].iloc[0]) * 100 for fi in xs]
    prom_a = [float(flds[(flds["regimen"] == "v2a_desbalanceada") & (flds["fold"] == fi)]["val_f1_macro"].mean()) * 100 for fi in xs]
    prom_b = [float(flds[(flds["regimen"] == "v2b_balanceada") & (flds["fold"] == fi)]["val_f1_macro"].mean()) * 100 for fi in xs]
    svc_a = [float(flds[(flds["slug"] == "v2a_desbalanceada_svc") & (flds["fold"] == fi)]["val_f1_macro"].iloc[0]) * 100 for fi in xs]

    long_med = [float(dev[dev["fold"] == fi]["n_pal"].mean()) for fi in xs]
    pct_corta = [float(dev[dev["fold"] == fi]["es_corta15"].mean() * 100) for fi in xs]
    pct_33 = [float((dev[dev["fold"] == fi]["concordancia_7b9b"] == "3/3").mean() * 100) for fi in xs]
    pct_23 = [float((dev[dev["fold"] == fi]["concordancia_7b9b"] == "2/3").mean() * 100) for fi in xs]
    pct_emp = [100.0 - a - b for a, b in zip(pct_33, pct_23)]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15.4, 9.6))

    # A: Val F1 por pliegue
    ax1.plot(xs, m12_a, "o-", color=C_V2A, lw=2.0, label="MiniLM-L12 (v2a)")
    ax1.plot(xs, v9_a, "^-", color=C_V2B, lw=1.9, label="Wavelet Haar V9 (v2a)")
    ax1.plot(xs, prom_a, "s--", color="#1E293B", lw=1.7, label="Promedio 9 modelos (v2a)")
    ax1.plot(xs, prom_b, "d:", color=C_TEST, lw=1.7, label="Promedio 9 modelos (v2b)")
    ax1.plot(xs, svc_a, "x-.", color="#DC2626", lw=1.6, label="TF-IDF LinearSVC (v2a)")
    ax1.set_xticks(xs)
    ax1.set_ylim(72, 85)
    ax1.set_xlabel("Pliegue de Validación (Fold)")
    ax1.set_ylabel("F1-Macro Validación (%)")
    ax1.set_title("A) Desempeño por Pliegue en Pasto v2 (Estabilidad Inter-Fold)", fontweight="bold", pad=8)
    ax1.legend(frameon=False, loc="lower right", ncol=2, fontsize=7.6)

    # B: Complejidad léxica por pliegue
    ax2.bar(xs, long_med, width=0.52, color="#60A5FA", label="Longitud media (palabras)")
    ax2.set_xticks(xs)
    ax2.set_ylim(max(0, min(long_med) - 6), max(long_med) + 5)
    ax2.set_xlabel("Pliegue de Validación (Fold)")
    ax2.set_ylabel("Palabras por reseña", color="#1D4ED8", fontweight="bold")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xs, pct_corta, "D-", color="#B45309", lw=2.0, ms=5.5, label="% Cortas (<15 palabras)")
    ax2_r.set_ylim(min(pct_corta) - 3, max(pct_corta) + 3)
    ax2_r.set_ylabel("% Reseñas cortas (<15 palabras)", color="#B45309", fontweight="bold")
    ax2.set_title("B) Homogeneidad Léxica por Pliegue tras Limpieza v2", fontweight="bold", pad=8)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=7.8)

    # C: Certeza docente por pliegue (3/3 vs 2/3)
    ax3.bar(xs, pct_33, width=0.68, color="#10B981", label="Consenso Unánime (3/3)")
    ax3.bar(xs, pct_23, width=0.68, bottom=pct_33, color="#F59E0B", label="Mayoría Simple (2/3)")
    ax3.bar(xs, pct_emp, width=0.68, bottom=np.array(pct_33) + np.array(pct_23), color="#EF4444", label="Empate 3 vías")
    ax3.set_xticks(xs)
    ax3.set_ylim(85, 100.5)
    ax3.set_xlabel("Pliegue de Validación (Fold)")
    ax3.set_ylabel("Proporción en pliegue (%)")
    ax3.set_title(f"C) Certeza Docente por Pliegue (Unanimidad media = {np.mean(pct_33):.2f}%)", fontweight="bold", pad=8)
    ax3.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.8)

    # D: Correlación desacuerdo docente vs Val F1-Macro
    lr = linregress(pct_23, prom_a)
    ax4.scatter(pct_23, prom_a, s=55, color="#1E3A8A", zorder=5)
    offsets_lbl = {
        1: (5, -4), 2: (5, -2), 3: (5, 4), 4: (5, 4), 5: (-18, 6),
        6: (-18, -11), 7: (6, 5), 8: (-6, 6), 9: (5, -2), 10: (-22, -10),
    }
    for fi, x_v, y_v in zip(xs, pct_23, prom_a):
        dx, dy = offsets_lbl.get(int(fi), (4, 4))
        ax4.annotate(f"F{fi}", (x_v, y_v), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.0, fontweight="bold", color="#0F172A")
    x_line = np.linspace(min(pct_23) - 0.1, max(pct_23) + 0.1, 50)
    ax4.plot(x_line, lr.slope * x_line + lr.intercept, "--", color="#DC2626", lw=1.6,
             label=f"Regresión lineal: r = {lr.rvalue:.3f} (p = {lr.pvalue:.3f})")
    ax4.set_xlim(min(pct_23) - 0.15, max(pct_23) + 0.16)
    ax4.set_xlabel("% Reseñas con Desacuerdo Docente (2/3)")
    ax4.set_ylabel("F1-Macro Promedio 9 Modelos v2a (%)")
    ax4.set_title("D) Relación entre Desacuerdo 2/3 y Desempeño de Validación", fontweight="bold", pad=8)
    ax4.legend(frameon=False, loc="best", fontsize=8.4)

    fig.suptitle("Auditoría Integral de los 10 Pliegues Estratificados — Pasto v2 (42,146 reseñas de desarrollo)", fontsize=12.6, fontweight="bold", y=0.995)
    plt.tight_layout()
    guardar_fig(fig, "fig17_auditoria_10folds_pasto_v2.png")


def fig18_certeza_por_clase(d):
    m = d["c52"].merge(d["p52"], on="idx", how="inner")
    clases = ["Positivo", "Neutral", "Negativo"]

    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    x_pos = []
    tick_lbls = []
    u_33, u_23, u_emp = [], [], []
    col_u = []

    for i, cls in enumerate(clases):
        for j, (ver, col_v, col_c, c_ver) in enumerate([
            ("v1 (Sin ctx)", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b", "#64748B"),
            ("v2 (CON ctx)", "voto_ensamble_7b9b", "concordancia_7b9b", "#10B981"),
        ]):
            sub = m[m[col_v] == cls]
            n = len(sub)
            p33 = float((sub[col_c] == "3/3").mean() * 100.0)
            p23 = float((sub[col_c] == "2/3").mean() * 100.0)
            pemp = max(0.0, 100.0 - p33 - p23)
            pos = i * 2.5 + j * 0.9
            x_pos.append(pos)
            tick_lbls.append(f"{cls}\n{ver}\n(n={n:,})")
            u_33.append(p33)
            u_23.append(p23)
            u_emp.append(pemp)
            col_u.append("#059669" if j == 1 else "#64748B")

    x_arr = np.array(x_pos)
    ax.bar(x_arr, u_33, width=0.72, color=col_u, label="Consenso Unánime (3/3) [Gris=v1 | Verde=v2]")
    ax.bar(x_arr, u_23, width=0.72, bottom=u_33, color="#F59E0B", label="Mayoría Simple (2/3 Discrepancia)")
    ax.bar(x_arr, u_emp, width=0.72, bottom=np.array(u_33) + np.array(u_23), color="#EF4444", label="Empate 3 vías")

    for xp, p33, p23, pe in zip(x_arr, u_33, u_23, u_emp):
        ax.text(xp, p33 / 2, f"{p33:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        if p23 >= 4.0:
            ax.text(xp, p33 + p23 / 2, f"{p23:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")
        if pe >= 2.0:
            ax.text(xp, p33 + p23 + pe / 2, f"{pe:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")

    ax.set_xticks(x_arr)
    ax.set_xticklabels(tick_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 121)
    ax.set_ylabel("Proporción dentro de cada clase en 52,683 reseñas (%)")
    ax.set_title("Composición de Certeza Docente por Clase: Pasto v1 (Sin Contexto) vs. Pasto v2 (CON Contexto)",
                 fontsize=11.6, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.6)
    ax.text(
        0.5, 0.90,
        f"Positivo sube unanimidad {u_33[0]:.1f}% -> {u_33[1]:.1f}%  |  Negativo sube {u_33[4]:.1f}% -> {u_33[5]:.1f}%  |  "
        f"Neutral reduce casos ambiguos de {len(m[m['v1_voto_ensamble_7b9b']=='Neutral']):,} a {len(m[m['voto_ensamble_7b9b']=='Neutral']):,}",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#D97706"),
    )

    plt.tight_layout()
    guardar_fig(fig, "fig18_certeza_docente_por_clase_v1_vs_v2.png")


def fig19_nemenyi_y_wilcoxon(d):
    flds = d["folds"]
    sub = flds[flds["regimen"] == "v2a_desbalanceada"]
    piv = sub.pivot(index="fold", columns="modelo", values="val_f1_macro") * 100.0
    modelos_list = [m for m, _ in ORDEN_MODELOS]
    piv = piv[modelos_list]

    # Rangos por pliegue (1 = mejor F1)
    ranks = np.array([rankdata(-piv.iloc[i].values, method="average") for i in range(len(piv))])
    mean_ranks = ranks.mean(axis=0)
    ord_idx = np.argsort(mean_ranks)
    modelos_ord = [modelos_list[i] for i in ord_idx]
    ranks_ord = ranks[:, ord_idx]
    mr_ord = mean_ranks[ord_idx]

    N, k = ranks_ord.shape
    stat_f, p_f = friedmanchisquare(*[piv[m].values for m in modelos_ord])
    q_alpha = float(studentized_range.ppf(0.95, k, np.inf)) / math.sqrt(2.0)
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * N))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 6.9), gridspec_kw={"width_ratios": [0.95, 1.20]})
    y = np.arange(k)
    col_fam = []
    for m in modelos_ord:
        if "TF-IDF" in m:
            col_fam.append("#0F766E")
        elif any(x in m for x in ("Fourier", "Haar", "FFT+IFFT")):
            col_fam.append("#D97706")
        else:
            col_fam.append("#2563EB")

    r_min = np.min(ranks_ord, axis=0)
    r_max = np.max(ranks_ord, axis=0)
    for i in range(k):
        ax1.errorbar(mr_ord[i], i, xerr=[[max(0.0, mr_ord[i] - r_min[i])], [max(0.0, r_max[i] - mr_ord[i])]],
                     fmt="o", color=col_fam[i], ecolor=col_fam[i], elinewidth=1.8, capsize=3.5, ms=7.0, zorder=5)
        ax1.text(max(r_max[i], mr_ord[i]) + 0.22, i, f"{mr_ord[i]:.2f}", va="center", fontsize=8.0, fontweight="bold", color=col_fam[i])

    # Barra CD Nemenyi abajo
    ax1.errorbar(1.0 + cd / 2.0, k - 0.15, xerr=cd / 2.0, fmt="none", ecolor="#DC2626", elinewidth=2.4, capsize=5, zorder=6)
    ax1.text(1.0 + cd / 2.0, k + 0.12, f"Diferencia Crítica Nemenyi (CD = {cd:.2f} rangos, α=0.05)",
             ha="center", va="top", fontsize=8.0, fontweight="bold", color="#B91C1C")
    from matplotlib.lines import Line2D
    fam_handles = [
        Line2D([0], [0], marker="o", color="#2563EB", lw=1.8, label="Transformer"),
        Line2D([0], [0], marker="o", color="#D97706", lw=1.8, label="Híbrido Espectral"),
        Line2D([0], [0], marker="o", color="#0F766E", lw=1.8, label="Clásico TF-IDF"),
    ]
    ax1.legend(handles=fam_handles, frameon=False, loc="upper right", fontsize=8.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels([NOMBRES_CORTOS[m] for m in modelos_ord], fontsize=8.4, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_ylim(k + 0.55, -0.6)
    ax1.set_xlim(0.5, k + 1.0)
    ax1.set_xticks(range(1, k + 1))
    ax1.set_xlabel("Rango Promedio en los 10 Pliegues (1 = Mejor Desempeño)")
    ax1.set_title(f"A) Friedman + Nemenyi en Pasto v2a (k={k}, N={N}, χ²={stat_f:.1f}, p={p_f:.1e})", fontweight="bold", pad=10)

    # Panel B: Matriz pareada 9x9 — sup: Delta de Cliff, inf: -log10(p_Holm) de Wilcoxon
    mat_sup = np.full((k, k), np.nan)
    mat_inf = np.full((k, k), np.nan)
    mat_sig = np.zeros((k, k), dtype=bool)
    pvals_raw = []
    pares = []
    for i in range(k):
        for j in range(i + 1, k):
            a = piv[modelos_ord[i]].values
            b = piv[modelos_ord[j]].values
            try:
                _, pv = wilcoxon(a, b, alternative="two-sided")
            except Exception:
                pv = 1.0
            pvals_raw.append(float(pv))
            pares.append((i, j))

    # Corrección Holm-Bonferroni
    ord_p = np.argsort(pvals_raw)
    p_holm = np.empty(len(pvals_raw))
    m_tot = len(pvals_raw)
    run_max = 0.0
    for rk, pid in enumerate(ord_p):
        adj = min(1.0, pvals_raw[pid] * (m_tot - rk))
        run_max = max(run_max, adj)
        p_holm[pid] = run_max

    for idx_p, (i, j) in enumerate(pares):
        a = piv[modelos_ord[i]].values
        b = piv[modelos_ord[j]].values
        diff = a[:, None] - b[None, :]
        delta = float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(a) * len(b)))
        mat_sup[i, j] = delta
        ph = max(float(p_holm[idx_p]), 1e-4)
        mat_inf[j, i] = -math.log10(ph)
        mat_sig[j, i] = p_holm[idx_p] < 0.05

    ax2.imshow(np.zeros((k, k)), cmap="Greys", vmin=0, vmax=8)
    im_sup = ax2.imshow(np.ma.masked_invalid(mat_sup), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    im_inf = ax2.imshow(np.ma.masked_invalid(mat_inf), cmap="YlOrRd", vmin=0.0, vmax=1.8)
    for i in range(k):
        for j in range(k):
            if i == j:
                ax2.text(j, i, "—", ha="center", va="center", fontsize=8.5, color="#475569")
            elif i < j:
                v = mat_sup[i, j]
                ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.3, fontweight="bold",
                         color="white" if abs(v) > 0.72 else "#0F172A")
            else:
                v = mat_inf[i, j]
                st = "*" if mat_sig[i, j] else ""
                ax2.text(j, i, f"{v:.1f}{st}", ha="center", va="center", fontsize=7.3, fontweight="bold",
                         color="white" if v > 1.25 else "#0F172A")

    cort_lbls = [NOMBRES_CORTOS[m] for m in modelos_ord]
    ax2.set_xticks(range(k))
    ax2.set_yticks(range(k))
    ax2.set_xticklabels(cort_lbls, rotation=38, ha="right", fontsize=7.6, fontweight="bold")
    ax2.set_yticklabels(cort_lbls, fontsize=7.6, fontweight="bold")
    ax2.set_title("B) Matriz Pareada (36 Contrastes v2a): Sup = Cliff δ | Inf = -log10(p_Holm)", fontweight="bold", pad=10)
    ax2.grid(False)
    cax1 = ax2.inset_axes([1.03, 0.54, 0.032, 0.44])
    cax2 = ax2.inset_axes([1.03, 0.02, 0.032, 0.44])
    cbar1 = fig.colorbar(im_sup, cax=cax1)
    cbar1.set_label("Sup: Delta Cliff δ", fontsize=7.8)
    cbar2 = fig.colorbar(im_inf, cax=cax2)
    cbar2.set_label("Inf: -log10(p_Holm)", fontsize=7.8)

    fig.suptitle("Pruebas No Paramétricas de Comparación Múltiple — Pasto v2a (10 Pliegues Estratificados)", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    guardar_fig(fig, "fig19_nemenyi_y_wilcoxon_cliff_pasto_v2.png")


def rope_nadeau_bengio(a, b, rope=0.5, rho=1.0 / 9.0):
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diffs)
    mu = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = max(sd * math.sqrt(1.0 / n + rho), 1e-9)
    df = n - 1
    p_b_gt_a = float(t_dist.cdf(-rope, df=df, loc=mu, scale=se)) * 100.0
    p_a_gt_b = float(1.0 - t_dist.cdf(rope, df=df, loc=mu, scale=se)) * 100.0
    p_rope = max(0.0, 100.0 - p_a_gt_b - p_b_gt_a)
    return p_a_gt_b, p_rope, p_b_gt_a


def fig20_bayesiano_rope(d):
    flds = d["folds"]
    a_piv = (flds[flds["regimen"] == "v2a_desbalanceada"].pivot(index="fold", columns="modelo", values="val_f1_macro") * 100.0)
    b_o927 = (flds.pivot(index="fold", columns="slug", values="oro927_f1_macro") * 100.0)
    b_o492 = (flds.pivot(index="fold", columns="slug", values="oro492_f1_macro") * 100.0)

    contrastes = [
        ("v2a 10-CV: MiniLM-L12 vs. Wavelet Haar V9", a_piv["MiniLM-L12 (p=0.25)"], a_piv["Wavelet Haar 1D (V9, p=0.15)"]),
        ("v2a 10-CV: MiniLM-L12 vs. FFT+IFFT V6", a_piv["MiniLM-L12 (p=0.25)"], a_piv["FFT+IFFT Aprendible (V6, lr_spec=1e-2)"]),
        ("v2a 10-CV: Wavelet Haar V9 vs. FFT+IFFT V6", a_piv["Wavelet Haar 1D (V9, p=0.15)"], a_piv["FFT+IFFT Aprendible (V6, lr_spec=1e-2)"]),
        ("v2a 10-CV: Wavelet Haar V9 vs. Fourier 1D V2", a_piv["Wavelet Haar 1D (V9, p=0.15)"], a_piv["Fourier FNet 1D (V2, Kc=64, p=0.15)"]),
        ("v2a 10-CV: Wavelet Haar V9 vs. MiniLM-L6", a_piv["Wavelet Haar 1D (V9, p=0.15)"], a_piv["MiniLM-L6 (p=0.20)"]),
        ("v2a 10-CV: MiniLM-L12 vs. DistilBERT", a_piv["MiniLM-L12 (p=0.25)"], a_piv["DistilBERT (p=0.30)"]),
        ("v2a 10-CV: MiniLM-L12 vs. TF-IDF LinearSVC", a_piv["MiniLM-L12 (p=0.25)"], a_piv["TF-IDF LinearSVC (10k, C=0.1)"]),
        ("v2a 10-CV: Wavelet Haar V9 vs. TF-IDF LinearSVC", a_piv["Wavelet Haar 1D (V9, p=0.15)"], a_piv["TF-IDF LinearSVC (10k, C=0.1)"]),
        ("v2a 10-CV: TF-IDF LinearSVC vs. TF-IDF RL", a_piv["TF-IDF LinearSVC (10k, C=0.1)"], a_piv["TF-IDF RL (25k, C=0.5)"]),
        ("v2a 10-CV: TF-IDF LinearSVC vs. ComplementNB", a_piv["TF-IDF LinearSVC (10k, C=0.1)"], a_piv["TF-IDF ComplementNB (10k, a=0.5)"]),
        ("Oro 927 (10F): MiniLM-L12 v2b vs. v2a", b_o927["v2b_balanceada_minilm_l12"], b_o927["v2a_desbalanceada_minilm_l12"]),
        ("Oro 492 (10F): FFT+IFFT V6 v2b vs. v2a", b_o492["v2b_balanceada_fft_ifft_v6"], b_o492["v2a_desbalanceada_fft_ifft_v6"]),
    ]

    fig, ax = plt.subplots(figsize=(14.8, 7.6))
    y = np.arange(len(contrastes))
    p_sup, p_rop, p_inf = [], [], []
    for _, va, vb in contrastes:
        s, rp, inf = rope_nadeau_bengio(va.values, vb.values)
        p_sup.append(s)
        p_rop.append(rp)
        p_inf.append(inf)

    ax.barh(y, p_sup, height=0.62, color="#10B981", label="P(A > B) [Superioridad Práctica]")
    ax.barh(y, p_rop, height=0.62, left=p_sup, color="#3B82F6", label="P(ROPE ±0.5 pp) [Equivalencia Práctica]")
    ax.barh(y, p_inf, height=0.62, left=np.array(p_sup) + np.array(p_rop), color="#EF4444", label="P(B > A) [Inferioridad]")

    for i, (s, rp, inf) in enumerate(zip(p_sup, p_rop, p_inf)):
        if s >= 7.0:
            ax.text(s / 2, i, f"{s:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        if rp >= 7.0:
            ax.text(s + rp / 2, i, f"{rp:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        if inf >= 7.0:
            ax.text(s + rp + inf / 2, i, f"{inf:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")

    ax.axhline(9.5, color="#1E293B", linestyle="--", linewidth=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in contrastes], fontsize=8.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilidad Posterior Bayesiana (%) [Modelo Nadeau-Bengio + t de Student, df=9, ROPE=±0.5 pp]")
    ax.set_title("Inferencia Bayesiana con Región de Equivalencia Práctica (ROPE = ±0.5 pp) en Pasto v2",
                 fontsize=12.0, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.8)

    plt.tight_layout()
    guardar_fig(fig, "fig20_analisis_bayesiano_rope_pasto_v2.png")


def main():
    d = cargar_todo()
    fig11_multiparticion_interna(d)
    fig12_multiparticion_con_oro(d)
    fig13_por_familias(d)
    fig14_boxplots_10folds(d)
    fig15_ranking_test(d)
    fig16_ranking_oro(d)
    fig17_auditoria_folds(d)
    fig18_certeza_por_clase(d)
    fig19_nemenyi_y_wilcoxon(d)
    fig20_bayesiano_rope(d)
    print(f"✓ 10 figuras adicionales (fig11..fig20, 300 DPI) generadas en:\n  - {DIR_OUT_REU}\n  - {DIR_OUT_RES}")


if __name__ == "__main__":
    main()
