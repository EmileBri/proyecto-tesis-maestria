#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Punto 4A (Fase 3 - Análisis final OOD): Fusiona las predicciones locales de los
3 motores v5.0 (Fourier FNet 1D, MiniLM-L12, TF-IDF + LinearSVC) y v4.0 histórico
con las etiquetas de referencia del Ensamble Maestro 7B-9B (Qwen2.5-7B + Llama-3.1-8B +
Gemma-2-9B) generadas en Colab A100 sobre las 4,000 reseñas de 4 familias agrícolas.

Produce tablas CSV (utf-8-sig), libro Excel multihoja y 2 figuras 300 DPI.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

RAIZ = Path(__file__).resolve().parents[2]
OUT_DIR = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "03_EVALUACION_OOD_4FAMILIAS"
FIG_DIR = OUT_DIR / "figuras_300dpi"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASES = ["Negativo", "Neutral", "Positivo"]
FAMILIAS_ORDEN = [
    "Semillas de Césped",
    "Fertilizantes y Nutrientes",
    "Tierras, Compost y Sustratos",
    "Control de Plagas y Repelentes",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def estilizar_hoja(ws, df, titulo=None):
    header_fill = PatternFill("solid", fgColor="1E3A2F")
    zebra_fill = PatternFill("solid", fgColor="F4F7F5")
    title_font = Font(name="Arial", size=12, bold=True, color="1E3A2F")
    header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Arial", size=10, color="1E293B")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    start_row = 1
    if titulo:
        ws.cell(row=1, column=1, value=titulo).font = title_font
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(1, len(df.columns)))
        start_row = 3

    for c_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for r_idx, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            cell.border = border
            if (r_idx - start_row) % 2 == 0:
                cell.fill = zebra_fill
            if isinstance(val, (int, float, np.integer, np.floating)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    for c_idx, col_name in enumerate(df.columns, start=1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].astype(str).tolist()])
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 48)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)


def graficar_transferencia_vs_7b9b(df_vs_7b, ruta_salida):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    etiquetas_x = [
        "Semillas Césped\n(In-Domain)",
        "Fertilizantes y\nNutrientes (OOD)",
        "Tierras, Compost\ny Sustratos (OOD)",
        "Control Plagas y\nRepelentes (OOD)",
    ]
    x = np.arange(len(FAMILIAS_ORDEN))
    w = 0.20

    modelos_plot = [
        ("Fourier FNet 1D (Kc=64, p=0.15)", "#15803D", "Fourier FNet 1D (Kc=64)"),
        ("MiniLM-L12 (p=0.25)", "#1D4ED8", "MiniLM-L12 (p=0.25)"),
        ("TF-IDF + LinearSVC (10k, C=0.1)", "#D97706", "TF-IDF + LinearSVC (10k)"),
        ("Proxy por estrellas (1-2/3/4-5)", "#94A3B8", "Proxy estrellas (1-2/3/4-5)"),
    ]

    for idx_m, (m_key, color, label) in enumerate(modelos_plot):
        sub = df_vs_7b[df_vs_7b["modelo"] == m_key].set_index("familia").loc[FAMILIAS_ORDEN]
        vals = sub["f1_macro_vs_7b9b_pct"].values
        offs = x + (idx_m - 1.5) * w
        bars = ax1.bar(offs, vals, width=w * 0.92, color=color, edgecolor="white", linewidth=0.7, label=label)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.axvline(0.5, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(0.54, 96.5, "Dominios nunca vistos (OOD) ->", fontsize=8.4, fontweight="bold", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas_x, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(40, 102)
    ax1.set_ylabel("F1-Macro contra Ensamble 7B-9B (%)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_title("A) Transferencia OOD (n = 1,000/familia) vs. Ensamble 7B-9B", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)

    # Panel B: Retención relativa de F1 respecto a In-Domain (Semillas) — caída en puntos porcentuales en OOD
    f_df = df_vs_7b[df_vs_7b["modelo"] == "Fourier FNet 1D (Kc=64, p=0.15)"].set_index("familia").loc[FAMILIAS_ORDEN]
    m_df = df_vs_7b[df_vs_7b["modelo"] == "MiniLM-L12 (p=0.25)"].set_index("familia").loc[FAMILIAS_ORDEN]
    s_df = df_vs_7b[df_vs_7b["modelo"] == "TF-IDF + LinearSVC (10k, C=0.1)"].set_index("familia").loc[FAMILIAS_ORDEN]

    ax2.plot(x, f_df["f1_macro_vs_7b9b_pct"], marker="o", linewidth=2.4, markersize=7.5, color="#15803D", label="Fourier FNet 1D (6.85 ms)")
    ax2.plot(x, m_df["f1_macro_vs_7b9b_pct"], marker="s", linewidth=2.2, markersize=6.8, color="#1D4ED8", linestyle="--", label="MiniLM-L12 (14.85 ms)")
    ax2.plot(x, s_df["f1_macro_vs_7b9b_pct"], marker="^", linewidth=2.0, markersize=7.0, color="#D97706", linestyle="-.", label="TF-IDF + LinearSVC (1.15 ms)")

    for i in range(len(x)):
        vf = f_df["f1_macro_vs_7b9b_pct"].iloc[i]
        vm = m_df["f1_macro_vs_7b9b_pct"].iloc[i]
        vs = s_df["f1_macro_vs_7b9b_pct"].iloc[i]
        ax2.annotate(f"{vm:.1f}%", (x[i], vm), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold", color="#1D4ED8")
        ax2.annotate(f"{vf:.1f}%", (x[i], vf), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, fontweight="bold", color="#15803D")
        ax2.annotate(f"{vs:.1f}%", (x[i], vs), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, fontweight="bold", color="#B45309")

    ax2.axvline(0.5, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Semillas\n(In-Dom)", "Fertiliz.\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)"], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(60, 96)
    ax2.set_ylabel("F1-Macro vs. Ensamble 7B-9B (%)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_title("B) Estabilidad semántica al cambiar de insumo", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)

    plt.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_intermodelo_y_estrellas(df_inter, df_est, ruta_salida):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)

    etiquetas_x = ["Semillas\n(In-Domain)", "Fertilizantes\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)"]
    x = np.arange(len(FAMILIAS_ORDEN))

    # Panel A: Acuerdo exacto Fourier vs MiniLM y consenso Qwen-7B = Llama-8B
    sub_i = df_inter.set_index("familia").loc[FAMILIAS_ORDEN]
    w = 0.34
    b1 = ax1.bar(x - w / 2, sub_i["acuerdo_fourier_vs_minilm_pct"], width=w, color="#15803D", label="Acuerdo exacto Fourier 1D = MiniLM-L12 (%)")
    b2 = ax1.bar(x + w / 2, sub_i["acuerdo_qwen_llama_pct"], width=w, color="#475569", label="Consenso directo Qwen-7B = Llama-8B (%)")
    for bar in b1:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#14532D")
    for bar in b2:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#334155")

    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas_x, fontsize=9.0, fontweight="bold")
    ax1.set_ylim(50, 104)
    ax1.set_ylabel("Porcentaje (%)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_title("A) Consistencia Fourier 1D vs. MiniLM-L12 y consenso docente", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    # Panel B: Comparación de exactitud frente al proxy de estrellas (continuidad con prueba del 12 nov)
    w2 = 0.20
    m_est = [
        ("Ensamble Maestro 7B-9B", "#475569", "Ensamble 7B-9B"),
        ("Fourier FNet 1D (Kc=64, p=0.15)", "#15803D", "Fourier FNet 1D"),
        ("MiniLM-L12 (p=0.25)", "#1D4ED8", "MiniLM-L12"),
        ("TF-IDF + RL (v4.0 histórico)", "#94A3B8", "TF-IDF + RL (v4.0)"),
    ]
    for idx_m, (m_key, color, label) in enumerate(m_est):
        sub = df_est[df_est["modelo"] == m_key].set_index("familia").loc[FAMILIAS_ORDEN]
        vals = sub["exactitud_vs_estrellas_pct"].values
        offs = x + (idx_m - 1.5) * w2
        bars = ax2.bar(offs, vals, width=w2 * 0.92, color=color, edgecolor="white", linewidth=0.7, label=label)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A")

    ax2.set_xticks(x)
    ax2.set_xticklabels(etiquetas_x, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(50, 96)
    ax2.set_ylabel("Concordancia con proxy por estrellas (%)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_title("B) Contraste frente al proxy por estrellas (1-2 / 3 / 4-5)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)

    plt.tight_layout()
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print("=== PUNTO 4A (FASE 3): ANÁLISIS CONSOLIDADO OOD (4,000 RESEÑAS x 4 FAMILIAS) ===")

    df_loc = pd.read_csv(OUT_DIR / "muestra_ood_4000_local.csv")
    df_7b = pd.read_csv(OUT_DIR / "muestra_ood_4000_ensamble_7b9b.csv")

    df = df_loc.merge(
        df_7b.drop(columns=[c for c in ["familia_corta", "categoria_tesis"] if c in df_7b.columns]),
        on="ood_id",
        how="inner",
    )
    assert len(df) == 4000, f"Esperadas 4,000 filas fusionadas, obtenidas {len(df)}"
    assert df["voto_ensamble_7b9b"].notna().all()

    # Guardar dataset maestro completo
    df.to_csv(OUT_DIR / "muestra_ood_4000_etiquetada_completa.csv", index=False, encoding="utf-8-sig")

    modelos_eval = [
        ("pred_fourier_1d", "Fourier FNet 1D (Kc=64, p=0.15)"),
        ("pred_minilm_l12", "MiniLM-L12 (p=0.25)"),
        ("pred_linearsvc", "TF-IDF + LinearSVC (10k, C=0.1)"),
        ("pred_tfidf_rl_v4", "TF-IDF + RL (v4.0 histórico)"),
        ("polaridad_proxy", "Proxy por estrellas (1-2/3/4-5)"),
    ]

    # 1. Evaluación contra Ensamble Maestro 7B-9B (referencia sin sesgo de estrellas)
    filas_7b = []
    for fam in FAMILIAS_ORDEN + ["Promedio 3 Familias OOD (n=3,000)"]:
        if fam.startswith("Promedio"):
            sub = df[df["tipo_dominio"] == "OOD"]
            dom = "OOD_Global"
        else:
            sub = df[df["familia_corta"] == fam]
            dom = sub["tipo_dominio"].iloc[0]

        y_ref = sub["voto_ensamble_7b9b"]
        consenso_ql = (sub["qwen_7b_etiqueta"] == sub["llama_8b_etiqueta"]).mean() * 100.0
        for col, m_nom in modelos_eval:
            y_p = sub[col]
            _, _, f1_c, _ = precision_recall_fscore_support(y_ref, y_p, labels=CLASES, zero_division=0)
            filas_7b.append({
                "familia": fam,
                "tipo_dominio": dom,
                "n_muestra": len(sub),
                "modelo": m_nom,
                "f1_macro_vs_7b9b_pct": round(f1_score(y_ref, y_p, average="macro", labels=CLASES) * 100.0, 2),
                "exactitud_vs_7b9b_pct": round(accuracy_score(y_ref, y_p) * 100.0, 2),
                "kappa_vs_7b9b": round(cohen_kappa_score(y_ref, y_p), 4),
                "f1_negativo_pct": round(float(f1_c[0]) * 100.0, 2),
                "f1_neutral_pct": round(float(f1_c[1]) * 100.0, 2),
                "f1_positivo_pct": round(float(f1_c[2]) * 100.0, 2),
                "acuerdo_qwen_llama_pct": round(consenso_ql, 2),
            })
    df_vs_7b = pd.DataFrame(filas_7b)

    # 2. Evaluación contra Proxy de Estrellas (continuidad con prueba del 12 nov + inclusión de 7B-9B)
    modelos_est = [("voto_ensamble_7b9b", "Ensamble Maestro 7B-9B")] + modelos_eval[:-1]
    filas_est = []
    for fam in FAMILIAS_ORDEN + ["Promedio 3 Familias OOD (n=3,000)"]:
        sub = df[df["tipo_dominio"] == "OOD"] if fam.startswith("Promedio") else df[df["familia_corta"] == fam]
        y_est = sub["polaridad_proxy"]
        for col, m_nom in modelos_est:
            y_p = sub[col]
            filas_est.append({
                "familia": fam,
                "n_muestra": len(sub),
                "modelo": m_nom,
                "exactitud_vs_estrellas_pct": round(accuracy_score(y_est, y_p) * 100.0, 2),
                "f1_macro_vs_estrellas_pct": round(f1_score(y_est, y_p, average="macro", labels=CLASES) * 100.0, 2),
                "kappa_vs_estrellas": round(cohen_kappa_score(y_est, y_p), 4),
                "pred_pos_pct": round((y_p == "Positivo").mean() * 100.0, 1),
                "pred_neu_pct": round((y_p == "Neutral").mean() * 100.0, 1),
                "pred_neg_pct": round((y_p == "Negativo").mean() * 100.0, 1),
            })
    df_vs_est = pd.DataFrame(filas_est)

    # 3. Consistencia inter-modelo (Fourier 1D vs MiniLM-L12 y McNemar vs LinearSVC contra referencia 7B-9B)
    filas_inter = []
    for fam in FAMILIAS_ORDEN + ["Promedio 3 Familias OOD (n=3,000)"]:
        sub = df[df["tipo_dominio"] == "OOD"] if fam.startswith("Promedio") else df[df["familia_corta"] == fam]
        y_ref = sub["voto_ensamble_7b9b"].values
        pf = sub["pred_fourier_1d"].values
        pm = sub["pred_minilm_l12"].values
        ps = sub["pred_linearsvc"].values

        # McNemar Fourier vs LinearSVC (contra 7B-9B)
        ok_f = (pf == y_ref)
        ok_s = (ps == y_ref)
        ok_m = (pm == y_ref)
        n10_fs = int(np.sum(ok_f & ~ok_s))
        n01_fs = int(np.sum(~ok_f & ok_s))
        p_fs = float(binomtest(min(n10_fs, n01_fs), n10_fs + n01_fs, 0.5).pvalue) if (n10_fs + n01_fs) > 0 else 1.0

        n10_fm = int(np.sum(ok_f & ~ok_m))
        n01_fm = int(np.sum(~ok_f & ok_m))
        p_fm = float(binomtest(min(n10_fm, n01_fm), n10_fm + n01_fm, 0.5).pvalue) if (n10_fm + n01_fm) > 0 else 1.0

        filas_inter.append({
            "familia": fam,
            "n_muestra": len(sub),
            "acuerdo_qwen_llama_pct": round((sub["qwen_7b_etiqueta"] == sub["llama_8b_etiqueta"]).mean() * 100.0, 2),
            "acuerdo_fourier_vs_minilm_pct": round(np.mean(pf == pm) * 100.0, 2),
            "kappa_fourier_vs_minilm": round(cohen_kappa_score(pf, pm), 4),
            "fourier_gana_a_svc": n10_fs,
            "svc_gana_a_fourier": n01_fs,
            "p_mcnemar_fourier_vs_svc": round(p_fs, 6),
            "fourier_gana_a_minilm": n10_fm,
            "minilm_gana_a_fourier": n01_fm,
            "p_mcnemar_fourier_vs_minilm": round(p_fm, 6),
        })
    df_inter = pd.DataFrame(filas_inter)

    # 4. Distribución de clases del Ensamble 7B-9B por familia
    filas_dist = []
    for fam in FAMILIAS_ORDEN:
        sub = df[df["familia_corta"] == fam]
        filas_dist.append({
            "familia": fam,
            "total_en_corpus": int(sub["total_en_corpus"].iloc[0]),
            "muestra": len(sub),
            "7b9b_positivo_pct": round((sub["voto_ensamble_7b9b"] == "Positivo").mean() * 100.0, 1),
            "7b9b_neutral_pct": round((sub["voto_ensamble_7b9b"] == "Neutral").mean() * 100.0, 1),
            "7b9b_negativo_pct": round((sub["voto_ensamble_7b9b"] == "Negativo").mean() * 100.0, 1),
            "acuerdo_directo_qwen_llama_pct": round((sub["concordancia_7b9b"] == "acuerdo_qwen_llama").mean() * 100.0, 2),
            "desempate_2de3_gemma_pct": round((sub["concordancia_7b9b"] == "desempate_2de3_gemma").mean() * 100.0, 2),
            "empates_3vias_n": int((sub["concordancia_7b9b"] == "empate_3vias").sum()),
        })
    df_dist = pd.DataFrame(filas_dist)

    # Guardar CSVs utf-8-sig
    df_vs_7b.to_csv(OUT_DIR / "resumen_ood_4familias_3motores_vs_ensamble7b9b.csv", index=False, encoding="utf-8-sig")
    df_vs_est.to_csv(OUT_DIR / "resumen_ood_4familias_3motores_vs_estrellas.csv", index=False, encoding="utf-8-sig")
    df_inter.to_csv(OUT_DIR / "acuerdo_intermodelo_fourier_vs_minilm_ood.csv", index=False, encoding="utf-8-sig")
    df_dist.to_csv(OUT_DIR / "distribucion_referencia_7b9b_ood.csv", index=False, encoding="utf-8-sig")

    # Tiempos locales medidos en 4,000 reseñas
    with open(OUT_DIR / "metadatos_ood_local.json", "r", encoding="utf-8") as f:
        meta_loc = json.load(f)
    df_tiempos = pd.DataFrame(list(meta_loc["tiempos_inferencia_local"].values()))

    # Excel formateado
    wb = Workbook()
    hojas = [
        ("01_OOD_vs_Ensamble_7B9B", df_vs_7b, "Evaluación Fuera de Dominio (4 familias x 1,000 reseñas) frente al Ensamble Maestro 7B-9B"),
        ("02_Acuerdo_Intermodelo", df_inter, "Consistencia inter-modelo (Fourier 1D vs. MiniLM-L12) y pruebas de McNemar OOD"),
        ("03_OOD_vs_Estrellas", df_vs_est, "Evaluación OOD frente al proxy por estrellas (trazabilidad con 12 nov)"),
        ("04_Distribucion_7B9B", df_dist, "Distribución y unanimidad 3/3 del Ensamble Maestro 7B-9B por familia agrícola"),
        ("05_Rendimiento_CPU_4000", df_tiempos, "Tiempos reales medidos de inferencia local en CPU (lote 64, 4,000 reseñas)"),
    ]
    for idx_h, (nom, df_h, tit) in enumerate(hojas):
        ws = wb.active if idx_h == 0 else wb.create_sheet(title=nom)
        ws.title = nom
        estilizar_hoja(ws, df_h, titulo=tit)
    wb.save(OUT_DIR / "01_TABLAS_EVALUACION_OOD_4FAMILIAS.xlsx")

    # Figuras 300 DPI
    graficar_transferencia_vs_7b9b(df_vs_7b, FIG_DIR / "fig03_transferencia_ood_3motores_vs_7b9b.png")
    graficar_intermodelo_y_estrellas(df_inter, df_vs_est, FIG_DIR / "fig04_acuerdo_fourier_minilm_y_estrellas_ood.png")

    print("\n=== TABLA CLAVE: F1-MACRO OOD CONTRA ENSAMBLE MAESTRO 7B-9B ===")
    piv = df_vs_7b.pivot(index="familia", columns="modelo", values="f1_macro_vs_7b9b_pct").loc[
        FAMILIAS_ORDEN + ["Promedio 3 Familias OOD (n=3,000)"]
    ]
    print(piv.to_string())
    print("\n=== CONSISTENCIA FOURIER 1D vs MINILM-L12 Y MCNEMAR vs LINEARSVC ===")
    print(df_inter.to_string(index=False))
    print("\n=== DISTRIBUCIÓN Y CONSENSO 7B-9B POR FAMILIA ===")
    print(df_dist.to_string(index=False))
    print(f"\n✓ Fase 3 OOD consolidada en {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
