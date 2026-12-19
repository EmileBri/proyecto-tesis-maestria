#!/usr/bin/env python3
"""Genera la Figura 20 (300 DPI) sobre el impacto de incluir contexto en entrada.

Compara en Oro Oficial (n=927) y Oro Balanceado (n=492):
  1) v1 solo texto (histórico)
  2) v2 solo texto (Fase 3B, regímenes v2a y v2b)
  3) v2_ctx evaluado con contexto en inferencia
  4) v2_ctx evaluado solo con el texto de la reseña en inferencia (dependencia)
Incluye pruebas exactas de McNemar pareadas sobre Oro 927.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

RAIZ = Path(__file__).resolve().parents[2]
DIR_RES_V2 = RAIZ / "resultados" / "pasto_v2"
DIR_OUT_RES = DIR_RES_V2 / "figuras_comparativa_completa_300dpi"

C_V1 = "#6E7781"
C_SIN = "#2B5C8F"     # v2 sin contexto en entrada
C_CTX = "#2E7D5B"     # v2_ctx evaluado con contexto
C_DEP = "#C57B1B"     # v2_ctx evaluado sin contexto (dependencia)
C_ROJO = "#B84A39"
C_TEXTO = "#222222"
C_SUB = "#4A5568"
C_EJES = "#555555"
C_GRID = "#E2E5E9"


def configurar_estilo() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": C_TEXTO,
            "axes.edgecolor": C_EJES,
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def estilizar_eje(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_EJES)
    ax.spines["bottom"].set_color(C_EJES)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def mcnemar_exacto(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, float]:
    """Devuelve (b_corrige, b_rompe, p_valor exacto) comparando B frente a A."""
    ok_a = y_true == pred_a
    ok_b = y_true == pred_b
    corr = int(np.sum((~ok_a) & ok_b))
    romp = int(np.sum(ok_a & (~ok_b)))
    n_disc = corr + romp
    pval = float(stats.binomtest(min(corr, romp), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return corr, romp, pval


def main() -> None:
    configurar_estilo()

    ma = pd.read_csv(DIR_RES_V2 / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv")
    ctx_clas = pd.read_csv(DIR_RES_V2 / "07_ablation_ctx_clasico_resumen.csv")
    ctx_neur = pd.read_csv(DIR_RES_V2 / "07_ablation_contexto_entrada_resumen.csv")
    ctx_res = pd.concat([ctx_clas, ctx_neur], ignore_index=True).set_index("slug")

    oro_clas_ctx = pd.read_csv(DIR_RES_V2 / "07_ablation_ctx_clasico_oro927.csv")
    oro_neur_ctx = pd.read_csv(DIR_RES_V2 / "07_ablation_contexto_entrada_oro927_preds.csv")
    oro_clas_sin = pd.read_csv(DIR_RES_V2 / "04_clasicos_predicciones_oro927.csv")
    oro_neur_sin = pd.read_csv(DIR_RES_V2 / "05_neurales_predicciones_oro927.csv")
    v1_oro = pd.read_csv(
        RAIZ
        / "documentos"
        / "reuniones"
        / "reunion_2026-12-04"
        / "02_ANALISIS_ERRORES_ORO927"
        / "predicciones_completas_oro927.csv"
    )

    df_m = oro_neur_ctx.merge(
        oro_clas_ctx[["idx", "pred_v2a_ctx_svc_ctx", "pred_v2a_ctx_svc_sinctx", "pred_v2b_ctx_svc_ctx", "pred_v2b_ctx_svc_sinctx"]],
        on="idx",
    ).merge(
        oro_neur_sin[[
            "idx",
            "pred_v2a_desbalanceada_minilm_l12", "pred_v2b_balanceada_minilm_l12",
            "pred_v2a_desbalanceada_haar_v9", "pred_v2b_balanceada_haar_v9",
            "pred_v2a_desbalanceada_fft_ifft_v6", "pred_v2b_balanceada_fft_ifft_v6",
        ]],
        on="idx",
    ).merge(
        oro_clas_sin[["idx", "pred_v2a_desbalanceada_svc", "pred_v2b_balanceada_svc"]],
        on="idx",
    ).merge(
        v1_oro[["idx", "pred_minilm_l12", "pred_linearsvc"]],
        on="idx",
    )

    ic_v1 = pd.read_csv(
        RAIZ / "resultados" / "analisis_estadistico_notebooks" / "nb2_ic95_bootstrap_oro927_492.csv"
    )
    esp_v1 = pd.read_csv(
        RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv"
    ).set_index("variante")
    v1_927 = ic_v1[ic_v1["particion"] == "Oro Oficial (n=927)"].set_index("modelo")
    v1_492 = ic_v1[ic_v1["particion"] == "Oro Balanceado (n=492)"].set_index("modelo")

    # Filas de comparación ordenadas de modelos clásicos abajo hacia espectrales arriba
    specs = [
        ("TF-IDF LinearSVC (10k, C=0.1)", "v2a", "v2a_desbalanceada_svc", "v2a_ctx_svc", "v2a · LinearSVC", float(v1_927.loc["TF-IDF LinearSVC", "f1_macro_pct"]), float(v1_492.loc["TF-IDF LinearSVC", "f1_macro_pct"]), "pred_linearsvc"),
        ("TF-IDF LinearSVC (10k, C=0.1)", "v2b", "v2b_balanceada_svc", "v2b_ctx_svc", "v2b · LinearSVC", float(v1_927.loc["TF-IDF LinearSVC", "f1_macro_pct"]), float(v1_492.loc["TF-IDF LinearSVC", "f1_macro_pct"]), "pred_linearsvc"),
        ("MiniLM-L12 (p=0.25)", "v2a", "v2a_desbalanceada_minilm_l12", "v2a_ctx_minilm_l12", "v2a · MiniLM-L12", float(v1_927.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"]), float(v1_492.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"]), "pred_minilm_l12"),
        ("MiniLM-L12 (p=0.25)", "v2b", "v2b_balanceada_minilm_l12", "v2b_ctx_minilm_l12", "v2b · MiniLM-L12", float(v1_927.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"]), float(v1_492.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"]), "pred_minilm_l12"),
        ("Wavelet Haar 1D (V9, p=0.15)", "v2a", "v2a_desbalanceada_haar_v9", "v2a_ctx_haar_v9", "v2a · Wavelet Haar V9", float(esp_v1.loc["V9_Wavelet_Haar_1D", "oro927_ensamble10_f1"] * 100.0), float(esp_v1.loc["V9_Wavelet_Haar_1D", "oro492_f1_macro"] * 100.0), None),
        ("Wavelet Haar 1D (V9, p=0.15)", "v2b", "v2b_balanceada_haar_v9", "v2b_ctx_haar_v9", "v2b · Wavelet Haar V9", float(esp_v1.loc["V9_Wavelet_Haar_1D", "oro927_ensamble10_f1"] * 100.0), float(esp_v1.loc["V9_Wavelet_Haar_1D", "oro492_f1_macro"] * 100.0), None),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2a", "v2a_desbalanceada_fft_ifft_v6", "v2a_ctx_fft_ifft_v6", "v2a · FFT+IFFT V6", float(esp_v1.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_ensamble10_f1"] * 100.0), float(esp_v1.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro492_f1_macro"] * 100.0), None),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2b", "v2b_balanceada_fft_ifft_v6", "v2b_ctx_fft_ifft_v6", "v2b · FFT+IFFT V6", float(esp_v1.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_ensamble10_f1"] * 100.0), float(esp_v1.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro492_f1_macro"] * 100.0), None),
    ]

    ma_idx = ma.set_index("slug")
    y_true_927 = df_m["voto_humano_final"].values

    fig = plt.figure(figsize=(15.2, 7.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.0, 0.95], wspace=0.22, top=0.80, bottom=0.14, left=0.15, right=0.97)

    # Panel (a) Oro 927 y (b) Oro 492 Macro-F1
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)
    for ax in (ax1, ax2, ax3):
        estilizar_eje(ax, grid_axis="x")

    y = np.arange(len(specs))
    all_vals_1, all_vals_2 = [], []
    mcn_rows = []
    for i, (_, _, slug_sin, slug_ctx, lbl, v1_o927, v1_o492, col_v1) in enumerate(specs):
        sin_927 = float(ma_idx.loc[slug_sin, "oro927_f1_ens10_pct"])
        sin_492 = float(ma_idx.loc[slug_sin, "oro492_f1_ens10_pct"])
        ctx_927 = float(ctx_res.loc[slug_ctx, "oro927_ctx_f1_ens10"])
        ctx_492 = float(ctx_res.loc[slug_ctx, "oro492_ctx_f1_ens10"])
        dep_927 = float(ctx_res.loc[slug_ctx, "oro927_sin_ctx_f1_ens10"])
        dep_492 = float(ctx_res.loc[slug_ctx, "oro492_sin_ctx_f1_ens10"])

        pts1 = [v1_o927, sin_927, ctx_927, dep_927]
        pts2 = [v1_o492, sin_492, ctx_492, dep_492]
        all_vals_1.extend(pts1)
        all_vals_2.extend(pts2)

        ax1.plot([min(pts1), max(pts1)], [i, i], color="#CBD2D9", lw=1.8, zorder=1)
        ax1.scatter(v1_o927, i, facecolors="none", edgecolors=C_V1, marker="s", s=54, lw=1.4, zorder=3)
        ax1.scatter(sin_927, i, color=C_SIN, marker="o", s=58, zorder=4)
        ax1.scatter(dep_927, i, color=C_DEP, marker="^", s=58, zorder=4)
        ax1.scatter(ctx_927, i, color=C_CTX, marker="D", s=62, zorder=5)
        ax1.text(max(pts1) + 0.45, i, f"{ctx_927:.1f} vs {sin_927:.1f}", va="center", ha="left", fontsize=8.1, color=C_CTX if ctx_927 >= sin_927 else C_ROJO)

        ax2.plot([min(pts2), max(pts2)], [i, i], color="#CBD2D9", lw=1.8, zorder=1)
        ax2.scatter(v1_o492, i, facecolors="none", edgecolors=C_V1, marker="s", s=54, lw=1.4, zorder=3)
        ax2.scatter(sin_492, i, color=C_SIN, marker="o", s=58, zorder=4)
        ax2.scatter(dep_492, i, color=C_DEP, marker="^", s=58, zorder=4)
        ax2.scatter(ctx_492, i, color=C_CTX, marker="D", s=62, zorder=5)
        ax2.text(max(pts2) + 0.45, i, f"{ctx_492:.1f} vs {sin_492:.1f}", va="center", ha="left", fontsize=8.1, color=C_CTX if ctx_492 >= sin_492 else C_ROJO)

        # Panel (c): McNemar exacto v2_ctx (con ctx) frente a v2 solo texto y frente a v1
        corr_s, romp_s, p_s = mcnemar_exacto(y_true_927, df_m[f"pred_{slug_sin}"].values, df_m[f"pred_{slug_ctx}_ctx"].values)
        dlt_acc = (accuracy_score(y_true_927, df_m[f"pred_{slug_ctx}_ctx"].values) - accuracy_score(y_true_927, df_m[f"pred_{slug_sin}"].values)) * 100.0
        col_mc = C_CTX if (corr_s >= romp_s) else C_ROJO
        ax3.axvline(0.05, color=C_ROJO, ls="--", lw=1.1)
        ax3.plot([0, p_s], [i, i], color=col_mc, lw=1.9)
        ax3.scatter(p_s, i, color=col_mc, s=62, zorder=4)
        ax3.text(
            p_s + 0.025,
            i,
            f"p={p_s:.3f} ({corr_s:+d}/-{romp_s}, Acc {dlt_acc:+.2f} pp)",
            va="center",
            ha="left",
            fontsize=8.0,
            color=col_mc,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
        )
        mcn_rows.append({"modelo": lbl, "slug_sin": slug_sin, "slug_ctx": slug_ctx, "corrige": corr_s, "rompe": romp_s, "mcnemar_p": p_s, "delta_acc_pp": round(dlt_acc, 2), "oro927_ctx_f1": ctx_927, "oro927_sin_f1": sin_927, "oro927_dep_sin_ctx_f1": dep_927, "oro492_ctx_f1": ctx_492, "oro492_sin_f1": sin_492})

    pd.DataFrame(mcn_rows).to_csv(DIR_RES_V2 / "07_ablation_contexto_mcnemar.csv", index=False, encoding="utf-8-sig")

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[4] for s in specs], fontsize=9.0)
    for ax, all_v, tit in [
        (ax1, all_vals_1, "(a) Oro Oficial n=927 (Macro-F1 %)"),
        (ax2, all_vals_2, "(b) Oro Balanceado n=492 (Macro-F1 %)"),
    ]:
        ax.set_xlim(min(all_v) - 1.5, max(all_v) + 5.8)
        ax.set_xlabel("Macro-F1 (%) · etiquetas: ctx vs sin ctx")
        ax.set_title(tit, loc="left", pad=10)

    plt.setp(ax2.get_yticklabels(), visible=False)
    plt.setp(ax3.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax3.tick_params(axis="y", length=0)
    ax3.set_xlim(0.0, 1.45)
    ax3.set_xlabel("Valor p McNemar (v2+ctx vs v2 solo texto)")
    ax3.set_title("(c) Significancia en exactitud Oro 927", loc="left", pad=10)

    handles = [
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_V1, marker="s", ls="", markersize=7, label="v1 (solo texto ref.)"),
        Line2D([0], [0], color=C_SIN, marker="o", ls="", markersize=7, label="v2 (entrenado e inferido sin ctx)"),
        Line2D([0], [0], color=C_DEP, marker="^", ls="", markersize=7, label="v2+ctx inferido solo texto"),
        Line2D([0], [0], color=C_CTX, marker="D", ls="", markersize=7, label="v2+ctx inferido con ctx"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.885), ncol=4, fontsize=8.5)
    fig.text(
        0.04,
        0.945,
        "Ablación controlada de contexto del producto en la entrada de los modelos estudiantes (Pasto v2)",
        fontsize=12.2,
        fontweight="bold",
        color=C_TEXTO,
        va="top",
    )
    fig.text(
        0.04,
        0.015,
        "Nota: pares tokenizados (reseña, ctx_corto <= 28 palabras) en MAX_LEN=128 manteniendo exactamente los 10 pliegues canónicos de pasto_v2.",
        fontsize=8.2,
        color=C_SUB,
        va="bottom",
    )

    DIR_OUT_RES.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIR_OUT_RES / "20_impacto_contexto_en_entrada_alumnos.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("  [OK] 20_impacto_contexto_en_entrada_alumnos.png")


if __name__ == "__main__":
    main()
