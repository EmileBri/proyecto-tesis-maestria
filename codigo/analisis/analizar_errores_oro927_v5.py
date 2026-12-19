#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Punto 4B - Análisis de errores por clase y matrices de confusión 3x3 en el
Estándar de Oro Oficial (n=927) y Muestra Balanceada (n=492).

Evalúa de forma estrictamente ciega los tres motores vigentes v5.0 (reajustados
sobre las 57,181 pseudoetiquetas sin fuga del estándar de oro) junto con el
Ensamble Maestro 7B-9B y el proxy ingenuo por estrellas.
"""

import json
import sys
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
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "codigo" / "demo_sentimientos_agricolas"))
from motor_v5 import MotorSentimientosV5

CLASES = ["Negativo", "Neutral", "Positivo"]
ETIQUETAS_CORTAS = ["Negativo", "Neutral", "Positivo"]

OUT_DIR = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "02_ANALISIS_ERRORES_ORO927"
FIG_DIR = OUT_DIR / "figuras_300dpi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def mapear_estrellas(rating):
    try:
        r = float(rating)
    except Exception:
        return "Neutral"
    if r <= 2.0:
        return "Negativo"
    if r == 3.0:
        return "Neutral"
    return "Positivo"


def mcnemar_exacto(y_true, pred_a, pred_b):
    ok_a = (np.asarray(pred_a) == np.asarray(y_true))
    ok_b = (np.asarray(pred_b) == np.asarray(y_true))
    n11 = int(np.sum(ok_a & ok_b))
    n10 = int(np.sum(ok_a & ~ok_b))  # A acierta, B falla
    n01 = int(np.sum(~ok_a & ok_b))  # A falla, B acierta
    n00 = int(np.sum(~ok_a & ~ok_b))
    disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    chi2_cc = float(((abs(n10 - n01) - 1) ** 2) / disc) if disc > 0 else 0.0
    acuerdo_ab = float(np.mean(np.asarray(pred_a) == np.asarray(pred_b)))
    kappa_ab = float(cohen_kappa_score(pred_a, pred_b))
    f1_ab = float(f1_score(pred_a, pred_b, average="macro", labels=CLASES))
    return {
        "ambos_aciertan": n11,
        "solo_A_acierta": n10,
        "solo_B_acierta": n01,
        "ambos_fallan": n00,
        "discordantes": disc,
        "chi2_continuidad": round(chi2_cc, 4),
        "p_mcnemar_exacto": round(p_val, 6),
        "significativo_005": p_val < 0.05,
        "acuerdo_A_vs_B_pct": round(acuerdo_ab * 100.0, 2),
        "kappa_A_vs_B": round(kappa_ab, 4),
        "f1_macro_A_vs_B_pct": round(f1_ab * 100.0, 2),
    }


def resumen_por_clase(y_true, y_pred, nombre_modelo, particion):
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=CLASES, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    f1_m = f1_score(y_true, y_pred, average="macro", labels=CLASES)
    kap = cohen_kappa_score(y_true, y_pred)
    filas = []
    for idx_c, c in enumerate(CLASES):
        filas.append({
            "particion": particion,
            "modelo": nombre_modelo,
            "clase": c,
            "soporte": int(sup[idx_c]),
            "precision_pct": round(float(p[idx_c]) * 100.0, 2),
            "recall_pct": round(float(r[idx_c]) * 100.0, 2),
            "f1_pct": round(float(f1[idx_c]) * 100.0, 2),
            "exactitud_global_pct": round(float(acc) * 100.0, 2),
            "f1_macro_global_pct": round(float(f1_m) * 100.0, 2),
            "kappa_global": round(float(kap), 4),
        })
    return filas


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
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 54)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)


def graficar_matrices_confusion(df927, modelos_info, ruta_salida):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.4), dpi=300)
    axes = axes.flatten()
    y_true = df927["voto_humano_final"].values

    for ax, (col, titulo, cmap_name, acento) in zip(axes, modelos_info):
        y_pred = df927[col].values
        cm = confusion_matrix(y_true, y_pred, labels=CLASES)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        f1_m = f1_score(y_true, y_pred, average="macro", labels=CLASES) * 100.0
        acc = accuracy_score(y_true, y_pred) * 100.0
        kap = cohen_kappa_score(y_true, y_pred)

        im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap_name, vmin=0, vmax=92)
        ax.set_title(
            f"{titulo}\nF1-Macro: {f1_m:.2f}% | Exact.: {acc:.2f}% | Kappa: {kap:.4f}",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ticks = np.arange(len(CLASES))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(ETIQUETAS_CORTAS, fontsize=9.5, fontweight="bold")
        ax.set_yticklabels(ETIQUETAS_CORTAS, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Predicción del modelo", fontsize=9.5, color="#334155", labelpad=6)
        ax.set_ylabel("Consenso humano (Oro 927)", fontsize=9.5, color="#334155", labelpad=6)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val_cnt = cm[i, j]
                val_pct = cm_pct[i, j]
                txt_color = "white" if val_pct >= 52 else "#0F172A"
                weight = "bold" if i == j else "normal"
                ax.text(
                    j,
                    i,
                    f"{val_cnt}\n({val_pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10.0,
                    fontweight=weight,
                )

        # Borde fino por celda
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_edgecolor(acento)
            spine.set_linewidth(1.3)

    fig.suptitle(
        "Matrices de confusión 3x3 en el Estándar de Oro Oficial (n = 927)\n"
        "Recuento absoluto y porcentaje normalizado por fila (sensibilidad por clase)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_diagnostico_f1_y_errores(df_clases_927, df_estrato, df_herencia, ruta_salida):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel izquierdo: F1 por clase
    modelos_orden = [
        ("Ensamble Maestro 7B-9B", "#475569"),
        ("Fourier FNet 1D (Kc=64, p=0.15)", "#15803D"),
        ("MiniLM-L12 (p=0.25)", "#1D4ED8"),
        ("TF-IDF + LinearSVC (10k, C=0.1)", "#D97706"),
    ]
    x = np.arange(len(CLASES))
    width = 0.19

    for idx_m, (m_name, color) in enumerate(modelos_orden):
        sub = df_clases_927[df_clases_927["modelo"] == m_name].set_index("clase").loc[CLASES]
        vals = sub["f1_pct"].values
        offsets = x + (idx_m - 1.5) * width
        bars = ax1.bar(offsets, vals, width=width * 0.92, label=m_name, color=color, edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.0,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Negativo\n(n=164)", "Neutral\n(n=242)", "Positivo\n(n=521)"], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("F1 por clase (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.set_title("A) Desempeño F1 por clase en Oro Oficial (n = 927)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # Panel derecho: Exactitud de Fourier 1D y MiniLM-L12 según nivel de acuerdo humano
    estratos = df_estrato["nivel_acuerdo_humano"].tolist()
    y_pos = np.arange(len(estratos))
    h = 0.25

    b1 = ax2.barh(y_pos - h, df_estrato["ensamble_7b9b_acc_pct"], height=h * 0.9, color="#475569", label="Ensamble 7B-9B")
    b2 = ax2.barh(y_pos, df_estrato["fourier_1d_acc_pct"], height=h * 0.9, color="#15803D", label="Fourier FNet 1D")
    b3 = ax2.barh(y_pos + h, df_estrato["minilm_l12_acc_pct"], height=h * 0.9, color="#1D4ED8", label="MiniLM-L12")

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 1.1, bar.get_y() + bar.get_height() / 2.0, f"{w:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F172A")

    etiquetas_y = [
        f"{row['nivel_acuerdo_humano']}\n(n={row['n_casos']})"
        for _, row in df_estrato.iterrows()
    ]
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(etiquetas_y, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Exactitud contra consenso humano (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_title("B) Exactitud según dificultad humana (Oro 927)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    # Nota de herencia del maestro en pie de figura
    pct_hered = df_herencia.loc[df_herencia["categoria"] == "Error heredado exacto del maestro 7B-9B", "porcentaje_errores_fourier"].values[0]
    n_err_tot = int(df_herencia["n_casos"].sum())
    fig.text(
        0.5,
        0.01,
        f"Nota diagnóstica: De los {n_err_tot} errores de Fourier FNet 1D en Oro 927, el {pct_hered:.1f}% replica exactamente el mismo error del Ensamble Maestro 7B-9B.",
        ha="center",
        fontsize=8.8,
        style="italic",
        color="#334155",
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print("=== PUNTO 4B: ANÁLISIS DE ERRORES Y MATRICES DE CONFUSIÓN EN ORO 927 / 492 ===")

    df_gold = pd.read_csv(RAIZ / "resultados" / "estandar_oro" / "estandar_oro_927.csv")
    df_bal = pd.read_csv(RAIZ / "resultados" / "estandar_oro" / "muestra_balanceada.csv")
    df_7b = pd.read_csv(
        RAIZ / "datos" / "etiquetados" / "linea_base_estudiantes_7b_9b.csv",
        usecols=["idx", "qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta", "voto_ensamble_alumnos", "concordancia_alumnos"],
    )

    df_gold["voto_humano_final"] = df_gold["voto_humano_final"].astype(str).str.strip().str.capitalize()
    df_gold = df_gold.merge(df_7b, on="idx", how="left")
    assert len(df_gold) == 927, f"Esperados 927 casos, obtenidos {len(df_gold)}"
    assert df_gold["voto_ensamble_alumnos"].notna().all(), "Faltan etiquetas del ensamble 7B-9B en Oro 927"

    df_gold["proxy_estrellas"] = df_gold["rating"].apply(mapear_estrellas)
    df_gold["n_palabras"] = df_gold["text"].fillna("").astype(str).apply(lambda s: len(s.split()))

    # Nivel de acuerdo humano (3-0, 2-1, 1-1-1 adjudicado)
    def clasificar_acuerdo(fila):
        if bool(fila["adjudicado"]):
            return "Empate 1-1-1 (adjudicado)"
        if float(fila["acuerdo_humano"]) >= 0.99:
            return "Unanimidad 3-0"
        return "Mayoría simple 2-1"

    df_gold["nivel_acuerdo_humano"] = df_gold.apply(clasificar_acuerdo, axis=1)

    # Cargar motor v5.0 e inferir los 3 modelos en los 927 textos
    motor = MotorSentimientosV5()
    assert motor.es_v5, "No se detectaron los modelos v5.0 en modelo_v5/"
    textos = df_gold["text"].fillna("").astype(str).tolist()

    mapa_motores = [
        ("h2_fourier_kc64", "pred_fourier_1d", "conf_fourier_1d", "Fourier FNet 1D (Kc=64, p=0.15)"),
        ("minilm_l12", "pred_minilm_l12", "conf_minilm_l12", "MiniLM-L12 (p=0.25)"),
        ("tfidf_linearsvc", "pred_linearsvc", "conf_linearsvc", "TF-IDF + LinearSVC (10k, C=0.1)"),
    ]

    for clave, col_pred, col_conf, nombre in mapa_motores:
        ti = time.perf_counter()
        res = motor.predecir(textos, clave=clave)
        dt = time.perf_counter() - ti
        df_gold[col_pred] = [r["prediccion"] for r in res]
        df_gold[col_conf] = [round(r["confianza"], 4) for r in res]
        f1_m = f1_score(df_gold["voto_humano_final"], df_gold[col_pred], average="macro", labels=CLASES) * 100.0
        acc = accuracy_score(df_gold["voto_humano_final"], df_gold[col_pred]) * 100.0
        kap = cohen_kappa_score(df_gold["voto_humano_final"], df_gold[col_pred])
        print(f"  ✓ {nombre:34s} | F1={f1_m:.2f}% | Acc={acc:.2f}% | Kappa={kap:.4f} ({dt:.2f}s)")

    # Subconjunto balanceado 492 exacto por idx
    idx_bal = set(df_bal["idx"].tolist())
    df_492 = df_gold[df_gold["idx"].isin(idx_bal)].copy()
    assert len(df_492) == 492, f"Esperados 492 balanceados, obtenidos {len(df_492)}"

    # 1. Métricas por clase (Oro 927 y Oro 492)
    todos_modelos = [
        ("voto_ensamble_alumnos", "Ensamble Maestro 7B-9B"),
        ("pred_fourier_1d", "Fourier FNet 1D (Kc=64, p=0.15)"),
        ("pred_minilm_l12", "MiniLM-L12 (p=0.25)"),
        ("pred_linearsvc", "TF-IDF + LinearSVC (10k, C=0.1)"),
        ("proxy_estrellas", "Proxy por estrellas (1-2/3/4-5)"),
    ]

    filas_927, filas_492, resumen_global = [], [], []
    for col, nombre in todos_modelos:
        filas_927.extend(resumen_por_clase(df_gold["voto_humano_final"], df_gold[col], nombre, "Oro_Oficial_927"))
        filas_492.extend(resumen_por_clase(df_492["voto_humano_final"], df_492[col], nombre, "Oro_Balanceado_492"))

        for part_nom, sub_df in [("Oro_Oficial_927", df_gold), ("Oro_Balanceado_492", df_492)]:
            y_t = sub_df["voto_humano_final"]
            y_p = sub_df[col]
            p_m, r_m, f1_c, _ = precision_recall_fscore_support(y_t, y_p, labels=CLASES, zero_division=0)
            resumen_global.append({
                "particion": part_nom,
                "modelo": nombre,
                "exactitud_pct": round(accuracy_score(y_t, y_p) * 100.0, 2),
                "f1_macro_pct": round(f1_score(y_t, y_p, average="macro", labels=CLASES) * 100.0, 2),
                "kappa": round(cohen_kappa_score(y_t, y_p), 4),
                "f1_negativo_pct": round(float(f1_c[0]) * 100.0, 2),
                "f1_neutral_pct": round(float(f1_c[1]) * 100.0, 2),
                "f1_positivo_pct": round(float(f1_c[2]) * 100.0, 2),
                "precision_macro_pct": round(float(np.mean(p_m)) * 100.0, 2),
                "recall_macro_pct": round(float(np.mean(r_m)) * 100.0, 2),
            })

    df_clases_927 = pd.DataFrame(filas_927)
    df_clases_492 = pd.DataFrame(filas_492)
    df_resumen_global = pd.DataFrame(resumen_global)

    # 2. Matrices de confusión 3x3 en formato tabular limpio
    filas_cm = []
    for col, nombre in todos_modelos:
        cm = confusion_matrix(df_gold["voto_humano_final"], df_gold[col], labels=CLASES)
        for i, real in enumerate(CLASES):
            tot_fila = int(cm[i].sum())
            filas_cm.append({
                "modelo": nombre,
                "clase_real_humana": real,
                "soporte_fila": tot_fila,
                "pred_Negativo": int(cm[i, 0]),
                "pred_Neutral": int(cm[i, 1]),
                "pred_Positivo": int(cm[i, 2]),
                "pct_Negativo": round(cm[i, 0] / tot_fila * 100.0, 2),
                "pct_Neutral": round(cm[i, 1] / tot_fila * 100.0, 2),
                "pct_Positivo": round(cm[i, 2] / tot_fila * 100.0, 2),
            })
    df_cm = pd.DataFrame(filas_cm)

    # 3. Comparación pareada: McNemar exacto + acuerdo inter-modelo
    pares = [
        ("Fourier FNet 1D", "pred_fourier_1d", "MiniLM-L12", "pred_minilm_l12"),
        ("Fourier FNet 1D", "pred_fourier_1d", "TF-IDF + LinearSVC", "pred_linearsvc"),
        ("Fourier FNet 1D", "pred_fourier_1d", "Ensamble Maestro 7B-9B", "voto_ensamble_alumnos"),
        ("MiniLM-L12", "pred_minilm_l12", "TF-IDF + LinearSVC", "pred_linearsvc"),
        ("MiniLM-L12", "pred_minilm_l12", "Ensamble Maestro 7B-9B", "voto_ensamble_alumnos"),
        ("TF-IDF + LinearSVC", "pred_linearsvc", "Ensamble Maestro 7B-9B", "voto_ensamble_alumnos"),
        ("Fourier FNet 1D", "pred_fourier_1d", "Proxy por estrellas", "proxy_estrellas"),
    ]
    filas_mcn = []
    for nom_a, col_a, nom_b, col_b in pares:
        stat = mcnemar_exacto(df_gold["voto_humano_final"], df_gold[col_a], df_gold[col_b])
        filas_mcn.append({"modelo_A": nom_a, "modelo_B": nom_b, **stat})
    df_mcnemar = pd.DataFrame(filas_mcn)

    # 4. Estratificación por nivel de acuerdo humano (3-0, 2-1, 1-1-1)
    filas_estrato = []
    orden_estratos = ["Unanimidad 3-0", "Mayoría simple 2-1", "Empate 1-1-1 (adjudicado)"]
    for est in orden_estratos:
        sub = df_gold[df_gold["nivel_acuerdo_humano"] == est]
        filas_estrato.append({
            "nivel_acuerdo_humano": est,
            "n_casos": len(sub),
            "pct_corpus_927": round(len(sub) / len(df_gold) * 100.0, 2),
            "ensamble_7b9b_acc_pct": round(accuracy_score(sub["voto_humano_final"], sub["voto_ensamble_alumnos"]) * 100.0, 2),
            "fourier_1d_acc_pct": round(accuracy_score(sub["voto_humano_final"], sub["pred_fourier_1d"]) * 100.0, 2),
            "minilm_l12_acc_pct": round(accuracy_score(sub["voto_humano_final"], sub["pred_minilm_l12"]) * 100.0, 2),
            "linearsvc_acc_pct": round(accuracy_score(sub["voto_humano_final"], sub["pred_linearsvc"]) * 100.0, 2),
            "estrellas_acc_pct": round(accuracy_score(sub["voto_humano_final"], sub["proxy_estrellas"]) * 100.0, 2),
        })
    df_estrato = pd.DataFrame(filas_estrato)

    # 5. Anatomía de errores de Fourier FNet 1D (herencia del maestro vs error propio + transiciones)
    err_f = df_gold[df_gold["pred_fourier_1d"] != df_gold["voto_humano_final"]].copy()
    n_err = len(err_f)
    hered_exacto = int((err_f["pred_fourier_1d"] == err_f["voto_ensamble_alumnos"]).sum())
    maestro_tambien_falla_distinto = int(
        ((err_f["voto_ensamble_alumnos"] != err_f["voto_humano_final"]) & (err_f["pred_fourier_1d"] != err_f["voto_ensamble_alumnos"])).sum()
    )
    error_propio_destilacion = int((err_f["voto_ensamble_alumnos"] == err_f["voto_humano_final"]).sum())

    df_herencia = pd.DataFrame([
        {
            "categoria": "Error heredado exacto del maestro 7B-9B",
            "n_casos": hered_exacto,
            "porcentaje_errores_fourier": round(hered_exacto / n_err * 100.0, 2),
            "interpretacion": "Fourier 1D predice exactamente la misma etiqueta errónea que el ensamble docente 7B-9B",
        },
        {
            "categoria": "Error propio de destilación (maestro acertó)",
            "n_casos": error_propio_destilacion,
            "porcentaje_errores_fourier": round(error_propio_destilacion / n_err * 100.0, 2),
            "interpretacion": "El ensamble 7B-9B coincide con humanos, pero el estudiante Fourier 1D se desvía",
        },
        {
            "categoria": "Discrepancia tripartita (maestro y Fourier fallan distinto)",
            "n_casos": maestro_tambien_falla_distinto,
            "porcentaje_errores_fourier": round(maestro_tambien_falla_distinto / n_err * 100.0, 2),
            "interpretacion": "Tanto el maestro como Fourier 1D discrepan del voto humano con clases diferentes",
        },
    ])

    # Transiciones de error de Fourier 1D y MiniLM-L12
    trans_rows = []
    for real in CLASES:
        for pred in CLASES:
            if real == pred:
                continue
            c_f = int(((df_gold["voto_humano_final"] == real) & (df_gold["pred_fourier_1d"] == pred)).sum())
            c_m = int(((df_gold["voto_humano_final"] == real) & (df_gold["pred_minilm_l12"] == pred)).sum())
            c_s = int(((df_gold["voto_humano_final"] == real) & (df_gold["pred_linearsvc"] == pred)).sum())
            c_t = int(((df_gold["voto_humano_final"] == real) & (df_gold["voto_ensamble_alumnos"] == pred)).sum())
            severidad = "Inversión polar extrema" if {real, pred} == {"Negativo", "Positivo"} else "Frontera con Neutral"
            trans_rows.append({
                "transicion_real_a_pred": f"{real} -> {pred}",
                "tipo_confusión": severidad,
                "ensamble_7b9b_n": c_t,
                "fourier_1d_n": c_f,
                "fourier_1d_pct_errores": round(c_f / n_err * 100.0, 2),
                "minilm_l12_n": c_m,
                "linearsvc_n": c_s,
            })
    df_trans = pd.DataFrame(trans_rows).sort_values("fourier_1d_n", ascending=False).reset_index(drop=True)

    # 6. Extraer 12 casos ilustrativos reales y diversos (errores y contrastes)
    ejemplos = []
    # (a) 3 casos Neutral humano -> Positivo/Negativo (ambigüedad agronómica clásica)
    sub_neu_pos = df_gold[
        (df_gold["voto_humano_final"] == "Neutral")
        & (df_gold["pred_fourier_1d"] == "Positivo")
        & (df_gold["voto_ensamble_alumnos"] == "Positivo")
        & (df_gold["n_palabras"].between(10, 45))
    ].head(2)
    sub_neu_neg = df_gold[
        (df_gold["voto_humano_final"] == "Neutral")
        & (df_gold["pred_fourier_1d"] == "Negativo")
        & (df_gold["voto_ensamble_alumnos"] == "Negativo")
        & (df_gold["n_palabras"].between(10, 45))
    ].head(2)
    # (b) 2 casos donde estrellas engañan (1-2★ o 5★) pero Fourier 1D acierta contra estrellas!
    sub_contra_est = df_gold[
        (df_gold["pred_fourier_1d"] == df_gold["voto_humano_final"])
        & (df_gold["proxy_estrellas"] != df_gold["voto_humano_final"])
        & (df_gold["n_palabras"].between(12, 55))
    ].head(3)
    # (c) 2 casos donde Fourier 1D supera a LinearSVC (negación / contexto)
    sub_f_gana_svm = df_gold[
        (df_gold["pred_fourier_1d"] == df_gold["voto_humano_final"])
        & (df_gold["pred_linearsvc"] != df_gold["voto_humano_final"])
        & (df_gold["n_palabras"].between(12, 50))
    ].head(2)
    # (d) 2 casos de inversión polar extrema de Fourier 1D (Neg->Pos o Pos->Neg)
    sub_extrema = df_gold[
        (((df_gold["voto_humano_final"] == "Negativo") & (df_gold["pred_fourier_1d"] == "Positivo"))
         | ((df_gold["voto_humano_final"] == "Positivo") & (df_gold["pred_fourier_1d"] == "Negativo")))
        & (df_gold["n_palabras"].between(6, 55))
    ].head(2)
    # (e) 1 caso donde MiniLM-L12 acierta y Fourier 1D falla
    sub_m_gana_f = df_gold[
        (df_gold["pred_minilm_l12"] == df_gold["voto_humano_final"])
        & (df_gold["pred_fourier_1d"] != df_gold["voto_humano_final"])
        & (df_gold["n_palabras"].between(10, 45))
    ].head(1)

    grupos_ej = [
        ("Ambigüedad Neutral -> Positivo (heredado 7B-9B)", sub_neu_pos),
        ("Ambigüedad Neutral -> Negativo (heredado 7B-9B)", sub_neu_neg),
        ("Ventaja sobre estrellas (Fourier 1D acierta, proxy falla)", sub_contra_est),
        ("Ventaja espectral sobre TF-IDF (Fourier 1D acierta, LinearSVC falla)", sub_f_gana_svm),
        ("Inversión polar extrema (Fourier 1D falla)", sub_extrema),
        ("Diferencia fina (MiniLM-L12 acierta, Fourier 1D falla)", sub_m_gana_f),
    ]
    usados = set()
    for etiq, gdf in grupos_ej:
        for _, r in gdf.iterrows():
            if int(r["idx"]) in usados:
                continue
            usados.add(int(r["idx"]))
            ejemplos.append({
                "categoria_diagnostica": etiq,
                "idx": int(r["idx"]),
                "rating_estrellas": float(r["rating"]),
                "nivel_acuerdo_humano": r["nivel_acuerdo_humano"],
                "voto_humano_final": r["voto_humano_final"],
                "ensamble_7b9b": r["voto_ensamble_alumnos"],
                "fourier_1d": r["pred_fourier_1d"],
                "minilm_l12": r["pred_minilm_l12"],
                "linearsvc": r["pred_linearsvc"],
                "proxy_estrellas": r["proxy_estrellas"],
                "texto_ingles": str(r["text"]).replace("\n", " ").strip()[:280],
            })
    df_ejemplos = pd.DataFrame(ejemplos)

    # Guardar CSVs en utf-8-sig
    df_resumen_global.to_csv(OUT_DIR / "resumen_global_oro927_y_492.csv", index=False, encoding="utf-8-sig")
    df_clases_927.to_csv(OUT_DIR / "metricas_por_clase_oro927.csv", index=False, encoding="utf-8-sig")
    df_clases_492.to_csv(OUT_DIR / "metricas_por_clase_oro492.csv", index=False, encoding="utf-8-sig")
    df_cm.to_csv(OUT_DIR / "matrices_confusion_oro927.csv", index=False, encoding="utf-8-sig")
    df_mcnemar.to_csv(OUT_DIR / "comparacion_pareada_mcnemar_kappa.csv", index=False, encoding="utf-8-sig")
    df_estrato.to_csv(OUT_DIR / "exactitud_por_acuerdo_humano_oro927.csv", index=False, encoding="utf-8-sig")
    df_herencia.to_csv(OUT_DIR / "anatomia_errores_herencia_maestro.csv", index=False, encoding="utf-8-sig")
    df_trans.to_csv(OUT_DIR / "transiciones_confusion_oro927.csv", index=False, encoding="utf-8-sig")
    df_ejemplos.to_csv(OUT_DIR / "casos_error_ilustrativos_oro927.csv", index=False, encoding="utf-8-sig")

    cols_full = [
        "pos", "idx", "rating", "n_palabras", "nivel_acuerdo_humano", "adjudicado",
        "voto_humano_final", "voto_ensamble_alumnos", "concordancia_alumnos",
        "pred_fourier_1d", "conf_fourier_1d", "pred_minilm_l12", "conf_minilm_l12",
        "pred_linearsvc", "conf_linearsvc", "proxy_estrellas", "text",
    ]
    df_gold[cols_full].to_csv(OUT_DIR / "predicciones_completas_oro927.csv", index=False, encoding="utf-8-sig")

    # Generar Excel multihoja formateado
    wb = Workbook()
    hojas = [
        ("01_Resumen_Global", df_resumen_global, "Resumen global de desempeño en Estándar de Oro Oficial (927) y Balanceado (492)"),
        ("02_Por_Clase_927", df_clases_927, "Métricas por clase (Precisión, Recall, F1) en Oro Oficial 927"),
        ("03_Por_Clase_492", df_clases_492, "Métricas por clase (Precisión, Recall, F1) en Oro Balanceado 492"),
        ("04_Matrices_3x3", df_cm, "Matrices de confusión 3x3 absolutas y porcentuales en Oro Oficial 927"),
        ("05_McNemar_Kappa", df_mcnemar, "Pruebas exactas de McNemar y concordancia inter-modelo en Oro Oficial 927"),
        ("06_Acuerdo_Humano", df_estrato, "Exactitud estratificada por consenso de los 3 anotadores humanos (Oro 927)"),
        ("07_Herencia_Errores", df_herencia, "Anatomía de los errores de Fourier FNet 1D respecto al Ensamble Maestro 7B-9B"),
        ("08_Transiciones", df_trans, "Frecuencia de cada transición de error (Real -> Predicción) en Oro 927"),
        ("09_Casos_Reales", df_ejemplos, "Casos reales ilustrativos del Estándar de Oro 927"),
    ]
    for idx_h, (nom_hoja, df_h, tit_h) in enumerate(hojas):
        ws = wb.active if idx_h == 0 else wb.create_sheet(title=nom_hoja)
        ws.title = nom_hoja
        estilizar_hoja(ws, df_h, titulo=tit_h)
    wb.save(OUT_DIR / "01_TABLAS_ANALISIS_ERRORES_ORO927.xlsx")

    # Generar figuras 300 DPI
    modelos_fig = [
        ("voto_ensamble_alumnos", "Ensamble Maestro 7B-9B (Techo Docente)", "Greys", "#475569"),
        ("pred_fourier_1d", "Fourier FNet 1D (Kc=64, p=0.15)", "Greens", "#15803D"),
        ("pred_minilm_l12", "Transformer MiniLM-L12 (p=0.25)", "Blues", "#1D4ED8"),
        ("pred_linearsvc", "TF-IDF + LinearSVC (10k, C=0.1)", "Oranges", "#D97706"),
    ]
    graficar_matrices_confusion(df_gold, modelos_fig, FIG_DIR / "fig01_matrices_confusion_3x3_oro927.png")
    graficar_diagnostico_f1_y_errores(df_clases_927, df_estrato, df_herencia, FIG_DIR / "fig02_f1_por_clase_y_diagnostico_errores_oro927.png")

    # Guardar resumen JSON de control
    resumen_json = {
        "n_oro_927": len(df_gold),
        "n_oro_492": len(df_492),
        "n_errores_fourier_1d": n_err,
        "herencia_maestro_pct": round(hered_exacto / n_err * 100.0, 2),
        "error_propio_destilacion_pct": round(error_propio_destilacion / n_err * 100.0, 2),
        "tiempo_total_seg": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_DIR / "metadatos_analisis_errores.json", "w", encoding="utf-8") as f:
        json.dump(resumen_json, f, indent=2, ensure_ascii=False)

    print("\n=== TABLA RESUMEN GLOBAL (ORO 927) ===")
    print(df_resumen_global[df_resumen_global["particion"] == "Oro_Oficial_927"].to_string(index=False))
    print("\n=== MCNEMAR & ACUERDO INTER-MODELO (ORO 927) ===")
    print(df_mcnemar[["modelo_A", "modelo_B", "solo_A_acierta", "solo_B_acierta", "p_mcnemar_exacto", "acuerdo_A_vs_B_pct", "kappa_A_vs_B"]].to_string(index=False))
    print("\n=== EXACTITUD SEGÚN ACUERDO HUMANO (ORO 927) ===")
    print(df_estrato.to_string(index=False))
    print("\n=== ANATOMÍA DE ERRORES DE FOURIER 1D ===")
    print(df_herencia.to_string(index=False))
    print("\n=== TRANSICIONES DE CONFUSIÓN (TOP) ===")
    print(df_trans.to_string(index=False))
    print(f"\n✓ Punto 4B completado en {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
