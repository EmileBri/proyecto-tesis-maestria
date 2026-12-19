#!/usr/bin/env python3
"""Suite académica de 19 figuras (300 DPI) para defensa ante comité de tesis.

Estilo visual académico sobrio (sin estética genérica de IA ni plantilla corporativa):
- Fondo blanco puro (#FFFFFF) en lienzo y subpaneles, sin franjas superiores ni
  cajas de colores pastel flotantes sobre los datos.
- Tipografía estándar científica (Arial / DejaVu Sans), pesos normales en ejes,
  ticks y anotaciones directas; negritas restringidas a títulos y encabezados de panel.
- Paleta científica apagada y apta para daltonismo.
- Cobertura completa de preguntas comparativas de comité sobre Pasto v1, v2a y v2b.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

# ==============================================================================
# RUTAS Y PALETA CIENTÍFICA APAGADA
# ==============================================================================
RAIZ = Path(__file__).resolve().parents[2]
DIR_RES_V2 = RAIZ / "resultados" / "pasto_v2"
DIR_DAT_V2 = RAIZ / "datos" / "pasto_v2"
DIR_OUT_RES = DIR_RES_V2 / "figuras_comparativa_completa_300dpi"
DIR_OUT_REU = DIR_OUT_RES

DIR_OUT_REU.mkdir(parents=True, exist_ok=True)
DIR_OUT_RES.mkdir(parents=True, exist_ok=True)

C_V1 = "#6E7781"      # Gris pizarra (histórico)
C_V2A = "#2B5C8F"     # Azul marino académico (desbalanceada con contexto)
C_V2B = "#2E7D5B"     # Verde bosque sobrio (balanceada 1:1:1 con contexto)
C_ROJO = "#B84A39"    # Terracota apagado (pérdida / error grave)
C_AMB = "#C57B1B"     # Ámbar sobrio (Neutral / advertencia / v1 ref)
C_SPEC = "#5B4B8A"    # Índigo sobrio (espectrales)
C_TRANS = "#2B5C8F"   # Azul marino (transformers)
C_CLAS = "#57606A"    # Acero oscuro (clásicos)
C_HUM = "#2C353D"     # Carbón (referencia humana / docente)
C_TEXTO = "#222222"
C_SUB = "#4A5568"
C_EJES = "#555555"
C_GRID = "#E2E5E9"

ORDEN_MODELOS = [
    "TF-IDF LinearSVC (10k, C=0.1)",
    "TF-IDF RL (25k, C=0.5)",
    "TF-IDF ComplementNB (10k, a=0.5)",
    "MiniLM-L12 (p=0.25)",
    "DistilBERT (p=0.30)",
    "MiniLM-L6 (p=0.20)",
    "Fourier FNet 1D (V2, Kc=64, p=0.15)",
    "Wavelet Haar 1D (V9, p=0.15)",
    "FFT+IFFT Aprendible (V6, lr_spec=1e-2)",
]

CORTO = {
    "TF-IDF LinearSVC (10k, C=0.1)": "TF-IDF LinearSVC",
    "TF-IDF RL (25k, C=0.5)": "TF-IDF Reg. Log.",
    "TF-IDF ComplementNB (10k, a=0.5)": "TF-IDF Compl. NB",
    "MiniLM-L12 (p=0.25)": "MiniLM-L12",
    "DistilBERT (p=0.30)": "DistilBERT",
    "MiniLM-L6 (p=0.20)": "MiniLM-L6",
    "Fourier FNet 1D (V2, Kc=64, p=0.15)": "Fourier FNet 1D (V2)",
    "Wavelet Haar 1D (V9, p=0.15)": "Wavelet Haar 1D (V9)",
    "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": "FFT+IFFT Aprende (V6)",
}

FAMILIA = {
    "TF-IDF LinearSVC (10k, C=0.1)": "Clásico",
    "TF-IDF RL (25k, C=0.5)": "Clásico",
    "TF-IDF ComplementNB (10k, a=0.5)": "Clásico",
    "MiniLM-L12 (p=0.25)": "Transformer",
    "DistilBERT (p=0.30)": "Transformer",
    "MiniLM-L6 (p=0.20)": "Transformer",
    "Fourier FNet 1D (V2, Kc=64, p=0.15)": "Espectral",
    "Wavelet Haar 1D (V9, p=0.15)": "Espectral",
    "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": "Espectral",
}

COLOR_FAMILIA = {
    "Clásico": C_CLAS,
    "Transformer": C_TRANS,
    "Espectral": C_SPEC,
}

SLUG_CLASICOS_MAP = {
    "TF-IDF LinearSVC (10k, C=0.1)": "svc",
    "TF-IDF RL (25k, C=0.5)": "rl",
    "TF-IDF ComplementNB (10k, a=0.5)": "cnb",
}


def configurar_estilo() -> None:
    """Configura apariencia académica sobria en blanco puro."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "font.weight": "normal",
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "normal",
            "axes.labelcolor": C_TEXTO,
            "axes.edgecolor": C_EJES,
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "xtick.color": C_TEXTO,
            "ytick.color": C_TEXTO,
            "legend.fontsize": 8.6,
            "legend.frameon": False,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def estilizar_eje(ax: plt.Axes, grid_axis: str = "x") -> None:
    """Estandariza bordes, rejilla discreta y fondo blanco en cada panel."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_EJES)
    ax.spines["bottom"].set_color(C_EJES)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def titulo_figura(fig: plt.Figure, titulo: str, nota: str = "") -> None:
    """Coloca título académico sobrio y opcionalmente una nota breve al pie."""
    fig.text(
        0.04,
        0.945,
        titulo,
        fontsize=12.2,
        fontweight="bold",
        color=C_TEXTO,
        va="top",
        ha="left",
    )
    if nota:
        fig.text(
            0.04,
            0.015,
            nota,
            fontsize=8.2,
            fontweight="normal",
            color=C_SUB,
            va="bottom",
            ha="left",
        )


def a_pct(v: float) -> float:
    """Convierte escala 0..1 a porcentaje si hace falta."""
    vf = float(v)
    return vf * 100.0 if vf <= 1.0 else vf


def repartir_etiquetas_y(vals: list[float], min_gap: float) -> list[float]:
    """Separa alturas de etiquetas muy cercanas evitando traslapes verticales."""
    if not vals:
        return []
    orden = np.argsort(vals)
    pos = np.array(vals, dtype=float)
    for k in range(1, len(orden)):
        i_p, i_c = orden[k - 1], orden[k]
        if pos[i_c] - pos[i_p] < min_gap:
            pos[i_c] = pos[i_p] + min_gap
    pos -= np.mean(pos) - np.mean(vals)
    for k in range(1, len(orden)):
        i_p, i_c = orden[k - 1], orden[k]
        if pos[i_c] - pos[i_p] < min_gap:
            pos[i_c] = pos[i_p] + min_gap
    return pos.tolist()


def guardar_figura(fig: plt.Figure, nombre_archivo: str) -> None:
    """Exporta PNG a 300 DPI en la carpeta de reunión y en resultados."""
    for carpeta in (DIR_OUT_REU, DIR_OUT_RES):
        fig.savefig(carpeta / nombre_archivo, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [OK] {nombre_archivo}")


# ==============================================================================
# CARGA DE ARTEFACTOS VIGENTES
# ==============================================================================
def cargar_datos() -> dict:
    """Lee dinámicamente resultados y datos reales sin modificar fuentes."""
    auditoria = pd.read_csv(DIR_RES_V2 / "01_auditoria_limpieza_pasto_v2.csv")
    ab_comp = pd.read_csv(DIR_RES_V2 / "02_gate_oro927_492_comparativa_ab.csv")
    ab_mcnemar = pd.read_csv(DIR_RES_V2 / "02_gate_oro927_mcnemar.csv")
    ab_cambios = pd.read_csv(DIR_RES_V2 / "02_gate_oro927_cambios_detalle.csv")
    aud_52k = pd.read_csv(DIR_RES_V2 / "03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv")
    with open(DIR_RES_V2 / "03_metadatos_particion_pasto_v2.json", encoding="utf-8") as f:
        meta_part = json.load(f)

    clas_res = pd.read_csv(DIR_RES_V2 / "04_clasicos_resumen_v2a_v2b.csv")
    neur_res = pd.read_csv(DIR_RES_V2 / "05_neurales_resumen_v2a_v2b.csv")
    clas_folds = pd.read_csv(DIR_RES_V2 / "04_clasicos_10folds_v2a_v2b.csv")
    neur_folds = pd.read_csv(DIR_RES_V2 / "05_neurales_10folds_v2a_v2b.csv")
    clas_folds["slug"] = clas_folds["regimen"] + "_" + clas_folds["modelo"].map(SLUG_CLASICOS_MAP)
    folds_all = pd.concat([clas_folds, neur_folds], ignore_index=True)

    maestra = pd.read_csv(DIR_RES_V2 / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv")
    mcnemar_est = pd.read_csv(DIR_RES_V2 / "06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv")
    tukey = pd.read_csv(DIR_RES_V2 / "06_tukey_hsd_005_pasto_v2.csv")
    ood = pd.read_csv(DIR_RES_V2 / "06_ood_4000_v1_vs_v2a_vs_v2b.csv")
    selectiva = pd.read_csv(DIR_RES_V2 / "06_selectiva_oro927_v2a_v2b.csv")

    oro_ctx = pd.read_csv(DIR_DAT_V2 / "oro_927_con_contexto.csv")
    pred_clas_oro = pd.read_csv(DIR_RES_V2 / "04_clasicos_predicciones_oro927.csv")
    pred_neur_oro = pd.read_csv(DIR_RES_V2 / "05_neurales_predicciones_oro927.csv")
    meta_prod = pd.read_csv(
        DIR_DAT_V2 / "meta_productos_pasto.csv",
        usecols=["parent_asin", "tiene_features", "tiene_description", "titulo_producto_en"],
    )
    pseudo_52k_asin = pd.read_csv(
        DIR_DAT_V2 / "pasto_v2_pseudoetiquetas_52k.csv.gz",
        usecols=["parent_asin"],
    )

    nb1_oro = pd.read_csv(
        RAIZ / "resultados" / "analisis_estadistico_notebooks" / "nb1_estandar_oro_metricas_y_pruebas.csv"
    )
    v1_sweet = pd.read_csv(
        RAIZ / "resultados" / "sweetspot_hiperparametros" / "resumen_sweetspot_optimos.csv"
    )
    v1_espect = pd.read_csv(
        RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv"
    )
    v1_ic95 = pd.read_csv(
        RAIZ / "resultados" / "analisis_estadistico_notebooks" / "nb2_ic95_bootstrap_oro927_492.csv"
    )
    v1_pred_oro = pd.read_csv(
        RAIZ
        / "documentos"
        / "reuniones"
        / "reunion_2026-12-04"
        / "02_ANALISIS_ERRORES_ORO927"
        / "predicciones_completas_oro927.csv"
    )

    return {
        "auditoria": auditoria,
        "ab_comp": ab_comp,
        "ab_mcnemar": ab_mcnemar,
        "ab_cambios": ab_cambios,
        "aud_52k": aud_52k,
        "meta_part": meta_part,
        "clas_res": clas_res,
        "neur_res": neur_res,
        "folds_all": folds_all,
        "maestra": maestra,
        "mcnemar_est": mcnemar_est,
        "tukey": tukey,
        "ood": ood,
        "selectiva": selectiva,
        "oro_ctx": oro_ctx,
        "pred_clas_oro": pred_clas_oro,
        "pred_neur_oro": pred_neur_oro,
        "meta_prod": meta_prod,
        "pseudo_52k_asin": pseudo_52k_asin,
        "nb1_oro": nb1_oro,
        "v1_sweet": v1_sweet,
        "v1_espect": v1_espect,
        "v1_ic95": v1_ic95,
        "v1_pred_oro": v1_pred_oro,
    }


def extraer_perfil_v1(d: dict) -> dict[str, dict[str, float]]:
    """Extrae métricas históricas v1 consolidadas por modelo desde fuentes vigentes."""
    sw = d["v1_sweet"].set_index("modelo_familia")
    esp = d["v1_espect"].set_index("variante")
    ic = d["v1_ic95"]
    ic927 = ic[ic["particion"] == "Oro Oficial (n=927)"].set_index("modelo")
    ic492 = ic[ic["particion"] == "Oro Balanceado (n=492)"].set_index("modelo")

    return {
        "TF-IDF LinearSVC (10k, C=0.1)": {
            "train": sw.loc["LinearSVC_L2_balanced", "train_f1_macro"] * 100.0,
            "val": sw.loc["LinearSVC_L2_balanced", "val_f1_macro"] * 100.0,
            "test": sw.loc["LinearSVC_L2_balanced", "test_f1_macro"] * 100.0,
            "oro927": ic927.loc["TF-IDF LinearSVC", "f1_macro_pct"],
            "oro927_acc": ic927.loc["TF-IDF LinearSVC", "exactitud_pct"],
            "oro927_kappa": ic927.loc["TF-IDF LinearSVC", "kappa"],
            "oro492": ic492.loc["TF-IDF LinearSVC", "f1_macro_pct"],
            "brecha": sw.loc["LinearSVC_L2_balanced", "brecha_train_val"] * 100.0,
        },
        "TF-IDF RL (25k, C=0.5)": {
            "train": sw.loc["RL_L2_balanced", "train_f1_macro"] * 100.0,
            "val": sw.loc["RL_L2_balanced", "val_f1_macro"] * 100.0,
            "test": sw.loc["RL_L2_balanced", "test_f1_macro"] * 100.0,
            "oro927": sw.loc["RL_L2_balanced", "oro927_f1_macro"] * 100.0,
            "oro492": sw.loc["RL_L2_balanced", "oro492_f1_macro"] * 100.0,
            "brecha": sw.loc["RL_L2_balanced", "brecha_train_val"] * 100.0,
        },
        "MiniLM-L12 (p=0.25)": {
            "train": sw.loc["MiniLM-L12", "train_f1_macro"] * 100.0,
            "val": sw.loc["MiniLM-L12", "val_f1_macro"] * 100.0,
            "test": sw.loc["MiniLM-L12", "test_f1_macro"] * 100.0,
            "oro927": ic927.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"],
            "oro927_acc": ic927.loc["MiniLM-L12 (p=0.25)", "exactitud_pct"],
            "oro927_kappa": ic927.loc["MiniLM-L12 (p=0.25)", "kappa"],
            "oro492": ic492.loc["MiniLM-L12 (p=0.25)", "f1_macro_pct"],
            "brecha": sw.loc["MiniLM-L12", "brecha_train_val"] * 100.0,
        },
        "DistilBERT (p=0.30)": {
            "train": sw.loc["DistilBERT", "train_f1_macro"] * 100.0,
            "val": sw.loc["DistilBERT", "val_f1_macro"] * 100.0,
            "test": sw.loc["DistilBERT", "test_f1_macro"] * 100.0,
            "oro927": sw.loc["DistilBERT", "oro927_f1_macro"] * 100.0,
            "oro492": sw.loc["DistilBERT", "oro492_f1_macro"] * 100.0,
            "brecha": sw.loc["DistilBERT", "brecha_train_val"] * 100.0,
        },
        "MiniLM-L6 (p=0.20)": {
            "train": sw.loc["MiniLM-L6", "train_f1_macro"] * 100.0,
            "val": sw.loc["MiniLM-L6", "val_f1_macro"] * 100.0,
            "test": sw.loc["MiniLM-L6", "test_f1_macro"] * 100.0,
            "oro927": esp.loc["V0_MiniLM_L6_Base", "oro927_f1_macro"] * 100.0,
            "oro492": esp.loc["V0_MiniLM_L6_Base", "oro492_f1_macro"] * 100.0,
            "f1_neg": esp.loc["V0_MiniLM_L6_Base", "oro927_f1_negativo"] * 100.0,
            "f1_neu": esp.loc["V0_MiniLM_L6_Base", "oro927_f1_neutral"] * 100.0,
            "f1_pos": esp.loc["V0_MiniLM_L6_Base", "oro927_f1_positivo"] * 100.0,
            "brecha": sw.loc["MiniLM-L6", "brecha_train_val"] * 100.0,
        },
        "Fourier FNet 1D (V2, Kc=64, p=0.15)": {
            "train": esp.loc["V2_FFT1D_Re_Kc64", "train_f1_macro"] * 100.0,
            "val": esp.loc["V2_FFT1D_Re_Kc64", "val_f1_macro"] * 100.0,
            "test": esp.loc["V2_FFT1D_Re_Kc64", "test_f1_macro"] * 100.0,
            "oro927": ic927.loc["Fourier FNet 1D (Kc=64)", "f1_macro_pct"],
            "oro927_acc": ic927.loc["Fourier FNet 1D (Kc=64)", "exactitud_pct"],
            "oro927_kappa": ic927.loc["Fourier FNet 1D (Kc=64)", "kappa"],
            "oro492": ic492.loc["Fourier FNet 1D (Kc=64)", "f1_macro_pct"],
            "f1_neg": esp.loc["V2_FFT1D_Re_Kc64", "oro927_f1_negativo"] * 100.0,
            "f1_neu": esp.loc["V2_FFT1D_Re_Kc64", "oro927_f1_neutral"] * 100.0,
            "f1_pos": esp.loc["V2_FFT1D_Re_Kc64", "oro927_f1_positivo"] * 100.0,
            "brecha": (esp.loc["V2_FFT1D_Re_Kc64", "train_f1_macro"] - esp.loc["V2_FFT1D_Re_Kc64", "val_f1_macro"]) * 100.0,
        },
        "Wavelet Haar 1D (V9, p=0.15)": {
            "train": esp.loc["V9_Wavelet_Haar_1D", "train_f1_macro"] * 100.0,
            "val": esp.loc["V9_Wavelet_Haar_1D", "val_f1_macro"] * 100.0,
            "test": esp.loc["V9_Wavelet_Haar_1D", "test_f1_macro"] * 100.0,
            "oro927": esp.loc["V9_Wavelet_Haar_1D", "oro927_ensamble10_f1"] * 100.0,
            "oro492": esp.loc["V9_Wavelet_Haar_1D", "oro492_f1_macro"] * 100.0,
            "f1_neg": esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_negativo"] * 100.0,
            "f1_neu": esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_neutral"] * 100.0,
            "f1_pos": esp.loc["V9_Wavelet_Haar_1D", "oro927_f1_positivo"] * 100.0,
            "brecha": (esp.loc["V9_Wavelet_Haar_1D", "train_f1_macro"] - esp.loc["V9_Wavelet_Haar_1D", "val_f1_macro"]) * 100.0,
        },
        "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": {
            "train": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "train_f1_macro"] * 100.0,
            "val": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "val_f1_macro"] * 100.0,
            "test": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "test_f1_macro"] * 100.0,
            "oro927": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_ensamble10_f1"] * 100.0,
            "oro492": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro492_f1_macro"] * 100.0,
            "f1_neg": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_negativo"] * 100.0,
            "f1_neu": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_neutral"] * 100.0,
            "f1_pos": esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "oro927_f1_positivo"] * 100.0,
            "brecha": (esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "train_f1_macro"] - esp.loc["V6_FFT1D_IFFT_Aprendible_Kc64", "val_f1_macro"]) * 100.0,
        },
    }


# ==============================================================================
# FIGURA 01: LIMPIEZA EN CASCADA Y COBERTURA DE METADATOS AMAZON
# ==============================================================================
def fig_01_limpieza_y_metadatos(d: dict) -> None:
    aud = d["auditoria"]
    fig = plt.figure(figsize=(14.4, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.36, top=0.83, bottom=0.14, left=0.06, right=0.96)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="y")
    pasos = [
        "Pool v1\n(sin oro)",
        "Vacíos /\nnulos",
        "Duplicados",
        "Emojis /\nsímbolos",
        "Ultracortos\n(<3 pal)",
        "Rating\n1-5 válido",
        "Corpus v2\nlimpio",
    ]
    vals = aud["registros_restantes"].tolist()
    drops = aud["eliminados_en_paso"].tolist()
    alturas = [vals[0]] + drops[1:] + [vals[-1]]
    bases = [0] + [vals[i] for i in range(1, len(vals))] + [0]
    colores = [C_V1] + [C_ROJO if v > 0 else "#C8CFD6" for v in drops[1:]] + [C_V2A]
    x = np.arange(len(pasos))

    for i in range(len(x)):
        h, b = alturas[i], bases[i]
        is_drop = 0 < i < len(x) - 1
        if is_drop and h == 0:
            ax1.plot([i - 0.30, i + 0.30], [b, b], color=C_SUB, linewidth=2.0)
            ax1.text(i, b + 1200, "0", ha="center", va="bottom", fontsize=8.8, color=C_SUB)
        else:
            ax1.bar(i, h, bottom=b, width=0.56, color=colores[i], edgecolor="#FFFFFF", linewidth=0.8)
            if i in (0, len(x) - 1):
                pct = 100.0 if i == 0 else (vals[-1] / vals[0]) * 100.0
                ax1.text(i, h / 2.0, f"{h:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=9.0, color="#FFFFFF")
            else:
                pct_drop = (h / vals[0]) * 100.0
                ax1.text(i, b + h + 1100, f"-{h:,}\n({pct_drop:.2f}%)", ha="center", va="bottom", fontsize=8.6, color=C_ROJO)

    for i in range(len(x) - 1):
        nivel = vals[i] if i < len(vals) else vals[-1]
        ax1.plot([i + 0.28, i + 0.72], [nivel, nivel], color="#9AA5B1", linestyle=":", linewidth=1.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(pasos, fontsize=8.8)
    ax1.set_ylim(0, 66500)
    ax1.set_ylabel("Número de reseñas")
    ax1.set_title("(a) Cascada de filtrado sobre el pool sin oro (57,181 a 52,683)", loc="left", pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    mp = d["meta_prod"]
    p52_meta = d["pseudo_52k_asin"].merge(mp, on="parent_asin", how="left")
    oro = d["oro_ctx"]

    def stats_cov(df_s: pd.DataFrame) -> list[float]:
        tit = df_s["titulo_producto_en"].fillna("").astype(str).str.strip().ne("")
        feat = df_s["tiene_features"].fillna(False).astype(bool)
        desc = df_s["tiene_description"].fillna(False).astype(bool)
        return [tit.mean() * 100.0, feat.mean() * 100.0, desc.mean() * 100.0, (tit & (feat | desc)).mean() * 100.0]

    cov_p, cov_52, cov_o = stats_cov(mp), stats_cov(p52_meta), stats_cov(oro)
    dims = ["Título del producto", "Viñetas breves (features)", "Descripción larga", "Título + contexto completo"]
    y = np.arange(len(dims))
    h = 0.24

    b1 = ax2.barh(y - h, cov_p, height=h, color=C_HUM, label=f"Productos ASIN (n={len(mp):,})")
    b2 = ax2.barh(y, cov_52, height=h, color=C_V2A, label=f"Corpus v2 limpio (n={len(p52_meta):,})")
    b3 = ax2.barh(y + h, cov_o, height=h, color=C_V2B, label=f"Oro Oficial (n={len(oro):,})")

    for bars, col in ((b1, C_HUM), (b2, C_V2A), (b3, C_V2B)):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 1.4, bar.get_y() + bar.get_height() / 2.0, f"{w:.1f}%", va="center", ha="left", fontsize=8.5, color=col)

    ax2.set_yticks(y)
    ax2.set_yticklabels(dims, fontsize=9.0)
    ax2.set_ylim(4.45, -0.55)
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Cobertura de metadatos (%)")
    ax2.set_title("(b) Cobertura de contexto Amazon incorporado en v2 (0% en v1)", loc="left", pad=10)
    ax2.legend(loc="lower center", ncol=2, fontsize=8.4)

    html_san = int(aud["html_saneado_pool"].iloc[-1])
    titulo_figura(
        fig,
        "Depuración del corpus de pasto y cobertura de metadatos de producto (v1 frente a v2)",
        f"Nota: se descartaron 4,498 registros (7.87%) por vacíos, duplicados, solo símbolos o menos de 3 palabras alfabéticas; {html_san:,} reseñas con HTML se sanearon y conservaron.",
    )
    guardar_figura(fig, "01_limpieza_y_cobertura_metadatos.png")


# ==============================================================================
# FIGURA 02: VALIDACIÓN A/B DEL DOCENTE CON CONTEXTO Y TRANSICIONES MCNEMAR
# ==============================================================================
def fig_02_validacion_docente_contexto(d: dict) -> None:
    ab = d["ab_comp"]
    camb = d["ab_cambios"]
    mcn = d["ab_mcnemar"]
    fig = plt.figure(figsize=(14.8, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.45, 1.05], width_ratios=[1.12, 1.0], hspace=0.48, wspace=0.33, top=0.84, bottom=0.12, left=0.15, right=0.96)

    ax1 = fig.add_subplot(gs[:, 0])
    estilizar_eje(ax1, grid_axis="x")
    metricas = [
        ("Oro_Oficial_927", "exactitud_pct", "Oro 927: Exactitud (%)"),
        ("Oro_Oficial_927", "f1_macro_pct", "Oro 927: Macro-F1 (%)"),
        ("Oro_Oficial_927", "kappa", "Oro 927: Cohen Kappa x 100"),
        ("Oro_Oficial_927", "f1_neutral", "Oro 927: F1 Neutral (%)"),
        ("Oro_Oficial_927", "unanimidad_3de3_pct", "Oro 927: Unanimidad 3/3 (%)"),
        ("Oro_Balanceado_492", "exactitud_pct", "Oro 492: Exactitud (%)"),
        ("Oro_Balanceado_492", "f1_macro_pct", "Oro 492: Macro-F1 (%)"),
        ("Oro_Balanceado_492", "kappa", "Oro 492: Cohen Kappa x 100"),
        ("Oro_Balanceado_492", "unanimidad_3de3_pct", "Oro 492: Unanimidad 3/3 (%)"),
    ]
    cfgs = [
        ("v1_original_sin_ctx", "v1 original (sin contexto)", C_V1, "o"),
        ("v2_limpio_sin_ctx", "v2 limpio (sin contexto)", C_AMB, "s"),
        ("v2_limpio_con_ctx", "v2 limpio + contexto", C_V2A, "D"),
    ]
    y = np.array([0, 1, 2, 3, 4, 5.6, 6.6, 7.6, 8.6])
    ax1.axhline(4.8, color=C_GRID, linewidth=1.2)

    for idx_m, (sub, col, _) in enumerate(metricas):
        vals = []
        for c_k, _, _, _ in cfgs:
            row = ab[(ab["subconjunto"] == sub) & (ab["configuracion"] == c_k)].iloc[0]
            v = float(row[col])
            if col in ("kappa", "f1_neutral") and v <= 1.0:
                v *= 100.0
            vals.append(v)
        ax1.plot([min(vals), max(vals)], [y[idx_m], y[idx_m]], color="#C8CFD6", linewidth=2.2, zorder=1)
        for j, (_, _, c, mk) in enumerate(cfgs):
            ax1.scatter(vals[j], y[idx_m], color=c, marker=mk, s=66, zorder=3, edgecolors="#FFFFFF", linewidths=0.7)
        dlt = vals[2] - vals[0]
        c_del = C_V2B if dlt >= 0 else C_ROJO
        ax1.text(max(vals) + 0.9, y[idx_m], f"{vals[2]:.2f} ({dlt:+.2f})", va="center", ha="left", fontsize=8.6, color=c_del)

    ax1.set_yticks(y)
    ax1.set_yticklabels([m[2] for m in metricas], fontsize=9.0)
    ax1.set_ylim(10.3, -0.5)
    ax1.set_xlim(48, 96)
    ax1.set_xlabel("Valor métrico (% o puntos kappa x 100)")
    ax1.set_title("(a) Evolución del ensamble docente 7B-9B en Oro 927 y Oro 492", loc="left", pad=10)
    handles = [Line2D([0], [0], color=c, marker=mk, linestyle="", markersize=7, label=lbl) for _, lbl, c, mk in cfgs]
    ax1.legend(handles=handles, loc="lower right", fontsize=8.4)

    # (b) Jueces individuales
    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    jueces = [
        ("Qwen2.5-7B", "v1_qwen_7b", "v2con_qwen_7b"),
        ("Llama3.1-8B", "v1_llama_8b", "v2con_llama_8b"),
        ("Gemma2-9B", "v1_gemma_9b", "v2con_gemma_9b"),
        ("Ensamble (May.)", "v1_original_sin_ctx", "v2_limpio_con_ctx"),
    ]
    yj = np.arange(len(jueces))
    for i, (_, k1, k2) in enumerate(jueces):
        r1 = ab[(ab["subconjunto"] == "Oro_Oficial_927") & (ab["configuracion"] == k1)].iloc[0]
        r2 = ab[(ab["subconjunto"] == "Oro_Oficial_927") & (ab["configuracion"] == k2)].iloc[0]
        a1, a2 = float(r1["exactitud_pct"]), float(r2["exactitud_pct"])
        f1a, f1b = float(r1["f1_macro_pct"]), float(r2["f1_macro_pct"])
        ax2.plot([a1, a2], [i - 0.14, i - 0.14], color=C_V2A, lw=2.0)
        ax2.scatter(a1, i - 0.14, color=C_V1, s=50, zorder=3)
        ax2.scatter(a2, i - 0.14, color=C_V2A, s=62, marker="D", zorder=4)
        ax2.plot([f1a, f1b], [i + 0.14, i + 0.14], color=C_V2B, lw=2.0, ls="--")
        ax2.scatter(f1a, i + 0.14, color="#9AA5B1", s=46, marker="s", zorder=3)
        ax2.scatter(f1b, i + 0.14, color=C_V2B, s=58, marker="s", zorder=4)
        ax2.text(max(a1, a2) + 0.35, i - 0.14, f"Acc {a1:.1f} a {a2:.1f}%", va="center", fontsize=8.3, color=C_V2A)
        ax2.text(max(f1a, f1b) + 0.35, i + 0.14, f"F1 {f1a:.1f} a {f1b:.1f}%", va="center", fontsize=8.3, color=C_V2B)

    ax2.set_yticks(yj)
    ax2.set_yticklabels([j[0] for j in jueces], fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(63.0, 81.0)
    ax2.set_xlabel("Desempeño en Oro Oficial n=927 (%)")
    ax2.set_title("(b) Salto por modelo juez LLM (v1 a v2 + contexto)", loc="left", pad=10)
    leg_b = [
        Line2D([0], [0], color=C_V2A, marker="D", lw=1.8, markersize=6, label="Exactitud"),
        Line2D([0], [0], color=C_V2B, marker="s", lw=1.8, ls="--", markersize=6, label="Macro-F1"),
    ]
    ax2.legend(handles=leg_b, loc="lower left", fontsize=8.3)

    # (c) Transiciones exactas McNemar v2+ctx vs v1 (dinámicas desde 02_gate_oro927_cambios_detalle.csv)
    ax3 = fig.add_subplot(gs[1, 1])
    estilizar_eje(ax3, grid_axis="x")
    corr_sub = camb[camb["resultado_cambio"] == "CORRIGE"]
    romp_sub = camb[camb["resultado_cambio"] == "ROMPE"]
    transiciones = [
        ("Neutral a Positivo", int(((corr_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (corr_sub["v2con_voto_ensamble"] == "Positivo")).sum()), int(((romp_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (romp_sub["v2con_voto_ensamble"] == "Positivo")).sum())),
        ("Neutral a Negativo", int(((corr_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (corr_sub["v2con_voto_ensamble"] == "Negativo")).sum()), int(((romp_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (romp_sub["v2con_voto_ensamble"] == "Negativo")).sum())),
        ("Positivo/Neg a Neutral u otro", int(len(corr_sub) - ((corr_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (corr_sub["v2con_voto_ensamble"].isin(["Positivo", "Negativo"]))).sum()), int(len(romp_sub) - ((romp_sub["v1_voto_ensamble_7b9b"] == "Neutral") & (romp_sub["v2con_voto_ensamble"].isin(["Positivo", "Negativo"]))).sum())),
    ]
    yt = np.arange(len(transiciones))
    for i, (lbl_t, nc, nr) in enumerate(transiciones):
        ax3.barh(i, nc, height=0.48, color=C_V2B, label="Corrige al docente" if i == 0 else "")
        ax3.barh(i, -nr, height=0.48, color=C_ROJO, label="Rompe acierto previo" if i == 0 else "")
        if nc > 0:
            ax3.text(nc + 1.5, i, f"+{nc}", va="center", ha="left", fontsize=8.5, color=C_V2B)
        if nr > 0:
            ax3.text(-nr - 1.5, i, f"-{nr}", va="center", ha="right", fontsize=8.5, color=C_ROJO)

    ax3.axvline(0, color=C_EJES, linewidth=1.0)
    ax3.set_yticks(yt)
    ax3.set_yticklabels([t[0] for t in transiciones], fontsize=8.8)
    ax3.invert_yaxis()
    ax3.set_xlim(-35, 68)
    m_p = float(mcn[(mcn["subconjunto"] == "Oro_Oficial_927") & (mcn["comparacion"] == "v2_con_ctx vs v1_original")]["mcnemar_p"].iloc[0])
    ax3.set_xlabel(f"Casos en Oro 927 (total: +73 corregidos vs -50 rotos, p = {m_p:.4f})")
    ax3.set_title("(c) Desglose de transiciones de cambio en McNemar", loc="left", pad=8)
    ax3.legend(loc="lower right", fontsize=8.2)

    titulo_figura(
        fig,
        "Validación experimental A/B del ensamble docente 7B-9B al incorporar contexto del producto",
        "Nota: las 21 predicciones donde v1 y v2+ctx fallaron de forma distinta ('NEUTRO_AMBOS_ERR') no alteran el balance de aciertos McNemar.",
    )
    guardar_figura(fig, "02_validacion_docente_con_contexto.png")


# ==============================================================================
# FIGURA 03: PSEUDOETIQUETAS 52,683 Y BALANCEO 1:1:1 EN CV
# ==============================================================================
def fig_03_pseudoetiquetas_y_balanceo(d: dict) -> None:
    aud52 = d["aud_52k"].set_index("clase")
    mpart = d["meta_part"]
    fig = plt.figure(figsize=(14.8, 5.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 0.80, 1.18], wspace=0.33, top=0.82, bottom=0.15, left=0.06, right=0.97)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    clases = ["Positivo", "Negativo", "Neutral"]
    y = np.arange(len(clases))
    h = 0.34
    v1_p = [float(aud52.loc[c, "v1_pct"]) for c in clases]
    v2_p = [float(aud52.loc[c, "v2_pct"]) for c in clases]
    v1_c = [int(aud52.loc[c, "v1_conteo"]) for c in clases]
    dlt = [float(aud52.loc[c, "delta_pp"]) for c in clases]

    ax1.barh(y - h / 2, v1_p, height=h, color=C_V1, label="v1 (sin contexto)")
    ax1.barh(y + h / 2, v2_p, height=h, color=C_V2A, label="v2 (con contexto)")
    for i in range(len(clases)):
        ax1.text(v1_p[i] + 1.0, y[i] - h / 2, f"{v1_p[i]:.1f}% ({v1_c[i]:,})", va="center", fontsize=8.4, color=C_V1)
        ax1.text(v2_p[i] + 1.0, y[i] + h / 2, f"{v2_p[i]:.1f}% ({dlt[i]:+.2f} pp)", va="center", fontsize=8.5, color=C_V2A)

    ax1.set_yticks(y)
    ax1.set_yticklabels(clases, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 74)
    ax1.set_xlabel("Proporción en 52,683 pseudoetiquetas (%)")
    ax1.set_title("(a) Distribución de clases del docente", loc="left", pad=10)
    ax1.legend(loc="lower right", fontsize=8.4)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="y")
    u1, u2 = float(mpart["v1_unanimidad_3de3_pct"]), float(mpart["v2_unanimidad_3de3_pct"])
    ax2.bar([0, 1], [u1, u2], width=0.50, color=[C_V1, C_V2B])
    for i, vu in enumerate([u1, u2]):
        ax2.text(i, vu / 2.0, f"{vu:.2f}%", ha="center", va="center", color="#FFFFFF", fontsize=10.0)
    ax2.text(0.5, 98.5, f"+{u2 - u1:.2f} pp de acuerdo 3/3", ha="center", fontsize=8.8, color=C_V2B)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["v1\n(sin contexto)", "v2\n(con contexto)"], fontsize=9.0)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Reseñas con acuerdo unánime 3/3 (%)")
    ax2.set_title("(b) Consenso entre los 3 jueces LLM", loc="left", pad=10)

    ax3 = fig.add_subplot(gs[0, 2])
    estilizar_eje(ax3, grid_axis="x")
    dist_dev = mpart["v2_distribucion_dev"]
    min_c = int(mpart["v2b_min_c_por_clase_en_fold_train"])
    c_pos = round(dist_dev["Positivo"] * 0.9)
    c_neg = round(dist_dev["Negativo"] * 0.9)
    c_neu = 37931 - c_pos - c_neg
    pos_a, neg_a, neu_a = np.array([c_pos, min_c]), np.array([c_neg, min_c]), np.array([c_neu, min_c])
    yr = np.array([0.1, 1.1])

    ax3.barh(yr, pos_a, height=0.36, color=C_V2B, label="Positivo")
    ax3.barh(yr, neg_a, left=pos_a, height=0.36, color=C_ROJO, label="Negativo")
    ax3.barh(yr, neu_a, left=pos_a + neg_a, height=0.36, color=C_AMB, label="Neutral")

    ax3.text(0, -0.22, "v2a Desbalanceada (37,931/fold, razón 6.5:1)", fontsize=8.9, color=C_V2A)
    ax3.text(0, 0.78, f"v2b Balanceada 1:1:1 (8,655/fold, min_c = {min_c:,})", fontsize=8.9, color=C_V2B)
    ax3.text(pos_a[0] / 2, yr[0], f"{pos_a[0]:,}", ha="center", va="center", color="#FFFFFF", fontsize=8.5)
    ax3.text(pos_a[0] + neg_a[0] / 2, yr[0], f"{neg_a[0]:,}", ha="center", va="center", color="#FFFFFF", fontsize=8.5)
    ax3.text(pos_a[0] + neg_a[0] + neu_a[0] / 2, yr[0], "2.9k", ha="center", va="center", color="#FFFFFF", fontsize=8.0)
    ax3.text(8655 + 1000, yr[1], f"{min_c:,} por clase (33.3% cada una)", va="center", fontsize=8.6, color=C_V2B)

    ax3.set_yticks([])
    ax3.set_ylim(1.65, -0.45)
    ax3.set_xlim(0, 42500)
    ax3.set_xlabel("Instancias de entrenamiento por pliegue (9/10 de desarrollo)")
    ax3.set_title("(c) Composición de entrenamiento v2a frente a v2b", loc="left", pad=10)
    ax3.legend(loc="lower right", ncol=3, fontsize=8.4)

    titulo_figura(
        fig,
        "Efecto del contexto en el corpus pseudoetiquetado (n = 52,683) y diseño de entrenamiento 1:1:1",
    )
    guardar_figura(fig, "03_pseudoetiquetas_y_particion_balanceada.png")


# ==============================================================================
# FIGURA 04 (NUEVA): ESCALERA PROXY ESTRELLAS -> CLÁSICOS -> NEURALES -> DOCENTE
# ==============================================================================
def fig_04_escalera_estrellas_docente(d: dict) -> None:
    ma = d["maestra"]
    v1p = d["v1_pred_oro"]
    oro = d["oro_ctx"]
    ab = d["ab_comp"]

    # Proxy estrellas exacto en Oro 927 y Oro 492
    df_px = oro[["idx", "es_492_balanceado", "voto_humano_final"]].merge(v1p[["idx", "proxy_estrellas"]], on="idx")
    px_927 = f1_score(df_px["voto_humano_final"], df_px["proxy_estrellas"], average="macro") * 100.0
    sub492 = df_px[df_px["es_492_balanceado"]]
    px_492 = f1_score(sub492["voto_humano_final"], sub492["proxy_estrellas"], average="macro") * 100.0

    v1_map = extraer_perfil_v1(d)
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    modelos_escalera = [
        ("Proxy calificación (estrellas)", None),
        ("TF-IDF ComplementNB (10k, a=0.5)", "TF-IDF ComplementNB"),
        ("TF-IDF RL (25k, C=0.5)", "TF-IDF Reg. Log."),
        ("TF-IDF LinearSVC (10k, C=0.1)", "TF-IDF LinearSVC"),
        ("DistilBERT (p=0.30)", "DistilBERT"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier FNet 1D (V2)"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar 1D (V9)"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT Aprende (V6)"),
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12"),
        ("Docente 7B-9B (ensamble)", None),
    ]

    fig = plt.figure(figsize=(15.0, 6.9))
    gs = gridspec.GridSpec(1, 2, wspace=0.18, top=0.80, bottom=0.14, left=0.17, right=0.96)

    for p_idx, (sub_ab, pref_col, tit, show_y) in enumerate([
        ("Oro_Oficial_927", "oro927", "(a) Oro Oficial (n = 927)", True),
        ("Oro_Balanceado_492", "oro492", "(b) Oro Balanceado (n = 492)", False),
    ]):
        ax = fig.add_subplot(gs[0, p_idx])
        estilizar_eje(ax, grid_axis="x")
        doc_v1 = float(ab[(ab["subconjunto"] == sub_ab) & (ab["configuracion"] == "v1_original_sin_ctx")]["f1_macro_pct"].iloc[0])
        doc_v2 = float(ab[(ab["subconjunto"] == sub_ab) & (ab["configuracion"] == "v2_limpio_con_ctx")]["f1_macro_pct"].iloc[0])
        px_val = px_927 if p_idx == 0 else px_492

        ax.axvline(doc_v2, color=C_HUM, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axvline(px_val, color=C_ROJO, linestyle=":", linewidth=1.0, alpha=0.7)

        for y_i, (key, nom_m) in enumerate(modelos_escalera):
            if key == "Proxy calificación (estrellas)":
                ax.scatter(px_val, y_i, color=C_ROJO, marker="X", s=78, zorder=4)
                ret = (px_val / doc_v2) * 100.0
                ax.text(76.2, y_i, f"{px_val:.2f}% ({ret:.1f}%)", va="center", ha="left", fontsize=8.3, color=C_ROJO)
            elif key == "Docente 7B-9B (ensamble)":
                ax.scatter(doc_v1, y_i, facecolors="none", edgecolors=C_V1, marker="s", s=64, lw=1.4, zorder=4)
                ax.scatter(doc_v2, y_i, color=C_HUM, marker="*", s=110, zorder=5)
                ax.text(76.2, y_i, f"v1 {doc_v1:.2f} / v2 {doc_v2:.2f}% (100%)", va="center", ha="left", fontsize=8.3, color=C_HUM)
            else:
                va = float(m_a.loc[key, f"{pref_col}_f1_ens10_pct"])
                vb = float(m_b.loc[key, f"{pref_col}_f1_ens10_pct"])
                pts = [va, vb]
                if key in v1_map:
                    vv1 = float(v1_map[key][pref_col])
                    pts.append(vv1)
                    ax.scatter(vv1, y_i, facecolors="none", edgecolors=C_AMB, marker="s", s=54, lw=1.3, zorder=4)
                ax.plot([min(pts), max(pts)], [y_i, y_i], color="#CBD2D9", lw=1.8, zorder=1)
                ax.scatter(va, y_i, color=C_V2A, marker="o", s=58, zorder=3)
                ax.scatter(vb, y_i, color=C_V2B, marker="D", s=54, zorder=3)
                best_v2 = max(va, vb)
                ret = (best_v2 / doc_v2) * 100.0
                ax.text(76.2, y_i, f"{va:.1f} / {vb:.1f}% (ret. {ret:.1f}%)", va="center", ha="left", fontsize=8.3, color=C_TEXTO)

        ax.text(76.2, len(modelos_escalera) - 0.15, "v2a / v2b (retención mejor v2)", ha="left", va="bottom", fontsize=8.4, color=C_SUB)
        ax.set_yticks(np.arange(len(modelos_escalera)))
        if show_y:
            lbls_y = [m[1] if m[1] else m[0] for m in modelos_escalera]
            ax.set_yticklabels(lbls_y, fontsize=9.0)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlim(53.0, 88.5)
        ax.set_ylim(-0.6, len(modelos_escalera) - 0.1)
        ax.set_xlabel("Macro-F1 externo (%)")
        ax.set_title(tit, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=C_ROJO, marker="X", ls="", markersize=7, label="Proxy estrellas"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="s", ls="", markersize=7, label="v1 ref."),
        Line2D([0], [0], color=C_V2A, marker="o", ls="", markersize=7, label="v2a (desbalanceada)"),
        Line2D([0], [0], color=C_V2B, marker="D", ls="", markersize=6.5, label="v2b (balanceada 1:1:1)"),
        Line2D([0], [0], color=C_HUM, marker="*", ls="", markersize=9.5, label="Docente v2+ctx (techo 100%)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.892), ncol=5, fontsize=8.5)

    titulo_figura(
        fig,
        "Escalera completa frente al límite inferior (estrellas) y al techo docente 7B-9B en oro humano",
        "Nota: en Oro 492 balanceado, FFT+IFFT V6 v2b alcanza 73.06%, reteniendo 99.8% del desempeño del ensamble docente v2+ctx (73.23%).",
    )
    guardar_figura(fig, "04_escalera_modelos_estrellas_y_docente.png")


# ==============================================================================
# FIGURA 05: TRAYECTORIA MULTIPARTICIÓN (TRAIN, VAL, TEST, ORO 492, ORO 927)
# ==============================================================================
def fig_05_trayectoria_multiparticion(d: dict) -> None:
    ma = d["maestra"]
    res_all = pd.concat([d["clas_res"], d["neur_res"]], ignore_index=True)
    v1_map = extraer_perfil_v1(d)

    fig = plt.figure(figsize=(15.2, 7.5))
    gs = gridspec.GridSpec(1, 2, wspace=0.14, top=0.81, bottom=0.14, left=0.18, right=0.97)
    etapas = [
        ("train_f1_macro", "Train", "#9AA5B1", "d", 48),
        ("val_10cv_pct", "Val 10-CV", C_V2A, "o", 56),
        ("test_interno_pct", "Test interno", "#3182CE", "s", 52),
        ("oro492_f1_ens10_pct", "Oro 492", C_SPEC, "^", 76),
        ("oro927_f1_ens10_pct", "Oro 927", C_HUM, "*", 115),
    ]

    for reg_key, tit, gcell, show_y in [
        ("v2a_desbalanceada", "(a) Régimen v2a Desbalanceada (37,931/fold)", gs[0, 0], True),
        ("v2b_balanceada", "(b) Régimen v2b Balanceada 1:1:1 (8,655/fold)", gs[0, 1], False),
    ]:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        sub_m = ma[ma["regimen"] == reg_key].set_index("modelo")
        sub_r = res_all[res_all["regimen"] == reg_key].set_index("modelo")

        ax.axhline(2.5, color=C_GRID, linewidth=1.1)
        ax.axhline(5.5, color=C_GRID, linewidth=1.1)

        for y_i, mod in enumerate(ORDEN_MODELOS):
            vt = a_pct(sub_r.loc[mod, "train_f1_macro"])
            vv = float(sub_m.loc[mod, "val_10cv_pct"])
            vts = float(sub_m.loc[mod, "test_interno_pct"])
            v492 = float(sub_m.loc[mod, "oro492_f1_ens10_pct"])
            v927 = float(sub_m.loc[mod, "oro927_f1_ens10_pct"])
            todos = [vt, vv, vts, v492, v927]
            ax.plot([min(todos), max(todos)], [y_i, y_i], color="#CBD2D9", lw=2.1, zorder=1)
            for col_k, _, col_pt, mk, sz in etapas:
                val = vt if col_k == "train_f1_macro" else float(sub_m.loc[mod, col_k])
                ax.scatter(val, y_i, color=col_pt, marker=mk, s=sz, zorder=3, edgecolors="#FFFFFF", linewidths=0.6)
            ax.text(min(todos) - 0.65, y_i, f"{v927:.1f}", va="center", ha="right", fontsize=8.4, color=C_HUM)
            ax.text(max(todos) + 0.65, y_i, f"{vt:.1f}", va="center", ha="left", fontsize=8.4, color=C_SUB)
            if show_y and mod in v1_map:
                ax.scatter(v1_map[mod]["oro927"], y_i, facecolors="none", edgecolors=C_AMB, marker="o", s=78, lw=1.4, zorder=4)

        ax.set_yticks(np.arange(len(ORDEN_MODELOS)))
        if show_y:
            ax.set_yticklabels([CORTO[m] for m in ORDEN_MODELOS], fontsize=9.1)
            ax.text(50.5, 2.36, "Clásicos", fontsize=8.3, color=C_SUB, va="top")
            ax.text(50.5, 5.36, "Transformers", fontsize=8.3, color=C_SUB, va="top")
            ax.text(50.5, 8.36, "Espectrales", fontsize=8.3, color=C_SUB, va="top")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlim(49.5, 97.5)
        ax.set_ylim(-0.55, 8.65)
        ax.set_xlabel("Macro-F1 (%)")
        ax.set_title(tit, loc="left", pad=10)

    handles = [Line2D([0], [0], color=col_pt, marker=mk, ls="", markersize=7.5, label=lbl) for _, lbl, col_pt, mk, _ in etapas]
    handles.append(Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="o", ls="", markersize=7.5, markeredgewidth=1.4, label="v1 Oro 927 ref."))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.89), ncol=6, fontsize=8.5)

    titulo_figura(
        fig,
        "Trayectoria completa de desempeño por partición en los nueve modelos evaluados",
        "Nota: Val y Test de v2 excluyen 3,761 ultracortos eliminados del pool; la comparación externa directa con v1 corresponde exclusivamente a Oro 927 y Oro 492.",
    )
    guardar_figura(fig, "05_trayectoria_multiparticion_modelos.png")


# ==============================================================================
# FIGURA 06: ESTABILIDAD EN 10 FOLDS (VAL) Y BRECHA TRAIN - VAL
# ==============================================================================
def fig_06_estabilidad_10folds_sobreajuste(d: dict) -> None:
    folds = d["folds_all"]
    v1_map = extraer_perfil_v1(d)
    fig = plt.figure(figsize=(14.6, 7.1))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.28, 1.0], wspace=0.20, top=0.83, bottom=0.13, left=0.16, right=0.97)

    mods_rev = list(reversed(ORDEN_MODELOS))
    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    rng = np.random.default_rng(42)

    for idx, mod in enumerate(mods_rev):
        f2a = folds[(folds["regimen"] == "v2a_desbalanceada") & (folds["modelo"] == mod)]["val_f1_macro"].values * 100.0
        f2b = folds[(folds["regimen"] == "v2b_balanceada") & (folds["modelo"] == mod)]["val_f1_macro"].values * 100.0
        ax1.boxplot(
            [f2a], positions=[idx + 0.17], widths=0.25, orientation="horizontal", patch_artist=True, showfliers=False,
            medianprops=dict(color=C_TEXTO, lw=1.3), whiskerprops=dict(color=C_V2A, lw=1.0), capprops=dict(color=C_V2A, lw=1.0),
            boxprops=dict(facecolor="#D9E6F2", edgecolor=C_V2A, lw=1.0),
        )
        ax1.boxplot(
            [f2b], positions=[idx - 0.17], widths=0.25, orientation="horizontal", patch_artist=True, showfliers=False,
            medianprops=dict(color=C_TEXTO, lw=1.3), whiskerprops=dict(color=C_V2B, lw=1.0), capprops=dict(color=C_V2B, lw=1.0),
            boxprops=dict(facecolor="#D6ECE2", edgecolor=C_V2B, lw=1.0),
        )
        jit = rng.uniform(-0.05, 0.05, size=len(f2a))
        ax1.scatter(f2a, idx + 0.17 + jit, color=C_V2A, s=14, alpha=0.72, zorder=4)
        ax1.scatter(f2b, idx - 0.17 + jit, color=C_V2B, s=14, alpha=0.72, zorder=4)
        if mod in v1_map:
            ax1.scatter(v1_map[mod]["val"], idx + 0.17, facecolors="none", edgecolors=C_AMB, marker="D", s=40, lw=1.3, zorder=5)

    ax1.set_yticks(np.arange(len(mods_rev)))
    ax1.set_yticklabels([CORTO[m] for m in mods_rev], fontsize=9.0)
    ax1.set_xlim(66.5, 86.2)
    ax1.set_ylim(-0.6, 9.15)
    ax1.set_xlabel("Macro-F1 de validación en 10 folds (%)")
    ax1.set_title("(a) Varianza entre los 10 pliegues internos", loc="left", pad=10)
    leg_a = [
        mpatches.Patch(facecolor="#D9E6F2", edgecolor=C_V2A, label="v2a Desbalanceada"),
        mpatches.Patch(facecolor="#D6ECE2", edgecolor=C_V2B, label="v2b Balanceada"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="D", ls="", markersize=6, label="v1 Sweetspot CV"),
    ]
    ax1.legend(handles=leg_a, loc="lower left", fontsize=8.4)

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvline(5.0, color=C_V2B, linestyle=":", linewidth=1.1)
    ax2.text(4.8, 8.9, "Umbral 5 pp", ha="right", va="center", fontsize=8.3, color=C_V2B)
    for idx, mod in enumerate(mods_rev):
        g2a = folds[(folds["regimen"] == "v2a_desbalanceada") & (folds["modelo"] == mod)]["brecha_train_val"].mean() * 100.0
        g2b = folds[(folds["regimen"] == "v2b_balanceada") & (folds["modelo"] == mod)]["brecha_train_val"].mean() * 100.0
        ax2.barh(idx + 0.16, g2a, height=0.28, color=C_V2A)
        ax2.barh(idx - 0.16, g2b, height=0.28, color=C_V2B)
        ax2.text(g2a + 0.25, idx + 0.16, f"{g2a:.2f}", va="center", fontsize=8.2, color=C_V2A, bbox=dict(boxstyle="square,pad=0.04", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
        ax2.text(g2b + 0.25, idx - 0.16, f"{g2b:.2f}", va="center", fontsize=8.2, color=C_V2B)
        if mod in v1_map:
            ax2.scatter(v1_map[mod]["brecha"], idx, color=C_AMB, marker="D", s=34, zorder=5)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0, 20.5)
    ax2.set_xlabel("Brecha promedio Train menos Val (pp)")
    ax2.set_title("(b) Brecha de sobreajuste por régimen", loc="left", pad=10)

    titulo_figura(
        fig,
        "Estabilidad en validación cruzada (10 folds) y riesgo de sobreajuste Train frente a Val",
        "Nota: al reducir cada pliegue de 37,931 a 8,655 ejemplos en v2b, la brecha Train menos Val sube en todos los modelos manteniendo mayor capacidad de memorización.",
    )
    guardar_figura(fig, "06_estabilidad_10folds_y_sobreajuste.png")


# ==============================================================================
# FIGURA 07 (NUEVA): ESTABILIDAD EN ORO 927 POR FOLD Y GANANCIA DEL ENSAMBLE
# ==============================================================================
def fig_07_estabilidad_oro_y_ensamble(d: dict) -> None:
    folds = d["folds_all"]
    ma = d["maestra"]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    fig = plt.figure(figsize=(14.8, 7.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22, top=0.83, bottom=0.14, left=0.16, right=0.97)
    mods_rev = list(reversed(ORDEN_MODELOS))

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    rng = np.random.default_rng(7)
    for idx, mod in enumerate(mods_rev):
        o2a = folds[(folds["regimen"] == "v2a_desbalanceada") & (folds["modelo"] == mod)]["oro927_f1_macro"].values * 100.0
        o2b = folds[(folds["regimen"] == "v2b_balanceada") & (folds["modelo"] == mod)]["oro927_f1_macro"].values * 100.0
        ens_a = float(m_a.loc[mod, "oro927_f1_ens10_pct"])
        ens_b = float(m_b.loc[mod, "oro927_f1_ens10_pct"])

        ax1.boxplot(
            [o2a], positions=[idx + 0.17], widths=0.25, orientation="horizontal", patch_artist=True, showfliers=False,
            medianprops=dict(color=C_TEXTO, lw=1.2), whiskerprops=dict(color=C_V2A, lw=1.0), capprops=dict(color=C_V2A, lw=1.0),
            boxprops=dict(facecolor="#D9E6F2", edgecolor=C_V2A, lw=1.0),
        )
        ax1.boxplot(
            [o2b], positions=[idx - 0.17], widths=0.25, orientation="horizontal", patch_artist=True, showfliers=False,
            medianprops=dict(color=C_TEXTO, lw=1.2), whiskerprops=dict(color=C_V2B, lw=1.0), capprops=dict(color=C_V2B, lw=1.0),
            boxprops=dict(facecolor="#D6ECE2", edgecolor=C_V2B, lw=1.0),
        )
        jit = rng.uniform(-0.04, 0.04, size=len(o2a))
        ax1.scatter(o2a, idx + 0.17 + jit, color=C_V2A, s=13, alpha=0.65)
        ax1.scatter(o2b, idx - 0.17 + jit, color=C_V2B, s=13, alpha=0.65)
        ax1.scatter(ens_a, idx + 0.17, color=C_HUM, marker="*", s=88, zorder=6)
        ax1.scatter(ens_b, idx - 0.17, color=C_HUM, marker="*", s=88, zorder=6)

    ax1.set_yticks(np.arange(len(mods_rev)))
    ax1.set_yticklabels([CORTO[m] for m in mods_rev], fontsize=9.0)
    ax1.set_xlim(52.0, 70.5)
    ax1.set_xlabel("Macro-F1 en Oro Oficial n=927 (%)")
    ax1.set_title("(a) Folds individuales frente a ensamble de 10 folds en Oro 927", loc="left", pad=10)
    leg1 = [
        mpatches.Patch(facecolor="#D9E6F2", edgecolor=C_V2A, label="10 folds v2a"),
        mpatches.Patch(facecolor="#D6ECE2", edgecolor=C_V2B, label="10 folds v2b"),
        Line2D([0], [0], color=C_HUM, marker="*", ls="", markersize=9, label="Ensamble 10-folds"),
    ]
    ax1.legend(handles=leg1, loc="lower left", fontsize=8.4)

    # (b) Ganancia neta del ensamble 10-folds respecto a la media de 1 fold en Oro 927 y Oro 492
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvline(0.0, color=C_EJES, linewidth=1.0)
    h = 0.20
    for idx, mod in enumerate(mods_rev):
        g_927_a = float(m_a.loc[mod, "oro927_f1_ens10_pct"]) - float(m_a.loc[mod, "oro927_f1_medio_pct"])
        g_927_b = float(m_b.loc[mod, "oro927_f1_ens10_pct"]) - float(m_b.loc[mod, "oro927_f1_medio_pct"])
        g_492_a = float(m_a.loc[mod, "oro492_f1_ens10_pct"]) - float(m_a.loc[mod, "oro492_f1_medio_pct"])
        g_492_b = float(m_b.loc[mod, "oro492_f1_ens10_pct"]) - float(m_b.loc[mod, "oro492_f1_medio_pct"])
        ax2.barh(idx + 0.25, g_927_a, height=h, color=C_V2A, alpha=0.88, label="Oro 927 (v2a)" if idx == 0 else "")
        ax2.barh(idx + 0.05, g_492_a, height=h, color="#7CA3C8", label="Oro 492 (v2a)" if idx == 0 else "")
        ax2.barh(idx - 0.15, g_927_b, height=h, color=C_V2B, alpha=0.92, label="Oro 927 (v2b)" if idx == 0 else "")
        ax2.barh(idx - 0.35, g_492_b, height=h, color="#74B99B", label="Oro 492 (v2b)" if idx == 0 else "")
        ax2.text(max(g_927_b, g_492_b, g_927_a, g_492_a, 0.0) + 0.08, idx - 0.22, f"v2b +{g_492_b:.2f}", va="center", fontsize=8.0, color=C_V2B)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(-1.0, 2.75)
    ax2.set_xlabel("Ganancia del ensamble frente a la media de 1 fold (pp)")
    ax2.set_title("(b) Efecto de promediar probabilidades de 10 folds", loc="left", pad=10)
    ax2.legend(loc="upper right", fontsize=8.2)

    titulo_figura(
        fig,
        "Variabilidad entre modelos individuales en oro humano y ganancia del ensamble de 10 pliegues",
        "Nota: en v2b (pliegues más pequeños), el ensamble aporta mayor reducción de varianza externa (hasta +1.93 pp en Wavelet Haar V9 y +1.91 pp en FFT+IFFT V6 sobre Oro 492).",
    )
    guardar_figura(fig, "07_estabilidad_oro_y_efecto_ensamble.png")


# ==============================================================================
# FIGURA 08: FOREST PLOT ORO 927 Y ORO 492 CON IC 95% BOOTSTRAP
# ==============================================================================
def fig_08_oro927_y_oro492_ic95(d: dict) -> None:
    ma = d["maestra"]
    v1_map = extraer_perfil_v1(d)
    ab_927 = d["ab_comp"][(d["ab_comp"]["subconjunto"] == "Oro_Oficial_927") & (d["ab_comp"]["configuracion"] == "v2_limpio_con_ctx")].iloc[0]
    ab_492 = d["ab_comp"][(d["ab_comp"]["subconjunto"] == "Oro_Balanceado_492") & (d["ab_comp"]["configuracion"] == "v2_limpio_con_ctx")].iloc[0]

    fig = plt.figure(figsize=(15.0, 7.3))
    gs = gridspec.GridSpec(1, 2, wspace=0.16, top=0.80, bottom=0.13, left=0.17, right=0.97)
    orden_desc = sorted(
        ORDEN_MODELOS,
        key=lambda m: max(ma[ma["modelo"] == m]["oro492_f1_ens10_pct"].max(), ma[ma["modelo"] == m]["oro927_f1_ens10_pct"].max()),
    )

    for titulo_p, pref, doc_ref, gcell, show_y in [
        ("(a) Oro Oficial (n = 927, distribución natural)", "oro927", float(ab_927["f1_macro_pct"]), gs[0, 0], True),
        ("(b) Oro Balanceado (n = 492, 164 por clase)", "oro492", float(ab_492["f1_macro_pct"]), gs[0, 1], False),
    ]:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        ax.axvline(doc_ref, color=C_HUM, linestyle="--", linewidth=1.1, alpha=0.8)
        ax.text(doc_ref + 0.25, 0.25, f"Docente v2\n{doc_ref:.2f}%", fontsize=8.2, color=C_HUM, va="bottom")

        m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
        m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

        for i, mod in enumerate(orden_desc):
            va = float(m_a.loc[mod, f"{pref}_f1_ens10_pct"])
            lo_a, hi_a = float(m_a.loc[mod, f"{pref}_f1_ic95_lo"]), float(m_a.loc[mod, f"{pref}_f1_ic95_hi"])
            vb = float(m_b.loc[mod, f"{pref}_f1_ens10_pct"])
            lo_b, hi_b = float(m_b.loc[mod, f"{pref}_f1_ic95_lo"]), float(m_b.loc[mod, f"{pref}_f1_ic95_hi"])
            ax.errorbar(va, i + 0.16, xerr=[[va - lo_a], [hi_a - va]], fmt="o", color=C_V2A, ecolor=C_V2A, elinewidth=1.4, capsize=2.8, markersize=6.0)
            ax.errorbar(vb, i - 0.16, xerr=[[vb - lo_b], [hi_b - vb]], fmt="D", color=C_V2B, ecolor=C_V2B, elinewidth=1.4, capsize=2.8, markersize=5.6)
            if mod in v1_map:
                ax.scatter(float(v1_map[mod][pref]), i, facecolors="none", edgecolors=C_AMB, marker="s", s=54, lw=1.3, zorder=5)
            dlt = vb - va
            c_del = C_V2B if dlt >= 0 else C_ROJO
            ax.text(77.4, i, f"{va:.1f} vs {vb:.1f} ({dlt:+.2f})", va="center", ha="left", fontsize=8.3, color=c_del)

        ax.text(77.4, len(orden_desc) - 0.22, "v2a vs v2b (dif.)", ha="left", va="bottom", fontsize=8.4, color=C_SUB)
        ax.set_yticks(np.arange(len(orden_desc)))
        if show_y:
            ax.set_yticklabels([CORTO[m] for m in orden_desc], fontsize=9.1)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlim(53.0, 86.2)
        ax.set_ylim(-0.6, len(orden_desc) - 0.1)
        ax.set_xlabel("Macro-F1 Ensamble 10-Folds (% con IC 95% bootstrap)")
        ax.set_title(titulo_p, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=C_V2A, marker="o", lw=1.4, markersize=6, label="v2a Desbalanceada (IC 95%)"),
        Line2D([0], [0], color=C_V2B, marker="D", lw=1.4, markersize=5.6, label="v2b Balanceada 1:1:1 (IC 95%)"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="s", ls="", markersize=7, markeredgewidth=1.3, label="v1 Histórico ref."),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.885), ncol=3, fontsize=8.7)

    titulo_figura(
        fig,
        "Desempeño externo con intervalos de confianza bootstrap al 95% (B = 5,000) en Oro 927 y Oro 492",
    )
    guardar_figura(fig, "08_evaluacion_externa_oro927_oro492_ic95.png")


# ==============================================================================
# FIGURA 09 (NUEVA): EXACTITUD, MACRO-F1, COHEN KAPPA Y ACUERDO HUMANO
# ==============================================================================
def fig_09_exactitud_f1_kappa_humano(d: dict) -> None:
    ma = d["maestra"]
    v1p = d["v1_pred_oro"]
    oro = d["oro_ctx"]
    ab = d["ab_comp"][d["ab_comp"]["subconjunto"] == "Oro_Oficial_927"]
    nb1 = d["nb1_oro"]
    row_f = nb1[nb1["subconjunto"] == "Oro oficial (n=927)"].iloc[0]
    fleiss_k = float(row_f["fleiss_kappa"])
    fleiss_lo, fleiss_hi = float(row_f["kappa_ic95_inf"]), float(row_f["kappa_ic95_sup"])
    krip_ord = float(row_f["krip_ordinal"])

    df_px = oro[["idx", "voto_humano_final"]].merge(v1p[["idx", "proxy_estrellas"]], on="idx")
    v1_map = extraer_perfil_v1(d)
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")
    ab_v2 = ab[ab["configuracion"] == "v2_limpio_con_ctx"].iloc[0]

    sistemas = [
        ("Proxy estrellas", f1_score(df_px["voto_humano_final"], df_px["proxy_estrellas"], average="macro") * 100.0, accuracy_score(df_px["voto_humano_final"], df_px["proxy_estrellas"]) * 100.0, cohen_kappa_score(df_px["voto_humano_final"], df_px["proxy_estrellas"])),
        ("v1 LinearSVC", v1_map["TF-IDF LinearSVC (10k, C=0.1)"]["oro927"], v1_map["TF-IDF LinearSVC (10k, C=0.1)"]["oro927_acc"], v1_map["TF-IDF LinearSVC (10k, C=0.1)"]["oro927_kappa"]),
        ("v2a FFT+IFFT V6", float(m_a.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_f1_ens10_pct"]), float(m_a.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_acc_ens10_pct"]), float(m_a.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_kappa_ens10"])),
        ("v2a MiniLM-L12", float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_f1_ens10_pct"]), float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"]), float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_kappa_ens10"])),
        ("v2b Wavelet Haar V9", float(m_b.loc["Wavelet Haar 1D (V9, p=0.15)", "oro927_f1_ens10_pct"]), float(m_b.loc["Wavelet Haar 1D (V9, p=0.15)", "oro927_acc_ens10_pct"]), float(m_b.loc["Wavelet Haar 1D (V9, p=0.15)", "oro927_kappa_ens10"])),
        ("v2b FFT+IFFT V6", float(m_b.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_f1_ens10_pct"]), float(m_b.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_acc_ens10_pct"]), float(m_b.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro927_kappa_ens10"])),
        ("v2b MiniLM-L12", float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_f1_ens10_pct"]), float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"]), float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_kappa_ens10"])),
        ("v1 MiniLM-L12", v1_map["MiniLM-L12 (p=0.25)"]["oro927"], v1_map["MiniLM-L12 (p=0.25)"]["oro927_acc"], v1_map["MiniLM-L12 (p=0.25)"]["oro927_kappa"]),
        ("Docente 7B-9B v2+ctx", float(ab_v2["f1_macro_pct"]), float(ab_v2["exactitud_pct"]), float(ab_v2["kappa"])),
    ]

    fig = plt.figure(figsize=(14.8, 6.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.18, top=0.83, bottom=0.14, left=0.16, right=0.96)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    y = np.arange(len(sistemas))
    for i, (_, f1m, acc, kap) in enumerate(sistemas):
        k100 = kap * 100.0
        vals = [k100, f1m, acc]
        ax1.plot([min(vals), max(vals)], [i, i], color="#CBD2D9", lw=2.0, zorder=1)
        ax1.scatter(acc, i, color=C_V2A, marker="o", s=60, zorder=3, label="Exactitud (%)" if i == 0 else "")
        ax1.scatter(f1m, i, color=C_V2B, marker="D", s=56, zorder=4, label="Macro-F1 (%)" if i == 0 else "")
        ax1.scatter(k100, i, color=C_HUM, marker="s", s=54, zorder=3, label="Kappa x 100" if i == 0 else "")
        ax1.text(max(vals) + 0.8, i, f"Acc {acc:.1f} | F1 {f1m:.1f}", va="center", ha="left", fontsize=8.3, color=C_TEXTO)

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in sistemas], fontsize=9.0)
    ax1.set_xlim(38.0, 86.0)
    ax1.set_ylim(-0.6, 9.75)
    ax1.set_xlabel("Valor en Oro Oficial n=927 (% o Kappa x 100)")
    ax1.set_title("(a) Perfil conjunto Exactitud, Macro-F1 y Kappa", loc="left", pad=10)
    ax1.legend(loc="lower right", fontsize=8.4)

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvline(fleiss_k, color=C_ROJO, linestyle="--", linewidth=1.2)
    ax2.axvline(fleiss_lo, color=C_ROJO, linestyle=":", linewidth=0.9, alpha=0.75)
    ax2.axvline(fleiss_hi, color=C_ROJO, linestyle=":", linewidth=0.9, alpha=0.75)
    ax2.axvline(krip_ord, color=C_AMB, linestyle="-.", linewidth=1.1)

    ax2.text(fleiss_k - 0.008, 9.15, f"Fleiss humano\nκ = {fleiss_k:.3f}", ha="right", va="center", fontsize=8.2, color=C_ROJO, bbox=dict(boxstyle="square,pad=0.04", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
    ax2.text(krip_ord + 0.008, 9.15, f"Krip. ord.\n{krip_ord:.3f}", ha="left", va="center", fontsize=8.2, color=C_AMB)

    for i, (nom, _, _, kap) in enumerate(sistemas):
        col = C_V2A if "v2a" in nom else (C_V2B if "v2b" in nom else (C_ROJO if "Proxy" in nom else C_HUM))
        ax2.barh(i, kap, height=0.45, color=col, alpha=0.88)
        ax2.text(kap + 0.008, i, f"{kap:.3f}", va="center", ha="left", fontsize=8.5, color=col)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0.0, 0.65)
    ax2.set_xlabel("Concordancia ajustada por azar (Kappa de Cohen)")
    ax2.set_title("(b) Acuerdo modelo-oro frente a acuerdo entre humanos", loc="left", pad=10)

    titulo_figura(
        fig,
        "Comparación simultánea de Exactitud, Macro-F1 y Kappa frente al acuerdo inter-anotador humano",
        f"Nota: los 3 anotadores humanos tuvieron Fleiss κ = {fleiss_k:.3f} (IC 95%: {fleiss_lo:.3f} a {fleiss_hi:.3f}); los modelos alcanzan κ entre 0.495 y 0.525 sobre el oro consolidado.",
    )
    guardar_figura(fig, "09_exactitud_f1_kappa_y_acuerdo_humano.png")


# ==============================================================================
# FIGURA 10 (NUEVA): MATRICES DE CONFUSIÓN Y ERRORES GRAVES (POS <-> NEG)
# ==============================================================================
def fig_10_confusion_y_errores_graves(d: dict) -> None:
    oro = d["oro_ctx"]
    pv1 = d["v1_pred_oro"]
    pcl = d["pred_clas_oro"]
    pnr = d["pred_neur_oro"]

    df = oro[["idx", "voto_humano_final"]].merge(
        pv1[["idx", "pred_minilm_l12", "pred_fourier_1d", "pred_linearsvc", "proxy_estrellas"]], on="idx"
    ).merge(pnr, on=["idx", "voto_humano_final"]).merge(
        pcl[["idx", "pred_v2a_desbalanceada_svc", "pred_v2b_balanceada_svc"]], on="idx"
    )

    clases = ["Negativo", "Neutral", "Positivo"]
    cms = [
        ("v1 MiniLM-L12 (desbalanceado)", "pred_minilm_l12", "(a) Matriz v1 MiniLM-L12"),
        ("v2a MiniLM-L12 (desbalanceado)", "pred_v2a_desbalanceada_minilm_l12", "(b) Matriz v2a MiniLM-L12"),
        ("v2b FFT+IFFT V6 (balanceado 1:1:1)", "pred_v2b_balanceada_fft_ifft_v6", "(c) Matriz v2b FFT+IFFT V6"),
    ]

    fig = plt.figure(figsize=(14.8, 8.4))
    gs_main = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.12], hspace=0.40, top=0.88, bottom=0.09, left=0.16, right=0.96)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[0], wspace=0.25)

    for k, (_, col_p, tit) in enumerate(cms):
        ax = fig.add_subplot(gs_top[0, k])
        cm = confusion_matrix(df["voto_humano_final"], df[col_p], labels=clases)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=92.0, aspect="auto")
        for r in range(3):
            for c in range(3):
                pct = cm_pct[r, c]
                c_txt = "#FFFFFF" if pct >= 52.0 else C_TEXTO
                ax.text(c, r, f"{cm[r, c]}\n({pct:.1f}%)", ha="center", va="center", fontsize=8.4, color=c_txt)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Neg", "Neu", "Pos"], fontsize=8.8)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Neg", "Neu", "Pos"] if k == 0 else ["", "", ""], fontsize=8.8)
        ax.set_xlabel("Predicción")
        if k == 0:
            ax.set_ylabel("Etiqueta humana real")
        ax.set_title(tit, loc="left", pad=8)

    # Fila inferior: Errores graves (Pos <-> Neg) vs adyacentes (<-> Neutral)
    ax_b = fig.add_subplot(gs_main[1])
    estilizar_eje(ax_b, grid_axis="x")
    lista_err = [
        ("Proxy estrellas", "proxy_estrellas"),
        ("v2a LinearSVC", "pred_v2a_desbalanceada_svc"),
        ("v1 LinearSVC", "pred_linearsvc"),
        ("v2b LinearSVC", "pred_v2b_balanceada_svc"),
        ("v2a FFT+IFFT V6", "pred_v2a_desbalanceada_fft_ifft_v6"),
        ("v2a MiniLM-L12", "pred_v2a_desbalanceada_minilm_l12"),
        ("v1 Fourier V2", "pred_fourier_1d"),
        ("v2b Wavelet Haar V9", "pred_v2b_balanceada_haar_v9"),
        ("v2b FFT+IFFT V6", "pred_v2b_balanceada_fft_ifft_v6"),
        ("v1 MiniLM-L12", "pred_minilm_l12"),
        ("v2b MiniLM-L12", "pred_v2b_balanceada_minilm_l12"),
    ]
    # Ordenar por % error grave ascendente para lectura directa
    rows_e = []
    for nom, col in lista_err:
        yt, yp = df["voto_humano_final"], df[col]
        err = yt != yp
        grave = ((yt == "Positivo") & (yp == "Negativo")) | ((yt == "Negativo") & (yp == "Positivo"))
        ady = err & (~grave)
        rows_e.append((nom, int(grave.sum()), grave.mean() * 100.0, int(ady.sum()), ady.mean() * 100.0))
    rows_e.sort(key=lambda t: t[2])  # menor error grave arriba

    ye = np.arange(len(rows_e))
    graves_pct = [r[2] for r in rows_e]
    ady_pct = [r[4] for r in rows_e]
    ax_b.barh(ye, graves_pct, height=0.56, color=C_ROJO, label="Error grave (Positivo confundido con Negativo)")
    ax_b.barh(ye, ady_pct, left=graves_pct, height=0.56, color="#C9CED4", label="Error adyacente (confusión con Neutral)")

    for i, (nom, ng, pg, na, pa) in enumerate(rows_e):
        ax_b.text(pg / 2.0, i, f"{pg:.1f}%", va="center", ha="center", fontsize=8.0, color="#FFFFFF")
        ax_b.text(pg + pa + 0.5, i, f"Total error: {pg + pa:.1f}% ({ng} graves, {na} adyacentes)", va="center", ha="left", fontsize=8.3, color=C_TEXTO)

    ax_b.set_yticks(ye)
    ax_b.set_yticklabels([r[0] for r in rows_e], fontsize=8.9)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 48.0)
    ax_b.set_xlabel("Porcentaje sobre el total de Oro Oficial (n = 927)")
    ax_b.set_title("(d) Errores graves de polaridad frente a errores adyacentes", loc="left", pad=10)
    ax_b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8.3)

    titulo_figura(
        fig,
        "Matrices de confusión en Oro 927 y análisis de gravedad de error (Positivo frente a Negativo)",
        "Nota: v2b MiniLM-L12 (4.2% de errores graves, n=39) y v2b V6 (4.7%, n=44) cometen menos inversiones graves de polaridad que v2a (6.1% a 6.8%).",
    )
    guardar_figura(fig, "10_matrices_confusion_y_errores_graves.png")


# ==============================================================================
# FIGURA 11: IMPACTO DEL BALANCEO (V2B - V2A) Y TIEMPO GPU L4
# ==============================================================================
def fig_11_efecto_balanceo_y_tiempo(d: dict) -> None:
    ma = d["maestra"]
    nr = d["neur_res"]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    fig = plt.figure(figsize=(15.2, 6.8))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[2.25, 1.15], wspace=0.40, top=0.83, bottom=0.14, left=0.15, right=0.97)
    gs_left = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.14)
    mods_rev = list(reversed(ORDEN_MODELOS))

    strips = [
        ("(a) Dif. Oro 927\nMacro-F1 (pp)", "oro927_f1_ens10_pct", True, (-2.6, 7.6)),
        ("(b) Dif. Oro 492\nMacro-F1 (pp)", "oro492_f1_ens10_pct", False, (-1.8, 10.6)),
        ("(c) Dif. Oro 927\nExactitud (pp)", "oro927_acc_ens10_pct", False, (-5.4, 1.8)),
    ]
    axes_s = []
    for k, (tit, col, show_y, xlims) in enumerate(strips):
        ax = fig.add_subplot(gs_left[0, k], sharey=axes_s[0] if axes_s else None)
        axes_s.append(ax)
        estilizar_eje(ax, grid_axis="x")
        ax.axvline(0.0, color=C_EJES, linewidth=1.0)
        for i, m in enumerate(mods_rev):
            diff = float(m_b.loc[m, col]) - float(m_a.loc[m, col])
            c = C_V2B if diff >= 0 else C_ROJO
            ax.barh(i, diff, height=0.54, color=c, alpha=0.9)
            off = 0.25 if diff >= 0 else -0.25
            ax.text(diff + off, i, f"{diff:+.2f}", va="center", ha="left" if diff >= 0 else "right", fontsize=8.3, color=c)
        ax.set_yticks(np.arange(len(mods_rev)))
        if show_y:
            ax.set_yticklabels([CORTO[m] for m in mods_rev], fontsize=9.0)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        ax.set_xlim(*xlims)
        ax.set_title(tit, loc="center", fontsize=9.8, pad=8)
        ax.set_xlabel("pp")

    ax4 = fig.add_subplot(gs_outer[1])
    estilizar_eje(ax4, grid_axis="x")
    neurales_rev = list(reversed(ORDEN_MODELOS[3:]))
    na = nr[nr["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    nb = nr[nr["regimen"] == "v2b_balanceada"].set_index("modelo")
    y_n = np.arange(len(neurales_rev))
    h = 0.34
    t_a = [float(na.loc[m, "tiempo_seg"]) / 60.0 for m in neurales_rev]
    t_b = [float(nb.loc[m, "tiempo_seg"]) / 60.0 for m in neurales_rev]

    ax4.barh(y_n + h / 2, t_a, height=h, color=C_V2A, label="v2a (37.9k/fold)")
    ax4.barh(y_n - h / 2, t_b, height=h, color=C_V2B, label="v2b (8.6k/fold)")
    for i in range(len(neurales_rev)):
        sp = t_a[i] / max(t_b[i], 0.01)
        ax4.text(t_a[i] + 0.5, y_n[i] + h / 2, f"{t_a[i]:.1f} min", va="center", fontsize=8.4, color=C_V2A)
        ax4.text(t_b[i] + 0.5, y_n[i] - h / 2, f"{t_b[i]:.1f} min ({sp:.1f}x)", va="center", fontsize=8.4, color=C_V2B)

    ax4.set_yticks(y_n)
    ax4.set_yticklabels([CORTO[m] for m in neurales_rev], fontsize=8.9)
    ax4.set_xlim(0, 38)
    ax4.set_xlabel("Tiempo total en 10 folds GPU L4 (min)")
    ax4.set_title("(d) Costo temporal de entrenamiento", loc="left", pad=8)
    ax4.legend(loc="lower right", fontsize=8.4)

    titulo_figura(
        fig,
        "Efecto neto del balanceo 1:1:1 (v2b menos v2a) sobre Macro-F1, exactitud cruda y tiempo en GPU",
    )
    guardar_figura(fig, "11_efecto_balanceo_v2b_y_costo_gpu.png")


# ==============================================================================
# FIGURA 12: RENDIMIENTO POR CLASE (NEGATIVO, NEUTRAL, POSITIVO)
# ==============================================================================
def fig_12_rendimiento_por_clase(d: dict) -> None:
    ma = d["maestra"]
    v1_map = extraer_perfil_v1(d)
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    fig = plt.figure(figsize=(15.0, 6.8))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, top=0.80, bottom=0.14, left=0.06, right=0.97)
    cfg = [
        ("oro927_f1_neg", "f1_neg", "(a) Clase Negativo", 39.0),
        ("oro927_f1_neu", "f1_neu", "(b) Clase Neutral (foco del balanceo)", 77.0),
        ("oro927_f1_pos", "f1_pos", "(c) Clase Positivo", 39.0),
    ]

    for k, (col_m, col_v1, tit, y_txt) in enumerate(cfg):
        ax = fig.add_subplot(gs[0, k])
        estilizar_eje(ax, grid_axis="y")
        for mod in ORDEN_MODELOS:
            fam = FAMILIA[mod]
            col = COLOR_FAMILIA[fam]
            lw = 2.0 if fam != "Clásico" else 1.1
            alpha = 0.85 if fam != "Clásico" else 0.50
            va, vb = float(m_a.loc[mod, col_m]), float(m_b.loc[mod, col_m])
            ax.plot([0, 1], [va, vb], color=col, lw=lw, alpha=alpha, marker="o", markersize=5.5)
            if mod in v1_map and col_v1 in v1_map[mod]:
                ax.scatter(-0.22, v1_map[mod][col_v1], facecolors="none", edgecolors=col, marker="D", s=44, lw=1.2, zorder=4)

        orden_b = sorted(ORDEN_MODELOS, key=lambda m: float(m_b.loc[m, col_m]), reverse=True)
        dest = [orden_b[0], orden_b[1], orden_b[-1]]
        ys_raw = [float(m_b.loc[m, col_m]) for m in dest]
        ys_adj = repartir_etiquetas_y(ys_raw, min_gap=4.2)
        for m_hl, yr_raw, yr_adj in zip(dest, ys_raw, ys_adj):
            col_hl = COLOR_FAMILIA[FAMILIA[m_hl]]
            ax.plot([1.02, 1.08], [yr_raw, yr_adj], color=col_hl, lw=0.8, alpha=0.75)
            ax.text(1.10, yr_adj, f"{CORTO[m_hl]}\n({yr_raw:.1f}%)", va="center", ha="left", fontsize=8.2, color=col_hl)

        ma_n = np.mean([float(m_a.loc[m, col_m]) for m in ORDEN_MODELOS[3:]])
        mb_n = np.mean([float(m_b.loc[m, col_m]) for m in ORDEN_MODELOS[3:]])
        ax.plot([0, 1], [ma_n, mb_n], color=C_TEXTO, lw=2.6, ls="--", zorder=6)
        ax.text(0.38, y_txt, f"Media neural:\n{ma_n:.1f}% a {mb_n:.1f}% ({mb_n - ma_n:+.1f} pp)", ha="center", va="center", fontsize=8.5, color=C_TEXTO)

        ax.set_xticks([-0.22, 0, 1])
        ax.set_xticklabels(["v1\nref.", "v2a\nDesbal.", "v2b\nBalanc."], fontsize=8.9)
        ax.set_xlim(-0.42, 1.92)
        ax.set_ylim(28, 84)
        ax.set_ylabel("F1 por clase en Oro 927 (%)" if k == 0 else "")
        ax.set_title(tit, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=C_SPEC, lw=2.0, marker="o", label="Espectrales (V2, V9, V6)"),
        Line2D([0], [0], color=C_TRANS, lw=2.0, marker="o", label="Transformers (L12, DistilBERT, L6)"),
        Line2D([0], [0], color=C_CLAS, lw=1.2, marker="o", label="Clásicos (SVC, RL, CNB)"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_SUB, marker="D", ls="", markersize=6, label="v1 Base"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.89), ncol=4, fontsize=8.6)

    titulo_figura(
        fig,
        "Trayectoria de rendimiento F1 por clase en Oro Oficial (n = 927) según régimen de entrenamiento",
    )
    guardar_figura(fig, "12_rendimiento_por_clase_oro927.png")


# ==============================================================================
# FIGURA 13 (NUEVA): RENDIMIENTO POR ESTRELLAS, CONTRADICCIONES Y LONGITUD
# ==============================================================================
def fig_13_estrellas_contradicciones_longitud(d: dict) -> None:
    oro = d["oro_ctx"]
    pv1 = d["v1_pred_oro"]
    pnr = d["pred_neur_oro"]
    df = oro[["idx", "rating", "voto_humano_final", "n_palabras_alfa"]].merge(
        pv1[["idx", "pred_minilm_l12", "proxy_estrellas"]], on="idx"
    ).merge(pnr[["idx", "pred_v2a_desbalanceada_minilm_l12", "pred_v2b_balanceada_fft_ifft_v6"]], on="idx")

    contrad_mask = df["proxy_estrellas"] != df["voto_humano_final"]
    sistemas = [
        ("Proxy estrellas", "proxy_estrellas", C_ROJO, "X"),
        ("v1 MiniLM-L12", "pred_minilm_l12", C_AMB, "s"),
        ("v2a MiniLM-L12", "pred_v2a_desbalanceada_minilm_l12", C_V2A, "o"),
        ("v2b FFT+IFFT V6", "pred_v2b_balanceada_fft_ifft_v6", C_V2B, "D"),
    ]

    fig = plt.figure(figsize=(14.8, 6.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.1, 1.0], wspace=0.26, top=0.80, bottom=0.14, left=0.15, right=0.96)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    grupos = [
        ("1-2 estrellas", df["rating"] <= 2),
        ("3 estrellas", df["rating"] == 3),
        ("4-5 estrellas", df["rating"] >= 4),
        ("Contradicción texto\nvs estrellas", contrad_mask),
    ]
    yg = np.arange(len(grupos))
    etqs_g = []
    for i, (nom, mask) in enumerate(grupos):
        sub = df[mask]
        etqs_g.append(f"{nom}\n(n={len(sub)})")
        vals = [accuracy_score(sub["voto_humano_final"], sub[c]) * 100.0 for _, c, _, _ in sistemas]
        ax1.plot([min(vals), max(vals)], [i, i], color="#CBD2D9", lw=2.0, zorder=1)
        for (_, _, col, mk), val in zip(sistemas, vals):
            ax1.scatter(val, i, color=col, marker=mk, s=64, zorder=4)
        ax1.text(max(vals) + 1.4, i, f"{max(vals):.1f}% max", va="center", ha="left", fontsize=8.3, color=C_TEXTO)

    ax1.set_yticks(yg)
    ax1.set_yticklabels(etqs_g, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-4.0, 92.0)
    ax1.set_xlabel("Exactitud respecto al oro humano en cada estrato (%)")
    ax1.set_title("(a) Exactitud por calificación de estrellas y contradicciones", loc="left", pad=10)

    # (b) Longitud en palabras
    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="both")
    bins = [(0, 5, "<=5 pal"), (6, 15, "6-15 pal"), (16, 35, "16-35 pal"), (36, 9999, "36+ pal")]
    xb = np.arange(len(bins))
    lbls_b = []
    for nom, col_m, col, mk in sistemas:
        vals_b = []
        for lo, hi, lbl in bins:
            sub = df[(df["n_palabras_alfa"] >= lo) & (df["n_palabras_alfa"] <= hi)]
            if len(lbls_b) < len(bins):
                lbls_b.append(f"{lbl}\n(n={len(sub)})")
            vals_b.append(f1_score(sub["voto_humano_final"], sub[col_m], average="macro", zero_division=0) * 100.0)
        ls = ":" if "Proxy" in nom else ("-." if "v1" in nom else "-")
        ax2.plot(xb, vals_b, color=col, linestyle=ls, marker=mk, markersize=6.5, lw=2.0, label=nom)
        ax2.text(xb[-1] + 0.08, vals_b[-1], f"{vals_b[-1]:.1f}%", va="center", ha="left", fontsize=8.2, color=col)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=8.8)
    ax2.set_xlim(-0.2, 3.6)
    ax2.set_ylim(52, 76)
    ax2.set_ylabel("Macro-F1 en Oro 927 (%)")
    ax2.set_title("(b) Desempeño según extensión de la reseña", loc="left", pad=10)

    handles = [Line2D([0], [0], color=c, marker=mk, lw=1.8, markersize=6.5, label=n) for n, _, c, mk in sistemas]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.89), ncol=4, fontsize=8.6)

    titulo_figura(
        fig,
        "Desempeño por calificación en estrellas, reseñas contradictorias y longitud del texto en Oro 927",
        f"Nota: en {int(contrad_mask.sum())} de 927 casos ({contrad_mask.mean()*100:.1f}%) el texto humano contradice al proxy de estrellas (donde v2b V6 acierta 55.4% frente a 0% del proxy).",
    )
    guardar_figura(fig, "13_estrellas_contradicciones_y_longitud.png")


# ==============================================================================
# FIGURA 14: ESTRATOS DE ACUERDO / ULTRACORTOS / HTML Y MCNEMAR V2 VS V1
# ==============================================================================
def fig_14_diagnostico_estratos_mcnemar(d: dict) -> None:
    oro = d["oro_ctx"]
    v1p = d["v1_pred_oro"]
    v2p = d["pred_neur_oro"]
    mcn = d["mcnemar_est"]

    df = oro[["idx", "voto_humano_final", "acuerdo_humano", "tuvo_html", "es_ultracorto"]].merge(
        v1p[["idx", "pred_minilm_l12"]], on="idx"
    ).merge(
        v2p[["idx", "pred_v2a_desbalanceada_minilm_l12", "pred_v2b_balanceada_fft_ifft_v6"]], on="idx"
    )
    estratos = [
        ("Consenso 3/3 (acuerdo total)", df["acuerdo_humano"] > 0.99),
        ("Consenso 2/3 (matiz)", (df["acuerdo_humano"] > 0.5) & (df["acuerdo_humano"] < 0.9)),
        ("Adjudicados 1/3 (empate)", df["acuerdo_humano"] < 0.5),
        ("Ultracortos (<3 pal, fuera v2)", df["es_ultracorto"].astype(bool)),
        ("Reseñas con HTML saneado", df["tuvo_html"].astype(bool)),
    ]

    fig = plt.figure(figsize=(15.0, 6.7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.05], wspace=0.33, top=0.80, bottom=0.14, left=0.19, right=0.96)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    y = np.arange(len(estratos))
    etqs = []
    for i, (nom, mask) in enumerate(estratos):
        sub = df[mask]
        etqs.append(f"{nom}\n(n={len(sub)})")
        yt = sub["voto_humano_final"]
        f_v1 = f1_score(yt, sub["pred_minilm_l12"], average="macro", zero_division=0) * 100.0
        f_2a = f1_score(yt, sub["pred_v2a_desbalanceada_minilm_l12"], average="macro", zero_division=0) * 100.0
        f_2b = f1_score(yt, sub["pred_v2b_balanceada_fft_ifft_v6"], average="macro", zero_division=0) * 100.0
        ax1.plot([min(f_v1, f_2a, f_2b), max(f_v1, f_2a, f_2b)], [i, i], color="#CBD2D9", lw=2.0, zorder=1)
        ax1.scatter(f_v1, i, color=C_AMB, marker="s", s=64, zorder=4)
        ax1.scatter(f_2a, i, color=C_V2A, marker="o", s=64, zorder=4)
        ax1.scatter(f_2b, i, color=C_V2B, marker="D", s=60, zorder=4)
        ax1.text(max(f_v1, f_2a, f_2b) + 1.3, i, f"v1 {f_v1:.1f} | v2a {f_2a:.1f} | v2b {f_2b:.1f}", va="center", fontsize=8.3, color=C_TEXTO)

    ax1.set_yticks(y)
    ax1.set_yticklabels(etqs, fontsize=8.9)
    ax1.invert_yaxis()
    ax1.set_xlim(45, 108)
    ax1.set_xlabel("Macro-F1 por estrato (%)")
    ax1.set_title("(a) Rendimiento por estrato diagnóstico de Oro 927", loc="left", pad=10)

    leg_a = [
        Line2D([0], [0], color=C_AMB, marker="s", ls="", markersize=6.8, label="v1 MiniLM-L12"),
        Line2D([0], [0], color=C_V2A, marker="o", ls="", markersize=6.8, label="v2a MiniLM-L12"),
        Line2D([0], [0], color=C_V2B, marker="D", ls="", markersize=6.5, label="v2b FFT+IFFT V6"),
    ]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.19, 0.885), ncol=3, fontsize=8.5)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvline(0.05, color=C_ROJO, linestyle="--", linewidth=1.2, label="Umbral α = 0.05")
    sub_mc = mcn[(mcn["subconjunto"] == "Oro_927") & (mcn["comparacion"].isin(["v2a_vs_v1", "v2b_vs_v1"]))].dropna(subset=["mcnemar_p"])
    mods_mc = [m for m in ["MiniLM-L12 (p=0.25)", "Fourier FNet 1D (V2, Kc=64, p=0.15)", "Wavelet Haar 1D (V9, p=0.15)", "TF-IDF LinearSVC (10k, C=0.1)"] if m in sub_mc["modelo"].values]

    ym = np.arange(len(mods_mc))
    for i, mod in enumerate(mods_mc):
        ra = sub_mc[(sub_mc["modelo"] == mod) & (sub_mc["comparacion"] == "v2a_vs_v1")].iloc[0]
        rb = sub_mc[(sub_mc["modelo"] == mod) & (sub_mc["comparacion"] == "v2b_vs_v1")].iloc[0]
        pa, pb = float(ra["mcnemar_p"]), float(rb["mcnemar_p"])
        ax2.plot([0, pa], [i - 0.14, i - 0.14], color=C_V2A, lw=1.8)
        ax2.scatter(pa, i - 0.14, color=C_V2A, s=62, marker="o", zorder=4, label="v2a vs v1" if i == 0 else "")
        ax2.text(pa + 0.02, i - 0.14, f"p={pa:.3f} (+{int(ra['B_corrige'])}/-{int(ra['B_rompe'])})", va="center", fontsize=8.2, color=C_V2A, bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))
        ax2.plot([0, pb], [i + 0.14, i + 0.14], color=C_V2B, lw=1.8, ls="--")
        ax2.scatter(pb, i + 0.14, color=C_V2B, s=58, marker="D", zorder=4, label="v2b vs v1" if i == 0 else "")
        ax2.text(pb + 0.02, i + 0.14, f"p={pb:.3f} (+{int(rb['B_corrige'])}/-{int(rb['B_rompe'])})", va="center", fontsize=8.2, color=C_V2B, bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))

    ax2.set_yticks(ym)
    ax2.set_yticklabels([CORTO[m] for m in mods_mc], fontsize=8.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Valor p exacto de McNemar en Oro 927 (v2 frente a v1)")
    ax2.set_title("(b) Significancia estadística de diferencias frente a v1", loc="left", pad=10)
    ax2.legend(loc="lower right", fontsize=8.4)

    titulo_figura(
        fig,
        "Auditoría por estratos de dificultad de Oro 927 y significancia estadística frente a v1",
        "Nota: ningún modelo neural difiere significativamente de v1 en exactitud cruda (p > 0.08); v2a cae en ultracortos porque fueron eliminados de su entrenamiento.",
    )
    guardar_figura(fig, "14_diagnostico_estratos_y_mcnemar_v1_v2.png")


# ==============================================================================
# FIGURA 15: PREDICCIÓN SELECTIVA POR CONFIANZA (ABSTENCIÓN)
# ==============================================================================
def fig_15_prediccion_selectiva(d: dict) -> None:
    sel = d["selectiva"]
    v1p = d["v1_pred_oro"]
    coberturas = [100, 80, 70]
    f1s_v1, accs_v1 = [], []
    for cob in coberturas:
        k = int(round(len(v1p) * (cob / 100.0)))
        sub = v1p.sort_values("conf_minilm_l12", ascending=False).head(k)
        f1s_v1.append(f1_score(sub["voto_humano_final"], sub["pred_minilm_l12"], average="macro") * 100.0)
        accs_v1.append(accuracy_score(sub["voto_humano_final"], sub["pred_minilm_l12"]) * 100.0)

    modelos_sel = [
        ("v2a_desbalanceada", "MiniLM-L12 (p=0.25)", "v2a MiniLM-L12", C_V2A, "-", "o"),
        ("v2a_desbalanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2a FFT+IFFT V6", C_SPEC, "-", "^"),
        ("v2a_desbalanceada", "Wavelet Haar 1D (V9, p=0.15)", "v2a Haar V9", "#4A90E2", "--", "s"),
        ("v2b_balanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2b FFT+IFFT V6", C_V2B, "-", "D"),
        ("v2a_desbalanceada", "TF-IDF LinearSVC (10k, C=0.1)", "v2a LinearSVC", C_CLAS, ":", "v"),
    ]

    fig = plt.figure(figsize=(14.8, 6.5))
    gs = gridspec.GridSpec(1, 2, wspace=0.22, top=0.80, bottom=0.14, left=0.07, right=0.97)
    handles_leg = []

    for idx_p, (met_col, v1_vals, ylab, tit) in enumerate([
        ("exactitud_pct", accs_v1, "Exactitud en Oro 927 (%)", "(a) Exactitud con abstención por baja confianza"),
        ("f1_macro_pct", f1s_v1, "Macro-F1 en Oro 927 (%)", "(b) Macro-F1 con abstención por baja confianza"),
    ]):
        ax = fig.add_subplot(gs[0, idx_p])
        estilizar_eje(ax, grid_axis="both")
        endpoints = []
        for reg, mod, lbl, col, ls, mk in modelos_sel:
            sub = sel[(sel["regimen"] == reg) & (sel["modelo"] == mod)].set_index("cobertura_pct")
            vals = [float(sub.loc[c, met_col]) for c in coberturas]
            ln, = ax.plot(coberturas, vals, color=col, ls=ls, lw=2.0, marker=mk, markersize=6.2, label=lbl)
            endpoints.append((lbl, vals[-1], col))
            if idx_p == 0:
                handles_leg.append(ln)

        ln_v1, = ax.plot(coberturas, v1_vals, color=C_AMB, ls="-.", lw=2.0, marker="P", markersize=6.2, label="v1 MiniLM-L12")
        endpoints.append(("v1 MiniLM-L12", v1_vals[-1], C_AMB))
        if idx_p == 0:
            handles_leg.append(ln_v1)

        ys_sp = repartir_etiquetas_y([e[1] for e in endpoints], min_gap=1.05)
        for (lbl, yr, col), ysp in zip(endpoints, ys_sp):
            ax.plot([69.5, 67.2], [yr, ysp], color=col, lw=0.8, alpha=0.75)
            ax.text(66.5, ysp, f"{lbl}: {yr:.2f}%", ha="left", va="center", fontsize=8.3, color=col)

        ax.invert_xaxis()
        ax.set_xticks(coberturas)
        ax.set_xticklabels(["100%\n(927)", "80%\n(742)", "70%\n(649)"], fontsize=9.0)
        ax.set_xlim(104, 41)
        ax.set_ylim(63, 83)
        ax.set_ylabel(ylab)
        ax.set_title(tit, loc="left", pad=10)

    fig.legend(handles=handles_leg, loc="upper center", bbox_to_anchor=(0.52, 0.89), ncol=6, fontsize=8.4)
    titulo_figura(
        fig,
        "Predicción selectiva en Oro 927 al abstener el 20% y 30% de casos con menor confianza",
    )
    guardar_figura(fig, "15_prediccion_selectiva_por_confianza.png")


# ==============================================================================
# FIGURA 16: TUKEY HSD (α = 0.05) BLOQUEADO EN 10-FOLD CV
# ==============================================================================
def fig_16_tukey_hsd(d: dict) -> None:
    tk = d["tukey"]
    fig = plt.figure(figsize=(14.6, 6.4))
    gs = gridspec.GridSpec(1, 2, wspace=0.34, top=0.83, bottom=0.14, left=0.16, right=0.96)

    for reg_key, tit, gcell in [
        ("v2a_desbalanceada", "(a) Régimen v2a Desbalanceada (HSD bloqueado = 0.96 pp)", gs[0, 0]),
        ("v2b_balanceada", "(b) Régimen v2b Balanceada 1:1:1 (HSD bloqueado = 0.74 pp)", gs[0, 1]),
    ]:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        sub = tk[tk["regimen"] == reg_key].sort_values("media_val_10cv", ascending=True).reset_index(drop=True)
        hsd = float(sub["hsd_bloqueado_pp"].iloc[0])
        max_m = float(sub["media_val_10cv"].max())
        ax.axvline(max_m - hsd, color=C_V2A, linestyle="--", linewidth=1.1)

        for i, row in sub.iterrows():
            mu, sd, grp, mod = float(row["media_val_10cv"]), float(row["std_val_10cv"]), str(row["grupo_tukey_005"]), str(row["modelo"])
            col = C_V2A if "a" in grp else COLOR_FAMILIA[FAMILIA[mod]]
            ax.plot([mu - sd, mu + sd], [i, i], color="#9AA5B1", lw=1.3, zorder=2)
            ax.plot([mu - hsd / 2.0, mu + hsd / 2.0], [i, i], color=col, lw=4.5, alpha=0.85, solid_capstyle="round", zorder=3)
            ax.scatter(mu, i, color="#FFFFFF", edgecolor=col, s=48, lw=1.7, zorder=4)
            ax.text(
                mu + max(sd, hsd / 2.0) + 0.35, i, f"{mu:.2f}% [{grp}]",
                va="center", ha="left", fontsize=8.6, color=col,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            )

        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels([CORTO[m] for m in sub["modelo"]], fontsize=9.0)
        ax.set_xlim(sub["media_val_10cv"].min() - 2.2, max_m + 4.3)
        ax.set_xlabel("Media Val Macro-F1 10-CV (%) · Barra ±HSD/2, bigote ±1 DE")
        ax.set_title(tit, loc="left", pad=10)
        ax.text(max_m - hsd - 0.15, 0.25, "Corte grupo [a]", ha="right", va="bottom", fontsize=8.2, color=C_V2A)

    titulo_figura(
        fig,
        "Comparación múltiple mediante ANOVA bloqueado por pliegue y prueba Tukey HSD (α = 0.05)",
    )
    guardar_figura(fig, "16_tukey_hsd_10folds.png")


# ==============================================================================
# FIGURA 17: FRIEDMAN-NEMENYI Y WILCOXON + CLIFF'S DELTA
# ==============================================================================
def fig_17_friedman_y_wilcoxon(d: dict) -> None:
    folds = d["folds_all"]
    piv = folds.pivot(index="fold", columns="slug", values="val_f1_macro") * 100.0
    ranks_df = piv.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks_df.mean(axis=0).sort_values()
    slugs_ord = mean_ranks.index.tolist()
    k, n_f = len(slugs_ord), len(piv)

    stat_fr, p_fr = stats.friedmanchisquare(*[piv[s].values for s in slugs_ord])
    cd = (stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)) * np.sqrt(k * (k + 1) / (6.0 * n_f))

    slug_to_nom = {}
    for _, r in folds[["slug", "regimen", "modelo"]].drop_duplicates().iterrows():
        pref = "v2a" if r["regimen"].startswith("v2a") else "v2b"
        slug_to_nom[r["slug"]] = f"{pref} - {CORTO[r['modelo']]}"

    fig = plt.figure(figsize=(15.4, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.35], wspace=0.38, top=0.83, bottom=0.22, left=0.16, right=0.95)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    y = np.arange(k)
    rv, rmin, rmax = mean_ranks.values, ranks_df[slugs_ord].min().values, ranks_df[slugs_ord].max().values
    for i, s in enumerate(slugs_ord):
        col = C_V2A if s.startswith("v2a") else C_V2B
        ax1.errorbar(rv[i], i, xerr=[[max(0.0, float(rv[i] - rmin[i]))], [max(0.0, float(rmax[i] - rv[i]))]], fmt="o", color=col, ecolor="#CBD2D9", elinewidth=1.8, capsize=2.2, markersize=5.8, zorder=4)
        ax1.text(rv[i], i - 0.30, f"{rv[i]:.1f}", ha="center", va="bottom", fontsize=7.9, color=col)

    cd_y = -0.85
    ax1.plot([rv[0], rv[0] + cd], [cd_y, cd_y], color=C_ROJO, lw=2.6)
    ax1.plot([rv[0], rv[0]], [cd_y - 0.16, cd_y + 0.16], color=C_ROJO, lw=1.6)
    ax1.plot([rv[0] + cd, rv[0] + cd], [cd_y - 0.16, cd_y + 0.16], color=C_ROJO, lw=1.6)
    ax1.text(rv[0] + cd / 2.0, cd_y - 0.32, f"CD Nemenyi = {cd:.2f}", ha="center", va="bottom", fontsize=8.5, color=C_ROJO)

    ax1.set_yticks(y)
    ax1.set_yticklabels([slug_to_nom[s] for s in slugs_ord], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_ylim(k - 0.3, -1.6)
    ax1.set_xlim(0.4, 18.8)
    ax1.set_xticks([1, 5, 10, 15, 18])
    ax1.set_xlabel("Rango promedio en 10 folds (1 = mejor)")
    ax1.set_title(f"(a) Prueba de Friedman (χ² = {stat_fr:.1f}, p = {p_fr:.1e})", loc="left", pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="")
    delta_mat = np.full((k, k), np.nan)
    p_raw_mat = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i):
            xi, xj = piv[slugs_ord[i]].values, piv[slugs_ord[j]].values
            dp = xi[:, None] - xj[None, :]
            delta_mat[i, j] = (np.sum(dp > 0) - np.sum(dp < 0)) / (n_f * n_f)
            _, pv = stats.wilcoxon(xi, xj, zero_method="wilcox")
            p_raw_mat[i, j] = float(pv)

    p_lider = sorted([(i, p_raw_mat[i, 0]) for i in range(1, k)], key=lambda t: t[1])
    holm_col0, prev = {}, 0.0
    for rnk, (ir, pv) in enumerate(p_lider):
        prev = min(1.0, max(prev, pv * (len(p_lider) - rnk)))
        holm_col0[ir] = prev

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#FFFFFF")
    im = ax2.imshow(delta_mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")

    for i in range(k):
        for j in range(i):
            pv = p_raw_mat[i, j]
            sig = "**" if pv < 0.005 else ("*" if pv < 0.05 else "")
            if j == 0 and holm_col0.get(i, 1.0) < 0.05:
                sig = "H*"
            if sig:
                ax2.text(j, i, sig, ha="center", va="center", fontsize=7.6 if sig == "H*" else 8.2, color="#FFFFFF" if abs(delta_mat[i, j]) > 0.45 else C_TEXTO)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.036, pad=0.03)
    cbar.set_label("Cliff's δ (-1 inferior, +1 superior)", fontsize=8.8)
    ax2.set_xticks(np.arange(k))
    ax2.set_xticklabels([slug_to_nom[s] for s in slugs_ord], rotation=45, ha="right", fontsize=8.1)
    ax2.set_yticks(np.arange(k))
    ax2.set_yticklabels([slug_to_nom[s] for s in slugs_ord], fontsize=8.1)
    ax2.set_title("(b) Cliff's δ y Wilcoxon pareado (* p<0.05, ** p<0.005; H* Holm vs líder)", loc="left", pad=10)

    titulo_figura(
        fig,
        "Análisis no paramétrico conjunto de los 18 enfoques (Friedman, Nemenyi, Wilcoxon y Cliff's δ)",
        "Nota: con n=10 pliegues, el mínimo p exacto de Wilcoxon es 2/1024 = 0.00195; por ello un ajuste Holm simultáneo de 153 pares topa un piso matemático de 0.299.",
    )
    guardar_figura(fig, "17_friedman_nemenyi_y_wilcoxon.png")


# ==============================================================================
# FIGURA 18: NADEAU-BENGIO (ROPE) Y FRONTERA DE PARETO TIEMPO VS DESEMPEÑO
# ==============================================================================
def fig_18_nadeau_y_pareto_espectral(d: dict) -> None:
    folds = d["folds_all"]
    ma = d["maestra"]
    nr = d["neur_res"]
    v1_esp = d["v1_espect"].set_index("variante")

    piv = folds.pivot(index="fold", columns="slug", values="val_f1_macro") * 100.0
    lider = piv.mean().idxmax()
    k_folds = len(piv)
    rho_corr = 1.0 / k_folds + 1.0 / (k_folds - 1.0)
    t_crit = stats.t.ppf(0.975, df=k_folds - 1)

    slug_to_nom = {}
    for _, r in folds[["slug", "regimen", "modelo"]].drop_duplicates().iterrows():
        pref = "v2a" if r["regimen"].startswith("v2a") else "v2b"
        slug_to_nom[r["slug"]] = f"{pref} - {CORTO[r['modelo']]}"
    orden_s = [s for s in piv.mean().sort_values(ascending=True).index.tolist() if s != lider]

    fig = plt.figure(figsize=(15.2, 7.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.33, top=0.83, bottom=0.14, left=0.16, right=0.97)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    ax1.axvspan(-0.5, 0.5, color="#EDF2F7", zorder=0, label="ROPE equivalencia [-0.5, +0.5 pp]")
    ax1.axvline(0.0, color=C_V2A, ls="--", lw=1.0)
    for i, s in enumerate(orden_s):
        diff = piv[s].values - piv[lider].values
        mu = float(np.mean(diff))
        ci = t_crit * float(np.sqrt(rho_corr * np.var(diff, ddof=1)))
        lo, hi = mu - ci, mu + ci
        col_st, est = (C_V2A, "Equiv.") if (lo >= -0.5 and hi <= 0.5) else ((C_ROJO, "Inferior") if hi < -0.5 else (C_AMB, "Mixto"))
        ax1.errorbar(mu, i, xerr=ci, fmt="o", color=col_st, ecolor=col_st, elinewidth=1.4, capsize=2.8, markersize=5.6)
        ax1.text(hi + 0.32, i, f"{mu:+.2f} pp ({est})", va="center", ha="left", fontsize=8.2, color=col_st, bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

    ax1.set_yticks(np.arange(len(orden_s)))
    ax1.set_yticklabels([slug_to_nom[s] for s in orden_s], fontsize=8.5)
    ax1.set_xlim(-15.5, 4.8)
    ax1.set_xlabel(f"Diferencia Val 10-CV frente a {slug_to_nom[lider]} (pp, IC 95% Nadeau-Bengio)")
    ax1.set_title("(a) Prueba de equivalencia ROPE (±0.5 pp) en desarrollo", loc="left", pad=10)
    ax1.legend(loc="upper left", fontsize=8.3)

    # (b) Frontera de Pareto Tiempo total GPU L4 vs Macro-F1 Oro 492 (los 6 neurales en v2a y v2b)
    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="both")
    m_all = ma.set_index(["regimen", "modelo"])
    nr_all = nr.set_index(["regimen", "modelo"])

    # Coordenadas explícitas limpias para los 12 puntos del plano Pareto sin colisiones
    pareto_pts = []
    pos_etq = {
        ("v2b_balanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)"): (4.4, 73.38, "v2b V6 (73.06%)"),
        ("v2b_balanceada", "Wavelet Haar 1D (V9, p=0.15)"): (4.4, 72.86, "v2b Haar V9 (72.87%)"),
        ("v2b_balanceada", "MiniLM-L6 (p=0.20)"): (4.4, 72.34, "v2b MiniLM-L6 (72.28%)"),
        ("v2b_balanceada", "MiniLM-L12 (p=0.25)"): (6.6, 71.82, "v2b MiniLM-L12 (71.94%)"),
        ("v2b_balanceada", "Fourier FNet 1D (V2, Kc=64, p=0.15)"): (4.4, 71.30, "v2b FNet V2 (71.25%)"),
        ("v2b_balanceada", "DistilBERT (p=0.30)"): (8.7, 70.96, "v2b DistilBERT (71.06%)"),
        ("v2a_desbalanceada", "Wavelet Haar 1D (V9, p=0.15)"): (10.1, 70.20, "v2a Haar V9 (70.03%)"),
        ("v2a_desbalanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)"): (10.5, 69.72, "v2a V6 (69.54%)"),
        ("v2a_desbalanceada", "Fourier FNet 1D (V2, Kc=64, p=0.15)"): (10.3, 69.25, "v2a FNet V2 (69.44%)"),
        ("v2a_desbalanceada", "MiniLM-L6 (p=0.20)"): (9.2, 68.85, "v2a MiniLM-L6 (69.20%)"),
        ("v2a_desbalanceada", "MiniLM-L12 (p=0.25)"): (17.1, 71.61, "v2a MiniLM-L12 (71.61%)"),
        ("v2a_desbalanceada", "DistilBERT (p=0.30)"): (21.5, 69.42, "v2a DistilBERT (69.81%)"),
    }

    for reg, col, mk, lbl_r in [
        ("v2a_desbalanceada", C_V2A, "o", "v2a (37.9k/fold)"),
        ("v2b_balanceada", C_V2B, "D", "v2b (8.6k/fold)"),
    ]:
        for idx_m, mod in enumerate(ORDEN_MODELOS[3:]):
            tmin = float(nr_all.loc[(reg, mod), "tiempo_seg"]) / 60.0
            f492 = float(m_all.loc[(reg, mod), "oro492_f1_ens10_pct"])
            pareto_pts.append((tmin, f492, reg, mod))
            ax2.scatter(tmin, f492, color=col, marker=mk, s=66, zorder=4, label=lbl_r if idx_m == 0 else "")
            tx, ty, txt_lbl = pos_etq[(reg, mod)]
            ax2.plot([tmin, tx - 0.15], [f492, ty], color="#CBD2D9", lw=0.8, zorder=1)
            ax2.text(tx, ty, txt_lbl, fontsize=8.0, color=col, va="center", ha="left" if mod != "DistilBERT (p=0.30)" or reg != "v2a_desbalanceada" else "center")

    # Trazar frente no dominado (minimizar tiempo, maximizar Macro-F1 Oro 492)
    pts_sorted = sorted(pareto_pts, key=lambda t: t[0])
    frontera = []
    max_y = -1.0
    for pt in pts_sorted:
        if pt[1] > max_y:
            frontera.append(pt)
            max_y = pt[1]
    ax2.plot([p[0] for p in frontera], [p[1] for p in frontera], color=C_SPEC, lw=1.6, ls="--", zorder=2, label="Frontera de Pareto (óptimos)")

    ax2.set_xlim(1.8, 26.5)
    ax2.set_ylim(68.4, 74.0)
    ax2.set_xlabel("Costo computacional total 10 folds GPU L4 (min)")
    ax2.set_ylabel("Macro-F1 Oro Balanceado 492 (%)")
    ax2.set_title("(b) Frontera de Pareto tiempo frente a desempeño externo", loc="left", pad=10)
    ax2.legend(loc="lower right", fontsize=8.3)

    nr_v6 = d["neur_res"][d["neur_res"]["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)"].set_index("regimen")
    m2a, m2b = float(nr_v6.loc["v2a_desbalanceada", "v6_mag_std_media"]), float(nr_v6.loc["v2b_balanceada", "v6_mag_std_media"])
    titulo_figura(
        fig,
        "Equivalencia estadística corregida en desarrollo y eficiencia de Pareto tiempo-precisión en Oro 492",
        f"Nota: el filtro espectral aprendible de V6 conserva selectividad útil (mag_std = {m2a:.3f} en v2a y {m2b:.3f} en v2b) y domina la frontera de Pareto junto con Haar V9 y MiniLM-L6 v2b.",
    )
    guardar_figura(fig, "18_nadeau_bengio_y_pareto_espectral.png")


# ==============================================================================
# FIGURA 19: GENERALIZACIÓN FUERA DE DOMINIO (OOD 4,000) Y SÍNTESIS FINAL
# ==============================================================================
def fig_19_ood_y_sintesis(d: dict) -> None:
    ood = d["ood"]
    ma = d["maestra"]
    mpart = d["meta_part"]
    ab_927 = d["ab_comp"][d["ab_comp"]["subconjunto"] == "Oro_Oficial_927"]

    fig = plt.figure(figsize=(15.4, 7.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.95], wspace=0.58, top=0.83, bottom=0.22, left=0.16, right=0.97)

    ax1 = fig.add_subplot(gs[0, 0])
    cols_fam = ["Semillas (In-Domain)", "Fertilizantes", "Sustratos", "Plagas", "OOD_3Familias"]
    cols_tit = ["Semillas\n(In-Dom.)", "Fertiliz.\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)", "OOD 3 Fam.\n(Comb.)"]
    piv_ood = ood.pivot(index="modelo", columns="familia", values="f1_macro_pct")[cols_fam]

    pares = [
        ("v1: MiniLM-L12", None),
        ("v1: Fourier FNet 1D", None),
        ("v1: LinearSVC", None),
        ("v2a: MiniLM-L12 (p=0.25)", "v2b: MiniLM-L12 (p=0.25)"),
        ("v2a: DistilBERT (p=0.30)", "v2b: DistilBERT (p=0.30)"),
        ("v2a: MiniLM-L6 (p=0.20)", "v2b: MiniLM-L6 (p=0.20)"),
        ("v2a: Fourier FNet 1D (V2, Kc=64, p=0.15)", "v2b: Fourier FNet 1D (V2, Kc=64, p=0.15)"),
        ("v2a: Wavelet Haar 1D (V9, p=0.15)", "v2b: Wavelet Haar 1D (V9, p=0.15)"),
        ("v2a: FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2b: FFT+IFFT Aprendible (V6, lr_spec=1e-2)"),
        ("v2a: TF-IDF LinearSVC (10k, C=0.1)", "v2b: TF-IDF LinearSVC (10k, C=0.1)"),
    ]
    filas, etqs, deltas = [], [], []
    for fa, fb in pares:
        if fb is None:
            filas.append(piv_ood.loc[fa].values)
            etqs.append(fa)
            deltas.append(np.nan)
        else:
            nom = (
                fb.replace("v2b: ", "").replace(" (p=0.25)", "").replace(" (p=0.30)", "")
                .replace(" (p=0.20)", "").replace(" (10k, C=0.1)", "").replace(", lr_spec=1e-2", "")
                .replace(", Kc=64, p=0.15", "").replace(", p=0.15", "")
            )
            filas.append(piv_ood.loc[fa].values)
            etqs.append(f"v2a: {nom}")
            deltas.append(np.nan)
            filas.append(piv_ood.loc[fb].values)
            etqs.append(f"v2b: {nom}")
            deltas.append(float(piv_ood.loc[fb, "OOD_3Familias"] - piv_ood.loc[fa, "OOD_3Familias"]))

    mat = np.vstack(filas)
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=60.0, vmax=86.5, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            ax1.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=8.3, color="#FFFFFF" if val >= 74.0 else C_TEXTO)
        dlt = deltas[r]
        if not np.isnan(dlt):
            ax1.text(mat.shape[1] - 0.35, r, f" {dlt:+.2f} pp", ha="left", va="center", fontsize=8.3, color=C_V2B if dlt > 0 else C_ROJO)

    ax1.axhline(2.5, color="#FFFFFF", linewidth=2.2)
    ax1.text(mat.shape[1] - 0.35, -0.55, " Dif. OOD3", ha="left", va="bottom", fontsize=8.3, color=C_SUB)
    ax1.set_xticks(np.arange(len(cols_tit)))
    ax1.set_xticklabels(cols_tit, fontsize=8.6)
    ax1.set_yticks(np.arange(len(etqs)))
    ax1.set_yticklabels(etqs, fontsize=8.3)
    ax1.set_xlim(-0.5, len(cols_tit) + 0.65)
    ax1.set_title("(a) Generalización fuera de dominio (n = 4,000 reseñas)", loc="left", pad=16)

    cax = fig.add_axes([0.16, 0.115, 0.35, 0.020])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Macro-F1 (%) en 1,000 reseñas por familia", fontsize=8.5, labelpad=4)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    ab_v1 = ab_927[ab_927["configuracion"] == "v1_original_sin_ctx"].iloc[0]
    ab_v2 = ab_927[ab_927["configuracion"] == "v2_limpio_con_ctx"].iloc[0]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    hallazgos = [
        ("F1 Neutral Oro 927 (L12 v2b vs v2a)", float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_f1_neu"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_f1_neu"])),
        ("OOD 3 Familias (L12 v2b vs v2a)", float(m_b.loc["MiniLM-L12 (p=0.25)", "ood3_f1_ens10_pct"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "ood3_f1_ens10_pct"])),
        ("Unanimidad 3/3 52.6k (v2+ctx vs v1)", float(mpart["v2_unanimidad_3de3_pct"]) - float(mpart["v1_unanimidad_3de3_pct"])),
        ("Oro 492 F1 (V6 v2b vs v2a)", float(m_b.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro492_f1_ens10_pct"]) - float(m_a.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro492_f1_ens10_pct"])),
        ("Exactitud Docente Oro 927 (p=0.047)", float(ab_v2["exactitud_pct"]) - float(ab_v1["exactitud_pct"])),
        ("Oro 927 F1 medio (v2a vs v1, p>0.16)", float(m_a.loc["MiniLM-L12 (p=0.25)", "delta_oro927_medio_vs_v1"])),
        ("Exactitud cruda Oro 927 (v2b vs v2a)", float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"])),
    ]
    yh = np.arange(len(hallazgos))
    ax2.axvline(0.0, color=C_EJES, lw=1.0)
    for i, (_, val) in enumerate(hallazgos):
        c = C_V2B if val >= 0 else C_ROJO
        ax2.barh(i, val, height=0.50, color=c, alpha=0.9)
        ax2.text(val + (0.25 if val >= 0 else -0.25), i, f"{val:+.2f} pp", va="center", ha="left" if val >= 0 else "right", fontsize=8.6, color=c)

    ax2.set_yticks(yh)
    ax2.set_yticklabels([h[0] for h in hallazgos], fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlim(-5.8, 11.2)
    ax2.set_xlabel("Diferencia medida en los experimentos (pp)")
    ax2.set_title("(b) Resumen comparativo de ganancias y compensaciones", loc="left", pad=16)

    titulo_figura(
        fig,
        "Transferencia fuera de dominio (Fertilizantes, Sustratos, Plagas) y síntesis cuantitativa v1 frente a v2",
        "Nota: la evaluación OOD refleja la transferencia entre productos agrícolas distintos; v2b mejora hasta +5.26 pp en Sustratos y +4.27 pp en el combinado OOD 3 Familias.",
    )
    guardar_figura(fig, "19_generalizacion_ood_y_sintesis.png")


def main() -> None:
    configurar_estilo()
    print("Cargando artefactos vigentes de Pasto v1, v2a y v2b...")
    d = cargar_datos()
    print("Generando suite académica humanizada de 19 figuras (300 DPI)...")
    fig_01_limpieza_y_metadatos(d)
    fig_02_validacion_docente_contexto(d)
    fig_03_pseudoetiquetas_y_balanceo(d)
    fig_04_escalera_estrellas_docente(d)
    fig_05_trayectoria_multiparticion(d)
    fig_06_estabilidad_10folds_sobreajuste(d)
    fig_07_estabilidad_oro_y_ensamble(d)
    fig_08_oro927_y_oro492_ic95(d)
    fig_09_exactitud_f1_kappa_humano(d)
    fig_10_confusion_y_errores_graves(d)
    fig_11_efecto_balanceo_y_tiempo(d)
    fig_12_rendimiento_por_clase(d)
    fig_13_estrellas_contradicciones_longitud(d)
    fig_14_diagnostico_estratos_mcnemar(d)
    fig_15_prediccion_selectiva(d)
    fig_16_tukey_hsd(d)
    fig_17_friedman_y_wilcoxon(d)
    fig_18_nadeau_y_pareto_espectral(d)
    fig_19_ood_y_sintesis(d)
    print("Listo: 19 figuras académicas generadas en ambas carpetas.")


if __name__ == "__main__":
    main()
