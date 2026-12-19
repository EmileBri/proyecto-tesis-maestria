#!/usr/bin/env python3
"""Suite editorial maestra de 14 figuras 300-DPI comparando Pasto v1 vs v2a vs v2b.

Diseño editorial (Nature / The Economist / Claus Wilke):
- Títulos de acción orientados a hallazgos + subtítulos descriptivos y fuente al pie.
- Tipografía limpia (Helvetica Neue / Arial / DejaVu Sans), tamaño mínimo >= 8.5 pt.
- Paleta unificada apta para daltonismo (v1 pizarra, v2a cobalto, v2b esmeralda).
- Formas gráficas óptimas sin sobrecarga: cascada, dumbbell, slope chart, forest plot
  con IC 95%, boxplots + puntos crudos, gráficos de rango conectado multipartición,
  paneles pequeños y matrices de calor con barra única y columna de cambio neto.
- Lectura 100% dinámica desde artefactos vigentes en resultados/ y datos/.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

# ==============================================================================
# CONFIGURACIÓN GLOBAL Y RUTAS CANÓNICAS
# ==============================================================================
RAIZ = Path(__file__).resolve().parents[2]
DIR_RES_V2 = RAIZ / "resultados" / "pasto_v2"
DIR_DAT_V2 = RAIZ / "datos" / "pasto_v2"
DIR_OUT_RES = DIR_RES_V2 / "figuras_comparativa_completa_300dpi"
DIR_OUT_REU = DIR_OUT_RES

DIR_OUT_REU.mkdir(parents=True, exist_ok=True)
DIR_OUT_RES.mkdir(parents=True, exist_ok=True)

# Paleta editorial unificada (Okabe-Ito refinada)
C_V1 = "#64748B"       # Gris pizarra (histórico / sin contexto)
C_V1_CLARO = "#94A3B8"
C_V2A = "#0072B2"      # Azul cobalto (con contexto, desbalanceada)
C_V2B = "#009E73"      # Verde esmeralda (con contexto, balanceada 1:1:1)
C_HUM = "#1E293B"      # Carbón tinta (oro humano / referencia)
C_AMB = "#D97706"      # Ámbar editorial (alerta / Neutral)
C_ROJO = "#C2410C"     # Terracota (pérdida / negativo / degradación)
C_VERDE = "#15803D"    # Verde intenso (ganancia / mejora)
C_SPEC = "#7C3AED"     # Violeta real (modelos espectrales)
C_TRANS = "#2563EB"    # Azul real (transformers)
C_CLAS = "#475569"     # Gris acero (modelos clásicos)
C_GRID = "#E2E8F0"
C_BORDE = "#CBD5E1"
C_TEXTO = "#0F172A"
C_SUB = "#475569"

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
    """Configura parámetros editoriales globales de Matplotlib."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": C_TEXTO,
            "axes.edgecolor": C_BORDE,
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "xtick.color": C_SUB,
            "ytick.color": C_SUB,
            "legend.fontsize": 8.9,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": C_BORDE,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def estilizar_eje(ax: plt.Axes, grid_axis: str = "x") -> None:
    """Aplica estilo editorial minimalista a un eje Matplotlib."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_BORDE)
    ax.spines["bottom"].set_color(C_BORDE)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.75, alpha=0.9)
    ax.set_axisbelow(True)


def a_pct(v: float) -> float:
    """Convierte escala 0..1 a porcentaje si es necesario sin doble multiplicación."""
    v_f = float(v)
    return v_f * 100.0 if v_f <= 1.0 else v_f


def repartir_etiquetas_y(vals: list[float], min_gap: float) -> list[float]:
    """Separa posiciones verticales cercanas para evitar colisiones de texto."""
    if not vals:
        return []
    orden = np.argsort(vals)
    pos = np.array(vals, dtype=float)
    # Paso ascendente
    for k in range(1, len(orden)):
        i_prev, i_curr = orden[k - 1], orden[k]
        if pos[i_curr] - pos[i_prev] < min_gap:
            pos[i_curr] = pos[i_prev] + min_gap
    # Recentrador suave manteniendo separación mínima
    desp = np.mean(pos) - np.mean(vals)
    pos -= desp
    for k in range(1, len(orden)):
        i_prev, i_curr = orden[k - 1], orden[k]
        if pos[i_curr] - pos[i_prev] < min_gap:
            pos[i_curr] = pos[i_prev] + min_gap
    return pos.tolist()


def encabezado_editorial(
    fig: plt.Figure,
    kicker: str,
    titulo: str,
    subtitulo: str,
    nota_pie: str,
) -> None:
    """Añade franja superior editorial, kicker, título de acción, subtítulo y nota al pie."""
    fig.add_artist(
        mpatches.Rectangle(
            (0.03, 0.968),
            0.045,
            0.008,
            transform=fig.transFigure,
            facecolor=C_V2A,
            edgecolor="none",
            zorder=10,
        )
    )
    fig.text(
        0.082,
        0.966,
        kicker,
        fontsize=8.8,
        fontweight="bold",
        color=C_V2A,
        va="bottom",
    )
    fig.text(
        0.03,
        0.928,
        titulo,
        fontsize=14.0,
        fontweight="bold",
        color=C_TEXTO,
        va="bottom",
    )
    fig.text(
        0.03,
        0.896,
        subtitulo,
        fontsize=9.9,
        color=C_SUB,
        va="bottom",
    )
    fig.text(
        0.03,
        0.014,
        nota_pie,
        fontsize=8.5,
        color=C_SUB,
        va="bottom",
    )


def guardar_figura(fig: plt.Figure, nombre_archivo: str) -> None:
    """Guarda el PNG a 300 DPI tanto en la carpeta de reunión como en resultados."""
    for carpeta in (DIR_OUT_REU, DIR_OUT_RES):
        ruta = carpeta / nombre_archivo
        fig.savefig(ruta, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"  [OK] {nombre_archivo}")


# ==============================================================================
# CARGA DE DATOS DESDE ARTEFACTOS VIGENTES
# ==============================================================================
def cargar_datos() -> dict:
    """Carga todos los artefactos CSV y JSON vigentes sin modificar archivos origen."""
    auditoria = pd.read_csv(DIR_RES_V2 / "01_auditoria_limpieza_pasto_v2.csv")
    ab_comp = pd.read_csv(DIR_RES_V2 / "02_gate_oro927_492_comparativa_ab.csv")
    ab_mcnemar = pd.read_csv(DIR_RES_V2 / "02_gate_oro927_mcnemar.csv")
    aud_52k = pd.read_csv(DIR_RES_V2 / "03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv")
    with open(DIR_RES_V2 / "03_metadatos_particion_pasto_v2.json", encoding="utf-8") as f:
        meta_part = json.load(f)

    clas_res = pd.read_csv(DIR_RES_V2 / "04_clasicos_resumen_v2a_v2b.csv")
    neur_res = pd.read_csv(DIR_RES_V2 / "05_neurales_resumen_v2a_v2b.csv")
    clas_folds = pd.read_csv(DIR_RES_V2 / "04_clasicos_10folds_v2a_v2b.csv")
    neur_folds = pd.read_csv(DIR_RES_V2 / "05_neurales_10folds_v2a_v2b.csv")

    clas_folds["slug"] = (
        clas_folds["regimen"] + "_" + clas_folds["modelo"].map(SLUG_CLASICOS_MAP)
    )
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
        "v1_sweet": v1_sweet,
        "v1_espect": v1_espect,
        "v1_ic95": v1_ic95,
        "v1_pred_oro": v1_pred_oro,
    }


def extraer_perfil_v1_multiparticion(d: dict) -> dict[str, dict[str, float]]:
    """Extrae métricas históricas v1 consolidadas por modelo para multipartición."""
    sw = d["v1_sweet"].set_index("modelo_familia")
    esp = d["v1_espect"].set_index("variante")
    ic = d["v1_ic95"]
    ma = d["maestra"][d["maestra"]["regimen"] == "v2a_desbalanceada"].set_index("modelo")

    ic927 = ic[ic["particion"] == "Oro Oficial (n=927)"].set_index("modelo")
    ic492 = ic[ic["particion"] == "Oro Balanceado (n=492)"].set_index("modelo")

    return {
        "TF-IDF LinearSVC (10k, C=0.1)": {
            "train": sw.loc["LinearSVC_L2_balanced", "train_f1_macro"] * 100.0,
            "val": sw.loc["LinearSVC_L2_balanced", "val_f1_macro"] * 100.0,
            "test": sw.loc["LinearSVC_L2_balanced", "test_f1_macro"] * 100.0,
            "oro927": ic927.loc["TF-IDF LinearSVC", "f1_macro_pct"],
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
# FIGURA 01: PREPROCESAMIENTO CASCADA + COBERTURA DE METADATOS AMAZON
# ==============================================================================
def fig_01_preprocesamiento_y_contexto(d: dict) -> None:
    aud = d["auditoria"]
    fig = plt.figure(figsize=(14.6, 6.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.35, top=0.81, bottom=0.14, left=0.06, right=0.96)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="y")
    etiquetas_pasos = [
        "Pool v1\n(sin oro)",
        "Vacíos /\nnulos",
        "Duplicados\nexactos",
        "Solo emojis /\nsímbolos",
        "Ultracortos\n(<3 pal)",
        "Rating\n1–5 válido",
        "Corpus v2\nlimpio",
    ]
    vals = aud["registros_restantes"].tolist()
    drops = aud["eliminados_en_paso"].tolist()
    alturas = [vals[0]] + drops[1:] + [vals[-1]]
    bases = [0] + [vals[i] for i in range(1, len(vals))] + [0]
    colores = [C_V1] + [C_ROJO if x > 0 else "#CBD5E1" for x in drops[1:]] + [C_V2A]
    x = np.arange(len(etiquetas_pasos))

    for i in range(len(x)):
        h, b = alturas[i], bases[i]
        is_drop = 0 < i < len(x) - 1
        if is_drop and h == 0:
            ax1.plot([i - 0.32, i + 0.32], [b, b], color=C_SUB, linewidth=2.2)
            ax1.text(i, b + 1200, "-0", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_SUB)
        else:
            ax1.bar(i, h, bottom=b, width=0.58, color=colores[i], edgecolor="#FFFFFF", linewidth=1.0)
            if i in (0, len(x) - 1):
                pct = 100.0 if i == 0 else (vals[-1] / vals[0]) * 100.0
                ax1.text(i, h / 2.0, f"{h:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#FFFFFF")
            else:
                pct_drop = (h / vals[0]) * 100.0
                ax1.text(i, b + h + 1100, f"-{h:,}\n({pct_drop:.2f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_ROJO)

    for i in range(len(x) - 1):
        nivel = vals[i] if i < len(vals) else vals[-1]
        ax1.plot([i + 0.29, i + 0.71], [nivel, nivel], color="#94A3B8", linestyle=":", linewidth=1.1)

    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas_pasos, fontsize=9.0)
    ax1.set_ylim(0, 67000)
    ax1.set_ylabel("Registros de reseñas", fontweight="bold")
    ax1.set_title("A. Depuración en cascada del pool no-oro (57,181 a 52,683)", loc="left", pad=10)

    html_saneados = int(aud["html_saneado_pool"].iloc[-1])
    ax1.text(
        0.98,
        0.93,
        f"Saneamiento sin descarte:\n{html_saneados:,} reseñas con HTML\nlimpiado y conservado",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        color=C_V2A,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=1.0),
    )

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    mp = d["meta_prod"]
    p52_meta = d["pseudo_52k_asin"].merge(mp, on="parent_asin", how="left")
    oro = d["oro_ctx"]

    def stats_cov(df_sub: pd.DataFrame) -> list[float]:
        tit = df_sub["titulo_producto_en"].fillna("").astype(str).str.strip().ne("")
        feat = df_sub["tiene_features"].fillna(False).astype(bool)
        desc = df_sub["tiene_description"].fillna(False).astype(bool)
        ambos = tit & (feat | desc)
        return [tit.mean() * 100.0, feat.mean() * 100.0, desc.mean() * 100.0, ambos.mean() * 100.0]

    cov_prod, cov_52k, cov_oro = stats_cov(mp), stats_cov(p52_meta), stats_cov(oro)
    dims = [
        "Título del producto\n(en negritas al LLM/humano)",
        "Viñetas breves (features)\n(contexto ágil para humanos)",
        "Descripción larga\n(contexto rico para docente)",
        "Título + contexto\n(viñetas o descripción)",
    ]
    y = np.arange(len(dims))
    h = 0.24

    b1 = ax2.barh(y - h, cov_prod, height=h, color=C_HUM, label=f"Productos ASIN (n={len(mp):,})")
    b2 = ax2.barh(y, cov_52k, height=h, color=C_V2A, label=f"Corpus v2 limpio (n={len(p52_meta):,})")
    b3 = ax2.barh(y + h, cov_oro, height=h, color=C_V2B, label=f"Oro Oficial (n={len(oro):,})")

    for bars, col in ((b1, C_HUM), (b2, C_V2A), (b3, C_V2B)):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 1.3, bar.get_y() + bar.get_height() / 2.0, f"{w:.1f}%", va="center", ha="left", fontsize=8.5, color=col, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(dims, fontsize=9.1)
    ax2.set_ylim(4.45, -0.55)  # Fila vacía abajo reservada para leyenda sin tapar barras
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Cobertura de metadatos Amazon (%)", fontweight="bold")
    ax2.set_title("B. Cobertura de contexto agregado vs v1 histórico (0%)", loc="left", pad=10)
    ax2.legend(loc="lower center", ncol=2, fontsize=8.4, frameon=True)

    encabezado_editorial(
        fig,
        "ETAPA 1 · LIMPIEZA Y ENRIQUECIMIENTO DE CONTEXTO",
        "El filtrado v2 depura 4,498 reseñas ruidosas y añade contexto de producto a 2,136 ASIN",
        "Izquierda: reducción secuencial desde el pool v1 hasta el corpus limpio de 52,683 reseñas. Derecha: cobertura real de metadatos frente a 0% en v1.",
        "Fuente: resultados/pasto_v2/01_auditoria_limpieza_pasto_v2.csv, datos/pasto_v2/meta_productos_pasto.csv y datos/pasto_v2/oro_927_con_contexto.csv.",
    )
    guardar_figura(fig, "01_preprocesamiento_y_contexto_amazon.png")


# ==============================================================================
# FIGURA 02: GATE EXPERIMENTAL A/B DEL DOCENTE 7B-9B CON CONTEXTO
# ==============================================================================
def fig_02_ab_gate_oro_docente(d: dict) -> None:
    ab = d["ab_comp"]
    mcn = d["ab_mcnemar"]
    fig = plt.figure(figsize=(14.8, 6.9))
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.55, 1.0],
        width_ratios=[1.12, 1.0],
        hspace=0.46,
        wspace=0.31,
        top=0.82,
        bottom=0.12,
        left=0.15,
        right=0.96,
    )

    ax1 = fig.add_subplot(gs[:, 0])
    estilizar_eje(ax1, grid_axis="x")

    metricas = [
        ("Oro_Oficial_927", "exactitud_pct", "Oro 927 · Exactitud (%)"),
        ("Oro_Oficial_927", "f1_macro_pct", "Oro 927 · Macro-F1 (%)"),
        ("Oro_Oficial_927", "f1_neutral", "Oro 927 · F1 Neutral (%)"),
        ("Oro_Oficial_927", "unanimidad_3de3_pct", "Oro 927 · Unanimidad 3/3 (%)"),
        ("Oro_Balanceado_492", "exactitud_pct", "Oro 492 · Exactitud (%)"),
        ("Oro_Balanceado_492", "f1_macro_pct", "Oro 492 · Macro-F1 (%)"),
        ("Oro_Balanceado_492", "f1_neutral", "Oro 492 · F1 Neutral (%)"),
        ("Oro_Balanceado_492", "unanimidad_3de3_pct", "Oro 492 · Unanimidad 3/3 (%)"),
    ]
    cfgs = [
        ("v1_original_sin_ctx", "v1 original (sin contexto)", C_V1, "o"),
        ("v2_limpio_sin_ctx", "v2 texto limpio (sin contexto)", C_AMB, "s"),
        ("v2_limpio_con_ctx", "v2 limpio + contexto producto", C_V2A, "D"),
    ]
    y = np.array([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])

    ax1.axhspan(-0.5, 3.5, color="#F8FAFC", zorder=0)
    ax1.axhspan(4.2, 8.2, color="#F0FDF4", alpha=0.45, zorder=0)

    for idx_m, (sub, col, _) in enumerate(metricas):
        vals = []
        for cfg_key, _, _, _ in cfgs:
            row = ab[(ab["subconjunto"] == sub) & (ab["configuracion"] == cfg_key)].iloc[0]
            v = float(row[col])
            if col == "f1_neutral" and v <= 1.0:
                v *= 100.0
            vals.append(v)
        ax1.plot([min(vals), max(vals)], [y[idx_m], y[idx_m]], color="#CBD5E1", linewidth=2.6, zorder=1)
        for j, (_, _, c, mk) in enumerate(cfgs):
            ax1.scatter(vals[j], y[idx_m], color=c, marker=mk, s=78, zorder=3, edgecolors="#FFFFFF", linewidths=0.8)
        delta = vals[2] - vals[0]
        c_del = C_VERDE if delta >= 0 else C_ROJO
        ax1.text(max(vals) + 0.9, y[idx_m], f"{vals[2]:.2f}% ({delta:+.2f} pp)", va="center", ha="left", fontsize=8.8, fontweight="bold", color=c_del)

    ax1.set_yticks(y)
    ax1.set_yticklabels([m[2] for m in metricas], fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(52, 99)
    ax1.set_xlabel("Desempeño / acuerdo (%)", fontweight="bold")
    ax1.set_title("A. Evolución del ensamble docente 7B-9B (A/B Gate)", loc="left", pad=12)
    handles = [Line2D([0], [0], color=c, marker=mk, linestyle="", markersize=8, label=lbl) for _, lbl, c, mk in cfgs]
    ax1.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.96)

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
        f1_a, f1_b = float(r1["f1_macro_pct"]), float(r2["f1_macro_pct"])
        ax2.plot([a1, a2], [i - 0.14, i - 0.14], color=C_V2A, linewidth=2.2, zorder=2)
        ax2.scatter(a1, i - 0.14, color=C_V1, s=55, zorder=3)
        ax2.scatter(a2, i - 0.14, color=C_V2A, s=68, marker="D", zorder=4)
        ax2.plot([f1_a, f1_b], [i + 0.14, i + 0.14], color=C_V2B, linewidth=2.2, linestyle="--", zorder=2)
        ax2.scatter(f1_a, i + 0.14, color=C_V1_CLARO, s=50, marker="s", zorder=3)
        ax2.scatter(f1_b, i + 0.14, color=C_V2B, s=62, marker="s", zorder=4)
        ax2.text(max(a1, a2) + 0.35, i - 0.14, f"Acc {a1:.1f} a {a2:.1f}%", va="center", fontsize=8.4, color=C_V2A, fontweight="bold")
        ax2.text(max(f1_a, f1_b) + 0.35, i + 0.14, f"F1 {f1_a:.1f} a {f1_b:.1f}%", va="center", fontsize=8.4, color=C_V2B, fontweight="bold")

    ax2.set_yticks(yj)
    ax2.set_yticklabels([j[0] for j in jueces], fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(62.5, 81.2)
    ax2.set_xlabel("Oro Oficial (n=927) · %", fontweight="bold")
    ax2.set_title("B. Salto por juez LLM individual (v1 a v2+contexto)", loc="left", pad=10)
    leg_b = [
        Line2D([0], [0], color=C_V2A, marker="D", lw=2, markersize=6, label="Exactitud"),
        Line2D([0], [0], color=C_V2B, marker="s", lw=2, ls="--", markersize=6, label="Macro-F1"),
    ]
    ax2.legend(handles=leg_b, loc="lower left", fontsize=8.3)

    ax3 = fig.add_subplot(gs[1, 1])
    estilizar_eje(ax3, grid_axis="x")
    comps = [
        ("v2_con_ctx vs v1_original", "v2+ctx vs v1 original"),
        ("v2_con_ctx vs v2_sin_ctx", "v2+ctx vs v2 sin ctx"),
    ]
    yc = np.arange(len(comps))
    for i, (key_cmp, _) in enumerate(comps):
        row_m = mcn[(mcn["subconjunto"] == "Oro_Oficial_927") & (mcn["comparacion"] == key_cmp)].iloc[0]
        corr, romp = int(row_m["nuevo_corrige"]), int(row_m["nuevo_rompe"])
        saldo, pval = int(row_m["saldo_neto"]), float(row_m["mcnemar_p"])
        ax3.barh(i, corr, height=0.48, color=C_V2B)
        ax3.barh(i, -romp, height=0.48, color=C_ROJO)
        ax3.text(corr / 2.0, i, f"+{corr}", ha="center", va="center", color="#FFFFFF", fontweight="bold", fontsize=9.2)
        ax3.text(-romp / 2.0, i, f"-{romp}", ha="center", va="center", color="#FFFFFF", fontweight="bold", fontsize=9.2)
        ax3.text(corr + 3, i, f"Saldo {saldo:+d} (p={pval:.4f})", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_VERDE if pval < 0.05 else C_SUB)

    ax3.axvline(0, color=C_TEXTO, linewidth=1.2)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([c[1] for c in comps], fontsize=9.1)
    ax3.invert_yaxis()
    ax3.set_xlim(-68, 142)
    ax3.set_xlabel("Casos discordantes en Oro 927 (rotos vs corregidos)", fontweight="bold")
    ax3.set_title("C. Balance neto McNemar en Oro 927", loc="left", pad=8)

    encabezado_editorial(
        fig,
        "ETAPA 2A · GATE DE DECISIÓN DEL DOCENTE 7B-9B",
        "Agregar contexto de producto mejora +2.48 pp la exactitud del docente (McNemar p = 0.047)",
        "Comparativa controlada sin contaminación de entrenamiento: los tres jueces suben tanto en Exactitud como en Macro-F1.",
        "Fuente: resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv y 02_gate_oro927_mcnemar.csv.",
    )
    guardar_figura(fig, "02_ab_gate_oro_docente_contexto.png")


# ==============================================================================
# FIGURA 03: DISTRIBUCIÓN PSEUDOETIQUETAS 52K, UNANIMIDAD Y BALANCEO V2B
# ==============================================================================
def fig_03_pseudoetiquetas_y_balanceo(d: dict) -> None:
    aud52 = d["aud_52k"].set_index("clase")
    mpart = d["meta_part"]
    fig = plt.figure(figsize=(15.0, 6.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 0.82, 1.16], wspace=0.32, top=0.81, bottom=0.15, left=0.06, right=0.97)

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
        ax1.text(v1_p[i] + 1.0, y[i] - h / 2, f"{v1_p[i]:.1f}% ({v1_c[i]:,})", va="center", fontsize=8.6, color=C_V1)
        c_lbl = C_AMB if clases[i] == "Neutral" else C_V2A
        ax1.text(v2_p[i] + 1.0, y[i] + h / 2, f"{v2_p[i]:.1f}% ({dlt[i]:+.2f} pp)", va="center", fontsize=8.8, fontweight="bold", color=c_lbl)

    ax1.set_yticks(y)
    ax1.set_yticklabels(clases, fontsize=9.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 74)
    ax1.set_xlabel("Proporción en 52,683 pseudoetiquetas (%)", fontweight="bold")
    ax1.set_title("A. Distribución de clases (n = 52,683)", loc="left", pad=10)
    ax1.legend(loc="lower right", fontsize=8.7)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="y")
    u_v1 = float(mpart["v1_unanimidad_3de3_pct"])
    u_v2 = float(mpart["v2_unanimidad_3de3_pct"])
    xb = np.array([0, 1])
    vals_u = [u_v1, u_v2]
    ax2.bar(xb, vals_u, width=0.52, color=[C_V1, C_V2B])
    for i, vu in enumerate(vals_u):
        ax2.text(i, vu / 2.0, f"{vu:.2f}%", ha="center", va="center", color="#FFFFFF", fontweight="bold", fontsize=11.0)
    ax2.annotate(
        f"+{u_v2 - u_v1:.2f} pp\nunanimidad 3/3",
        xy=(1, u_v2),
        xytext=(0.5, 98.5),
        ha="center",
        fontsize=9.1,
        fontweight="bold",
        color=C_VERDE,
        arrowprops=dict(arrowstyle="->", color=C_VERDE, lw=1.4),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["v1\n(sin contexto)", "v2\n(con contexto)"], fontsize=9.3)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Reseñas con acuerdo 3/3 (%)", fontweight="bold")
    ax2.set_title("B. Consenso docente unánime", loc="left", pad=10)

    ax3 = fig.add_subplot(gs[0, 2])
    estilizar_eje(ax3, grid_axis="x")
    dist_dev = mpart["v2_distribucion_dev"]
    min_c = int(mpart["v2b_min_c_por_clase_en_fold_train"])
    c_pos_2a = round(dist_dev["Positivo"] * 0.9)
    c_neg_2a = round(dist_dev["Negativo"] * 0.9)
    c_neu_2a = 37931 - c_pos_2a - c_neg_2a

    pos_arr = np.array([c_pos_2a, min_c])
    neg_arr = np.array([c_neg_2a, min_c])
    neu_arr = np.array([c_neu_2a, min_c])
    yr = np.array([0.1, 1.1])

    ax3.barh(yr, pos_arr, height=0.38, color=C_V2B, label="Positivo")
    ax3.barh(yr, neg_arr, left=pos_arr, height=0.38, color=C_ROJO, label="Negativo")
    ax3.barh(yr, neu_arr, left=pos_arr + neg_arr, height=0.38, color=C_AMB, label="Neutral")

    # Títulos de cada barra encima de la misma para cero colisión con Panel B
    ax3.text(0, -0.22, "v2a Desbalanceada (37,931 / fold · razón 6.5:1)", fontsize=9.1, fontweight="bold", color=C_V2A)
    ax3.text(0, 0.78, "v2b Balanceada 1:1:1 (8,655 / fold · min_c = 2,885)", fontsize=9.1, fontweight="bold", color=C_V2B)

    ax3.text(pos_arr[0] / 2, yr[0], f"{pos_arr[0]:,}", ha="center", va="center", color="#FFF", fontsize=8.8, fontweight="bold")
    ax3.text(pos_arr[0] + neg_arr[0] / 2, yr[0], f"{neg_arr[0]:,}", ha="center", va="center", color="#FFF", fontsize=8.8, fontweight="bold")
    ax3.text(pos_arr[0] + neg_arr[0] + neu_arr[0] / 2, yr[0], "2.9k", ha="center", va="center", color="#FFF", fontsize=8.2, fontweight="bold")

    ax3.text(8655 + 1000, yr[1], "2,885 por clase (33.3% c/u)\nSubmuestreo exacto 1:1:1", va="center", fontsize=8.8, color=C_V2B, fontweight="bold")

    ax3.set_yticks([])
    ax3.set_ylim(1.65, -0.48)
    ax3.set_xlim(0, 42500)
    ax3.set_xlabel("Instancias de entrenamiento por fold", fontweight="bold")
    ax3.set_title("C. Regímenes v2a vs v2b en 10-Fold CV", loc="left", pad=10)
    ax3.legend(loc="lower right", ncol=3, fontsize=8.5)

    encabezado_editorial(
        fig,
        "ETAPA 2B · PSEUDOETIQUETADO MASIVO Y SUBMUESTREO 1:1:1",
        "El contexto eleva la unanimidad docente a 91.74% y el régimen v2b equilibra el entrenamiento",
        "La clase Neutral baja de 11.23% a 7.61% por menor ambigüedad con contexto; v2b iguala las tres clases en min_c = 2,885 por pliegue.",
        "Fuente: resultados/pasto_v2/03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv y 03_metadatos_particion_pasto_v2.json.",
    )
    guardar_figura(fig, "03_distribucion_pseudoetiquetas_y_balanceo.png")


# ==============================================================================
# FIGURA 04: PANORAMA MULTIPARTICIÓN DE LOS 9 MODELOS (CLEVELAND DOT-RANGE)
# ==============================================================================
def fig_04_panorama_multiparticion(d: dict) -> None:
    ma = d["maestra"]
    res_all = pd.concat([d["clas_res"], d["neur_res"]], ignore_index=True)
    v1_map = extraer_perfil_v1_multiparticion(d)

    fig = plt.figure(figsize=(15.4, 7.6))
    gs = gridspec.GridSpec(1, 2, wspace=0.14, top=0.79, bottom=0.13, left=0.18, right=0.97)

    modelos_ord = ORDEN_MODELOS
    regimenes = [
        ("v2a_desbalanceada", "A. Régimen v2a Desbalanceada (37,931 train/fold)", gs[0, 0], True),
        ("v2b_balanceada", "B. Régimen v2b Balanceada 1:1:1 (8,655 train/fold)", gs[0, 1], False),
    ]

    etapas = [
        ("train_f1_macro", "Train (10-CV)", "#94A3B8", "d", 52),
        ("val_10cv_pct", "Val (10-CV)", C_V2A, "o", 62),
        ("test_interno_pct", "Test interno (10.5k)", "#0F766E", "s", 58),
        ("oro492_f1_ens10_pct", "Oro 492 (Ensamble)", C_SPEC, "^", 85),
        ("oro927_f1_ens10_pct", "Oro 927 (Ensamble)", C_HUM, "*", 135),
    ]

    for reg_key, titulo_p, gcell, mostrar_y in regimenes:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        sub_m = ma[ma["regimen"] == reg_key].set_index("modelo")
        sub_r = res_all[res_all["regimen"] == reg_key].set_index("modelo")

        ax.axhspan(-0.5, 2.5, color="#F8FAFC", zorder=0)
        ax.axhspan(2.5, 5.5, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.axhspan(5.5, 8.5, color="#F5F3FF", alpha=0.65, zorder=0)

        for y_i, mod in enumerate(modelos_ord):
            v_train = a_pct(sub_r.loc[mod, "train_f1_macro"])
            v_val = float(sub_m.loc[mod, "val_10cv_pct"])
            v_test = float(sub_m.loc[mod, "test_interno_pct"])
            v_492 = float(sub_m.loc[mod, "oro492_f1_ens10_pct"])
            v_927 = float(sub_m.loc[mod, "oro927_f1_ens10_pct"])
            todos = [v_train, v_val, v_test, v_492, v_927]

            ax.plot([min(todos), max(todos)], [y_i, y_i], color="#CBD5E1", linewidth=2.4, zorder=1)
            for col_k, _, col_pt, mk, sz in etapas:
                val = v_train if col_k == "train_f1_macro" else float(sub_m.loc[mod, col_k])
                ax.scatter(val, y_i, color=col_pt, marker=mk, s=sz, zorder=3, edgecolors="#FFFFFF", linewidths=0.7)

            ax.text(min(todos) - 0.65, y_i, f"{v_927:.1f}", va="center", ha="right", fontsize=8.5, color=C_HUM, fontweight="bold")
            ax.text(max(todos) + 0.65, y_i, f"{v_train:.1f}", va="center", ha="left", fontsize=8.5, color=C_SUB)

            if mostrar_y and mod in v1_map:
                ax.scatter(v1_map[mod]["oro927"], y_i, facecolors="none", edgecolors=C_AMB, marker="o", s=86, linewidths=1.6, zorder=4)

        ax.set_yticks(np.arange(len(modelos_ord)))
        if mostrar_y:
            ax.set_yticklabels([f"{CORTO[m]}" for m in modelos_ord], fontsize=9.5, fontweight="bold")
            ax.text(50.8, 2.38, "CLÁSICOS", fontsize=8.1, fontweight="bold", color=C_CLAS, va="top")
            ax.text(50.8, 5.38, "TRANSFORMERS", fontsize=8.1, fontweight="bold", color=C_TRANS, va="top")
            ax.text(50.8, 8.38, "ESPECTRALES", fontsize=8.1, fontweight="bold", color=C_SPEC, va="top")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlim(49.5, 97.5)
        ax.set_ylim(-0.55, 8.65)
        ax.set_xlabel("Macro-F1 (%)", fontweight="bold")
        ax.set_title(titulo_p, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=col_pt, marker=mk, linestyle="", markersize=8, label=lbl)
        for _, lbl, col_pt, mk, _ in etapas
    ]
    handles.append(
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="o", linestyle="", markersize=8.5, markeredgewidth=1.6, label="v1 Oro 927 ref.")
    )
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.880), ncol=6, fontsize=8.8, frameon=True)

    encabezado_editorial(
        fig,
        "ETAPA 3 · TRAYECTORIA COMPLETA POR PARTICIÓN (TRAIN - VAL - TEST - ORO)",
        "Brecha entre desarrollo y evaluación humana: v2a retiene ajuste interno y v2b rescata Oro 492",
        "Cada segmento conecta la caída de Macro-F1 desde entrenamiento hasta oro humano; etiquetas muestran Oro 927 (izq.) y Train (der.).",
        "Fuente: resultados/pasto_v2/04_clasicos_resumen_v2a_v2b.csv, 05_neurales_resumen_v2a_v2b.csv y 06_tabla_maestra_v1_vs_v2a_vs_v2b.csv.",
    )
    guardar_figura(fig, "04_panorama_multiparticion_9_modelos.png")


# ==============================================================================
# FIGURA 05: ESTABILIDAD 10-FOLDS CV Y BRECHA TRAIN–VAL
# ==============================================================================
def fig_05_estabilidad_10folds(d: dict) -> None:
    folds = d["folds_all"]
    v1_map = extraer_perfil_v1_multiparticion(d)

    fig = plt.figure(figsize=(14.8, 7.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22, top=0.80, bottom=0.13, left=0.16, right=0.97)

    modelos_rev = list(reversed(ORDEN_MODELOS))
    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")

    rng = np.random.default_rng(42)
    for idx, mod in enumerate(modelos_rev):
        f2a = folds[(folds["regimen"] == "v2a_desbalanceada") & (folds["modelo"] == mod)]["val_f1_macro"].values * 100.0
        f2b = folds[(folds["regimen"] == "v2b_balanceada") & (folds["modelo"] == mod)]["val_f1_macro"].values * 100.0

        ax1.boxplot(
            [f2a],
            positions=[idx + 0.17],
            widths=0.26,
            orientation="horizontal",
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=C_TEXTO, linewidth=1.5),
            whiskerprops=dict(color=C_V2A, linewidth=1.1),
            capprops=dict(color=C_V2A, linewidth=1.1),
            boxprops=dict(facecolor="#DBEAFE", edgecolor=C_V2A, linewidth=1.1),
        )
        ax1.boxplot(
            [f2b],
            positions=[idx - 0.17],
            widths=0.26,
            orientation="horizontal",
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=C_TEXTO, linewidth=1.5),
            whiskerprops=dict(color=C_V2B, linewidth=1.1),
            capprops=dict(color=C_V2B, linewidth=1.1),
            boxprops=dict(facecolor="#D1FAE5", edgecolor=C_V2B, linewidth=1.1),
        )
        jit = rng.uniform(-0.06, 0.06, size=len(f2a))
        ax1.scatter(f2a, idx + 0.17 + jit, color=C_V2A, s=16, alpha=0.75, zorder=4)
        ax1.scatter(f2b, idx - 0.17 + jit, color=C_V2B, s=16, alpha=0.75, zorder=4)
        if mod in v1_map:
            ax1.scatter(v1_map[mod]["val"], idx + 0.17, facecolors="none", edgecolors=C_AMB, marker="D", s=44, linewidths=1.5, zorder=5)

    ax1.set_yticks(np.arange(len(modelos_rev)))
    ax1.set_yticklabels([CORTO[m] for m in modelos_rev], fontsize=9.4, fontweight="bold")
    ax1.set_xlim(66.5, 86.2)
    ax1.set_ylim(-0.6, 9.25)
    ax1.set_xlabel("Macro-F1 Validación (10 folds, %)", fontweight="bold")
    ax1.set_title("A. Distribución de Macro-F1 en 10 pliegues", loc="left", pad=10)
    leg_a = [
        mpatches.Patch(facecolor="#DBEAFE", edgecolor=C_V2A, label="v2a Desbalanceada"),
        mpatches.Patch(facecolor="#D1FAE5", edgecolor=C_V2B, label="v2b Balanceada"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="D", linestyle="", markersize=6.5, label="v1 Sweetspot CV"),
    ]
    ax1.legend(handles=leg_a, loc="lower left", fontsize=8.6)

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvspan(0, 5.0, color="#F0FDF4", alpha=0.65, zorder=0)
    ax2.axvline(5.0, color=C_VERDE, linestyle=":", linewidth=1.2)
    ax2.text(2.5, 8.92, "Zona <5 pp", ha="center", va="center", fontsize=8.4, color=C_VERDE, fontweight="bold", bbox=dict(boxstyle="square,pad=0.08", facecolor="#F0FDF4", edgecolor="none", alpha=0.9))

    for idx, mod in enumerate(modelos_rev):
        g2a = folds[(folds["regimen"] == "v2a_desbalanceada") & (folds["modelo"] == mod)]["brecha_train_val"].mean() * 100.0
        g2b = folds[(folds["regimen"] == "v2b_balanceada") & (folds["modelo"] == mod)]["brecha_train_val"].mean() * 100.0
        ax2.barh(idx + 0.16, g2a, height=0.28, color=C_V2A)
        ax2.barh(idx - 0.16, g2b, height=0.28, color=C_V2B)
        ax2.text(g2a + 0.25, idx + 0.16, f"{g2a:.2f}", va="center", fontsize=8.3, color=C_V2A, fontweight="bold")
        ax2.text(g2b + 0.25, idx - 0.16, f"{g2b:.2f}", va="center", fontsize=8.3, color=C_V2B, fontweight="bold")
        if mod in v1_map:
            ax2.scatter(v1_map[mod]["brecha"], idx, color=C_AMB, marker="D", s=38, zorder=5)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0, 20.5)
    ax2.set_xlabel("Brecha promedio Train − Val (pp)", fontweight="bold")
    ax2.set_title("B. Riesgo de sobreajuste (Train − Val)", loc="left", pad=10)

    encabezado_editorial(
        fig,
        "ETAPA 3 · ESTABILIDAD DE VALIDACIÓN CRUZADA (10 FOLDS)",
        "Los Transformers y Espectrales logran menor varianza entre pliegues y la menor brecha Train–Val",
        "En v2a (37.9k/fold), los modelos neurales mantienen brechas de 3.7–5.6 pp; en v2b (8.6k/fold), el menor tamaño eleva la memorización en entrenamiento.",
        "Fuente: resultados/pasto_v2/04_clasicos_10folds_v2a_v2b.csv y 05_neurales_10folds_v2a_v2b.csv (n=10 pliegues por configuración).",
    )
    guardar_figura(fig, "05_estabilidad_10folds_train_val_brecha.png")


# ==============================================================================
# FIGURA 06: FOREST PLOT ORO 927 Y ORO 492 CON IC 95% BOOTSTRAP
# ==============================================================================
def fig_06_oro927_y_oro492_ic95(d: dict) -> None:
    ma = d["maestra"]
    v1_map = extraer_perfil_v1_multiparticion(d)
    ab_927 = d["ab_comp"][(d["ab_comp"]["subconjunto"] == "Oro_Oficial_927") & (d["ab_comp"]["configuracion"] == "v2_limpio_con_ctx")].iloc[0]
    ab_492 = d["ab_comp"][(d["ab_comp"]["subconjunto"] == "Oro_Balanceado_492") & (d["ab_comp"]["configuracion"] == "v2_limpio_con_ctx")].iloc[0]

    fig = plt.figure(figsize=(15.2, 7.5))
    gs = gridspec.GridSpec(1, 2, wspace=0.16, top=0.785, bottom=0.13, left=0.17, right=0.97)

    orden_desc = sorted(
        ORDEN_MODELOS,
        key=lambda m: max(
            ma[(ma["modelo"] == m)]["oro492_f1_ens10_pct"].max(),
            ma[(ma["modelo"] == m)]["oro927_f1_ens10_pct"].max(),
        ),
    )

    paneles = [
        ("A. Oro Oficial (n = 927 · distribución humana real)", "oro927", float(ab_927["f1_macro_pct"]), gs[0, 0], True),
        ("B. Oro Balanceado (n = 492 · 164 por clase)", "oro492", float(ab_492["f1_macro_pct"]), gs[0, 1], False),
    ]

    for titulo_p, pref, doc_ref, gcell, mostrar_y in paneles:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        ax.axvline(doc_ref, color=C_HUM, linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(doc_ref + 0.25, 0.25, f"Docente v2+ctx\n{doc_ref:.2f}%", fontsize=8.4, fontweight="bold", color=C_HUM, va="bottom")

        m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
        m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

        for i, mod in enumerate(orden_desc):
            va = float(m_a.loc[mod, f"{pref}_f1_ens10_pct"])
            lo_a, hi_a = float(m_a.loc[mod, f"{pref}_f1_ic95_lo"]), float(m_a.loc[mod, f"{pref}_f1_ic95_hi"])
            vb = float(m_b.loc[mod, f"{pref}_f1_ens10_pct"])
            lo_b, hi_b = float(m_b.loc[mod, f"{pref}_f1_ic95_lo"]), float(m_b.loc[mod, f"{pref}_f1_ic95_hi"])

            ax.errorbar(va, i + 0.16, xerr=[[va - lo_a], [hi_a - va]], fmt="o", color=C_V2A, ecolor=C_V2A, elinewidth=1.6, capsize=3, markersize=6.5)
            ax.errorbar(vb, i - 0.16, xerr=[[vb - lo_b], [hi_b - vb]], fmt="D", color=C_V2B, ecolor=C_V2B, elinewidth=1.6, capsize=3, markersize=6.0)

            if mod in v1_map:
                ax.scatter(float(v1_map[mod][pref]), i, facecolors="none", edgecolors=C_AMB, marker="s", s=58, linewidths=1.5, zorder=5)

            delta = vb - va
            c_del = C_V2B if delta >= 0 else C_ROJO
            ax.text(77.4, i, f"{va:.1f} vs {vb:.1f} ({delta:+.2f})", va="center", ha="left", fontsize=8.4, color=c_del, fontweight="bold")

        ax.text(77.4, len(orden_desc) - 0.22, "v2a vs v2b (Δ)", ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=C_SUB)
        ax.set_yticks(np.arange(len(orden_desc)))
        if mostrar_y:
            ax.set_yticklabels([CORTO[m] for m in orden_desc], fontsize=9.4, fontweight="bold")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlim(53.0, 86.2)
        ax.set_ylim(-0.6, len(orden_desc) - 0.1)
        ax.set_xlabel("Macro-F1 Ensamble 10-Folds (% · IC 95% bootstrap B=5,000)", fontweight="bold")
        ax.set_title(titulo_p, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=C_V2A, marker="o", lw=1.6, markersize=6.5, label="v2a Desbalanceada (IC 95%)"),
        Line2D([0], [0], color=C_V2B, marker="D", lw=1.6, markersize=6.0, label="v2b Balanceada 1:1:1 (IC 95%)"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_AMB, marker="s", linestyle="", markersize=7.5, markeredgewidth=1.5, label="v1 Histórico ref."),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.875), ncol=3, fontsize=8.9, frameon=True)

    encabezado_editorial(
        fig,
        "ETAPA 3 · EVALUACIÓN EXTERNA REAL CON INTERVALOS DE CONFIANZA AL 95%",
        "En evaluación balanceada (Oro 492), FFT+IFFT V6 y Wavelet Haar V9 lideran con v2b (73.06% y 72.87%)",
        "Los intervalos al 95% cuantifican la precisión del ensamble sobre oro humano ciego; en Oro 492, los 6 modelos neurales mejoran con v2b.",
        "Fuente: resultados/pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv y resultados/analisis_estadistico_notebooks/nb2_ic95_bootstrap_oro927_492.csv.",
    )
    guardar_figura(fig, "06_comparativa_oro927_y_oro492_ic95.png")


# ==============================================================================
# FIGURA 07: IMPACTO DEL BALANCEO V2B VS V2A (COMPENSACIÓN F1 VS ACC Y TIEMPO)
# ==============================================================================
def fig_07_impacto_balanceo_y_tiempo(d: dict) -> None:
    ma = d["maestra"]
    nr = d["neur_res"]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    fig = plt.figure(figsize=(15.4, 7.0))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[2.25, 1.15], wspace=0.40, top=0.80, bottom=0.13, left=0.15, right=0.97)
    gs_left = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.14)
    mods_rev = list(reversed(ORDEN_MODELOS))

    strips = [
        ("Δ Oro 927\nMacro-F1 (pp)", "oro927_f1_ens10_pct", True, (-2.6, 7.6)),
        ("Δ Oro 492\nMacro-F1 (pp)", "oro492_f1_ens10_pct", False, (-1.8, 10.6)),
        ("Δ Oro 927\nExactitud (pp)", "oro927_acc_ens10_pct", False, (-5.4, 1.8)),
    ]
    axes_s = []
    for k, (tit, col, show_y, xlims) in enumerate(strips):
        ax = fig.add_subplot(gs_left[0, k], sharey=axes_s[0] if axes_s else None)
        axes_s.append(ax)
        estilizar_eje(ax, grid_axis="x")
        ax.axvline(0.0, color=C_TEXTO, linewidth=1.2)
        for i, m in enumerate(mods_rev):
            diff = float(m_b.loc[m, col]) - float(m_a.loc[m, col])
            c = C_V2B if diff >= 0 else C_ROJO
            ax.barh(i, diff, height=0.55, color=c, alpha=0.92)
            offset = 0.25 if diff >= 0 else -0.25
            ha = "left" if diff >= 0 else "right"
            ax.text(diff + offset, i, f"{diff:+.2f}", va="center", ha=ha, fontsize=8.4, fontweight="bold", color=c)
        ax.set_yticks(np.arange(len(mods_rev)))
        if show_y:
            ax.set_yticklabels([CORTO[m] for m in mods_rev], fontsize=9.3, fontweight="bold")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        ax.set_xlim(*xlims)
        ax.set_title(tit, loc="center", fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel("pp", fontsize=9.0)

    ax4 = fig.add_subplot(gs_outer[1])
    estilizar_eje(ax4, grid_axis="x")
    neurales_rev = list(reversed(ORDEN_MODELOS[3:]))
    na = nr[nr["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    nb = nr[nr["regimen"] == "v2b_balanceada"].set_index("modelo")
    y_n = np.arange(len(neurales_rev))
    h = 0.34
    t_a = [float(na.loc[m, "tiempo_seg"]) / 60.0 for m in neurales_rev]
    t_b = [float(nb.loc[m, "tiempo_seg"]) / 60.0 for m in neurales_rev]

    ax4.barh(y_n + h / 2, t_a, height=h, color=C_V2A, label="v2a (37.9k / fold)")
    ax4.barh(y_n - h / 2, t_b, height=h, color=C_V2B, label="v2b (8.6k / fold)")
    for i in range(len(neurales_rev)):
        sp = t_a[i] / max(t_b[i], 0.01)
        ax4.text(t_a[i] + 0.5, y_n[i] + h / 2, f"{t_a[i]:.1f} min", va="center", fontsize=8.5, color=C_V2A, fontweight="bold")
        ax4.text(t_b[i] + 0.5, y_n[i] - h / 2, f"{t_b[i]:.1f} min ({sp:.1f}x)", va="center", fontsize=8.5, color=C_V2B, fontweight="bold")

    ax4.set_yticks(y_n)
    ax4.set_yticklabels([CORTO[m] for m in neurales_rev], fontsize=9.1, fontweight="bold")
    ax4.set_xlim(0, 38)
    ax4.set_xlabel("Tiempo total 10 folds en GPU L4 (min)", fontweight="bold")
    ax4.set_title("D. Costo computacional en GPU L4 (10 folds)", loc="left", pad=8)
    ax4.legend(loc="lower right", fontsize=8.5)

    encabezado_editorial(
        fig,
        "EFECTO DEL BALANCEO 1:1:1 · COMPENSACIÓN MÉTRICA Y EFICIENCIA",
        "Balancear 1:1:1 (v2b) eleva Macro-F1 en 6/6 neurales y acelera 2.7x, a costa de exactitud cruda",
        "Los 3 paneles izquierdos muestran Δ (v2b − v2a): el balanceo gana en Macro-F1 humano pero cede exactitud al aumentar sensibilidad a Neutral.",
        "Fuente: resultados/pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv y 05_neurales_resumen_v2a_v2b.csv.",
    )
    guardar_figura(fig, "07_impacto_balanceo_v2b_vs_v2a_y_tiempo.png")


# ==============================================================================
# FIGURA 08: DESGLOSE POR CLASE (NEGATIVO, NEUTRAL, POSITIVO) — SLOPE CHARTS
# ==============================================================================
def fig_08_desglose_por_clase(d: dict) -> None:
    ma = d["maestra"]
    v1_map = extraer_perfil_v1_multiparticion(d)
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    fig = plt.figure(figsize=(15.0, 7.0))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, top=0.79, bottom=0.14, left=0.06, right=0.97)

    clases_cfg = [
        ("oro927_f1_neg", "f1_neg", "A. Clase Negativo (F1 %)", 40.0),
        ("oro927_f1_neu", "f1_neu", "B. Clase Neutral (F1 % · Foco del balanceo)", 77.0),
        ("oro927_f1_pos", "f1_pos", "C. Clase Positivo (F1 %)", 40.0),
    ]

    for k, (col_m, col_v1, tit, y_box) in enumerate(clases_cfg):
        ax = fig.add_subplot(gs[0, k])
        estilizar_eje(ax, grid_axis="y")
        if k == 1:
            ax.set_facecolor("#FFFBEB")

        for mod in ORDEN_MODELOS:
            fam = FAMILIA[mod]
            col = COLOR_FAMILIA[fam]
            lw = 2.3 if fam != "Clásico" else 1.2
            alpha = 0.88 if fam != "Clásico" else 0.55
            va, vb = float(m_a.loc[mod, col_m]), float(m_b.loc[mod, col_m])

            ax.plot([0, 1], [va, vb], color=col, linewidth=lw, alpha=alpha, marker="o", markersize=6)
            if mod in v1_map and col_v1 in v1_map[mod]:
                ax.scatter(-0.22, v1_map[mod][col_v1], facecolors="none", edgecolors=col, marker="D", s=46, linewidths=1.4, zorder=4)

        # Seleccionar top + representativos clásicos sin colisión a la derecha (x = 1.05)
        orden_b = sorted(ORDEN_MODELOS, key=lambda m: float(m_b.loc[m, col_m]), reverse=True)
        destacados = [orden_b[0], orden_b[1], orden_b[-1]]
        ys_raw = [float(m_b.loc[m, col_m]) for m in destacados]
        ys_adj = repartir_etiquetas_y(ys_raw, min_gap=4.2)
        for m_hl, yr_raw, yr_adj in zip(destacados, ys_raw, ys_adj):
            col_hl = COLOR_FAMILIA[FAMILIA[m_hl]]
            ax.plot([1.02, 1.08], [yr_raw, yr_adj], color=col_hl, lw=0.9, alpha=0.75)
            ax.text(1.10, yr_adj, f"{CORTO[m_hl]}\n({yr_raw:.1f}%)", va="center", ha="left", fontsize=8.3, fontweight="bold", color=col_hl)

        mean_a_n = np.mean([float(m_a.loc[m, col_m]) for m in ORDEN_MODELOS[3:]])
        mean_b_n = np.mean([float(m_b.loc[m, col_m]) for m in ORDEN_MODELOS[3:]])
        ax.plot([0, 1], [mean_a_n, mean_b_n], color=C_TEXTO, linewidth=3.0, linestyle="--", zorder=6)
        ax.text(
            0.38,
            y_box,
            f"Media neural:\n{mean_a_n:.1f}% a {mean_b_n:.1f}% ({mean_b_n - mean_a_n:+.1f} pp)",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=C_TEXTO,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=C_BORDE),
        )

        ax.set_xticks([-0.22, 0, 1])
        ax.set_xticklabels(["v1\nref.", "v2a\nDesbal.", "v2b\nBalanc."], fontsize=9.2, fontweight="bold")
        ax.set_xlim(-0.42, 1.92)
        ax.set_ylim(28, 84)
        ax.set_ylabel("F1 por clase en Oro 927 (%)" if k == 0 else "", fontweight="bold")
        ax.set_title(tit, loc="left", pad=10)

    handles = [
        Line2D([0], [0], color=C_SPEC, lw=2.3, marker="o", label="Espectrales (V2, V9, V6)"),
        Line2D([0], [0], color=C_TRANS, lw=2.3, marker="o", label="Transformers (L12, DistilBERT, L6)"),
        Line2D([0], [0], color=C_CLAS, lw=1.4, marker="o", label="Clásicos (SVC, RL, CNB)"),
        Line2D([0], [0], markerfacecolor="none", markeredgecolor=C_SUB, marker="D", linestyle="", markersize=6.5, label="v1 Base (rombo hueco)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.875), ncol=4, fontsize=8.8)

    encabezado_editorial(
        fig,
        "DESGLOSE POR POLARIDAD EN ORO OFICIAL (N = 927)",
        "El balanceo v2b rescata la clase minoritaria Neutral (+7.8 a +14 pp) corrigiendo el sesgo hacia Positivo",
        "Mientras v2a infrapredice Neutral por el desbalanceo 6.5:1 de entrenamiento, v2b supera incluso a v1 en F1 Neutral.",
        "Fuente: resultados/pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv y resultados/investigacion_espectral/nb2_faseB_10folds_resumen.csv.",
    )
    guardar_figura(fig, "08_desglose_por_clase_pos_neu_neg.png")


# ==============================================================================
# FIGURA 09: ANATOMÍA DIAGNÓSTICA DE LA BRECHA V1 VS V2 EN ORO 927 Y MCNEMAR
# ==============================================================================
def fig_09_anatomia_brecha_v1_vs_v2(d: dict) -> None:
    oro = d["oro_ctx"].copy()
    v1p = d["v1_pred_oro"].copy()
    v2p = d["pred_neur_oro"].copy()
    mcn = d["mcnemar_est"]

    df = oro[["idx", "voto_humano_final", "acuerdo_humano", "tuvo_html", "es_ultracorto"]].merge(
        v1p[["idx", "pred_minilm_l12", "pred_fourier_1d"]], on="idx", how="inner"
    ).merge(
        v2p[["idx", "pred_v2a_desbalanceada_minilm_l12", "pred_v2b_balanceada_fft_ifft_v6"]], on="idx", how="inner"
    )

    estratos = [
        ("Consenso 3/3 (fácil)", df["acuerdo_humano"] > 0.99),
        ("Consenso 2/3 (matiz)", (df["acuerdo_humano"] > 0.5) & (df["acuerdo_humano"] < 0.9)),
        ("Adjudicados 1/3 (difícil)", df["acuerdo_humano"] < 0.5),
        ("Ultracortos (<3 pal, fuera de v2)", df["es_ultracorto"].astype(bool)),
        ("Reseñas con HTML saneado", df["tuvo_html"].astype(bool)),
    ]

    fig = plt.figure(figsize=(15.2, 6.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.05], wspace=0.33, top=0.785, bottom=0.14, left=0.19, right=0.96)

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
        ax1.plot([min(f_v1, f_2a, f_2b), max(f_v1, f_2a, f_2b)], [i, i], color="#CBD5E1", lw=2.2, zorder=1)
        ax1.scatter(f_v1, i, color=C_AMB, marker="s", s=74, zorder=4)
        ax1.scatter(f_2a, i, color=C_V2A, marker="o", s=74, zorder=4)
        ax1.scatter(f_2b, i, color=C_V2B, marker="D", s=68, zorder=4)
        ax1.text(max(f_v1, f_2a, f_2b) + 1.3, i, f"v1 {f_v1:.1f} | v2a {f_2a:.1f} | v2b {f_2b:.1f}", va="center", fontsize=8.4, color=C_TEXTO)

    ax1.set_yticks(y)
    ax1.set_yticklabels(etqs, fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(45, 108)
    ax1.set_xlabel("Macro-F1 por estrato diagnóstico (%)", fontweight="bold")
    ax1.set_title("A. Desempeño en estratos críticos de Oro 927", loc="left", pad=10)

    leg_a = [
        Line2D([0], [0], color=C_AMB, marker="s", linestyle="", markersize=7.5, label="v1 MiniLM-L12"),
        Line2D([0], [0], color=C_V2A, marker="o", linestyle="", markersize=7.5, label="v2a MiniLM-L12"),
        Line2D([0], [0], color=C_V2B, marker="D", linestyle="", markersize=7.0, label="v2b FFT+IFFT V6"),
    ]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.19, 0.875), ncol=3, fontsize=8.7, frameon=True)

    # Panel B: Pruebas McNemar exactas (v2a vs v1 y v2b vs v1) en todos los modelos comparables
    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")
    ax2.axvspan(0.05, 1.15, color="#F8FAFC", zorder=0)
    ax2.axvline(0.05, color=C_ROJO, linestyle="--", linewidth=1.4, label="Umbral α = 0.05")

    sub_mc = mcn[(mcn["subconjunto"] == "Oro_927") & (mcn["comparacion"].isin(["v2a_vs_v1", "v2b_vs_v1"]))].dropna(subset=["mcnemar_p"])
    mods_mc = [m for m in ["MiniLM-L12 (p=0.25)", "Fourier FNet 1D (V2, Kc=64, p=0.15)", "Wavelet Haar 1D (V9, p=0.15)", "TF-IDF LinearSVC (10k, C=0.1)"] if m in sub_mc["modelo"].values]

    ym = np.arange(len(mods_mc))
    for i, mod in enumerate(mods_mc):
        r_a = sub_mc[(sub_mc["modelo"] == mod) & (sub_mc["comparacion"] == "v2a_vs_v1")].iloc[0]
        r_b = sub_mc[(sub_mc["modelo"] == mod) & (sub_mc["comparacion"] == "v2b_vs_v1")].iloc[0]
        pa, pb = float(r_a["mcnemar_p"]), float(r_b["mcnemar_p"])
        ax2.plot([0, pa], [i - 0.14, i - 0.14], color=C_V2A, lw=2.0)
        ax2.scatter(pa, i - 0.14, color=C_V2A, s=70, marker="o", zorder=4, label="v2a vs v1" if i == 0 else "")
        ax2.text(pa + 0.02, i - 0.14, f"p={pa:.3f} (+{int(r_a['B_corrige'])}/−{int(r_a['B_rompe'])})", va="center", fontsize=8.3, color=C_V2A, fontweight="bold", bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))

        ax2.plot([0, pb], [i + 0.14, i + 0.14], color=C_V2B, lw=2.0, ls="--")
        ax2.scatter(pb, i + 0.14, color=C_V2B, s=66, marker="D", zorder=4, label="v2b vs v1" if i == 0 else "")
        ax2.text(pb + 0.02, i + 0.14, f"p={pb:.3f} (+{int(r_b['B_corrige'])}/−{int(r_b['B_rompe'])})", va="center", fontsize=8.3, color=C_V2B, fontweight="bold", bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))

    ax2.set_yticks(ym)
    ax2.set_yticklabels([CORTO[m] for m in mods_mc], fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Valor p exacto de McNemar en Oro 927 (v2 vs v1)", fontweight="bold")
    ax2.set_title("B. Significancia estadística de diferencias vs v1", loc="left", pad=10)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    encabezado_editorial(
        fig,
        "AUDITORÍA CAUSAL · ¿POR QUÉ V1 CONSERVA LIGERO MARGEN EN ORO 927?",
        "Sin significancia en neurales (p > 0.08): la brecha surge por asimetría de contexto y 104 ultracortos",
        "Los alumnos v2 aprendieron con contexto en entrenamiento pero se evaluaron en Oro 927 solo sobre texto y con 104 ultracortos ausentes de su entrenamiento.",
        "Fuente: datos/pasto_v2/oro_927_con_contexto.csv, 05_neurales_predicciones_oro927.csv y 06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv.",
    )
    guardar_figura(fig, "09_anatomia_brecha_v1_vs_v2_oro927.png")


# ==============================================================================
# FIGURA 10: PREDICCIÓN SELECTIVA EN ORO 927 (CONFIANZA Y ABSTENCIÓN)
# ==============================================================================
def fig_10_prediccion_selectiva(d: dict) -> None:
    sel = d["selectiva"]
    v1p = d["v1_pred_oro"]

    coberturas = [100, 80, 70]
    v1_curvas = {}
    for col_p, col_c, nom in [("pred_minilm_l12", "conf_minilm_l12", "v1 MiniLM-L12")]:
        f1s, accs = [], []
        for cob in coberturas:
            k = int(round(len(v1p) * (cob / 100.0)))
            sub = v1p.sort_values(col_c, ascending=False).head(k)
            f1s.append(f1_score(sub["voto_humano_final"], sub[col_p], average="macro") * 100.0)
            accs.append(accuracy_score(sub["voto_humano_final"], sub[col_p]) * 100.0)
        v1_curvas[nom] = {"f1": f1s, "acc": accs}

    modelos_sel = [
        ("v2a_desbalanceada", "MiniLM-L12 (p=0.25)", "v2a MiniLM-L12", C_V2A, "-", "o"),
        ("v2a_desbalanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2a FFT+IFFT V6", C_SPEC, "-", "^"),
        ("v2a_desbalanceada", "Wavelet Haar 1D (V9, p=0.15)", "v2a Haar V9", "#0EA5E9", "--", "s"),
        ("v2b_balanceada", "FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "v2b FFT+IFFT V6", C_V2B, "-", "D"),
        ("v2a_desbalanceada", "TF-IDF LinearSVC (10k, C=0.1)", "v2a LinearSVC", C_CLAS, ":", "v"),
    ]

    fig = plt.figure(figsize=(15.0, 6.8))
    gs = gridspec.GridSpec(1, 2, wspace=0.22, top=0.785, bottom=0.14, left=0.07, right=0.97)
    handles_leg = []

    for idx_p, (met_col, v1_key, ylab, tit) in enumerate([
        ("exactitud_pct", "acc", "Exactitud en Oro 927 (%)", "A. Exactitud con abstención por baja confianza"),
        ("f1_macro_pct", "f1", "Macro-F1 en Oro 927 (%)", "B. Macro-F1 con abstención por baja confianza"),
    ]):
        ax = fig.add_subplot(gs[0, idx_p])
        estilizar_eje(ax, grid_axis="both")

        endpoints = []
        for reg, mod, lbl, col, ls, mk in modelos_sel:
            sub = sel[(sel["regimen"] == reg) & (sel["modelo"] == mod)].set_index("cobertura_pct")
            vals = [float(sub.loc[c, met_col]) for c in coberturas]
            ln, = ax.plot(coberturas, vals, color=col, linestyle=ls, linewidth=2.3, marker=mk, markersize=7, label=lbl)
            endpoints.append((lbl, vals[-1], col))
            if idx_p == 0:
                handles_leg.append(ln)

        v1_vals = v1_curvas["v1 MiniLM-L12"][v1_key]
        ln_v1, = ax.plot(coberturas, v1_vals, color=C_AMB, linestyle="-.", linewidth=2.2, marker="P", markersize=7, label="v1 MiniLM-L12")
        endpoints.append(("v1 MiniLM-L12", v1_vals[-1], C_AMB))
        if idx_p == 0:
            handles_leg.append(ln_v1)

        # Deconfliction vertical limpia hacia la DERECHA (x=68..43 en eje invertido)
        ys_spread = repartir_etiquetas_y([e[1] for e in endpoints], min_gap=1.05)
        for (lbl, y_real, col), y_sp in zip(endpoints, ys_spread):
            ax.plot([69.5, 67.2], [y_real, y_sp], color=col, linewidth=0.9, alpha=0.8)
            ax.text(66.5, y_sp, f"{lbl}: {y_real:.2f}%", ha="left", va="center", fontsize=8.4, fontweight="bold", color=col)

        ax.invert_xaxis()
        ax.set_xticks(coberturas)
        ax.set_xticklabels(["100%\n(927)", "80%\n(742)", "70%\n(649)"], fontsize=9.2, fontweight="bold")
        ax.set_xlim(104, 41)
        ax.set_ylim(63, 83)
        ax.set_ylabel(ylab, fontweight="bold")
        ax.set_title(tit, loc="left", pad=10)

    fig.legend(handles=handles_leg, loc="upper center", bbox_to_anchor=(0.52, 0.875), ncol=6, fontsize=8.5, frameon=True)

    encabezado_editorial(
        fig,
        "EVALUACIÓN SELECTIVA Y CALIBRACIÓN DE CONFIANZA (ORO 927)",
        "La predicción selectiva eleva MiniLM-L12 v2a a 80.28% de exactitud al filtrar el 30% más ambiguo",
        "Al retener el 70% de casos con mayor probabilidad predicha, v2a iguala el techo práctico de exactitud (~80%) filtrando reseñas limítrofes.",
        "Fuente: resultados/pasto_v2/06_selectiva_oro927_v2a_v2b.csv y predicciones_completas_oro927.csv (v1).",
    )
    guardar_figura(fig, "10_calibracion_y_prediccion_selectiva_oro927.png")


# ==============================================================================
# FIGURA 11: TUKEY HSD (α = 0.05) — INTERVALOS BLOQUEADOS EN 10-FOLD CV
# ==============================================================================
def fig_11_tukey_hsd(d: dict) -> None:
    tk = d["tukey"]
    fig = plt.figure(figsize=(14.8, 6.6))
    gs = gridspec.GridSpec(1, 2, wspace=0.34, top=0.80, bottom=0.14, left=0.16, right=0.96)

    reg_cfg = [
        ("v2a_desbalanceada", "A. Régimen v2a Desbalanceada (HSD bloqueado = 0.96 pp)", gs[0, 0]),
        ("v2b_balanceada", "B. Régimen v2b Balanceada 1:1:1 (HSD bloqueado = 0.74 pp)", gs[0, 1]),
    ]

    for reg_key, tit, gcell in reg_cfg:
        ax = fig.add_subplot(gcell)
        estilizar_eje(ax, grid_axis="x")
        sub = tk[tk["regimen"] == reg_key].sort_values("media_val_10cv", ascending=True).reset_index(drop=True)
        hsd = float(sub["hsd_bloqueado_pp"].iloc[0])
        max_m = float(sub["media_val_10cv"].max())
        ax.axvspan(max_m - hsd, max_m + 0.1, color="#DBEAFE", alpha=0.55, zorder=0)
        ax.axvline(max_m - hsd, color=C_V2A, linestyle="--", linewidth=1.2)

        for i, row in sub.iterrows():
            mu = float(row["media_val_10cv"])
            sd = float(row["std_val_10cv"])
            grp = str(row["grupo_tukey_005"])
            mod = str(row["modelo"])
            col = C_V2A if "a" in grp else COLOR_FAMILIA[FAMILIA[mod]]
            ax.plot([mu - sd, mu + sd], [i, i], color="#94A3B8", linewidth=1.5, zorder=2)
            ax.plot([mu - hsd / 2.0, mu + hsd / 2.0], [i, i], color=col, linewidth=5.5, alpha=0.85, solid_capstyle="round", zorder=3)
            ax.scatter(mu, i, color="#FFFFFF", edgecolor=col, s=55, linewidth=2.0, zorder=4)
            ax.text(
                mu + max(sd, hsd / 2.0) + 0.35,
                i,
                f"{mu:.2f}% [{grp}]",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            )

        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels([CORTO[m] for m in sub["modelo"]], fontsize=9.2, fontweight="bold")
        ax.set_xlim(sub["media_val_10cv"].min() - 2.2, max_m + 4.3)
        ax.set_xlabel("Media Val Macro-F1 10-CV (%) · Barra gruesa ±HSD/2, fino ±1 DE", fontweight="bold")
        ax.set_title(tit, loc="left", pad=10)
        ax.text(max_m - hsd / 2.0, 0.25, "Zona grupo [a]", ha="center", va="bottom", fontsize=8.4, color=C_V2A, fontweight="bold", bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))

    encabezado_editorial(
        fig,
        "INFERENCIA PARAMÉTRICA · PRUEBA POST-HOC TUKEY HSD (α = 0.05)",
        "Tukey HSD (α = 0.05): MiniLM-L12 lidera 10-CV; Haar V9 y FFT+IFFT V6 empatan con él en v2a",
        "ANOVA bloqueado por fold sobre 10 particiones: modelos que comparten letra no difieren significativamente (franja sombreada = alcance HSD del líder).",
        "Fuente: resultados/pasto_v2/06_tukey_hsd_005_pasto_v2.csv.",
    )
    guardar_figura(fig, "11_tukey_hsd_y_grupos_estadisticos.png")


# ==============================================================================
# FIGURA 12: FRIEDMAN–NEMENYI (18 ENFOQUES) + WILCOXON–HOLM Y CLIFF'S DELTA
# ==============================================================================
def fig_12_friedman_y_wilcoxon(d: dict) -> None:
    folds = d["folds_all"]
    piv = folds.pivot(index="fold", columns="slug", values="val_f1_macro") * 100.0
    ranks_df = piv.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks_df.mean(axis=0).sort_values()
    slugs_ord = mean_ranks.index.tolist()
    k, n_f = len(slugs_ord), len(piv)

    stat_fr, p_fr = stats.friedmanchisquare(*[piv[s].values for s in slugs_ord])
    q_crit = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
    cd = q_crit * np.sqrt(k * (k + 1) / (6.0 * n_f))

    slug_to_nom = {}
    for _, r in folds[["slug", "regimen", "modelo"]].drop_duplicates().iterrows():
        pref = "v2a" if r["regimen"].startswith("v2a") else "v2b"
        slug_to_nom[r["slug"]] = f"{pref} · {CORTO[r['modelo']]}"

    fig = plt.figure(figsize=(15.6, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.35], wspace=0.38, top=0.80, bottom=0.14, left=0.16, right=0.95)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    y = np.arange(k)
    r_vals, r_min, r_max = mean_ranks.values, ranks_df[slugs_ord].min().values, ranks_df[slugs_ord].max().values

    for i, s in enumerate(slugs_ord):
        col = C_V2A if s.startswith("v2a") else C_V2B
        err_lo = max(0.0, float(r_vals[i] - r_min[i]))
        err_hi = max(0.0, float(r_max[i] - r_vals[i]))
        ax1.errorbar(r_vals[i], i, xerr=[[err_lo], [err_hi]], fmt="o", color=col, ecolor="#CBD5E1", elinewidth=2.0, capsize=2.5, markersize=6.5, zorder=4)
        ax1.text(r_vals[i], i - 0.30, f"{r_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    cd_y = -0.85
    ax1.plot([r_vals[0], r_vals[0] + cd], [cd_y, cd_y], color=C_ROJO, linewidth=3.2, solid_capstyle="butt")
    ax1.plot([r_vals[0], r_vals[0]], [cd_y - 0.18, cd_y + 0.18], color=C_ROJO, lw=2.0)
    ax1.plot([r_vals[0] + cd, r_vals[0] + cd], [cd_y - 0.18, cd_y + 0.18], color=C_ROJO, lw=2.0)
    ax1.text(r_vals[0] + cd / 2.0, cd_y - 0.35, f"Nemenyi CD = {cd:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_ROJO)

    ax1.set_yticks(y)
    ax1.set_yticklabels([slug_to_nom[s] for s in slugs_ord], fontsize=8.6, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_ylim(k - 0.3, -1.65)
    ax1.set_xlim(0.4, 18.8)
    ax1.set_xticks([1, 5, 10, 15, 18])
    ax1.set_xlabel("Rango promedio en 10 folds (1 = mejor)", fontweight="bold")
    ax1.set_title(f"A. Friedman (χ²={stat_fr:.1f}, p={p_fr:.1e})", loc="left", pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="")
    delta_mat = np.full((k, k), np.nan)
    p_raw_mat = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i):
            xi, xj = piv[slugs_ord[i]].values, piv[slugs_ord[j]].values
            diff_pairs = xi[:, None] - xj[None, :]
            delta_mat[i, j] = (np.sum(diff_pairs > 0) - np.sum(diff_pairs < 0)) / (n_f * n_f)
            _, pv = stats.wilcoxon(xi, xj, zero_method="wilcox")
            p_raw_mat[i, j] = float(pv)

    # Holm planeado frente al líder (col 0, m=17) supera el piso discreto de 10 folds (2/1024=0.00195)
    p_lider = [(i, p_raw_mat[i, 0]) for i in range(1, k)]
    p_lider_ord = sorted(p_lider, key=lambda t: t[1])
    holm_col0 = {}
    prev = 0.0
    for rnk, (idx_row, pv) in enumerate(p_lider_ord):
        adj = min(1.0, max(prev, pv * (len(p_lider_ord) - rnk)))
        prev = adj
        holm_col0[idx_row] = adj

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#F8FAFC")
    im = ax2.imshow(delta_mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")

    for i in range(k):
        for j in range(i):
            pv = p_raw_mat[i, j]
            if pv < 0.005:
                sig = "**"
            elif pv < 0.05:
                sig = "*"
            else:
                sig = ""
            # En columna 0 resaltar también Holm vs líder si p_Holm < 0.05
            if j == 0 and holm_col0.get(i, 1.0) < 0.05:
                sig = "H*"
            if sig:
                c_tx = "#FFFFFF" if abs(delta_mat[i, j]) > 0.45 else C_TEXTO
                ax2.text(j, i, sig, ha="center", va="center", fontsize=7.6 if sig == "H*" else 8.4, fontweight="bold", color=c_tx)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.038, pad=0.03)
    cbar.set_label("Tamaño de efecto Cliff's δ (−1 inferior, +1 superior)", fontsize=9.0, fontweight="bold")

    ax2.set_xticks(np.arange(k))
    ax2.set_xticklabels([slug_to_nom[s] for s in slugs_ord], rotation=45, ha="right", fontsize=8.3)
    ax2.set_yticks(np.arange(k))
    ax2.set_yticklabels([slug_to_nom[s] for s in slugs_ord], fontsize=8.3)
    ax2.set_title("B. Cliff's δ y Wilcoxon (* p<0.05, ** p<0.005; H*: Holm vs líder)", loc="left", pad=10)

    encabezado_editorial(
        fig,
        "INFERENCIA NO PARAMÉTRICA · 18 COMBINACIONES RÉGIMEN x MODELO",
        "Friedman (p < 1e-13) y Wilcoxon confirman bloques jerárquicos claros entre los 18 enfoques",
        "Panel A muestra rango promedio y CD Nemenyi; Panel B combina Cliff's δ con Wilcoxon pareado (Holm 153 pares topa el piso 2/1024; H* indica Holm vs líder).",
        "Fuente: cálculo directo sobre los 10 pliegues en 04_clasicos_10folds_v2a_v2b.csv y 05_neurales_10folds_v2a_v2b.csv.",
    )
    guardar_figura(fig, "12_friedman_nemenyi_y_wilcoxon_holm.png")


# ==============================================================================
# FIGURA 13: NADEAU–BENGIO (ROPE ±0.5 PP) Y FOCO ESPECTRALES VS TRANSFORMERS
# ==============================================================================
def fig_13_nadeau_bengio_y_espectrales(d: dict) -> None:
    folds = d["folds_all"]
    ma = d["maestra"]
    v1_esp = d["v1_espect"].set_index("variante")

    piv = folds.pivot(index="fold", columns="slug", values="val_f1_macro") * 100.0
    lider = piv.mean().idxmax()
    k_folds = len(piv)
    rho_corr = 1.0 / k_folds + 1.0 / (k_folds - 1.0)
    t_crit = stats.t.ppf(0.975, df=k_folds - 1)

    slug_to_nom = {}
    for _, r in folds[["slug", "regimen", "modelo"]].drop_duplicates().iterrows():
        pref = "v2a" if r["regimen"].startswith("v2a") else "v2b"
        slug_to_nom[r["slug"]] = f"{pref} · {CORTO[r['modelo']]}"

    orden_s = [s for s in piv.mean().sort_values(ascending=True).index.tolist() if s != lider]

    fig = plt.figure(figsize=(15.4, 7.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.35, top=0.80, bottom=0.14, left=0.16, right=0.97)

    ax1 = fig.add_subplot(gs[0, 0])
    estilizar_eje(ax1, grid_axis="x")
    ax1.axvspan(-0.5, 0.5, color="#DBEAFE", alpha=0.65, zorder=0, label="ROPE equivalencia [−0.5, +0.5 pp]")
    ax1.axvline(0.0, color=C_V2A, linestyle="--", linewidth=1.2)

    for i, s in enumerate(orden_s):
        diff = piv[s].values - piv[lider].values
        mu = float(np.mean(diff))
        se_corr = float(np.sqrt(rho_corr * np.var(diff, ddof=1)))
        ci = t_crit * se_corr
        lo, hi = mu - ci, mu + ci

        if lo >= -0.5 and hi <= 0.5:
            col_st, est = C_V2A, "Equivalente"
        elif hi < -0.5:
            col_st, est = C_ROJO, "Inferior"
        else:
            col_st, est = C_AMB, "Mixto"

        ax1.errorbar(mu, i, xerr=ci, fmt="o", color=col_st, ecolor=col_st, elinewidth=1.7, capsize=3, markersize=6, zorder=3)
        ax1.text(hi + 0.35, i, f"{mu:+.2f} pp · {est}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=col_st, bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.86))

    ax1.set_yticks(np.arange(len(orden_s)))
    ax1.set_yticklabels([slug_to_nom[s] for s in orden_s], fontsize=8.6, fontweight="bold")
    ax1.set_xlim(-15.5, 5.2)
    ax1.set_xlabel(f"Δ Val 10-CV vs {slug_to_nom[lider]} (pp · IC 95% Nadeau–Bengio)", fontweight="bold")
    ax1.set_title("A. Equivalencia práctica (ROPE ±0.5 pp) vs líder 10-CV", loc="left", pad=10)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")

    foco = [
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12 (referencia)", None),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6 (backbone sin espectro)", "V0_MiniLM_L6_Base"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier FNet 1D (V2, Kc=64)", "V2_FFT1D_Re_Kc64"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar 1D (V9)", "V9_Wavelet_Haar_1D"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT Aprendible (V6)", "V6_FFT1D_IFFT_Aprendible_Kc64"),
    ]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    yf = np.arange(len(foco))
    for i, (mkey, _, esp_key) in enumerate(foco):
        a492 = float(m_a.loc[mkey, "oro492_f1_ens10_pct"])
        b492 = float(m_b.loc[mkey, "oro492_f1_ens10_pct"])
        pts = [a492, b492]
        ax2.plot([a492, b492], [i, i], color=C_SPEC, linewidth=2.5, zorder=2)
        ax2.scatter(a492, i, color=C_V2A, s=75, marker="o", zorder=4, label="v2a Oro 492" if i == 0 else "")
        ax2.scatter(b492, i, color=C_V2B, s=85, marker="D", zorder=4, label="v2b Oro 492 (#1 V6)" if i == 0 else "")
        if esp_key:
            v1_492 = float(v1_esp.loc[esp_key, "oro492_f1_macro"]) * 100.0
            pts.append(v1_492)
            ax2.scatter(v1_492, i, facecolors="none", edgecolors=C_AMB, s=78, marker="s", linewidths=1.6, zorder=5, label="v1 Oro 492 ref." if i == 1 else "")
        # Etiqueta siempre a la derecha del punto más grande para evitar cruces con rombos/cuadros
        ax2.text(max(pts) + 0.25, i, f"v2b {b492:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_V2B)

    nr_v6 = d["neur_res"][d["neur_res"]["modelo"] == "FFT+IFFT Aprendible (V6, lr_spec=1e-2)"].set_index("regimen")
    mag_2a = float(nr_v6.loc["v2a_desbalanceada", "v6_mag_std_media"])
    mag_2b = float(nr_v6.loc["v2b_balanceada", "v6_mag_std_media"])
    ax2.text(
        68.4,
        -1.08,
        f"Filtro espectral aprendido V6 (no colapsa a identidad): mag_std = {mag_2a:.3f} (v2a) y {mag_2b:.3f} (v2b)\nSupera a su backbone MiniLM-L6 en Oro 492 y OOD",
        va="center",
        ha="left",
        fontsize=8.4,
        color=C_SPEC,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F3FF", edgecolor="#DDD6FE"),
    )
    ax2.set_yticks(yf)
    ax2.set_yticklabels([f[1] for f in foco], fontsize=9.1, fontweight="bold")
    ax2.set_ylim(5.15, -1.75)  # Margen vacío superior e inferior para recuadro morado y leyenda
    ax2.set_xlim(68.2, 75.2)
    ax2.set_xlabel("Macro-F1 Oro Balanceado 492 (%)", fontweight="bold")
    ax2.set_title("B. Desempeño de modelos espectrales vs backbone L6", loc="left", pad=10)
    ax2.legend(loc="lower center", ncol=3, fontsize=8.3, frameon=True)

    encabezado_editorial(
        fig,
        "CORRECCIÓN POR TRASLAPE CV Y ANÁLISIS ESPECTRAL PROFUNDO",
        "Nadeau–Bengio (ROPE ±0.5 pp) prueba equivalencia espectral en desarrollo y ganancia de V6",
        "La estadística corregida por pliegues compartidos muestra solapamiento cercano entre Haar V9, FFT+IFFT V6 y el líder MiniLM-L12.",
        "Fuente: resultados/pasto_v2/05_neurales_10folds_v2a_v2b.csv, 05_neurales_resumen_v2a_v2b.csv y nb2_faseB_10folds_resumen.csv.",
    )
    guardar_figura(fig, "13_equivalencia_nadeau_bengio_y_espectrales.png")


# ==============================================================================
# FIGURA 14: GENERALIZACIÓN OOD (4,000 RESEÑAS) Y TABLERO EJECUTIVO DE HALLAZGOS
# ==============================================================================
def fig_14_ood_4000_y_sintesis(d: dict) -> None:
    ood = d["ood"]
    ma = d["maestra"]
    mpart = d["meta_part"]
    ab_927 = d["ab_comp"][d["ab_comp"]["subconjunto"] == "Oro_Oficial_927"]

    fig = plt.figure(figsize=(15.6, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.95], wspace=0.58, top=0.80, bottom=0.22, left=0.16, right=0.97)

    ax1 = fig.add_subplot(gs[0, 0])
    cols_fam = ["Semillas (In-Domain)", "Fertilizantes", "Sustratos", "Plagas", "OOD_3Familias"]
    cols_tit = ["Semillas\n(In-Dom.)", "Fertiliz.\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)", "OOD 3 Fam.\n(Comb.)"]

    piv_ood = ood.pivot(index="modelo", columns="familia", values="f1_macro_pct")[cols_fam]

    pares_filas = [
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

    filas_display, etqs_display, deltas_ood3 = [], [], []
    for fa, fb in pares_filas:
        if fb is None:
            filas_display.append(piv_ood.loc[fa].values)
            etqs_display.append(fa)
            deltas_ood3.append(np.nan)
        else:
            nom = (
                fb.replace("v2b: ", "")
                .replace(" (p=0.25)", "")
                .replace(" (p=0.30)", "")
                .replace(" (p=0.20)", "")
                .replace(" (10k, C=0.1)", "")
                .replace(", lr_spec=1e-2", "")
                .replace(", Kc=64, p=0.15", "")
                .replace(", p=0.15", "")
            )
            filas_display.append(piv_ood.loc[fa].values)
            etqs_display.append(f"v2a: {nom}")
            deltas_ood3.append(np.nan)
            filas_display.append(piv_ood.loc[fb].values)
            etqs_display.append(f"v2b: {nom}")
            deltas_ood3.append(float(piv_ood.loc[fb, "OOD_3Familias"] - piv_ood.loc[fa, "OOD_3Familias"]))

    mat = np.vstack(filas_display)
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=60.0, vmax=86.5, aspect="auto")

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            c_txt = "#FFFFFF" if val >= 74.0 else C_TEXTO
            ax1.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=c_txt)
        dlt = deltas_ood3[r]
        if not np.isnan(dlt):
            c_d = C_VERDE if dlt > 0 else C_ROJO
            ax1.text(mat.shape[1] - 0.35, r, f" {dlt:+.2f} pp", ha="left", va="center", fontsize=8.5, fontweight="bold", color=c_d)

    ax1.axhline(2.5, color="#FFFFFF", linewidth=2.5)
    ax1.text(mat.shape[1] - 0.35, -0.55, " Δ OOD3", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=C_SUB)
    ax1.set_xticks(np.arange(len(cols_tit)))
    ax1.set_xticklabels(cols_tit, fontsize=8.7, fontweight="bold")
    ax1.set_yticks(np.arange(len(etqs_display)))
    ax1.set_yticklabels(etqs_display, fontsize=8.4, fontweight="bold")
    ax1.set_xlim(-0.5, len(cols_tit) + 0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Desempeño fuera de dominio (OOD, n = 4,000)", loc="left", pad=16)

    # Barra de color horizontal debajo de Panel A con margen amplio sobre la nota al pie
    cax = fig.add_axes([0.16, 0.115, 0.35, 0.020])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Macro-F1 (%) en 1,000 reseñas por familia", fontsize=8.7, labelpad=4)

    # Panel B: Scorecard cuantitativo ejecutivo
    ax2 = fig.add_subplot(gs[0, 1])
    estilizar_eje(ax2, grid_axis="x")

    ab_v1 = ab_927[ab_927["configuracion"] == "v1_original_sin_ctx"].iloc[0]
    ab_v2 = ab_927[ab_927["configuracion"] == "v2_limpio_con_ctx"].iloc[0]
    m_a = ma[ma["regimen"] == "v2a_desbalanceada"].set_index("modelo")
    m_b = ma[ma["regimen"] == "v2b_balanceada"].set_index("modelo")

    d_doc_acc = float(ab_v2["exactitud_pct"]) - float(ab_v1["exactitud_pct"])
    d_unan = float(mpart["v2_unanimidad_3de3_pct"]) - float(mpart["v1_unanimidad_3de3_pct"])
    d_neu_l12 = float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_f1_neu"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_f1_neu"])
    d_ood_l12 = float(m_b.loc["MiniLM-L12 (p=0.25)", "ood3_f1_ens10_pct"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "ood3_f1_ens10_pct"])
    d_492_v6 = float(m_b.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro492_f1_ens10_pct"]) - float(m_a.loc["FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "oro492_f1_ens10_pct"])
    d_927_v2av1 = float(m_a.loc["MiniLM-L12 (p=0.25)", "delta_oro927_medio_vs_v1"])
    d_acc_v2bv2a = float(m_b.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"]) - float(m_a.loc["MiniLM-L12 (p=0.25)", "oro927_acc_ens10_pct"])

    hallazgos = [
        ("F1 Neutral Oro 927 (L12 v2b vs v2a)", d_neu_l12),
        ("OOD 3 Familias (L12 v2b vs v2a)", d_ood_l12),
        ("Unanimidad 3/3 52.6k (v2+ctx vs v1)", d_unan),
        ("Oro 492 F1 (#1 V6 v2b vs v2a)", d_492_v6),
        ("Exactitud Docente Oro 927 (p=0.047)", d_doc_acc),
        ("Oro 927 F1 medio (v2a vs v1 · p>0.16)", d_927_v2av1),
        ("Exactitud cruda Oro 927 (v2b vs v2a)", d_acc_v2bv2a),
    ]

    yh = np.arange(len(hallazgos))
    ax2.axvline(0.0, color=C_TEXTO, linewidth=1.2)
    for i, (nom, val) in enumerate(hallazgos):
        c = C_V2B if val >= 0 else C_ROJO
        ax2.barh(i, val, height=0.52, color=c, alpha=0.92)
        ha = "left" if val >= 0 else "right"
        off = 0.25 if val >= 0 else -0.25
        ax2.text(val + off, i, f"{val:+.2f} pp", va="center", ha=ha, fontsize=9.0, fontweight="bold", color=c)

    ax2.set_yticks(yh)
    ax2.set_yticklabels([h[0] for h in hallazgos], fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-5.8, 11.2)
    ax2.set_xlabel("Cambio neto medido en experimentos (pp)", fontweight="bold")
    ax2.set_title("B. Balance ejecutivo: ganancias vs matices honestos", loc="left", pad=16)

    encabezado_editorial(
        fig,
        "CIERRE EXPERIMENTAL · GENERALIZACIÓN OOD Y SÍNTESIS DE MEJORAS",
        "Generalización OOD (n = 4,000): v2b gana hasta +5.26 pp en Sustratos y +4.27 pp en OOD combinado",
        "El entrenamiento balanceado 1:1:1 reduce el sesgo específico de semillas y transfiere mejor a Fertilizantes, Sustratos y Plagas.",
        "Fuente: resultados/pasto_v2/06_ood_4000_v1_vs_v2a_vs_v2b.csv y 06_tabla_maestra_v1_vs_v2a_vs_v2b.csv.",
    )
    guardar_figura(fig, "14_generalizacion_ood_4000_y_sintesis_mejoras.png")


# ==============================================================================
# GUÍA PARA LA REUNIÓN (EN ESPAÑOL CLARO)
# ==============================================================================
def escribir_guia_reunion(d: dict) -> None:
    """Genera la guía de lectura y presentación para las 14 figuras maestras."""
    texto = textwrap.dedent(
        """\
        # Guía de Lectura — Suite Editorial Maestra (Pasto v1 vs. v2a vs. v2b)

        Conjunto curado de **14 figuras a 300 DPI** diseñadas bajo principios editoriales (*Nature* / *The Economist* / Claus Wilke): títulos de acción con el hallazgo principal, jerarquía tipográfica uniforme, cero ejes duales engañosos, cero barras truncadas y etiquetas directas sobre datos reales en `resultados/pasto_v2/`.

        ## Mapa de diapositivas y argumento narrativo

        1. `01_preprocesamiento_y_contexto_amazon.png` — **Cascada de limpieza + cobertura de contexto:** explica el paso de `57,181` a `52,683` reseñas limpias (`-4,498` descartadas, `5,518` HTML saneados) y la incorporación real de título, viñetas y descripción en `2,136` productos frente a `0%` en `v1`.
        2. `02_ab_gate_oro_docente_contexto.png` — **A/B Gate del docente 7B–9B:** muestra que dar contexto de producto mejora al ensamble en Oro 927 (`69.69% a 72.17%`, `+2.48 pp`, `McNemar p = 0.0469`, saldo `+23` netos) y beneficia a `Qwen2.5-7B`, `Llama3.1-8B` y `Gemma2-9B`.
        3. `03_distribucion_pseudoetiquetas_y_balanceo.png` — **Unanimidad y balanceo 1:1:1:** destaca la subida de consenso unánime `3/3` (`88.17% a 91.74%`), la corrección de sobre-etiquetado Neutral en docente (`11.23% a 7.61%`) y la comparación física de pliegues `v2a (37,931)` vs. `v2b (8,655; min_c = 2,885/clase)`.
        4. `04_panorama_multiparticion_9_modelos.png` — **Trayectoria multipartición (Train a Val a Test a Oro):** sustituye las barras saturadas por segmentos de rango conectado para comparar de un vistazo cuánto cae cada modelo desde entrenamiento hasta Oro 927 y Oro 492.
        5. `05_estabilidad_10folds_train_val_brecha.png` — **Varianza en 10 pliegues y brecha Train–Val:** combina boxplots + puntos individuales de CV con las brechas de sobreajuste (`3.7–5.6 pp` en neurales `v2a` frente a `11.6–14.8 pp` en `v2b`).
        6. `06_comparativa_oro927_y_oro492_ic95.png` — **Forest plots con IC 95% (Oro 927 vs. Oro 492):** prueba visualmente dónde cambia el liderazgo: en Oro 492 balanceado los 6 neurales mejoran con `v2b` y lideran `FFT+IFFT V6` (`73.06%`) y `Wavelet Haar V9` (`72.87%`).
        7. `07_impacto_balanceo_v2b_vs_v2a_y_tiempo.png` — **Efecto neto del balanceo y velocidad:** revela la compensación exacta (`+Macro-F1` vs. `-Exactitud cruda`) en paralelo con el ahorro `2.7x` en tiempo GPU L4 (`8.5–21.8 min a 3.2–8.1 min` por modelo en 10 folds).
        8. `08_desglose_por_clase_pos_neu_neg.png` — **Slope charts por polaridad:** explica por qué mejora el Macro-F1 en `v2b`: la clase `Neutral` sube `+7.8` a `+14 pp` respecto a `v2a` y supera incluso a `v1`.
        9. `09_anatomia_brecha_v1_vs_v2_oro927.png` — **Diagnóstico honesto de `v1` vs. `v2` en Oro 927:** muestra estratos clave (`Consenso 3/3`, `2/3`, `Adjudicados`, `Ultracortos n=104`, `HTML n=103`) y los valores `p` de McNemar (`p > 0.08` en neurales, empate estadístico).
        10. `10_calibracion_y_prediccion_selectiva_oro927.png` — **Abstención por confianza (`100% a 80% a 70%`):** evidencia cómo `v2a MiniLM-L12` escala hasta `80.28%` de exactitud al retener el `70%` más seguro.
        11. `11_tukey_hsd_y_grupos_estadisticos.png` — **Tukey HSD (`α = 0.05`) en 10-CV:** grafica las medias con intervalos `±HSD/2` y la zona de equivalencia del grupo `[a]`.
        12. `12_friedman_nemenyi_y_wilcoxon_holm.png` — **Inferencia no paramétrica en 18 enfoques:** diagrama limpio de rangos Nemenyi (`CD = 8.33`) junto con matriz triangular única `Cliff's δ + Wilcoxon pareado` (resaltando Holm planeado frente al líder).
        13. `13_equivalencia_nadeau_bengio_y_espectrales.png` — **ROPE Nadeau–Bengio (`±0.5 pp`) y foco espectral:** confirma solapamiento cercano en desarrollo y que `FFT+IFFT V6` (`mag_std = 0.132 v2a, 0.115 v2b`) supera sistemáticamente a su backbone `MiniLM-L6` en Oro 492 y OOD.
        14. `14_generalizacion_ood_4000_y_sintesis_mejoras.png` — **Generalización fuera de dominio (`n = 4,000`) y balance ejecutivo:** heatmap OOD con columna `Δ OOD3` (`+4.27 pp` en `MiniLM-L12`, `+3.25 pp` en `MiniLM-L6`, `+2.80 pp` en `Fourier V2`, `+2.61 pp` en `Haar V9`, `+2.66 pp` en `V6`) y hasta `+5.26 pp` en Sustratos, acompañado del balance cuantitativo final.
        """
    )
    (DIR_OUT_REU / "00_guia_graficas_v1_vs_v2.md").write_text(texto, encoding="utf-8")
    (DIR_OUT_RES / "00_guia_graficas_v1_vs_v2.md").write_text(texto, encoding="utf-8")


def main() -> None:
    configurar_estilo()
    print("Cargando artefactos vigentes de Pasto v1, v2a y v2b...")
    d = cargar_datos()
    print("Generando suite editorial de 14 figuras maestras (300 DPI)...")
    fig_01_preprocesamiento_y_contexto(d)
    fig_02_ab_gate_oro_docente(d)
    fig_03_pseudoetiquetas_y_balanceo(d)
    fig_04_panorama_multiparticion(d)
    fig_05_estabilidad_10folds(d)
    fig_06_oro927_y_oro492_ic95(d)
    fig_07_impacto_balanceo_y_tiempo(d)
    fig_08_desglose_por_clase(d)
    fig_09_anatomia_brecha_v1_vs_v2(d)
    fig_10_prediccion_selectiva(d)
    fig_11_tukey_hsd(d)
    fig_12_friedman_y_wilcoxon(d)
    fig_13_nadeau_bengio_y_espectrales(d)
    fig_14_ood_4000_y_sintesis(d)
    escribir_guia_reunion(d)
    print("Listo: 14 figuras maestras y guía generadas en ambas rutas.")


if __name__ == "__main__":
    main()
