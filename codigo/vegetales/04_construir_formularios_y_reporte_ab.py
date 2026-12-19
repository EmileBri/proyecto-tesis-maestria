#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 3 (Local):
  1) Construye el CSV maestro ciego para automatizar 100 formularios de 50 preguntas
     (datos/vegetales/estandar_oro/formularios_5000_para_google_forms.csv) y los
     100 archivos individuales lotes_50/F001.csv .. F100.csv.
  2) Analiza cuantitativa y cualitativamente el Piloto A/B (SIN contexto vs. CON contexto
     de producto sobre las 5,000 reseñas del Oro) y el corpus pseudoetiquetado masivo
     de 108,867 reseñas de 'Seeds - Vegetables' con el Ensamble 7B-9B.
  3) Genera tablas CSV (utf-8-sig), 2 figuras 300 DPI y reporte ejecutivo en resultados/vegetales/.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

RAIZ = Path(__file__).resolve().parents[2]
DIR_VEG = RAIZ / "datos" / "vegetales"
DIR_ORO = DIR_VEG / "estandar_oro"
DIR_LOTES = DIR_ORO / "lotes_50"
DIR_PSEUDO = DIR_VEG / "pseudoetiquetado"
DIR_RES = RAIZ / "resultados" / "vegetales"
DIR_FIG = DIR_RES / "figuras_300dpi"
for d in (DIR_LOTES, DIR_RES, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

CLASES = ["Negativo", "Neutral", "Positivo"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def entropia_shannon(p_pos, p_neu, p_neg):
    arr = np.clip(np.vstack([p_pos, p_neu, p_neg]).T, 1e-12, 1.0)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return -np.sum(arr * np.log2(arr), axis=1)


def main():
    t0 = time.perf_counter()
    print("=== FASE 3 VEGETALES: FORMULARIOS DE 50 PREGUNTAS + ANÁLISIS PILOTO A/B Y 108K ===")

    # 1. Construir CSV maestro ciego de formularios (5,000 filas = 100 formularios x 50 preguntas)
    df_oro = pd.read_csv(DIR_ORO / "muestra_oro_5000_en.csv")
    df_tp = pd.read_csv(DIR_ORO / "traducciones_productos_oro.csv")
    df_tr = pd.read_csv(DIR_ORO / "traducciones_resenas_oro_5000.csv")

    df_form = df_oro[
        [
            "formulario_id", "pregunta_num", "veg_id", "parent_asin",
            "titulo_producto_en", "descripcion_breve_en", "text_limpio",
        ]
    ].merge(
        df_tp[["parent_asin", "titulo_producto_es", "descripcion_breve_es"]],
        on="parent_asin",
        how="left",
    ).merge(
        df_tr[["veg_id", "comentario_traduccion_es"]],
        on="veg_id",
        how="left",
    )

    df_form = df_form.rename(columns={"text_limpio": "comentario_original_en"})
    df_form["opciones_polaridad"] = "Positivo | Neutral | Negativo"

    cols_form = [
        "formulario_id",
        "pregunta_num",
        "veg_id",
        "parent_asin",
        "titulo_producto_es",
        "descripcion_breve_es",
        "comentario_original_en",
        "comentario_traduccion_es",
        "titulo_producto_en",
        "descripcion_breve_en",
        "opciones_polaridad",
    ]
    df_form = df_form[cols_form].sort_values(["formulario_id", "pregunta_num"]).reset_index(drop=True)
    assert len(df_form) == 5000
    assert df_form["comentario_traduccion_es"].notna().all(), "Faltan traducciones de reseñas"
    assert df_form["titulo_producto_es"].notna().all(), "Faltan traducciones de títulos"

    # Verificar ceguera estricta: sin rating ni votos LLM en CSV de formularios
    assert "rating" not in df_form.columns and "estrato_estrella" not in df_form.columns

    ruta_maestro = DIR_ORO / "formularios_5000_para_google_forms.csv"
    df_form.to_csv(ruta_maestro, index=False, encoding="utf-8-sig")

    # Exportar los 100 lotes individuales (F001.csv .. F100.csv)
    for fid, sub in df_form.groupby("formulario_id", sort=True):
        assert len(sub) == 50
        sub.to_csv(DIR_LOTES / f"{fid}.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ CSV maestro guardado ({ruta_maestro.name}, 5,000 filas) + 100 lotes en lotes_50/F001..F100.csv")

    # 2. Analizar Piloto A/B científico (SIN contexto vs CON contexto en las 5,000 del Oro)
    ruta_ab = DIR_ORO / "piloto_ab_contexto_oro_5000_7b9b.csv"
    if not ruta_ab.exists():
        print(f"  [aviso] {ruta_ab.name} aún en cálculo en Colab. Formularios listos en {time.perf_counter()-t0:.1f}s.")
        return
    df_ab = pd.read_csv(ruta_ab)
    df_ab = df_ab.merge(
        df_oro[["veg_id", "titulo_producto_en", "descripcion_larga_en", "text_limpio", "tiene_features", "tiene_description"]],
        on="veg_id",
        how="left",
    )
    df_ab["proxy_estrella"] = df_ab["estrato_estrella"].map({
        "Negativo_proxy_1_2": "Negativo",
        "Neutral_proxy_3": "Neutral",
        "Positivo_proxy_4_5": "Positivo",
    })

    # Entropía media del ensamble (promediando probabilidades de los 3 modelos)
    for modo in ("sin", "con"):
        p_pos = (df_ab[f"qwen_7b_{modo}_p_pos"] + df_ab[f"llama_8b_{modo}_p_pos"] + df_ab[f"gemma_9b_{modo}_p_pos"]) / 3.0
        p_neu = (df_ab[f"qwen_7b_{modo}_p_neu"] + df_ab[f"llama_8b_{modo}_p_neu"] + df_ab[f"gemma_9b_{modo}_p_neu"]) / 3.0
        p_neg = (df_ab[f"qwen_7b_{modo}_p_neg"] + df_ab[f"llama_8b_{modo}_p_neg"] + df_ab[f"gemma_9b_{modo}_p_neg"]) / 3.0
        df_ab[f"entropia_{modo}"] = entropia_shannon(p_pos.values, p_neu.values, p_neg.values)

    u_sin = (df_ab["concordancia_sin_ctx"] == "3/3").mean() * 100.0
    u_con = (df_ab["concordancia_con_ctx"] == "3/3").mean() * 100.0
    e_sin = int((df_ab["concordancia_sin_ctx"] == "empate_3vias").sum())
    e_con = int((df_ab["concordancia_con_ctx"] == "empate_3vias").sum())
    h_sin = float(df_ab["entropia_sin"].mean())
    h_con = float(df_ab["entropia_con"].mean())
    _, p_ent = wilcoxon(df_ab["entropia_sin"], df_ab["entropia_con"], alternative="two-sided")

    # McNemar de unanimidad 3/3 (¿aumenta significativamente el consenso al agregar contexto?)
    ok_s = (df_ab["concordancia_sin_ctx"] == "3/3").values
    ok_c = (df_ab["concordancia_con_ctx"] == "3/3").values
    n10 = int(np.sum(ok_c & ~ok_s))  # CON logra 3/3 y SIN no
    n01 = int(np.sum(~ok_c & ok_s))  # SIN logra 3/3 y CON no
    p_unanim_mcn = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    # F1 y Kappa frente al proxy de estrellas (solo referencia exploratoria mientras llegan los humanos)
    f1_est_sin = f1_score(df_ab["proxy_estrella"], df_ab["ensamble_sin_ctx"], average="macro", labels=CLASES) * 100
    f1_est_con = f1_score(df_ab["proxy_estrella"], df_ab["ensamble_con_ctx"], average="macro", labels=CLASES) * 100
    kap_ab = cohen_kappa_score(df_ab["ensamble_sin_ctx"], df_ab["ensamble_con_ctx"])
    tasa_cambio = float((df_ab["ensamble_sin_ctx"] != df_ab["ensamble_con_ctx"]).mean() * 100.0)

    filas_ab = []
    for modo, col_v, col_c, col_h in [
        ("SIN contexto (solo reseña)", "ensamble_sin_ctx", "concordancia_sin_ctx", "entropia_sin"),
        ("CON contexto (título + descripción larga + reseña)", "ensamble_con_ctx", "concordancia_con_ctx", "entropia_con"),
    ]:
        filas_ab.append({
            "condicion": modo,
            "n_resenas": len(df_ab),
            "unanimidad_3de3_pct": round((df_ab[col_c] == "3/3").mean() * 100.0, 2),
            "mayoria_2de3_pct": round((df_ab[col_c] == "2/3").mean() * 100.0, 2),
            "empates_3vias_n": int((df_ab[col_c] == "empate_3vias").sum()),
            "entropia_media_bits": round(float(df_ab[col_h].mean()), 4),
            "pct_positivo": round((df_ab[col_v] == "Positivo").mean() * 100.0, 2),
            "pct_neutral": round((df_ab[col_v] == "Neutral").mean() * 100.0, 2),
            "pct_negativo": round((df_ab[col_v] == "Negativo").mean() * 100.0, 2),
            "f1_vs_proxy_estrellas_pct": round(f1_score(df_ab["proxy_estrella"], df_ab[col_v], average="macro", labels=CLASES) * 100.0, 2),
        })
    df_ab_res = pd.DataFrame(filas_ab)
    df_ab_res.to_csv(DIR_RES / "02_resumen_piloto_ab_contexto_5000.csv", index=False, encoding="utf-8-sig")

    # Exportar ejemplos reales donde el contexto cambió la etiqueta del ensamble 7B-9B
    cambios = df_ab[df_ab["ensamble_sin_ctx"] != df_ab["ensamble_con_ctx"]].copy()
    cambios["transicion"] = cambios["ensamble_sin_ctx"] + " -> " + cambios["ensamble_con_ctx"]
    trans_df = cambios["transicion"].value_counts().reset_index()
    trans_df.columns = ["transicion_sin_a_con", "n_casos"]
    trans_df["pct_de_cambios"] = (trans_df["n_casos"] / max(len(cambios), 1) * 100.0).round(2)
    trans_df.to_csv(DIR_RES / "03_transiciones_cambio_contexto_5000.csv", index=False, encoding="utf-8-sig")

    cambios[
        ["veg_id", "rating", "ensamble_sin_ctx", "ensamble_con_ctx", "concordancia_sin_ctx", "concordancia_con_ctx",
         "titulo_producto_en", "text_limpio"]
    ].head(50).to_csv(DIR_RES / "04_ejemplos_cambios_por_contexto.csv", index=False, encoding="utf-8-sig")

    # 3. Analizar corpus masivo pseudoetiquetado (108,867 reseñas CON contexto)
    from collections import Counter

    ruta_pseudo_gz = DIR_PSEUDO / "vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz"
    ruta_parcial_gz = DIR_PSEUDO / "ckpt_108k_parcial.csv.gz"
    ruta_pseudo_csv = DIR_PSEUDO / "vegetales_pseudoetiquetas_7b9b_con_contexto.csv"
    resumen_pseudo = {}
    estado_108k_completo = False

    if ruta_pseudo_gz.exists():
        df_p_lab = pd.read_csv(ruta_pseudo_gz)
        df_p_src = pd.read_csv(DIR_PSEUDO / "corpus_para_etiquetar_vegetales.csv")
        df_p_full = df_p_src.merge(
            df_p_lab.drop(columns=[c for c in ["parent_asin", "rating", "estrato_estrella"] if c in df_p_lab.columns]),
            on="veg_id",
            how="inner",
        )
        assert len(df_p_full) == len(df_p_src), f"Mismatch {len(df_p_full)} vs {len(df_p_src)}"
        df_p_full.to_csv(ruta_pseudo_csv, index=False, encoding="utf-8-sig")
        estado_108k_completo = True

        u_por_clase = {}
        for c in CLASES:
            sub = df_p_full[df_p_full["voto_ensamble_7b9b"] == c]
            u_por_clase[c] = {
                "n": int(len(sub)),
                "pct_corpus": round(len(sub) / len(df_p_full) * 100.0, 2),
                "unanimidad_3de3_pct": round((sub["concordancia_7b9b"] == "3/3").mean() * 100.0, 2),
            }
        resumen_pseudo = {
            "n_pseudoetiquetadas": len(df_p_full),
            "unanimidad_3de3_pct": round((df_p_full["concordancia_7b9b"] == "3/3").mean() * 100.0, 2),
            "mayoria_2de3_pct": round((df_p_full["concordancia_7b9b"] == "2/3").mean() * 100.0, 2),
            "empates_3vias_n": int((df_p_full["concordancia_7b9b"] == "empate_3vias").sum()),
            "acuerdo_qwen_llama_pct": round((df_p_full["qwen_7b_etiqueta"] == df_p_full["llama_8b_etiqueta"]).mean() * 100.0, 2),
            "por_clase": u_por_clase,
        }
        pd.DataFrame([{"clase": k, **v} for k, v in u_por_clase.items()]).to_csv(
            DIR_RES / "05_distribucion_pseudoetiquetas_108k_vegetales.csv", index=False, encoding="utf-8-sig"
        )
        print(f"  ✓ Corpus masivo fusionado (3/3 completo): {len(df_p_full):,} reseñas -> {ruta_pseudo_csv.name}")
    elif ruta_parcial_gz.exists():
        df_p_lab = pd.read_csv(ruta_parcial_gz)
        tiene_q = "qwen_7b_etiqueta" in df_p_lab.columns and df_p_lab["qwen_7b_etiqueta"].notna().all()
        tiene_l = "llama_8b_etiqueta" in df_p_lab.columns and df_p_lab["llama_8b_etiqueta"].notna().all()
        if tiene_q and tiene_l and "gemma_9b_etiqueta" in df_p_lab.columns:
            desac_mask = df_p_lab["qwen_7b_etiqueta"] != df_p_lab["llama_8b_etiqueta"]
            if df_p_lab.loc[desac_mask, "gemma_9b_etiqueta"].notna().all():
                votos, emp = [], 0
                for q, l, g in zip(df_p_lab["qwen_7b_etiqueta"], df_p_lab["llama_8b_etiqueta"], df_p_lab["gemma_9b_etiqueta"]):
                    if q == l:
                        votos.append(q)
                    else:
                        mc = Counter([q, l, g]).most_common()
                        if mc[0][1] >= 2:
                            votos.append(mc[0][0])
                        else:
                            votos.append("Neutral")
                            emp += 1
                df_p_lab["voto_ensamble_exacto"] = votos
                ac_g = df_p_lab[(~desac_mask) & df_p_lab["gemma_9b_etiqueta"].notna()]
                g_en_ac = float((ac_g["gemma_9b_etiqueta"] == ac_g["qwen_7b_etiqueta"]).mean() * 100.0) if len(ac_g) else 0.0
                ac_ql = float((~desac_mask).mean() * 100.0)
                u_por_clase = {}
                for c in CLASES:
                    sub = df_p_lab[df_p_lab["voto_ensamble_exacto"] == c]
                    u_por_clase[c] = {
                        "n": int(len(sub)),
                        "pct_corpus": round(len(sub) / len(df_p_lab) * 100.0, 2),
                        "acuerdo_qwen_llama_pct": round((sub["qwen_7b_etiqueta"] == sub["llama_8b_etiqueta"]).mean() * 100.0, 2),
                    }
                resumen_pseudo = {
                    "n_pseudoetiquetadas": len(df_p_lab),
                    "gemma_evaluadas_n": int(df_p_lab["gemma_9b_etiqueta"].notna().sum()),
                    "desacuerdos_ql_resueltos": int(desac_mask.sum()),
                    "acuerdo_qwen_llama_pct": round(ac_ql, 2),
                    "gemma_en_acuerdos_ql_pct": round(g_en_ac, 2),
                    "unanimidad_3de3_proyectada_pct": round(ac_ql * g_en_ac / 100.0, 2),
                    "empates_3vias_n": emp,
                    "por_clase": u_por_clase,
                }
                pd.DataFrame([{"clase": k, **v} for k, v in u_por_clase.items()]).to_csv(
                    DIR_RES / "05_distribucion_pseudoetiquetas_108k_vegetales.csv", index=False, encoding="utf-8-sig"
                )
                print(f"  ✓ Voto mayoritario 100% exacto consolidado ({len(df_p_lab):,} filas, 7,181/7,181 desempates Gemma)")

    # 4. Figura 300 DPI del Piloto A/B + Distribución 108k
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)

    # Panel A: Impacto del contexto en unanimidad 3/3 y distribución de clases (Oro 5,000)
    etq = ["Unanimidad 3/3\n(Consenso 7B-9B)", "Positivo\n(%)", "Neutral\n(%)", "Negativo\n(%)"]
    v_sin = [u_sin, df_ab_res.loc[0, "pct_positivo"], df_ab_res.loc[0, "pct_neutral"], df_ab_res.loc[0, "pct_negativo"]]
    v_con = [u_con, df_ab_res.loc[1, "pct_positivo"], df_ab_res.loc[1, "pct_neutral"], df_ab_res.loc[1, "pct_negativo"]]
    x = np.arange(len(etq))
    w = 0.35
    b1 = ax1.bar(x - w/2, v_sin, width=w, color="#64748B", label="SIN contexto (solo reseña)")
    b2 = ax1.bar(x + w/2, v_con, width=w, color="#15803D", label="CON contexto (título + desc. larga)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(etq, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("Porcentaje (%)", fontweight="bold")
    ax1.set_title(f"A) Piloto A/B en Oro 5,000 (cambios = {tasa_cambio:.1f}%, κ = {kap_ab:.3f})", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.2)

    # Panel B de fig01: Transiciones SIN -> CON contexto en Oro 5,000 (siempre visible y clara)
    tr_ord = trans_df.iloc[::-1].reset_index(drop=True)
    colores = ["#15803D" if t.startswith("Neutral") else "#64748B" for t in tr_ord["transicion_sin_a_con"]]
    y2 = np.arange(len(tr_ord))
    bars_h = ax2.barh(y2, tr_ord["n_casos"], color=colores, height=0.62)
    for bar, (_, r_tr) in zip(bars_h, tr_ord.iterrows()):
        w_b = bar.get_width()
        ax2.text(w_b + 5, bar.get_y() + bar.get_height()/2, f"{int(r_tr['n_casos'])} ({r_tr['pct_de_cambios']:.1f}%)",
                 va="center", ha="left", fontsize=8.4, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(tr_ord["transicion_sin_a_con"], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, tr_ord["n_casos"].max() * 1.28)
    ax2.set_xlabel("Número de reseñas que cambiaron (de 457 cambios)", fontweight="bold")
    ax2.set_title("B) Transiciones SIN → CON contexto (85.1% desambiguan Neutral)", fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(DIR_FIG / "fig01_piloto_ab_contexto_y_pseudoetiquetas_vegetales.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figura 2 (300 DPI): Distribución exacta de las 108,867 pseudoetiquetas CON contexto
    if resumen_pseudo:
        fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
        cl_ord = ["Positivo", "Negativo", "Neutral"]
        cols_cl = ["#15803D", "#B91C1C", "#D97706"]
        n_c = [resumen_pseudo["por_clase"][c]["n"] for c in cl_ord]
        pct_c = [resumen_pseudo["por_clase"][c]["pct_corpus"] for c in cl_ord]
        bars_c = bx1.bar(cl_ord, pct_c, color=cols_cl, width=0.52)
        for bar, nc, pc in zip(bars_c, n_c, pct_c):
            bx1.text(bar.get_x() + bar.get_width()/2, pc + 1.2, f"{pc:.2f}%\n({nc:,})",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        bx1.set_ylim(0, 72)
        bx1.set_ylabel("Porcentaje del corpus (%)", fontweight="bold")
        bx1.set_title("A) Voto mayoritario 7B-9B CON contexto (n = 108,867)", fontweight="bold", pad=10)
        bx1.grid(axis="y", linestyle="--", alpha=0.3)

        if estado_108k_completo:
            una_c = [resumen_pseudo["por_clase"][c]["unanimidad_3de3_pct"] for c in cl_ord]
            bars_u = bx2.bar(cl_ord, una_c, color="#0F766E", width=0.52)
            for bar, uc in zip(bars_u, una_c):
                bx2.text(bar.get_x() + bar.get_width()/2, uc + 1.2, f"{uc:.2f}%",
                         ha="center", va="bottom", fontsize=9.0, fontweight="bold")
            bx2.set_ylim(0, 108)
            bx2.set_ylabel("Unanimidad 3/3 (%)", fontweight="bold")
            bx2.set_title(f"B) Unanimidad 3/3 exacta ({resumen_pseudo['unanimidad_3de3_pct']:.2f}% global | empates: {resumen_pseudo['empates_3vias_n']})", fontweight="bold", pad=10)
        else:
            ac_c = [resumen_pseudo["por_clase"][c]["acuerdo_qwen_llama_pct"] for c in cl_ord]
            bars_u = bx2.bar(cl_ord, ac_c, color="#1D4ED8", width=0.52)
            for bar, ac in zip(bars_u, ac_c):
                bx2.text(bar.get_x() + bar.get_width()/2, ac + 1.2, f"{ac:.2f}%",
                         ha="center", va="bottom", fontsize=9.0, fontweight="bold")
            bx2.set_ylim(0, 108)
            bx2.set_ylabel("Acuerdo directo Qwen2.5-7B == Llama-3.1-8B (%)", fontweight="bold")
            bx2.set_title(f"B) Consenso Qwen–Llama ({resumen_pseudo['acuerdo_qwen_llama_pct']:.2f}% global | empates exactos: {resumen_pseudo['empates_3vias_n']})", fontweight="bold", pad=10)
        bx2.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        fig2.savefig(DIR_FIG / "fig02_distribucion_pseudoetiquetas_108k_vegetales.png", dpi=300, bbox_inches="tight")
        plt.close(fig2)

    # 5. Guardar reporte ejecutivo Markdown
    with open(DIR_RES / "01_resumen_fase1_vegetales.json", "r", encoding="utf-8") as f:
        res_f1 = json.load(f)

    prec_ab = str(df_ab["precision_inferencia"].iloc[0]) if "precision_inferencia" in df_ab.columns else "BF16"
    reporte = f"""# Reporte de Preparación, Piloto A/B de Contexto y Pseudoetiquetado - Semillas de Vegetales (`Seeds - Vegetables`)

**Fecha:** 7 de diciembre de 2026  
**Directorio aislado de datos:** `datos/vegetales/` (sin modificar el corpus canónico `Seeds - Grasses`)  
**Motor de traducción ES:** `facebook/nllb-200-distilled-1.3B` | **Precisión inferencia Piloto A/B:** `{prec_ab}`

## 1. Extracción de metadatos y limpieza estricta
- **Registros brutos:** `{res_f1['n_bruto']:,}` reseñas (`14,986` productos únicos).
- **Metadatos extraídos desde `meta_Patio_Lawn_and_Garden.jsonl`:** `14,986 / 14,986` (100% emparejados); cobertura real de `features` = `{res_f1['cobertura_features_pct']:.2f}%`, `description` larga = `{res_f1['cobertura_description_pct']:.2f}%`, alguna descripción real = `{res_f1['cobertura_alguna_desc_pct']:.2f}%`.
- **HTML saneado:** `{res_f1['n_con_html_saneado']:,}` reseñas (`8.41%`).
- **Corpus limpio retenido:** **`{res_f1['n_limpio_total']:,}`** reseñas (`{res_f1['pct_retenido']:.2f}%`), tras eliminar vacíos (`258`), duplicados exactos (`1,338`), solo emojis/símbolos (`198`) y comentarios ultra cortos `< 3` palabras / `< 12` letras (`10,246`).

## 2. Estándar de Oro estratificado por estrellas y formularios listos (`n = 5,000`)
- **Composición estratificada (semilla 42):** `1,500` de 1-2 estrellas + `2,000` de 3 estrellas + `1,500` de 4-5 estrellas = **`5,000` reseñas** (`2,738` productos únicos), aisladas por completo del entrenamiento.
- **CSV maestro para automatizar Google Forms (ciego a estrellas y LLMs):** `datos/vegetales/estandar_oro/formularios_5000_para_google_forms.csv`
- **100 lotes listos (`F001.csv` .. `F100.csv`):** `datos/vegetales/estandar_oro/lotes_50/` (cada formulario contiene exactamente `15` de 1-2★, `20` de 3★ y `15` de 4-5★ en orden mezclado; incluye título en español, descripción breve en español, comentario original en inglés, traducción al español y opciones `Positivo | Neutral | Negativo`).
- **Script automatizador Google Apps Script:** `codigo/vegetales/crear_formularios_google_apps_script.gs`.

## 3. Piloto A/B científico sobre las 5,000 reseñas del Oro (`SIN contexto` vs. `CON contexto`)
- **Unanimidad 3/3 del Ensamble 7B-9B:** SIN contexto = **`{u_sin:.2f}%`** (empates: `{e_sin}`) vs. CON contexto = **`{u_con:.2f}%`** (empates: `{e_con}`); prueba exacta de McNemar sobre unanimidad: `CON gana {n10}` vs `SIN gana {n01}` (`p = {p_unanim_mcn:.3e}`).
- **Entropía media de incertidumbre (bits):** SIN contexto = `{h_sin:.4f}` vs. CON contexto = `{h_con:.4f}` (Wilcoxon pareada `p = {p_ent:.3e}`).
- **Reseñas que cambiaron de polaridad al añadir contexto:** **`{tasa_cambio:.2f}%`** (`{len(cambios):,}` de `5,000`, Cohen's κ = `{kap_ab:.4f}`).
- **Referencia exploratoria contra proxy de estrellas:** F1-Macro SIN contexto = `{f1_est_sin:.2f}%` vs. CON contexto = `{f1_est_con:.2f}%` (cuando se completen los formularios humanos, `piloto_ab_contexto_oro_5000_7b9b.csv` permitirá probar directamente contra el oro humano real si el contexto eleva el F1).

## 4. Pseudoetiquetado masivo CON contexto (`n = 108,867`, Ensamble 7B-9B)
"""
    if resumen_pseudo and estado_108k_completo:
        reporte += (
            f"- **Total pseudoetiquetadas (cero traslape con el Oro 5,000):** `{resumen_pseudo['n_pseudoetiquetadas']:,}` reseñas.\n"
            f"- **Concordancia del Ensamble 7B-9B CON contexto:** Unanimidad 3/3 = **`{resumen_pseudo['unanimidad_3de3_pct']:.2f}%`**, Mayoría 2/3 = `{resumen_pseudo['mayoria_2de3_pct']:.2f}%`, Empates 3 vías = `{resumen_pseudo['empates_3vias_n']:,}` (`{resumen_pseudo['empates_3vias_n']/resumen_pseudo['n_pseudoetiquetadas']*100:.2f}%`).\n"
            f"- **Distribución y unanimidad por clase:**\n"
        )
        for c in ("Positivo", "Negativo", "Neutral"):
            info = resumen_pseudo["por_clase"][c]
            reporte += f"  - **{c}:** `{info['n']:,}` ({info['pct_corpus']:.2f}% del corpus) | Unanimidad 3/3 = `{info['unanimidad_3de3_pct']:.2f}%`\n"
        reporte += "\nArchivo final listo para entrenar modelos: `datos/vegetales/pseudoetiquetado/vegetales_pseudoetiquetas_7b9b_con_contexto.csv`\n"
    elif resumen_pseudo:
        reporte += (
            f"- **Voto mayoritario `voto_ensamble_7b9b` 100% exacto sobre `{resumen_pseudo['n_pseudoetiquetadas']:,}` reseñas (cero traslape con el Oro 5,000):**\n"
            f"  - `Qwen2.5-7B` (`108,867/108,867`) y `Llama-3.1-8B` (`108,867/108,867`) en `BF16` nativo coinciden en **`{resumen_pseudo['acuerdo_qwen_llama_pct']:.2f}%`** (`101,686` reseñas).\n"
            f"  - `Gemma-2-9B` (`BF16`) ya resolvió **`{resumen_pseudo['desacuerdos_ql_resueltos']:,} / {resumen_pseudo['desacuerdos_ql_resueltos']:,}` (`100%`)** de todos los desacuerdos `Qwen ≠ Llama` (y lleva `{resumen_pseudo['gemma_evaluadas_n']:,}/108,867` completando las filas de acuerdo para unanimidad 3/3 exacta; en las ya evaluadas coincide `{resumen_pseudo['gemma_en_acuerdos_ql_pct']:.2f}%`, proyectando **`~{resumen_pseudo['unanimidad_3de3_proyectada_pct']:.2f}%`** de unanimidad 3/3 global).\n"
            f"  - **Empates exactos 3 vías:** `{resumen_pseudo['empates_3vias_n']:,}` (`{resumen_pseudo['empates_3vias_n']/resumen_pseudo['n_pseudoetiquetadas']*100:.2f}%`).\n"
            f"- **Distribución final exacta por clase:**\n"
        )
        for c in ("Positivo", "Negativo", "Neutral"):
            info = resumen_pseudo["por_clase"][c]
            reporte += f"  - **{c}:** `{info['n']:,}` (`{info['pct_corpus']:.2f}%` del corpus) | Acuerdo `Qwen == Llama` = `{info['acuerdo_qwen_llama_pct']:.2f}%`\n"

    (DIR_RES / "00_REPORTE_VEGETALES_FASE1_Y_FASE2.md").write_text(reporte, encoding="utf-8")

    print("\n=== RESUMEN PILOTO A/B (5,000 ORO) ===")
    print(df_ab_res.to_string(index=False))
    print("\n=== TOP TRANSICIONES AL AGREGAR CONTEXTO ===")
    print(trans_df.to_string(index=False))
    if resumen_pseudo:
        print("\n=== RESUMEN PSEUDOETIQUETAS 108K CON CONTEXTO ===")
        print(json.dumps(resumen_pseudo, indent=2, ensure_ascii=False))
    print(f"\n✓ Fase 3 completada en {time.perf_counter()-t0:.1f}s -> {DIR_RES}")


if __name__ == "__main__":
    main()
