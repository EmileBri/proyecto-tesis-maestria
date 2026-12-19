#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 4 (Pasto v2 — Evaluación externa comparativa v1 vs. v2a vs. v2b):
Consolida TODOS los resultados de Pasto v1 (previa), Pasto v2a (limpieza + contexto
desbalanceada) y Pasto v2b (limpieza + contexto balanceada 1:1:1 al mínimo por clase)
sobre el MISMO Estándar de Oro humano (927 y 492) y el mismo conjunto OOD (4,000).

Genera:
  - resultados/pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv
  - resultados/pasto_v2/06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv
  - resultados/pasto_v2/06_tukey_hsd_005_pasto_v2.csv
  - resultados/pasto_v2/06_ood_4000_v1_vs_v2a_vs_v2b.csv
  - resultados/pasto_v2/06_selectiva_oro927_v2a_v2b.csv
  - resultados/pasto_v2/figuras_300dpi/fig01_pasto_v2_gate_y_pseudoetiquetas.png
  - resultados/pasto_v2/figuras_300dpi/fig02_comparativa_oro927_492_v1_vs_v2a_vs_v2b.png
  - resultados/pasto_v2/figuras_300dpi/fig03_tukey_y_ood_pasto_v2.png
  - notebooks/09_comparativa_pasto_v2/01_comparativa_pasto_v1_vs_v2a_vs_v2b.ipynb
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
from scipy.stats import binomtest, f_oneway, studentized_range
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

RAIZ = Path(__file__).resolve().parents[2]
DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_FIG = DIR_RES / "figuras_300dpi"
DIR_NB = RAIZ / "notebooks" / "09_comparativa_pasto_v2"
for d in (DIR_RES, DIR_FIG, DIR_NB):
    d.mkdir(parents=True, exist_ok=True)

CLASES = ["Negativo", "Neutral", "Positivo"]
SEMILLA = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 140,
})


def bootstrap_ic95(y_true, y_pred, n_boot=5000, seed=SEMILLA):
    rng = np.random.default_rng(seed)
    mapa = {c: i for i, c in enumerate(CLASES)}
    yt = np.array([mapa[x] for x in y_true])
    yp = np.array([mapa[x] for x in y_pred])
    n = len(yt)
    idx = rng.integers(0, n, size=(n_boot, n))
    f1s = np.empty(n_boot)
    accs = np.empty(n_boot)
    for b in range(n_boot):
        a, p = yt[idx[b]], yp[idx[b]]
        accs[b] = (a == p).mean() * 100.0
        vals = []
        for k in range(3):
            tp = np.sum((a == k) & (p == k))
            fp = np.sum((a != k) & (p == k))
            fn = np.sum((a == k) & (p != k))
            den = 2 * tp + fp + fn
            vals.append(2 * tp / den if den > 0 else 0.0)
        f1s[b] = np.mean(vals) * 100.0
    return (
        round(float(np.percentile(f1s, 2.5)), 2),
        round(float(np.percentile(f1s, 97.5)), 2),
        round(float(np.percentile(accs, 2.5)), 2),
        round(float(np.percentile(accs, 97.5)), 2),
    )


def mcnemar_exacto(y_true, pred_a, pred_b):
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    b_gana = int(np.sum((~ok_a) & ok_b))
    a_gana = int(np.sum(ok_a & (~ok_b)))
    tot = a_gana + b_gana
    pval = float(binomtest(min(a_gana, b_gana), tot, 0.5).pvalue) if tot > 0 else 1.0
    return b_gana, a_gana, pval


def tukey_bloqueado_cld(df_folds, col_modelo="modelo", col_fold="fold", col_val="val_f1_macro", alpha=0.05):
    """ANOVA en bloques aleatorizados por pliegue + Tukey HSD (alpha=0.05) con letras CLD."""
    piv = df_folds.pivot(index=col_fold, columns=col_modelo, values=col_val) * 100.0
    b, k = piv.shape  # b=10 folds, k modelos
    mat = piv.values
    grand = mat.mean()
    row_m = mat.mean(axis=1, keepdims=True)
    col_m = mat.mean(axis=0, keepdims=True)
    ss_err = float(np.sum((mat - row_m - col_m + grand) ** 2))
    df_err = (b - 1) * (k - 1)
    mse = ss_err / df_err
    se = math.sqrt(mse / b)
    q_crit = float(studentized_range.ppf(1.0 - alpha, k, df_err))
    hsd = q_crit * se

    medias = piv.mean(axis=0).sort_values(ascending=False)
    stds = piv.std(axis=0, ddof=1)
    nombres = list(medias.index)

    # Algoritmo CLD simple: grupos máximos sin diferencia significativa (|d| <= hsd)
    grupos = []
    for i in range(k):
        g = {j for j in range(k) if abs(medias.iloc[i] - medias.iloc[j]) <= hsd}
        # Mantener solo bloques contiguos donde todos los pares distan <= hsd
        bloque = [i]
        for j in range(i + 1, k):
            if all(abs(medias.iloc[m] - medias.iloc[j]) <= hsd for m in bloque):
                bloque.append(j)
            else:
                break
        bset = set(bloque)
        if not any(bset.issubset(prev) for prev in grupos):
            grupos.append(bset)

    letras_ab = "abcdefghijklmnopqrstuvwxyz"
    rows = []
    for idx_m, nom in enumerate(nombres):
        ls = "".join(letras_ab[gi] for gi, g in enumerate(grupos) if idx_m in g)
        rows.append({
            "modelo": nom,
            "media_val_10cv": round(float(medias[nom]), 2),
            "std_val_10cv": round(float(stds[nom]), 2),
            "hsd_bloqueado_pp": round(hsd, 2),
            "grupo_tukey_005": ls,
        })
    return pd.DataFrame(rows), hsd


def main():
    print("=== FASE 4 PASTO v2: COMPARATIVA ESTADÍSTICA COMPLETA v1 vs. v2a vs. v2b ===")

    # Cargar resultados v2
    clas_res = pd.read_csv(DIR_RES / "04_clasicos_resumen_v2a_v2b.csv")
    clas_fld = pd.read_csv(DIR_RES / "04_clasicos_10folds_v2a_v2b.csv")
    clas_o927 = pd.read_csv(DIR_RES / "04_clasicos_predicciones_oro927.csv")
    clas_ood = pd.read_csv(DIR_RES / "04_clasicos_predicciones_ood4000.csv")

    neu_res = pd.read_csv(DIR_RES / "05_neurales_resumen_v2a_v2b.csv")
    neu_fld = pd.read_csv(DIR_RES / "05_neurales_10folds_v2a_v2b.csv")
    neu_o927 = pd.read_csv(DIR_RES / "05_neurales_predicciones_oro927.csv")
    neu_ood = pd.read_csv(DIR_RES / "05_neurales_predicciones_ood4000.csv")

    gate_ab = pd.read_csv(DIR_RES / "02_gate_oro927_492_comparativa_ab.csv")
    aud_52k = pd.read_csv(DIR_RES / "03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv")
    with open(DIR_RES / "03_metadatos_particion_pasto_v2.json") as f:
        meta_part = json.load(f)

    # Referencias v1 canónicas
    v1_ss = pd.read_csv(RAIZ / "resultados" / "sweetspot_hiperparametros" / "resumen_sweetspot_optimos.csv")
    v1_esp = pd.read_csv(RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv")
    v1_ood = pd.read_csv(RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "03_EVALUACION_OOD_4FAMILIAS" / "muestra_ood_4000_etiquetada_completa.csv")

    # Predicciones v1 en Oro 927 (si existe archivo de errores v5 con los 3 motores principales)
    p_v1_pred927 = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "02_ANALISIS_ERRORES_ORO927" / "predicciones_completas_oro927.csv"
    df_v1_p927 = pd.read_csv(p_v1_pred927) if p_v1_pred927.exists() else None

    # Unir predicciones Oro 927 v2 (clásicos + neurales)
    pred927 = clas_o927.merge(
        neu_o927.drop(columns=["pos", "voto_humano_final", "es_492_balanceado"]),
        on="idx",
        how="inner",
    )
    y927 = pred927["voto_humano_final"].astype(str).str.strip().str.capitalize().tolist()
    mask492 = pred927["es_492_balanceado"].astype(bool).values
    y492 = [y for y, m in zip(y927, mask492) if m]

    # Unir resúmenes v2 y enriquecer con IC 95% Bootstrap y F1 por clase en Oro 927 y Oro 492
    all_v2 = pd.concat([clas_res, neu_res], ignore_index=True)
    maestra_rows = []

    # Mapa de referencia v1 por modelo (para deltas directos en la tabla maestra)
    mapa_v1 = {
        "MiniLM-L12 (p=0.25)": (85.03, 85.16, 68.28, 72.27),
        "DistilBERT (p=0.30)": (84.63, 84.57, 67.02, 70.79),
        "MiniLM-L6 (p=0.20)": (83.39, 83.93, 67.59, 71.61),
        "Fourier FNet 1D (V2, Kc=64, p=0.15)": (83.78, 84.20, 68.18, 71.86),
        "Wavelet Haar 1D (V9, p=0.15)": (84.15, 84.61, 68.19, 71.83),
        "FFT+IFFT Aprendible (V6, lr_spec=1e-2)": (84.10, 84.54, 68.47, 72.17),
        "TF-IDF LinearSVC (10k, C=0.1)": (78.73, 78.95, 63.60, 66.40),
        "TF-IDF RL (25k, C=0.5)": (78.11, 78.00, 62.96, 66.50),
        "TF-IDF ComplementNB (10k, a=0.5)": (72.00, np.nan, np.nan, np.nan),
    }

    for _, r in all_v2.iterrows():
        slug = r["slug"]
        p927 = pred927[f"pred_{slug}"].tolist()
        p492 = [p for p, m in zip(p927, mask492) if m]
        lo927, hi927, acc_lo927, acc_hi927 = bootstrap_ic95(y927, p927)
        lo492, hi492, _, _ = bootstrap_ic95(y492, p492)
        f1_cls = f1_score(y927, p927, average=None, labels=CLASES) * 100.0
        v1_val, v1_test, v1_o927, v1_o492 = mapa_v1.get(r["modelo"], (np.nan, np.nan, np.nan, np.nan))

        maestra_rows.append({
            "regimen": r["regimen"],
            "modelo": r["modelo"],
            "slug": slug,
            "n_train_fold": int(r["n_train_fold"]),
            "val_10cv_pct": r["val_f1_macro"],
            "val_std_pct": r["val_f1_std"],
            "test_interno_pct": r["test_f1_macro"],
            "brecha_train_val_pp": r["brecha_train_val"],
            "oro927_f1_medio_pct": r["oro927_f1_medio"],
            "oro927_f1_ens10_pct": r["oro927_f1_ensamble10"],
            "oro927_f1_ic95_lo": lo927,
            "oro927_f1_ic95_hi": hi927,
            "oro927_acc_ens10_pct": r["oro927_acc_ensamble10"],
            "oro927_kappa_ens10": r["oro927_kappa_ensamble10"],
            "oro927_f1_neg": round(f1_cls[0], 2),
            "oro927_f1_neu": round(f1_cls[1], 2),
            "oro927_f1_pos": round(f1_cls[2], 2),
            "oro492_f1_medio_pct": r["oro492_f1_medio"],
            "oro492_f1_ens10_pct": r["oro492_f1_ensamble10"],
            "oro492_f1_ic95_lo": lo492,
            "oro492_f1_ic95_hi": hi492,
            "ood3_f1_ens10_pct": r["ood3_f1_ensamble10"],
            "v1_oro927_medio_ref": v1_o927,
            "delta_oro927_medio_vs_v1": round(r["oro927_f1_medio"] - v1_o927, 2) if not np.isnan(v1_o927) else np.nan,
            "v1_oro492_medio_ref": v1_o492,
            "delta_oro492_medio_vs_v1": round(r["oro492_f1_medio"] - v1_o492, 2) if not np.isnan(v1_o492) else np.nan,
        })

    df_maestra = pd.DataFrame(maestra_rows)
    df_maestra.to_csv(DIR_RES / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABLA MAESTRA PASTO v2a (DESBALANCEADA) vs v2b (BALANCEADA 1:1:1) ===")
    cols_p = ["regimen", "modelo", "val_10cv_pct", "oro927_f1_medio_pct", "oro927_f1_ens10_pct", "oro927_acc_ens10_pct", "oro492_f1_ens10_pct", "ood3_f1_ens10_pct", "delta_oro927_medio_vs_v1"]
    print(df_maestra[cols_p].to_string(index=False))

    # 2. Pruebas exactas de McNemar: v2b vs v2a para los 9 modelos + vs v1 (si existe df_v1_p927)
    mc_rows = []
    modelos_orden = list(dict.fromkeys(df_maestra["modelo"].tolist()))
    for nom_m in modelos_orden:
        s_a = df_maestra[(df_maestra["modelo"] == nom_m) & (df_maestra["regimen"] == "v2a_desbalanceada")]["slug"].iloc[0]
        s_b = df_maestra[(df_maestra["modelo"] == nom_m) & (df_maestra["regimen"] == "v2b_balanceada")]["slug"].iloc[0]
        for sub_nom, yt_s, pa_s, pb_s in [
            ("Oro_927", y927, pred927[f"pred_{s_a}"].tolist(), pred927[f"pred_{s_b}"].tolist()),
            ("Oro_492", y492, pred927.loc[mask492, f"pred_{s_a}"].tolist(), pred927.loc[mask492, f"pred_{s_b}"].tolist()),
        ]:
            bg, ag, pv = mcnemar_exacto(yt_s, pa_s, pb_s)
            mc_rows.append({
                "subconjunto": sub_nom,
                "modelo": nom_m,
                "comparacion": "v2b_balanceada vs v2a_desbalanceada",
                "f1_A": round(f1_score(yt_s, pa_s, average="macro", labels=CLASES) * 100, 2),
                "f1_B": round(f1_score(yt_s, pb_s, average="macro", labels=CLASES) * 100, 2),
                "acc_A": round(accuracy_score(yt_s, pa_s) * 100, 2),
                "acc_B": round(accuracy_score(yt_s, pb_s) * 100, 2),
                "B_corrige": bg,
                "B_rompe": ag,
                "mcnemar_p": round(pv, 5),
                "sig_005": pv < 0.05,
            })

    if df_v1_p927 is not None:
        m_v1 = pred927.merge(df_v1_p927[["idx", "pred_minilm_l12", "pred_fourier_1d", "pred_linearsvc"]], on="idx", how="inner")
        pares_v1 = [
            ("MiniLM-L12 (p=0.25)", "pred_minilm_l12", "v2a_desbalanceada_minilm_l12", "v2b_balanceada_minilm_l12"),
            ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "pred_fourier_1d", "v2a_desbalanceada_fourier_v2", "v2b_balanceada_fourier_v2"),
            ("Wavelet Haar 1D (V9, p=0.15)", "pred_fourier_1d", "v2a_desbalanceada_haar_v9", "v2b_balanceada_haar_v9"),
            ("TF-IDF LinearSVC (10k, C=0.1)", "pred_linearsvc", "v2a_desbalanceada_svc", "v2b_balanceada_svc"),
        ]
        m_v1["voto_humano_norm"] = m_v1["voto_humano_final"].astype(str).str.strip().str.capitalize()
        m492_v1 = m_v1["es_492_balanceado"].astype(bool).values
        for nom_m, col_v1, s_a, s_b in pares_v1:
            for reg_nom, slg in [("v2a_vs_v1", s_a), ("v2b_vs_v1", s_b)]:
                for sub_nom, sub_df in [("Oro_927", m_v1), ("Oro_492", m_v1[m492_v1])]:
                    yt_sub = sub_df["voto_humano_norm"].tolist()
                    pa_sub = sub_df[col_v1].astype(str).str.strip().str.capitalize().tolist()
                    pb_sub = sub_df[f"pred_{slg}"].astype(str).str.strip().str.capitalize().tolist()
                    bg, ag, pv = mcnemar_exacto(yt_sub, pa_sub, pb_sub)
                    mc_rows.append({
                        "subconjunto": sub_nom,
                        "modelo": nom_m,
                        "comparacion": reg_nom,
                        "f1_A": round(f1_score(yt_sub, pa_sub, average="macro", labels=CLASES) * 100, 2),
                        "f1_B": round(f1_score(yt_sub, pb_sub, average="macro", labels=CLASES) * 100, 2),
                        "acc_A": round(accuracy_score(yt_sub, pa_sub) * 100, 2),
                        "acc_B": round(accuracy_score(yt_sub, pb_sub) * 100, 2),
                        "B_corrige": bg,
                        "B_rompe": ag,
                        "mcnemar_p": round(pv, 5),
                        "sig_005": pv < 0.05,
                    })

    df_mc = pd.DataFrame(mc_rows)
    df_mc.to_csv(DIR_RES / "06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv", index=False, encoding="utf-8-sig")

    # 3. ANOVA + Tukey HSD (alpha=0.05, bloqueado por pliegue) en v2a y v2b
    all_fld = pd.concat([clas_fld, neu_fld], ignore_index=True)
    tuk_dfs = []
    for reg in ("v2a_desbalanceada", "v2b_balanceada"):
        tk, hsd = tukey_bloqueado_cld(all_fld[all_fld["regimen"] == reg])
        tk.insert(0, "regimen", reg)
        tuk_dfs.append(tk)
    df_tuk = pd.concat(tuk_dfs, ignore_index=True)
    df_tuk.to_csv(DIR_RES / "06_tukey_hsd_005_pasto_v2.csv", index=False, encoding="utf-8-sig")
    print("\n=== TUKEY HSD (alpha=0.05, BLOQUEADO POR PLIEGUE) ===")
    print(df_tuk.to_string(index=False))

    # 4. OOD 4,000 (4 familias) v1 vs v2a vs v2b
    ood_all = clas_ood.merge(neu_ood.drop(columns=["familia_corta", "tipo_dominio", "voto_ensamble_7b9b"]), on="ood_id", how="inner")
    ood_all = ood_all.merge(v1_ood[["ood_id", "pred_minilm_l12", "pred_fourier_1d", "pred_linearsvc"]], on="ood_id", how="inner")
    ood_rows = []
    fams = ["Semillas (In-Domain)", "Fertilizantes", "Sustratos", "Plagas", "OOD_3Familias"]
    for fam in fams:
        if fam == "OOD_3Familias":
            sub = ood_all[ood_all["tipo_dominio"] == "OOD"]
        elif fam.startswith("Semillas"):
            sub = ood_all[ood_all["tipo_dominio"] != "OOD"]
        else:
            sub = ood_all[ood_all["familia_corta"].str.contains(fam[:6], case=False, na=False)]
        yt_o = sub["voto_ensamble_7b9b"].astype(str).str.strip().str.capitalize().tolist()
        for label_c, col_p in [
            ("v1: MiniLM-L12", "pred_minilm_l12"),
            ("v1: Fourier FNet 1D", "pred_fourier_1d"),
            ("v1: LinearSVC", "pred_linearsvc"),
        ] + [(f"{r['regimen'][:3]}: {r['modelo']}", f"pred_{r['slug']}") for _, r in all_v2.iterrows()]:
            f1_o = f1_score(yt_o, sub[col_p].tolist(), average="macro", labels=CLASES) * 100.0
            ood_rows.append({"familia": fam, "n": len(sub), "modelo": label_c, "f1_macro_pct": round(f1_o, 2)})
    df_ood_res = pd.DataFrame(ood_rows)
    df_ood_res.to_csv(DIR_RES / "06_ood_4000_v1_vs_v2a_vs_v2b.csv", index=False, encoding="utf-8-sig")

    # 5. Clasificación selectiva en Oro 927 (100%, 80%, 70%)
    sel_rows = []
    for _, r in all_v2.iterrows():
        slug = r["slug"]
        confs = pred927[f"conf_{slug}"].values
        yp_s = pred927[f"pred_{slug}"].values
        yt_s = np.array(y927)
        for cov in (1.00, 0.80, 0.70):
            k_keep = int(round(len(yt_s) * cov))
            ord_c = np.argsort(-confs)[:k_keep]
            sel_rows.append({
                "regimen": r["regimen"],
                "modelo": r["modelo"],
                "cobertura_pct": int(cov * 100),
                "n_evaluados": k_keep,
                "f1_macro_pct": round(f1_score(yt_s[ord_c], yp_s[ord_c], average="macro", labels=CLASES) * 100, 2),
                "exactitud_pct": round(accuracy_score(yt_s[ord_c], yp_s[ord_c]) * 100, 2),
            })
    pd.DataFrame(sel_rows).to_csv(DIR_RES / "06_selectiva_oro927_v2a_v2b.csv", index=False, encoding="utf-8-sig")

    # 6. Figuras 300-DPI
    # --- FIGURA 1: Gate Oro 927 + Distribución 52.7k v1 vs v2 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    g927 = gate_ab[(gate_ab["subconjunto"] == "Oro_Oficial_927") & (gate_ab["configuracion"].str.contains("original|limpio"))]
    etqs = ["v1 Original\n(sin ctx)", "v2 Limpio\n(sin ctx)", "v2 Limpio\n(CON ctx)"]
    x = np.arange(3)
    w = 0.26
    ax1.bar(x - w, g927["exactitud_pct"], w, label="Exactitud (%)", color="#1D4ED8")
    ax1.bar(x, g927["f1_macro_pct"], w, label="F1-Macro (%)", color="#059669")
    ax1.bar(x + w, g927["unanimidad_3de3_pct"], w, label="Unanimidad 3/3 (%)", color="#D97706")
    for bars in ax1.containers:
        ax1.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(etqs, fontsize=9, fontweight="bold")
    vals_g1 = pd.concat([g927["exactitud_pct"], g927["f1_macro_pct"], g927["unanimidad_3de3_pct"]])
    ax1.set_ylim(max(0.0, float(vals_g1.min()) - 8.0), min(100.0, float(vals_g1.max()) + 6.5))
    ax1.set_ylabel("Porcentaje (%)")
    ax1.set_title("A) Gate Ensamble 7B-9B vs. Humanos (Oro 927)\nMcNemar v2 CON ctx vs. v1: p = 0.0469 (+23 aciertos)", fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    xc = np.arange(3)
    ax2.bar(xc - 0.18, aud_52k["v1_pct"], 0.35, label="v1 (sin contexto)", color="#94A3B8")
    ax2.bar(xc + 0.18, aud_52k["v2_pct"], 0.35, label="v2 (CON contexto)", color="#0F766E")
    for bars in ax2.containers:
        ax2.bar_label(bars, fmt="%.1f%%", fontsize=8.5, padding=2)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(aud_52k["clase"], fontsize=9.5, fontweight="bold")
    max_a2 = float(max(aud_52k["v1_pct"].max(), aud_52k["v2_pct"].max()))
    ax2.set_ylim(0, max(65.0, max_a2 + 12.0))
    ax2.set_ylabel("Proporción en 52,683 reseñas (%)")
    ax2.set_title(f"B) Cambio de pseudoetiquetas en Pasto (52,683)\nv2b balancea 1:1:1 a {meta_part['v2b_min_c_por_clase_en_fold_train']:,}/clase por pliegue", fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(DIR_FIG / "fig01_pasto_v2_gate_y_pseudoetiquetas.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIGURA 2: Comparativa Oro 927 y Oro 492 (v1 vs v2a vs v2b) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    modelos_plot = [
        ("MiniLM-L12 (p=0.25)", "MiniLM-L12"),
        ("DistilBERT (p=0.30)", "DistilBERT"),
        ("Wavelet Haar 1D (V9, p=0.15)", "Wavelet Haar\n(V9, 0 params)"),
        ("FFT+IFFT Aprendible (V6, lr_spec=1e-2)", "FFT+IFFT\n(V6, lr_spec)"),
        ("Fourier FNet 1D (V2, Kc=64, p=0.15)", "Fourier 1D\n(V2)"),
        ("MiniLM-L6 (p=0.20)", "MiniLM-L6"),
        ("TF-IDF LinearSVC (10k, C=0.1)", "LinearSVC"),
        ("TF-IDF RL (25k, C=0.5)", "Reg. Logística"),
    ]
    for ax, col_m, col_v1, titulo in [
        (ax1, "oro927_f1_medio_pct", "v1_oro927_medio_ref", "A) Estándar de Oro Oficial (n = 927) — F1-Macro media 10F"),
        (ax2, "oro492_f1_medio_pct", "v1_oro492_medio_ref", "B) Estándar de Oro Balanceado (n = 492) — F1-Macro media 10F"),
    ]:
        y_pos = np.arange(len(modelos_plot))
        h = 0.26
        v1_vals, v2a_vals, v2b_vals = [], [], []
        for m_full, _ in modelos_plot:
            ra = df_maestra[(df_maestra["modelo"] == m_full) & (df_maestra["regimen"] == "v2a_desbalanceada")].iloc[0]
            rb = df_maestra[(df_maestra["modelo"] == m_full) & (df_maestra["regimen"] == "v2b_balanceada")].iloc[0]
            v1_vals.append(ra[col_v1])
            v2a_vals.append(ra[col_m])
            v2b_vals.append(rb[col_m])
        ax.barh(y_pos + h, v1_vals, h, label="v1 Previa (media 10F)", color="#94A3B8")
        ax.barh(y_pos, v2a_vals, h, label="v2a Desbal. (media 10F)", color="#1D4ED8")
        ax.barh(y_pos - h, v2b_vals, h, label="v2b Bal. 1:1:1 (media 10F)", color="#059669")
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for _, lbl in modelos_plot], fontsize=8.8, fontweight="bold")
        ax.invert_yaxis()
        todos_v = np.array(v1_vals + v2a_vals + v2b_vals, dtype=float)
        ax.set_xlim(max(0.0, float(np.nanmin(todos_v)) - 6.0), min(100.0, float(np.nanmax(todos_v)) + 5.5))
        ax.set_xlabel("F1-Macro (%)")
        ax.set_title(titulo, fontsize=10.5, fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "fig02_comparativa_oro927_492_v1_vs_v2a_vs_v2b.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIGURA 3: Tukey HSD 10-CV (v2a vs v2b) + OOD 4,000 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    t_a = df_tuk[df_tuk["regimen"] == "v2a_desbalanceada"].reset_index(drop=True)
    y_t = np.arange(len(t_a))
    ax1.barh(y_t, t_a["media_val_10cv"], xerr=t_a["std_val_10cv"], color="#2563EB", alpha=0.85, capsize=3)
    for i, row in t_a.iterrows():
        ax1.text(row["media_val_10cv"] + row["std_val_10cv"] + 0.3, i, f"{row['media_val_10cv']:.2f}% [{row['grupo_tukey_005']}]", va="center", fontsize=8, fontweight="bold")
    ax1.set_yticks(y_t)
    ax1.set_yticklabels([m.split(" (")[0] for m in t_a["modelo"]], fontsize=8.5, fontweight="bold")
    ax1.invert_yaxis()
    min_t1 = float((t_a["media_val_10cv"] - t_a["std_val_10cv"]).min())
    max_t1 = float((t_a["media_val_10cv"] + t_a["std_val_10cv"]).max())
    ax1.set_xlim(max(0.0, min_t1 - 4.0), min(102.0, max_t1 + 9.5))
    ax1.set_xlabel("F1-Macro Validación 10-CV (%)")
    ax1.set_title(f"A) Tukey HSD (α=0.05) en Pasto v2a (HSD={t_a['hsd_bloqueado_pp'].iloc[0]:.2f} pp)", fontsize=10, fontweight="bold")

    fams_x = ["Semillas (In-Domain)", "Fertilizantes", "Sustratos", "Plagas"]
    x_f = np.arange(len(fams_x))
    series_ood = [
        ("v1: MiniLM-L12", "#94A3B8", "--", "o"),
        ("v2a: MiniLM-L12 (p=0.25)", "#1D4ED8", "-", "o"),
        ("v2b: MiniLM-L12 (p=0.25)", "#60A5FA", ":", "s"),
        ("v2a: Wavelet Haar 1D (V9, p=0.15)", "#059669", "-", "^"),
        ("v2b: Wavelet Haar 1D (V9, p=0.15)", "#34D399", ":", "^"),
        ("v2a: TF-IDF LinearSVC (10k, C=0.1)", "#DC2626", "-", "x"),
    ]
    vals_ood_all = []
    for nom_s, col_c, ls, mk in series_ood:
        sub_s = df_ood_res[(df_ood_res["modelo"] == nom_s) & (df_ood_res["familia"].isin(fams_x))]
        if len(sub_s) == len(fams_x):
            vals = [sub_s[sub_s["familia"] == fm]["f1_macro_pct"].iloc[0] for fm in fams_x]
            vals_ood_all.extend(vals)
            ax2.plot(x_f, vals, linestyle=ls, marker=mk, linewidth=2.0, color=col_c, label=nom_s.split(" (")[0])
    ax2.set_xticks(x_f)
    ax2.set_xticklabels(["Semillas\n(In-Dom)", "Fertilizantes\n(OOD)", "Sustratos\n(OOD)", "Plagas\n(OOD)"], fontsize=9, fontweight="bold")
    ax2.set_ylabel("F1-Macro vs. Ensamble 7B-9B (%)")
    if vals_ood_all:
        ax2.set_ylim(max(0.0, min(vals_ood_all) - 8.0), min(100.0, max(vals_ood_all) + 4.5))
    else:
        ax2.set_ylim(50, 96)
    ax2.set_title("B) Transferencia fuera de dominio (OOD, n = 4,000)", fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.8, loc="lower left")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "fig03_tukey_y_ood_pasto_v2.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 7. Construir Notebook ultra-sencillo de resultados comparativos
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Comparativa controlada en Semillas de Pasto: Metodología Previa (v1) vs. Mejorada (v2a y v2b)\n\n"
            "Este cuaderno compara tres versiones de la metodología evaluadas con la **misma regla humana** "
            "(el Estándar de Oro oficial de **927 reseñas** y la submuestra balanceada de **492**):\n"
            "- **v1 (Previa):** 57,181 reseñas sin limpiar y pseudoetiquetadas **sin contexto** de producto.\n"
            "- **v2a (Mejorada desbalanceada):** 52,683 reseñas limpias (sin HTML, duplicados, emojis ni ultracortas) "
            "pseudoetiquetadas **con título y descripción larga del producto**.\n"
            "- **v2b (Mejorada balanceada `1:1:1`):** mismas pseudoetiquetas limpias con contexto, pero submuestreando "
            "dinámicamente al mínimo por clase (`min_c`) dentro de cada pliegue de entrenamiento.\n"
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "RAIZ = next(p for p in [Path('.').resolve(), *Path('.').resolve().parents] if (p / 'resultados' / 'pasto_v2').exists())\n"
            "RES = RAIZ / 'resultados' / 'pasto_v2'\n"
            "FIG = RES / 'figuras_300dpi'\n"
            "pd.set_option('display.max_columns', 20)\n"
            "print('Resultados listos en:', RES)"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Limpieza, Gate humano en Oro 927 y cambio en pseudoetiquetas (`52,683`)\n\n"
            "> **Qué decir en la reunión (15 segundos):** \"Al limpiar HTML/ruido y dar título y descripción del producto "
            "al ensamble docente 7B-9B, su exactitud frente a los humanos del Oro 927 subió de `69.69%` a `72.17%` "
            "(`McNemar p = 0.0469`, +23 aciertos netos) y corrigió el exceso de casos Neutral.\""
        ),
        nbf.v4.new_code_cell(
            "display(pd.read_csv(RES / '01_auditoria_limpieza_pasto_v2.csv')[['paso', 'registros_restantes', 'eliminados_en_paso', 'porcentaje_retenido']])\n"
            "display(pd.read_csv(RES / '03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv'))\n"
            "display(Image(filename=str(FIG / 'fig01_pasto_v2_gate_y_pseudoetiquetas.png'), width=920))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Veredicto en el Estándar de Oro humano (`927` y `492`): v1 vs. v2a vs. v2b\n\n"
            "Aquí vemos si entrenar con pseudoetiquetas más limpias y con contexto (**v2a**) o balancearlas `1:1:1` (**v2b**) "
            "mejora a los modelos clásicos, Transformers y espectrales (`Fourier 1D`, `Wavelet Haar`, `FFT+IFFT`)."
        ),
        nbf.v4.new_code_cell(
            "m = pd.read_csv(RES / '06_tabla_maestra_v1_vs_v2a_vs_v2b.csv')\n"
            "cols = ['regimen', 'modelo', 'n_train_fold', 'val_10cv_pct', 'oro927_f1_medio_pct', 'oro927_f1_ens10_pct', 'oro927_acc_ens10_pct', 'oro492_f1_ens10_pct', 'delta_oro927_medio_vs_v1']\n"
            "display(m[cols].sort_values(['oro927_f1_ens10_pct'], ascending=False))\n"
            "display(Image(filename=str(FIG / 'fig02_comparativa_oro927_492_v1_vs_v2a_vs_v2b.png'), width=950))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Pruebas exactas de McNemar (`v2b` vs. `v2a`, y `v2` vs. `v1`) en el Oro humano"
        ),
        nbf.v4.new_code_cell(
            "mc = pd.read_csv(RES / '06_pruebas_mcnemar_v1_v2a_v2b_oro927.csv')\n"
            "display(mc)"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Tukey HSD (`α = 0.05`) en 10-CV y transferencia fuera de dominio (OOD `4,000`)"
        ),
        nbf.v4.new_code_cell(
            "display(pd.read_csv(RES / '06_tukey_hsd_005_pasto_v2.csv'))\n"
            "ood = pd.read_csv(RES / '06_ood_4000_v1_vs_v2a_vs_v2b.csv')\n"
            "display(ood[ood['familia'] == 'OOD_3Familias'].sort_values('f1_macro_pct', ascending=False).head(12))\n"
            "display(Image(filename=str(FIG / 'fig03_tukey_y_ood_pasto_v2.png'), width=950))"
        ),
    ]
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    ruta_nb = DIR_NB / "01_comparativa_pasto_v1_vs_v2a_vs_v2b.ipynb"
    with open(ruta_nb, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"\n✓ FASE 4 COMPLETADA: tablas, 3 figuras 300-DPI y notebook creados en {DIR_RES} y {ruta_nb}")


if __name__ == "__main__":
    main()
