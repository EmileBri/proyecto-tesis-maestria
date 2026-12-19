#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analiza los resultados del Gate rápido Fase 2A sobre el Estándar de Oro humano
(n=927 oficial y n=492 balanceado) comparando:
  - v1 (original sin contexto)
  - v2_sin_ctx (texto limpio HTML + prompt uniforme sin contexto)
  - v2_con_ctx (texto limpio + título y descripción larga del producto)
Calcula F1-Macro, Exactitud, Kappa, IC 95% Bootstrap (B=5,000), F1 por clase,
unanimidad 3/3, prueba exacta de McNemar y ejemplos de aciertos/errores al cambiar.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

RAIZ = Path(__file__).resolve().parents[2]
RUTA_IN = RAIZ / "datos" / "pasto_v2" / "piloto_ab_oro927_pasto_v2.csv"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_RES.mkdir(parents=True, exist_ok=True)

CLASES = ["Positivo", "Neutral", "Negativo"]
SEMILLA = 42


def bootstrap_f1_acc(y_true, y_pred, n_boot=5000, seed=SEMILLA):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    f1s = np.empty(n_boot, dtype=np.float64)
    accs = np.empty(n_boot, dtype=np.float64)
    # Codificar 0/1/2 para bootstrap vectorizado rápido
    mapa = {c: i for i, c in enumerate(CLASES)}
    yt_i = np.array([mapa[x] for x in yt])
    yp_i = np.array([mapa[x] for x in yp])
    idx = rng.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        ii = idx[b]
        a, p = yt_i[ii], yp_i[ii]
        accs[b] = (a == p).mean() * 100.0
        f1_c = []
        for k in range(3):
            tp = np.sum((a == k) & (p == k))
            fp = np.sum((a != k) & (p == k))
            fn = np.sum((a == k) & (p != k))
            denom = 2 * tp + fp + fn
            f1_c.append(2 * tp / denom if denom > 0 else 0.0)
        f1s[b] = np.mean(f1_c) * 100.0
    return (
        float(np.percentile(f1s, 2.5)),
        float(np.percentile(f1s, 97.5)),
        float(np.percentile(accs, 2.5)),
        float(np.percentile(accs, 97.5)),
    )


def mcnemar_exacto(y_true, pred_a, pred_b):
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    b_gana = int(np.sum((~ok_a) & ok_b))
    a_gana = int(np.sum(ok_a & (~ok_b)))
    tot = a_gana + b_gana
    pval = float(binomtest(min(a_gana, b_gana), tot, 0.5).pvalue) if tot > 0 else 1.0
    return b_gana, a_gana, pval


def evaluar_subconjunto(df, nombre_sub):
    y = df["voto_humano_final"].tolist()
    configs = [
        ("v1_original_sin_ctx", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b"),
        ("v2_limpio_sin_ctx", "v2sin_voto_ensamble", "v2sin_concordancia"),
        ("v2_limpio_con_ctx", "v2con_voto_ensamble", "v2con_concordancia"),
        ("v1_qwen_7b", "v1_qwen_7b", None),
        ("v2con_qwen_7b", "v2con_qwen_7b", None),
        ("v1_llama_8b", "v1_llama_8b", None),
        ("v2con_llama_8b", "v2con_llama_8b", None),
        ("v1_gemma_9b", "v1_gemma_9b", None),
        ("v2con_gemma_9b", "v2con_gemma_9b", None),
    ]
    filas = []
    for nom, col_p, col_c in configs:
        p = df[col_p].astype(str).str.strip().str.capitalize().tolist()
        f1m = f1_score(y, p, average="macro", labels=CLASES) * 100.0
        acc = accuracy_score(y, p) * 100.0
        kap = cohen_kappa_score(y, p, labels=CLASES)
        f1_cls = f1_score(y, p, average=None, labels=CLASES) * 100.0
        lo_f1, hi_f1, lo_acc, hi_acc = bootstrap_f1_acc(y, p)
        unanim = float((df[col_c] == "3/3").mean() * 100.0) if col_c else np.nan
        empates = int((df[col_c].astype(str).str.contains("empate|1/3|0/3", case=False, na=False)).sum()) if col_c else np.nan
        dist = pd.Series(p).value_counts(normalize=True) * 100.0
        filas.append({
            "subconjunto": nombre_sub,
            "n": len(df),
            "configuracion": nom,
            "f1_macro_pct": round(f1m, 2),
            "f1_ic95_lo": round(lo_f1, 2),
            "f1_ic95_hi": round(hi_f1, 2),
            "exactitud_pct": round(acc, 2),
            "kappa": round(kap, 4),
            "f1_positivo": round(f1_cls[0], 2),
            "f1_neutral": round(f1_cls[1], 2),
            "f1_negativo": round(f1_cls[2], 2),
            "unanimidad_3de3_pct": round(unanim, 2) if not np.isnan(unanim) else np.nan,
            "empates_3vias": empates,
            "pred_pos_pct": round(dist.get("Positivo", 0.0), 2),
            "pred_neu_pct": round(dist.get("Neutral", 0.0), 2),
            "pred_neg_pct": round(dist.get("Negativo", 0.0), 2),
        })
    return pd.DataFrame(filas)


def main():
    df = pd.read_csv(RUTA_IN)
    assert len(df) == 927
    df_492 = df[df["es_492_balanceado"].astype(bool)].copy()
    assert len(df_492) == 492

    res_927 = evaluar_subconjunto(df, "Oro_Oficial_927")
    res_492 = evaluar_subconjunto(df_492, "Oro_Balanceado_492")
    res = pd.concat([res_927, res_492], ignore_index=True)
    res.to_csv(DIR_RES / "02_gate_oro927_492_comparativa_ab.csv", index=False, encoding="utf-8-sig")

    print("=== GATE FASE 2A: ENSAMBLE 7B-9B EN ORO OFICIAL (927) Y BALANCEADO (492) ===")
    cols_show = ["subconjunto", "configuracion", "f1_macro_pct", "exactitud_pct", "kappa", "f1_positivo", "f1_neutral", "f1_negativo", "unanimidad_3de3_pct"]
    print(res[res["configuracion"].str.contains("original|limpio")][cols_show].to_string(index=False))

    print("\n=== MODELOS INDIVIDUALES EN ORO 927 (v1 vs v2_con_ctx) ===")
    print(res_927[~res_927["configuracion"].str.contains("original|limpio")][["configuracion", "f1_macro_pct", "exactitud_pct", "kappa", "f1_neutral"]].to_string(index=False))

    # Pruebas exactas de McNemar
    pruebas = []
    for nom_sub, sub in [("Oro_Oficial_927", df), ("Oro_Balanceado_492", df_492)]:
        y = sub["voto_humano_final"]
        for nom_cmp, col_a, col_b in [
            ("v2_con_ctx vs v1_original", "v1_voto_ensamble_7b9b", "v2con_voto_ensamble"),
            ("v2_con_ctx vs v2_sin_ctx", "v2sin_voto_ensamble", "v2con_voto_ensamble"),
            ("v2_sin_ctx vs v1_original", "v1_voto_ensamble_7b9b", "v2sin_voto_ensamble"),
        ]:
            b_g, a_g, pv = mcnemar_exacto(y, sub[col_a], sub[col_b])
            n_camb = int((sub[col_a] != sub[col_b]).sum())
            pruebas.append({
                "subconjunto": nom_sub,
                "comparacion": nom_cmp,
                "cambios_totales": n_camb,
                "nuevo_corrige": b_g,
                "nuevo_rompe": a_g,
                "saldo_neto": b_g - a_g,
                "mcnemar_p": pv,
            })
    df_mc = pd.DataFrame(pruebas)
    df_mc.to_csv(DIR_RES / "02_gate_oro927_mcnemar.csv", index=False, encoding="utf-8-sig")
    print("\n=== PRUEBAS EXACTAS DE MCNEMAR ===")
    print(df_mc.to_string(index=False))

    # Unanimidad McNemar (v2_con vs v1 y vs v2_sin)
    for nom_cmp, col_a, col_b in [
        ("Unanimidad 3/3: v2_con vs v1", "v1_concordancia_7b9b", "v2con_concordancia"),
        ("Unanimidad 3/3: v2_con vs v2_sin", "v2sin_concordancia", "v2con_concordancia"),
    ]:
        ua = (df[col_a] == "3/3").to_numpy()
        ub = (df[col_b] == "3/3").to_numpy()
        g_b = int(np.sum((~ua) & ub))
        g_a = int(np.sum(ua & (~ub)))
        pv = float(binomtest(min(g_a, g_b), g_a + g_b, 0.5).pvalue) if (g_a + g_b) > 0 else 1.0
        print(f"  {nom_cmp}: {ua.mean()*100:.2f}% -> {ub.mean()*100:.2f}% ({(ub.mean()-ua.mean())*100:+.2f} pp | gana_con={g_b}, gana_sin={g_a}, p={pv:.4g})")

    # Análisis por estrato de acuerdo humano y por HTML
    print("\n=== DESGLOSE POR CONDICIÓN EN ORO 927 (F1-Macro v1 -> v2_sin -> v2_con) ===")
    for nom_g, mask in [
        ("HTML saneado (n=103)", df["tuvo_html"].astype(bool)),
        ("Sin HTML (n=824)", ~df["tuvo_html"].astype(bool)),
        ("Ultracortas (n=104)", df["es_ultracorto"].astype(bool)),
        ("Largas >=3 pal (n=823)", ~df["es_ultracorto"].astype(bool)),
        ("Humanos 3-0", (~df["adjudicado"].astype(bool)) & (df["acuerdo_humano"] >= 0.99)),
        ("Humanos 2-1", (~df["adjudicado"].astype(bool)) & (df["acuerdo_humano"] < 0.99)),
        ("Adjudicados 1-1-1", df["adjudicado"].astype(bool)),
    ]:
        sub = df[mask]
        f1_v1 = f1_score(sub["voto_humano_final"], sub["v1_voto_ensamble_7b9b"], average="macro", labels=CLASES) * 100
        f1_vs = f1_score(sub["voto_humano_final"], sub["v2sin_voto_ensamble"], average="macro", labels=CLASES) * 100
        f1_vc = f1_score(sub["voto_humano_final"], sub["v2con_voto_ensamble"], average="macro", labels=CLASES) * 100
        print(f"  {nom_g:24s} (n={len(sub):3d}): v1={f1_v1:5.2f}% | v2_sin={f1_vs:5.2f}% | v2_con={f1_vc:5.2f}% (Δ vs v1={f1_vc-f1_v1:+.2f} pp)")

    # Guardar cambios detallados v1 vs v2_con para inspección cualitativa
    camb = df[df["v1_voto_ensamble_7b9b"] != df["v2con_voto_ensamble"]].copy()
    camb["resultado_cambio"] = np.where(
        (camb["v1_voto_ensamble_7b9b"] != camb["voto_humano_final"]) & (camb["v2con_voto_ensamble"] == camb["voto_humano_final"]),
        "CORRIGE",
        np.where(
            (camb["v1_voto_ensamble_7b9b"] == camb["voto_humano_final"]) & (camb["v2con_voto_ensamble"] != camb["voto_humano_final"]),
            "ROMPE",
            "NEUTRO_AMBOS_ERR",
        ),
    )
    cols_ej = ["idx", "rating", "voto_humano_final", "v1_voto_ensamble_7b9b", "v2sin_voto_ensamble", "v2con_voto_ensamble", "resultado_cambio", "titulo_producto_en", "text_limpio"]
    camb[cols_ej].to_csv(DIR_RES / "02_gate_oro927_cambios_detalle.csv", index=False, encoding="utf-8-sig")

    print("\n=== DISTRIBUCIÓN DE CLASES PREDICHAS EN ORO 927 (Humano vs v1 vs v2_sin vs v2_con) ===")
    for nom, s in [
        ("Humano real", df["voto_humano_final"]),
        ("v1 original", df["v1_voto_ensamble_7b9b"]),
        ("v2 sin ctx ", df["v2sin_voto_ensamble"]),
        ("v2 con ctx ", df["v2con_voto_ensamble"]),
    ]:
        vc = s.value_counts()
        print(f"  {nom}: Pos={vc.get('Positivo',0):3d} ({vc.get('Positivo',0)/9.27:5.1f}%) | Neu={vc.get('Neutral',0):3d} ({vc.get('Neutral',0)/9.27:5.1f}%) | Neg={vc.get('Negativo',0):3d} ({vc.get('Negativo',0)/9.27:5.1f}%)")


if __name__ == "__main__":
    main()
