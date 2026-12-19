#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 3A (Pasto v2 — Local Mac CPU):
  1) Consolida las 52,683 pseudoetiquetas CON contexto de Fase 2B y audita cambios v1 -> v2.
  2) Construye la partición estratificada canónica de Pasto v2:
     80/20 (42,146 desarrollo / 10,537 prueba interna, semilla 42) + 10-fold StratifiedKFold
     con firma SHA-256 trazable y verificación estricta de 0 traslape frente al Oro 927.
  3) Entrena y evalúa los 3 clasificadores clásicos (TF-IDF LinearSVC, TF-IDF RL y
     TF-IDF ComplementNB) en ambos regímenes:
       - v2a: muestra natural desbalanceada (todos los casos del pliegue)
       - v2b: muestra balanceada 1:1:1 al mínimo por clase (min_c dinámico por pliegue)
     evaluando sobre Validación 10-CV, Prueba Interna común, Estándar de Oro 927/492
     y OOD 4,000 (4 familias agrícolas).
  4) Empaqueta el bundle compacto `datos/pasto_v2/fase3_gpu_bundle.tar.gz` para Colab GPU.
"""

import hashlib
import html
import json
import os
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parents[2]
DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_RES.mkdir(parents=True, exist_ok=True)

RUTA_CORPUS_52K = DIR_DAT / "corpus_limpio_pasto_v2_52k.csv"
RUTA_PSEUDO_52K = DIR_DAT / "pasto_v2_pseudoetiquetas_52k.csv.gz"
RUTA_ORO_927 = DIR_DAT / "oro_927_con_contexto.csv"
RUTA_OOD_4000 = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-04" / "03_EVALUACION_OOD_4FAMILIAS" / "muestra_ood_4000_etiquetada_completa.csv"

SEMILLA = 42
FOLDS = 10
CLASES = ["Negativo", "Neutral", "Positivo"]
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<\s*(?:br|p|div|li)\s*/?\s*>", flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")


def limpiar_texto(texto: str) -> str:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    s = html.unescape(html.unescape(str(texto)))
    s = BR_RE.sub(" ", s)
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)
    return WS_RE.sub(" ", s).strip()


def submuestrear_balanceado_indices(tr_idx: np.ndarray, y_dev: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Submuestrea dinámicamente al mínimo por clase (min_c) dentro de tr_idx sin hardcodear."""
    rng = np.random.default_rng(seed)
    y_tr = y_dev[tr_idx]
    grupos = [tr_idx[y_tr == c] for c in (0, 1, 2)]
    min_c = min(len(g) for g in grupos)
    assert min_c > 0, "Clase vacía en entrenamiento"
    sel = [rng.choice(g, size=min_c, replace=False) for g in grupos]
    out = np.concatenate(sel)
    rng.shuffle(out)
    return out, int(min_c)


def probs_desde_modelo(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X).astype(np.float64)
    dec = clf.decision_function(X)
    return softmax(dec, axis=1).astype(np.float64)


def main():
    t0 = time.perf_counter()
    print("=== FASE 3A PASTO v2: PARTICIÓN CANÓNICA v2 + CLÁSICOS (v2a DESBAL. vs v2b BAL. 1:1:1) ===")

    df_c = pd.read_csv(RUTA_CORPUS_52K)
    df_p = pd.read_csv(RUTA_PSEUDO_52K)
    df_oro = pd.read_csv(RUTA_ORO_927)
    df_ood = pd.read_csv(RUTA_OOD_4000)

    assert len(df_c) == 52683 and len(df_p) == 52683, f"Longitudes inesperadas: {len(df_c)} vs {len(df_p)}"
    assert (df_c["idx"].values == df_p["idx"].values).all(), "Desalineación de idx entre corpus y pseudoetiquetas"
    for col in ("qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta", "voto_ensamble_7b9b", "concordancia_7b9b"):
        assert df_p[col].notna().all(), f"Nulos detectados en {col}"
    assert set(df_c["idx"]).isdisjoint(set(df_oro["idx"])), "FUGA detectada con Oro 927!"

    df = df_c.merge(
        df_p[[
            "idx", "qwen_7b_etiqueta", "llama_8b_etiqueta", "gemma_9b_etiqueta",
            "qwen_7b_prob_positivo", "qwen_7b_prob_neutral", "qwen_7b_prob_negativo",
            "llama_8b_prob_positivo", "llama_8b_prob_neutral", "llama_8b_prob_negativo",
            "gemma_9b_prob_positivo", "gemma_9b_prob_neutral", "gemma_9b_prob_negativo",
            "voto_ensamble_7b9b", "concordancia_7b9b",
        ]],
        on="idx",
        how="inner",
    )
    df["voto_ensamble_7b9b"] = df["voto_ensamble_7b9b"].astype(str).str.strip().str.capitalize()
    df["v1_voto_ensamble_7b9b"] = df["v1_voto_ensamble_7b9b"].astype(str).str.strip().str.capitalize()
    df["label"] = df["voto_ensamble_7b9b"].map(LABEL2ID)
    assert df["label"].notna().all()

    # 1. Auditoría v1 vs v2 sobre las 52,683 reseñas limpias
    vc_v1 = df["v1_voto_ensamble_7b9b"].value_counts()
    vc_v2 = df["voto_ensamble_7b9b"].value_counts()
    un_v1 = (df["v1_concordancia_7b9b"] == "3/3").mean() * 100.0
    un_v2 = (df["concordancia_7b9b"] == "3/3").mean() * 100.0
    emp_v2 = int((df["concordancia_7b9b"] == "empate_3vias").sum())
    tasa_cambio = (df["v1_voto_ensamble_7b9b"] != df["voto_ensamble_7b9b"]).mean() * 100.0

    aud_rows = []
    for cls in ("Positivo", "Neutral", "Negativo"):
        aud_rows.append({
            "clase": cls,
            "v1_conteo": int(vc_v1.get(cls, 0)),
            "v1_pct": round(vc_v1.get(cls, 0) / len(df) * 100, 2),
            "v2_conteo": int(vc_v2.get(cls, 0)),
            "v2_pct": round(vc_v2.get(cls, 0) / len(df) * 100, 2),
            "delta_pp": round((vc_v2.get(cls, 0) - vc_v1.get(cls, 0)) / len(df) * 100, 2),
        })
    df_aud_p = pd.DataFrame(aud_rows)
    df_aud_p.to_csv(DIR_RES / "03_auditoria_pseudoetiquetas_52k_v1_vs_v2.csv", index=False, encoding="utf-8-sig")
    print("\n--- Distribución 52,683 pseudoetiquetas (v1 sin ctx vs v2 con ctx) ---")
    print(df_aud_p.to_string(index=False))
    print(f"Unanimidad 3/3: v1={un_v1:.2f}% -> v2={un_v2:.2f}% ({un_v2-un_v1:+.2f} pp) | Empates 3-vías v2={emp_v2} | Cambios v1->v2={tasa_cambio:.2f}%")

    # 2. Partición canónica 80/20 + 10-fold StratifiedKFold sobre Pasto v2
    dev_df, test_df = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEMILLA)
    dev_df = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    dev_df["split"] = "dev"
    test_df["split"] = "test"
    test_df["fold"] = 0

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEMILLA)
    folds_indices = list(skf.split(dev_df, dev_df["label"]))
    fold_arr = np.zeros(len(dev_df), dtype=int)
    hasher = hashlib.sha256()
    for fi, (_, vl_idx) in enumerate(folds_indices, 1):
        fold_arr[vl_idx] = fi
        hasher.update(vl_idx.tobytes())
    dev_df["fold"] = fold_arr
    sha_v2 = hasher.hexdigest()

    min_c_dev = int(dev_df["label"].value_counts().min())
    min_c_fold_sample = int(min(np.bincount(dev_df["label"].values[folds_indices[0][0]])))

    meta_part = {
        "n_total_limpio": int(len(df)),
        "n_dev": int(len(dev_df)),
        "n_test_interno": int(len(test_df)),
        "n_oro_927": int(len(df_oro)),
        "n_oro_492": int(df_oro["es_492_balanceado"].sum()),
        "semilla": SEMILLA,
        "folds": FOLDS,
        "sha256_10folds_pasto_v2": sha_v2,
        "v2_distribucion_dev": dev_df["voto_ensamble_7b9b"].value_counts().to_dict(),
        "v2_unanimidad_3de3_pct": round(un_v2, 2),
        "v1_unanimidad_3de3_pct": round(un_v1, 2),
        "v2b_min_c_por_clase_en_dev": min_c_dev,
        "v2b_min_c_por_clase_en_fold_train": min_c_fold_sample,
        "v2b_total_train_por_fold": min_c_fold_sample * 3,
    }
    with open(DIR_RES / "03_metadatos_particion_pasto_v2.json", "w", encoding="utf-8") as f:
        json.dump(meta_part, f, indent=2, ensure_ascii=False)

    part_df = pd.concat([dev_df, test_df], ignore_index=True)
    cols_part = ["idx", "split", "fold", "label", "voto_ensamble_7b9b", "concordancia_7b9b", "v1_voto_ensamble_7b9b", "rating", "text_limpio"]
    part_df[cols_part].to_csv(DIR_DAT / "particion_pasto_v2.csv", index=False, encoding="utf-8-sig")

    # Preparar OOD 4,000 con el mismo saneado HTML de v2
    df_ood_clean = df_ood[["ood_id", "familia_corta", "tipo_dominio", "rating", "voto_ensamble_7b9b", "text"]].copy()
    df_ood_clean["text_limpio"] = df_ood_clean["text"].fillna("").astype(str).apply(limpiar_texto)
    df_ood_clean["voto_ensamble_7b9b"] = df_ood_clean["voto_ensamble_7b9b"].astype(str).str.strip().str.capitalize()
    df_ood_clean["label"] = df_ood_clean["voto_ensamble_7b9b"].map(LABEL2ID)
    df_ood_clean.to_csv(DIR_DAT / "ood_4000_limpio.csv", index=False, encoding="utf-8-sig")

    # Empaquetar bundle compacto para Fase 3B Colab GPU
    ruta_tar = DIR_DAT / "fase3_gpu_bundle.tar.gz"
    with tarfile.open(ruta_tar, "w:gz") as tar:
        tar.add(DIR_DAT / "particion_pasto_v2.csv", arcname="particion_pasto_v2.csv")
        tar.add(RUTA_ORO_927, arcname="oro_927_con_contexto.csv")
        tar.add(DIR_DAT / "ood_4000_limpio.csv", arcname="ood_4000_limpio.csv")
    print(f"✓ Partición v2 guardada (dev={len(dev_df):,}, test={len(test_df):,}, SHA-256={sha_v2[:16]}...)")
    print(f"✓ Régimen v2b balanceado 1:1:1 por fold: {min_c_fold_sample:,}/clase = {min_c_fold_sample*3:,} reseñas/fold")
    print(f"✓ Bundle GPU creado: {ruta_tar.name} ({ruta_tar.stat().st_size/1e6:.1f} MB)")

    # 3. Entrenamiento 10-CV de los 3 modelos clásicos en v2a y v2b
    textos_dev = dev_df["text_limpio"].fillna("").astype(str).values
    y_dev = dev_df["label"].values
    textos_test = test_df["text_limpio"].fillna("").astype(str).values
    y_test = test_df["label"].values

    df_oro["voto_humano_final"] = df_oro["voto_humano_final"].astype(str).str.strip().str.capitalize()
    textos_o927 = df_oro["text_limpio"].fillna("").astype(str).values
    y_o927 = df_oro["voto_humano_final"].map(LABEL2ID).values
    mask_492 = df_oro["es_492_balanceado"].astype(bool).values
    y_o492 = y_o927[mask_492]

    textos_ood = df_ood_clean["text_limpio"].fillna("").astype(str).values
    y_ood = df_ood_clean["label"].values
    mask_ood3 = (df_ood_clean["tipo_dominio"] == "OOD").values

    modelos_clasicos = [
        ("TF-IDF LinearSVC (10k, C=0.1)", "svc", 10000, 0.10),
        ("TF-IDF RL (25k, C=0.5)", "rl", 25000, 0.50),
        ("TF-IDF ComplementNB (10k, a=0.5)", "cnb", 10000, 0.50),
    ]

    regimenes = ["v2a_desbalanceada", "v2b_balanceada"]
    registros_folds = []
    resumen_rows = []
    preds_oro927 = df_oro[["idx", "pos", "voto_humano_final", "es_492_balanceado"]].copy()
    preds_ood = df_ood_clean[["ood_id", "familia_corta", "tipo_dominio", "voto_ensamble_7b9b"]].copy()

    def _correr_fold(regimen, nom_m, tipo_m, mf, param, fold_i, tr_idx, vl_idx):
        with threadpool_limits(limits=1):
            if regimen == "v2b_balanceada":
                tr_use, min_c = submuestrear_balanceado_indices(tr_idx, y_dev, seed=SEMILLA + fold_i)
                cw = None
            else:
                tr_use, min_c = tr_idx, int(min(np.bincount(y_dev[tr_idx])))
                cw = "balanced"

            vec = TfidfVectorizer(max_features=mf, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
            X_tr = vec.fit_transform(textos_dev[tr_use])
            X_vl = vec.transform(textos_dev[vl_idx])
            X_te = vec.transform(textos_test)
            X_927 = vec.transform(textos_o927)
            X_ood = vec.transform(textos_ood)

            if tipo_m == "svc":
                clf = LinearSVC(C=param, class_weight=cw, max_iter=2000, random_state=SEMILLA + fold_i)
            elif tipo_m == "rl":
                clf = LogisticRegression(C=param, class_weight=cw, max_iter=800, random_state=SEMILLA + fold_i)
            else:
                clf = ComplementNB(alpha=param)

            clf.fit(X_tr, y_dev[tr_use])

            p_tr = clf.predict(X_tr)
            p_vl = clf.predict(X_vl)
            p_te = clf.predict(X_te)
            p_927 = clf.predict(X_927)
            p_ood = clf.predict(X_ood)

            pr_927 = probs_desde_modelo(clf, X_927)
            pr_ood = probs_desde_modelo(clf, X_ood)

            return {
                "fold": fold_i,
                "n_train": int(len(tr_use)),
                "min_c_train": int(min_c),
                "train_f1": float(f1_score(y_dev[tr_use], p_tr, average="macro")),
                "val_f1": float(f1_score(y_dev[vl_idx], p_vl, average="macro")),
                "test_f1": float(f1_score(y_test, p_te, average="macro")),
                "oro492_f1": float(f1_score(y_o492, p_927[mask_492], average="macro")),
                "oro927_f1": float(f1_score(y_o927, p_927, average="macro")),
                "oro927_acc": float(accuracy_score(y_o927, p_927)),
                "ood3_f1": float(f1_score(y_ood[mask_ood3], p_ood[mask_ood3], average="macro")),
                "pr_927": pr_927,
                "pr_ood": pr_ood,
            }

    n_jobs = min(FOLDS, os.cpu_count() or 1)
    print(f"\nEntrenando 3 clásicos x 2 regímenes x 10 folds (n_jobs={n_jobs})...")
    for reg in regimenes:
        for nom_m, tipo_m, mf, param in modelos_clasicos:
            tm = time.perf_counter()
            outs = Parallel(n_jobs=n_jobs)(
                delayed(_correr_fold)(reg, nom_m, tipo_m, mf, param, fi, tr_idx, vl_idx)
                for fi, (tr_idx, vl_idx) in enumerate(folds_indices, 1)
            )
            prob_927_ens = np.mean([o["pr_927"] for o in outs], axis=0)
            prob_ood_ens = np.mean([o["pr_ood"] for o in outs], axis=0)
            pred_927_ens = prob_927_ens.argmax(axis=1)
            pred_ood_ens = prob_ood_ens.argmax(axis=1)

            slug = f"{reg}_{tipo_m}"
            preds_oro927[f"pred_{slug}"] = [ID2LABEL[i] for i in pred_927_ens]
            preds_oro927[f"conf_{slug}"] = np.round(prob_927_ens.max(axis=1), 5)
            preds_oro927[f"pneg_{slug}"] = np.round(prob_927_ens[:, 0], 5)
            preds_oro927[f"pneu_{slug}"] = np.round(prob_927_ens[:, 1], 5)
            preds_oro927[f"ppos_{slug}"] = np.round(prob_927_ens[:, 2], 5)
            preds_ood[f"pred_{slug}"] = [ID2LABEL[i] for i in pred_ood_ens]

            for o in outs:
                registros_folds.append({
                    "regimen": reg,
                    "modelo": nom_m,
                    "fold": o["fold"],
                    "n_train": o["n_train"],
                    "train_f1_macro": o["train_f1"],
                    "val_f1_macro": o["val_f1"],
                    "test_f1_macro": o["test_f1"],
                    "oro492_f1_macro": o["oro492_f1"],
                    "oro927_f1_macro": o["oro927_f1"],
                    "oro927_acc": o["oro927_acc"],
                    "ood3_f1_macro": o["ood3_f1"],
                    "brecha_train_val": o["train_f1"] - o["val_f1"],
                })

            ens_927_f1 = float(f1_score(y_o927, pred_927_ens, average="macro"))
            ens_927_acc = float(accuracy_score(y_o927, pred_927_ens))
            ens_927_kap = float(cohen_kappa_score(y_o927, pred_927_ens))
            ens_492_f1 = float(f1_score(y_o492, pred_927_ens[mask_492], average="macro"))
            ens_ood3_f1 = float(f1_score(y_ood[mask_ood3], pred_ood_ens[mask_ood3], average="macro"))

            row_r = {
                "regimen": reg,
                "modelo": nom_m,
                "slug": slug,
                "n_train_fold": int(np.mean([o["n_train"] for o in outs])),
                "train_f1_macro": round(float(np.mean([o["train_f1"] for o in outs])) * 100, 2),
                "val_f1_macro": round(float(np.mean([o["val_f1"] for o in outs])) * 100, 2),
                "val_f1_std": round(float(np.std([o["val_f1"] for o in outs], ddof=1)) * 100, 2),
                "test_f1_macro": round(float(np.mean([o["test_f1"] for o in outs])) * 100, 2),
                "oro492_f1_medio": round(float(np.mean([o["oro492_f1"] for o in outs])) * 100, 2),
                "oro492_f1_ensamble10": round(ens_492_f1 * 100, 2),
                "oro927_f1_medio": round(float(np.mean([o["oro927_f1"] for o in outs])) * 100, 2),
                "oro927_f1_ensamble10": round(ens_927_f1 * 100, 2),
                "oro927_acc_ensamble10": round(ens_927_acc * 100, 2),
                "oro927_kappa_ensamble10": round(ens_927_kap, 4),
                "ood3_f1_ensamble10": round(ens_ood3_f1 * 100, 2),
                "brecha_train_val": round(float(np.mean([o["train_f1"] - o["val_f1"] for o in outs])) * 100, 2),
            }
            resumen_rows.append(row_r)
            print(
                f"  ✓ [{reg:17s}] {nom_m:32s} | Val={row_r['val_f1_macro']:5.2f}% | Test={row_r['test_f1_macro']:5.2f}% | "
                f"Oro927(10F)={row_r['oro927_f1_ensamble10']:5.2f}% | Oro492(10F)={row_r['oro492_f1_ensamble10']:5.2f}% | "
                f"OOD3={row_r['ood3_f1_ensamble10']:5.2f}% ({time.perf_counter()-tm:.1f}s)"
            )

    pd.DataFrame(registros_folds).to_csv(DIR_RES / "04_clasicos_10folds_v2a_v2b.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(resumen_rows).to_csv(DIR_RES / "04_clasicos_resumen_v2a_v2b.csv", index=False, encoding="utf-8-sig")
    preds_oro927.to_csv(DIR_RES / "04_clasicos_predicciones_oro927.csv", index=False, encoding="utf-8-sig")
    preds_ood.to_csv(DIR_RES / "04_clasicos_predicciones_ood4000.csv", index=False, encoding="utf-8-sig")
    print(f"\n✓ FASE 3A CLÁSICOS COMPLETADA en {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
