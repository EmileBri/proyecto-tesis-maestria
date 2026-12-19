#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fase 4 (Etapa 1): Prepara bundle con contexto corto en la entrada de alumnos
y evalúa TF-IDF LinearSVC (10-CV, v2a_ctx y v2b_ctx) localmente en CPU.

Objetivo experimental:
  Medir si entrenar e inferir incorporando el contexto del producto
  (`titulo_producto_en` + `descripcion_breve_en`, acotado a 28 palabras) en los
  modelos estudiantes explica la ligera ventaja previa de v1 en Oro 927 cuando v2
  solo veía el texto crudo de la reseña.
"""

from __future__ import annotations

import html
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
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parents[2]
DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_RES.mkdir(parents=True, exist_ok=True)

RUTA_PARTICION = DIR_DAT / "particion_pasto_v2.csv"
RUTA_CORPUS_52K = DIR_DAT / "corpus_limpio_pasto_v2_52k.csv"
RUTA_ORO_927 = DIR_DAT / "oro_927_con_contexto.csv"

SEMILLA = 42
FOLDS = 10
MAX_PALABRAS_CTX = 28
LABEL2ID = {"Negativo": 0, "Neutral": 1, "Positivo": 2}
ID2LABEL = {0: "Negativo", 1: "Neutral", 2: "Positivo"}

TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<\s*(?:br|p|div|li)\s*/?\s*>", flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")


def limpiar_texto(texto: object) -> str:
    """Normaliza entidades HTML, etiquetas residuales, URLs y espacios."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    s = html.unescape(html.unescape(str(texto)))
    if s.lower() == "nan":
        return ""
    s = BR_RE.sub(" ", s)
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)
    return WS_RE.sub(" ", s).strip()


def construir_ctx_corto(df: pd.DataFrame, max_palabras: int = MAX_PALABRAS_CTX) -> pd.Series:
    """Concatena título y viñetas breves saneadas, truncando a max_palabras."""
    tits = df["titulo_producto_en"].apply(limpiar_texto)
    brevs = df["descripcion_breve_en"].apply(limpiar_texto)
    out = []
    for tit, br in zip(tits, brevs):
        br_clean = br.lstrip("{").replace("}", "").replace(" | ", ", ").strip()
        if tit and br_clean:
            comb = f"{tit}. {br_clean}"
        else:
            comb = tit or br_clean
        palabras = comb.split()[:max_palabras]
        out.append(" ".join(palabras))
    return pd.Series(out, index=df.index)


def submuestrear_balanceado_indices(tr_idx: np.ndarray, y_dev: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Submuestreo dinámico 1:1:1 al mínimo de clase por pliegue."""
    rng = np.random.default_rng(seed)
    y_tr = y_dev[tr_idx]
    grupos = [tr_idx[y_tr == c] for c in (0, 1, 2)]
    min_c = min(len(g) for g in grupos)
    assert min_c > 0, "Clase vacía en entrenamiento"
    sel = [rng.choice(g, size=min_c, replace=False) for g in grupos]
    out = np.concatenate(sel)
    rng.shuffle(out)
    return out, int(min_c)


def main() -> None:
    t0 = time.perf_counter()
    print("=== FASE 4A: BUNDLE CON CONTEXTO EN ENTRADA + LINEA BASE LINEARSVC ===")

    part = pd.read_csv(RUTA_PARTICION)
    corp = pd.read_csv(RUTA_CORPUS_52K, usecols=["idx", "titulo_producto_en", "descripcion_breve_en"])
    oro = pd.read_csv(RUTA_ORO_927)

    assert len(part) == 52683 and len(corp) == 52683, f"Longitudes inesperadas: {len(part)} / {len(corp)}"
    assert set(part["idx"]).isdisjoint(set(oro["idx"])), "Fuga detectada con Oro 927"

    part_ctx = part.merge(corp, on="idx", how="inner")
    assert len(part_ctx) == 52683, f"Merge incompleto: {len(part_ctx)}"

    part_ctx["text_limpio"] = part_ctx["text_limpio"].fillna("").astype(str)
    part_ctx["ctx_corto"] = construir_ctx_corto(part_ctx, MAX_PALABRAS_CTX)
    assert part_ctx["ctx_corto"].str.len().gt(0).all(), "Hay filas sin ctx_corto en particion_pasto_v2_ctx"

    oro["text_limpio"] = oro["text_limpio"].fillna("").astype(str)
    oro["voto_humano_final"] = oro["voto_humano_final"].astype(str).str.strip().str.capitalize()
    oro["ctx_corto"] = construir_ctx_corto(oro, MAX_PALABRAS_CTX)
    assert oro["ctx_corto"].str.len().gt(0).all(), "Hay filas sin ctx_corto en Oro 927"

    cols_part_ctx = ["idx", "split", "fold", "label", "voto_ensamble_7b9b", "rating", "text_limpio", "ctx_corto"]
    ruta_part_ctx = DIR_DAT / "particion_pasto_v2_ctx.csv"
    part_ctx[cols_part_ctx].to_csv(ruta_part_ctx, index=False, encoding="utf-8-sig")

    ruta_oro_eval = DIR_DAT / "oro_927_ctx_eval.csv"
    oro[["idx", "pos", "voto_humano_final", "es_492_balanceado", "text_limpio", "ctx_corto"]].to_csv(
        ruta_oro_eval, index=False, encoding="utf-8-sig"
    )

    ruta_tar = DIR_DAT / "fase4_ctx_gpu_bundle.tar.gz"
    with tarfile.open(ruta_tar, "w:gz") as tar:
        tar.add(ruta_part_ctx, arcname="particion_pasto_v2_ctx.csv")
        tar.add(ruta_oro_eval, arcname="oro_927_ctx_eval.csv")

    print(
        f"✓ Bundle con contexto guardado: {ruta_tar.name} ({ruta_tar.stat().st_size / 1e6:.2f} MB) | "
        f"mediana palabras ctx={part_ctx['ctx_corto'].str.split().str.len().median():.0f}"
    )

    # Evaluación CPU de TF-IDF LinearSVC (10k, C=0.1) con contexto corto en entrada
    dev_df = part_ctx[part_ctx["split"] == "dev"].reset_index(drop=True)
    test_df = part_ctx[part_ctx["split"] == "test"].reset_index(drop=True)
    assert len(dev_df) == 42146 and len(test_df) == 10537

    x_dev_txt = (dev_df["text_limpio"] + " " + dev_df["ctx_corto"]).values
    y_dev = dev_df["label"].values.astype(np.int64)
    x_test_txt = (test_df["text_limpio"] + " " + test_df["ctx_corto"]).values
    y_test = test_df["label"].values.astype(np.int64)

    x_oro_ctx = (oro["text_limpio"] + " " + oro["ctx_corto"]).values
    x_oro_sin = oro["text_limpio"].values
    y_o927 = oro["voto_humano_final"].map(LABEL2ID).values.astype(np.int64)
    mask_492 = oro["es_492_balanceado"].astype(bool).values
    y_o492 = y_o927[mask_492]

    folds_indices = [
        (np.where(dev_df["fold"].values != fi)[0], np.where(dev_df["fold"].values == fi)[0])
        for fi in range(1, FOLDS + 1)
    ]

    def _run_svc(regimen: str, fold_i: int, tr_idx: np.ndarray, vl_idx: np.ndarray) -> dict:
        with threadpool_limits(limits=1):
            if regimen == "v2b_ctx":
                tr_use, min_c = submuestrear_balanceado_indices(tr_idx, y_dev, seed=SEMILLA + fold_i)
                cw = None
            else:
                tr_use, min_c = tr_idx, int(min(np.bincount(y_dev[tr_idx])))
                cw = "balanced"

            vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
            X_tr = vec.fit_transform(x_dev_txt[tr_use])
            X_vl = vec.transform(x_dev_txt[vl_idx])
            X_te = vec.transform(x_test_txt)
            X_o_ctx = vec.transform(x_oro_ctx)
            X_o_sin = vec.transform(x_oro_sin)

            clf = LinearSVC(C=0.10, class_weight=cw, max_iter=2000, random_state=SEMILLA + fold_i)
            clf.fit(X_tr, y_dev[tr_use])

            p_tr = clf.predict(X_tr)
            p_vl = clf.predict(X_vl)
            p_te = clf.predict(X_te)
            pr_ctx = softmax(clf.decision_function(X_o_ctx), axis=1).astype(np.float64)
            pr_sin = softmax(clf.decision_function(X_o_sin), axis=1).astype(np.float64)
            p_ctx = pr_ctx.argmax(axis=1)
            p_sin = pr_sin.argmax(axis=1)

            return {
                "fold": fold_i,
                "n_train": int(len(tr_use)),
                "min_c": int(min_c),
                "train_f1": float(f1_score(y_dev[tr_use], p_tr, average="macro")),
                "val_f1": float(f1_score(y_dev[vl_idx], p_vl, average="macro")),
                "test_f1": float(f1_score(y_test, p_te, average="macro")),
                "o927_ctx_f1": float(f1_score(y_o927, p_ctx, average="macro")),
                "o492_ctx_f1": float(f1_score(y_o492, p_ctx[mask_492], average="macro")),
                "o927_sin_f1": float(f1_score(y_o927, p_sin, average="macro")),
                "o492_sin_f1": float(f1_score(y_o492, p_sin[mask_492], average="macro")),
                "pr_ctx": pr_ctx,
                "pr_sin": pr_sin,
            }

    n_jobs = min(FOLDS, os.cpu_count() or 1)
    res_rows = []
    preds_df = oro[["idx", "pos", "voto_humano_final", "es_492_balanceado"]].copy()

    for reg in ("v2a_ctx", "v2b_ctx"):
        outs = Parallel(n_jobs=n_jobs)(
            delayed(_run_svc)(reg, fi, tr_i, vl_i) for fi, (tr_i, vl_i) in enumerate(folds_indices, 1)
        )
        pr_ctx_ens = np.mean([o["pr_ctx"] for o in outs], axis=0)
        pr_sin_ens = np.mean([o["pr_sin"] for o in outs], axis=0)
        y_ctx_ens = pr_ctx_ens.argmax(axis=1)
        y_sin_ens = pr_sin_ens.argmax(axis=1)

        slug = f"{reg}_svc"
        preds_df[f"pred_{slug}_ctx"] = [ID2LABEL[i] for i in y_ctx_ens]
        preds_df[f"pred_{slug}_sinctx"] = [ID2LABEL[i] for i in y_sin_ens]
        preds_df[f"conf_{slug}_ctx"] = np.round(pr_ctx_ens.max(axis=1), 5)

        row = {
            "regimen": reg,
            "modelo": "TF-IDF LinearSVC (10k, C=0.1)",
            "slug": slug,
            "n_train_fold": int(round(np.mean([o["n_train"] for o in outs]))),
            "train_f1_macro": round(float(np.mean([o["train_f1"] for o in outs])) * 100.0, 2),
            "val_f1_macro": round(float(np.mean([o["val_f1"] for o in outs])) * 100.0, 2),
            "val_f1_std": round(float(np.std([o["val_f1"] for o in outs], ddof=1)) * 100.0, 2),
            "test_f1_macro": round(float(np.mean([o["test_f1"] for o in outs])) * 100.0, 2),
            "oro927_ctx_f1_medio": round(float(np.mean([o["o927_ctx_f1"] for o in outs])) * 100.0, 2),
            "oro927_ctx_f1_ens10": round(float(f1_score(y_o927, y_ctx_ens, average="macro")) * 100.0, 2),
            "oro927_ctx_acc_ens10": round(float(accuracy_score(y_o927, y_ctx_ens)) * 100.0, 2),
            "oro927_ctx_kappa_ens10": round(float(cohen_kappa_score(y_o927, y_ctx_ens)), 4),
            "oro492_ctx_f1_ens10": round(float(f1_score(y_o492, y_ctx_ens[mask_492], average="macro")) * 100.0, 2),
            "oro927_sin_ctx_f1_ens10": round(float(f1_score(y_o927, y_sin_ens, average="macro")) * 100.0, 2),
            "oro927_sin_ctx_acc_ens10": round(float(accuracy_score(y_o927, y_sin_ens)) * 100.0, 2),
            "oro492_sin_ctx_f1_ens10": round(float(f1_score(y_o492, y_sin_ens[mask_492], average="macro")) * 100.0, 2),
        }
        res_rows.append(row)
        print(
            f"  [{slug}] Val={row['val_f1_macro']:.2f}% | Test={row['test_f1_macro']:.2f}% | "
            f"Oro927(ctx)={row['oro927_ctx_f1_ens10']:.2f}% (Acc={row['oro927_ctx_acc_ens10']:.2f}%) | "
            f"Oro927(sin_ctx)={row['oro927_sin_ctx_f1_ens10']:.2f}% | Oro492(ctx)={row['oro492_ctx_f1_ens10']:.2f}%"
        )

    pd.DataFrame(res_rows).to_csv(DIR_RES / "07_ablation_ctx_clasico_resumen.csv", index=False, encoding="utf-8-sig")
    preds_df.to_csv(DIR_RES / "07_ablation_ctx_clasico_oro927.csv", index=False, encoding="utf-8-sig")
    print(f"Listo Fase 4A en {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
