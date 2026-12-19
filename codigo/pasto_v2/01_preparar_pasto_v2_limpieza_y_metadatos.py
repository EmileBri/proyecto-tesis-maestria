#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 1 (Pasto v2 — Metodología Mejorada):
Replica sobre 'Seeds - Grasses' (58,108 reseñas) el preprocesamiento estricto y la
extracción de metadatos de producto (title, features, description) diseñados para
Vegetales, manteniendo 100% intacto el Estándar de Oro humano oficial (n=927 y n=492)
y sin modificar ningún archivo canónico de la etapa v1.

Salidas:
  - datos/pasto_v2/meta_productos_pasto.csv
  - datos/pasto_v2/oro_927_con_contexto.csv
  - datos/pasto_v2/corpus_limpio_pasto_v2_52k.csv
  - resultados/pasto_v2/01_auditoria_limpieza_pasto_v2.csv
"""

import html
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RUTA_JSON_LOCAL = RAIZ / "datos" / "etiquetados" / "resenas_llm_local_3clases.json"
RUTA_CSV_7B9B = RAIZ / "datos" / "etiquetados" / "linea_base_estudiantes_7b_9b.csv"
RUTA_ORO_927 = RAIZ / "resultados" / "estandar_oro" / "estandar_oro_927.csv"
RUTA_ORO_492 = RAIZ / "resultados" / "estandar_oro" / "muestra_balanceada.csv"
RUTA_CSV_AMPLIADO = RAIZ / "datos" / "procesados" / "dataset_tesis_ampliado.csv"
RUTA_7Z = RAIZ / "datos" / "originales" / "amazon" / "full_patio_lawn_garden.7z"

DIR_DAT = RAIZ / "datos" / "pasto_v2"
DIR_RES = RAIZ / "resultados" / "pasto_v2"
DIR_DAT.mkdir(parents=True, exist_ok=True)
DIR_RES.mkdir(parents=True, exist_ok=True)

TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<\s*(?:br|p|div|li)\s*/?\s*>", flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
PALABRA_ALFA_RE = re.compile(r"[A-Za-z]{2,}")
LETRAS_RE = re.compile(r"[A-Za-z]")
HTML_DETECT_RE = re.compile(r"<[^>]+>|&(?:amp|quot|lt|gt|#\d+|nbsp);", flags=re.IGNORECASE)


def limpiar_texto(texto: str) -> str:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    s = str(texto)
    s = html.unescape(html.unescape(s))
    s = BR_RE.sub(" ", s)
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)
    return WS_RE.sub(" ", s).strip()


def recortar_en_limite(texto: str, max_chars: int) -> str:
    if len(texto) <= max_chars:
        return texto
    corte = texto[:max_chars]
    for sep in (". ", "; ", " | "):
        pos = corte.rfind(sep)
        if pos >= int(max_chars * 0.55):
            return corte[: pos + (1 if sep == ". " else 0)].strip()
    esp = corte.rfind(" ")
    if esp >= int(max_chars * 0.6):
        return corte[:esp].strip() + "..."
    return corte.strip() + "..."


def construir_descripciones(title: str, features: list, description: list, store: str, categories: list) -> tuple[str, str]:
    feats_limp = []
    seen = set()
    for f in (features or []):
        fl = limpiar_texto(f)
        if len(fl) >= 4 and fl.lower() not in seen:
            feats_limp.append(fl)
            seen.add(fl.lower())

    desc_limp = []
    for d in (description or []):
        dl = limpiar_texto(d)
        if len(dl) >= 4 and dl.lower() not in seen:
            desc_limp.append(dl)
            seen.add(dl.lower())

    if feats_limp:
        breve = recortar_en_limite(" | ".join(feats_limp[:2]), 220)
    elif desc_limp:
        breve = recortar_en_limite(" ".join(desc_limp), 220)
    else:
        cat_txt = " > ".join(categories[-2:]) if categories else "Grass Seeds & Lawn Care"
        marca = f"Brand: {store}. " if store else ""
        breve = recortar_en_limite(f"{marca}Category: {cat_txt}.", 220)

    bloques = []
    if desc_limp:
        bloques.append(" ".join(desc_limp))
    if feats_limp:
        bloques.append("Key features: " + " | ".join(feats_limp))
    if not bloques:
        cat_txt = " > ".join(categories[-3:]) if categories else "Grass Seeds & Lawn Care"
        marca = f"Store: {store}. " if store else ""
        bloques.append(f"{marca}Category: {cat_txt}.")
    larga = recortar_en_limite(" ".join(bloques), 1000)

    return breve, larga


def extraer_metadatos_streaming(asins_objetivo: set[str]) -> pd.DataFrame:
    print(f"[2/5] Extrayendo metadatos de {len(asins_objetivo):,} parent_asin en streaming desde {RUTA_7Z.name}...")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["bsdtar", "-xOf", str(RUTA_7Z), "meta_Patio_Lawn_and_Garden.jsonl"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
    )

    hallados = {}
    leidas = 0
    for raw_line in proc.stdout:
        leidas += 1
        if b'"parent_asin"' not in raw_line:
            continue
        try:
            obj = json.loads(raw_line)
        except Exception:
            continue
        pasin = obj.get("parent_asin")
        if pasin in asins_objetivo and pasin not in hallados:
            title_c = limpiar_texto(obj.get("title", ""))
            store_c = limpiar_texto(obj.get("store", ""))
            feats = obj.get("features") if isinstance(obj.get("features"), list) else []
            desc = obj.get("description") if isinstance(obj.get("description"), list) else []
            cats = obj.get("categories") if isinstance(obj.get("categories"), list) else []
            breve, larga = construir_descripciones(title_c, feats, desc, store_c, cats)
            hallados[pasin] = {
                "parent_asin": pasin,
                "meta_title_en": title_c,
                "meta_store": store_c,
                "tiene_features": len([x for x in feats if limpiar_texto(x)]) > 0,
                "tiene_description": len([x for x in desc if limpiar_texto(x)]) > 0,
                "n_features": len([x for x in feats if limpiar_texto(x)]),
                "descripcion_breve_en": breve,
                "descripcion_larga_en": larga,
            }
            if len(hallados) == len(asins_objetivo):
                break
        if leidas % 250000 == 0:
            print(f"    ... {leidas:,} líneas | encontrados {len(hallados):,}/{len(asins_objetivo):,} ({time.perf_counter()-t0:.1f}s)")

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()

    dt = time.perf_counter() - t0
    print(f"  ✓ Metadatos extraídos: {len(hallados):,}/{len(asins_objetivo):,} productos en {dt:.1f}s ({leidas:,} registros escaneados)")
    return pd.DataFrame(list(hallados.values()))


def main():
    t_ini = time.perf_counter()
    print("=== FASE 1 PASTO v2: METADATOS, LIMPIEZA ESTRICTA Y PRESERVACIÓN DEL ORO 927 ===")

    # 1. Cargar 58,108 reseñas de Seeds - Grasses + etiquetas v1 7B-9B + Oro 927/492
    print("[1/5] Cargando corpus canónico Seeds - Grasses (58,108) y Estándar de Oro (927 / 492)...")
    with open(RUTA_JSON_LOCAL, "r", encoding="utf-8") as f:
        df_json = pd.DataFrame(json.load(f))[["idx", "parent_asin", "asin", "user_id", "rating_orig", "text"]]
    df_json = df_json.rename(columns={"text": "text_json", "rating_orig": "rating"})

    df_v1 = pd.read_csv(RUTA_CSV_7B9B)
    df_v1 = df_v1.rename(columns={
        "text": "text_v1_csv",
        "qwen_7b_etiqueta": "v1_qwen_7b",
        "qwen_7b_prob_positivo": "v1_qwen_prob_pos",
        "qwen_7b_prob_neutral": "v1_qwen_prob_neu",
        "qwen_7b_prob_negativo": "v1_qwen_prob_neg",
        "llama_8b_etiqueta": "v1_llama_8b",
        "gemma_9b_etiqueta": "v1_gemma_9b",
        "gemma_9b_prob_positivo": "v1_gemma_prob_pos",
        "gemma_9b_prob_neutral": "v1_gemma_prob_neu",
        "gemma_9b_prob_negativo": "v1_gemma_prob_neg",
        "voto_ensamble_alumnos": "v1_voto_ensamble_7b9b",
        "concordancia_alumnos": "v1_concordancia_7b9b",
    })

    df_all = df_json.merge(df_v1, on="idx", how="inner")
    assert len(df_all) == 58108, f"Esperadas 58,108 filas, obtenidas {len(df_all)}"
    # Texto original completo: preferir CSV 7B-9B y recuperar 17 nulos desde JSON (como convención canónica)
    df_all["text_original"] = df_all["text_v1_csv"].fillna(df_all["text_json"]).fillna("").astype(str)

    oro927 = pd.read_csv(RUTA_ORO_927)
    oro492 = pd.read_csv(RUTA_ORO_492)
    assert len(oro927) == 927, f"Esperados 927 en Oro oficial, obtenidos {len(oro927)}"
    assert len(oro492) == 492, f"Esperados 492 en Oro balanceado, obtenidos {len(oro492)}"
    oro_ids = set(oro927["idx"].tolist())
    bal_ids = set(oro492["idx"].tolist())
    assert bal_ids.issubset(oro_ids), "muestra_balanceada.csv debe ser subconjunto exacto de estandar_oro_927.csv"

    # 2. Extraer metadatos ricos de los 2,136 parent_asin desde el .7z
    asins_set = set(df_all["parent_asin"].dropna().astype(str).unique())
    df_meta = extraer_metadatos_streaming(asins_set)

    # Respaldo de product_title desde dataset_tesis_ampliado solo si faltara algún título
    amp_titles = (
        pd.read_csv(RUTA_CSV_AMPLIADO, usecols=["parent_asin", "product_title", "categories"], low_memory=False)
        .query("parent_asin in @asins_set")
        .drop_duplicates("parent_asin")
    )
    df_meta = amp_titles.merge(df_meta, on="parent_asin", how="left")
    df_meta["titulo_producto_en"] = df_meta["meta_title_en"].fillna("").astype(str)
    sin_tit = df_meta["titulo_producto_en"].str.len() == 0
    df_meta.loc[sin_tit, "titulo_producto_en"] = df_meta.loc[sin_tit, "product_title"].fillna("").astype(str).apply(limpiar_texto)

    falta_breve = df_meta["descripcion_breve_en"].isna() | (df_meta["descripcion_breve_en"].astype(str).str.strip() == "")
    df_meta.loc[falta_breve, "descripcion_breve_en"] = "Category: " + df_meta.loc[falta_breve, "categories"].fillna("Grass Seeds").astype(str)
    falta_larga = df_meta["descripcion_larga_en"].isna() | (df_meta["descripcion_larga_en"].astype(str).str.strip() == "")
    df_meta.loc[falta_larga, "descripcion_larga_en"] = df_meta.loc[falta_larga, "descripcion_breve_en"]
    df_meta["tiene_features"] = df_meta["tiene_features"].fillna(False).astype(bool)
    df_meta["tiene_description"] = df_meta["tiene_description"].fillna(False).astype(bool)
    df_meta["n_features"] = df_meta["n_features"].fillna(0).astype(int)

    df_meta.to_csv(DIR_DAT / "meta_productos_pasto.csv", index=False, encoding="utf-8-sig")
    cob_real = (df_meta["tiene_features"] | df_meta["tiene_description"]).mean() * 100
    print(f"  ✓ Cobertura metadatos: {len(df_meta):,}/{len(asins_set):,} | features={df_meta['tiene_features'].mean()*100:.2f}% | desc={df_meta['tiene_description'].mean()*100:.2f}% | real={cob_real:.2f}%")

    cols_meta = ["parent_asin", "titulo_producto_en", "descripcion_breve_en", "descripcion_larga_en", "tiene_features", "tiene_description", "n_features"]
    df_all = df_all.merge(df_meta[cols_meta], on="parent_asin", how="left")

    # 3. Separar PRIMERO el Estándar de Oro 927 (SE CONSERVAN TODOS LOS 927 SIN FILTRAR)
    print("[3/5] Construyendo tabla del Estándar de Oro (927 / 492) con contexto de producto...")
    df_oro = oro927[["pos", "idx", "voto_humano_final", "acuerdo_humano", "adjudicado", "rating", "text"]].rename(
        columns={"text": "text_oro_oficial", "rating": "rating_oro"}
    ).merge(
        df_all.drop(columns=["rating"]), on="idx", how="left"
    )
    assert len(df_oro) == 927, f"Error al unir Oro 927: {len(df_oro)}"
    df_oro["voto_humano_final"] = df_oro["voto_humano_final"].astype(str).str.strip().str.capitalize()
    df_oro["es_492_balanceado"] = df_oro["idx"].isin(bal_ids)
    assert int(df_oro["es_492_balanceado"].sum()) == 492

    raw_oro = df_oro["text_oro_oficial"].fillna(df_oro["text_original"]).fillna("").astype(str)
    df_oro["tuvo_html"] = raw_oro.str.contains(HTML_DETECT_RE)
    df_oro["text_limpio"] = raw_oro.apply(limpiar_texto)
    # Salvaguarda: si alguna reseña del Oro quedara vacía tras limpiar URL/símbolos, conservar raw_oro.strip()
    vacio_oro = df_oro["text_limpio"].str.len() == 0
    if vacio_oro.any():
        print(f"  [aviso] {int(vacio_oro.sum())} fila(s) en Oro 927 quedaban vacías al limpiar; se conserva texto original.")
        df_oro.loc[vacio_oro, "text_limpio"] = raw_oro[vacio_oro].str.strip()

    pa_oro = df_oro["text_limpio"].apply(lambda s: len(PALABRA_ALFA_RE.findall(s)))
    ca_oro = df_oro["text_limpio"].apply(lambda s: len(LETRAS_RE.findall(s)))
    df_oro["n_palabras_alfa"] = pa_oro
    df_oro["es_ultracorto"] = (pa_oro < 3) | (ca_oro < 12)
    df_oro = df_oro.rename(columns={"rating_oro": "rating"})

    cols_oro_out = [
        "pos", "idx", "parent_asin", "rating", "voto_humano_final", "acuerdo_humano", "adjudicado",
        "es_492_balanceado", "tuvo_html", "es_ultracorto", "n_palabras_alfa",
        "text_oro_oficial", "text_limpio",
        "titulo_producto_en", "descripcion_breve_en", "descripcion_larga_en",
        "tiene_features", "tiene_description",
        "v1_qwen_7b", "v1_llama_8b", "v1_gemma_9b", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b",
        "v1_qwen_prob_pos", "v1_qwen_prob_neu", "v1_qwen_prob_neg",
        "v1_gemma_prob_pos", "v1_gemma_prob_neu", "v1_gemma_prob_neg",
    ]
    df_oro[cols_oro_out].to_csv(DIR_DAT / "oro_927_con_contexto.csv", index=False, encoding="utf-8-sig")
    print(
        f"  ✓ Oro 927 guardado: {len(df_oro)} filas ({int(df_oro['es_492_balanceado'].sum())} en 492) | "
        f"HTML saneado={int(df_oro['tuvo_html'].sum())} | ultracortas preservadas={int(df_oro['es_ultracorto'].sum())}"
    )

    # 4. Limpieza estricta de las 57,181 reseñas de entrenamiento/prueba interna (idéntica a Vegetales)
    print("[4/5] Aplicando las 5 reglas estrictas de limpieza sobre las 57,181 reseñas no-Oro...")
    df_tr = df_all[~df_all["idx"].isin(oro_ids)].copy().reset_index(drop=True)
    assert len(df_tr) == 57181, f"Esperadas 57,181 no-Oro, obtenidas {len(df_tr)}"

    auditoria = [{
        "paso": "0_pool_no_oro_seeds_grasses",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": 0,
        "porcentaje_retenido": 100.0,
        "motivo": "Corpus completo Seeds - Grasses excluyendo el Estándar de Oro 927",
    }]

    raw_tr = df_tr["text_original"].fillna("").astype(str)
    n_html_tr = int(raw_tr.str.contains(HTML_DETECT_RE).sum())
    df_tr["tuvo_html"] = raw_tr.str.contains(HTML_DETECT_RE)
    df_tr["text_limpio"] = raw_tr.apply(limpiar_texto)

    # Paso 1: Vacíos / nulos
    m1 = df_tr["text_limpio"].str.len() == 0
    e1 = int(m1.sum())
    df_tr = df_tr[~m1].copy()
    auditoria.append({
        "paso": "1_eliminar_vacios_y_nulos",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": e1,
        "porcentaje_retenido": round(len(df_tr) / 57181 * 100, 2),
        "motivo": "Texto nulo o vacío tras remover HTML/URLs",
    })

    # Paso 2: Duplicados exactos (usuario + producto + texto normalizado)
    df_tr["_tn"] = df_tr["text_limpio"].str.lower()
    m2 = df_tr.duplicated(subset=["user_id", "parent_asin", "_tn"], keep="first")
    e2 = int(m2.sum())
    df_tr = df_tr[~m2].copy()
    auditoria.append({
        "paso": "2_eliminar_duplicados_usuario_producto_texto",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": e2,
        "porcentaje_retenido": round(len(df_tr) / 57181 * 100, 2),
        "motivo": "Reseña duplicada exacta por usuario y producto",
    })

    # Paso 3: Solo emojis o símbolos (0 palabras alfabéticas)
    pa = df_tr["text_limpio"].apply(lambda s: len(PALABRA_ALFA_RE.findall(s)))
    ca = df_tr["text_limpio"].apply(lambda s: len(LETRAS_RE.findall(s)))
    df_tr["n_palabras_alfa"] = pa
    df_tr["n_chars_alfa"] = ca
    m3 = pa == 0
    e3 = int(m3.sum())
    df_tr = df_tr[~m3].copy()
    auditoria.append({
        "paso": "3_eliminar_solo_emojis_o_simbolos",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": e3,
        "porcentaje_retenido": round(len(df_tr) / 57181 * 100, 2),
        "motivo": "Solo emojis, números o signos sin palabras alfabéticas",
    })

    # Paso 4: Comentarios ultracortos (< 3 palabras alfabéticas o < 12 letras)
    m4 = (df_tr["n_palabras_alfa"] < 3) | (df_tr["n_chars_alfa"] < 12)
    e4 = int(m4.sum())
    df_tr = df_tr[~m4].copy()
    auditoria.append({
        "paso": "4_eliminar_ultracortos_menor_3_palabras_o_12_letras",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": e4,
        "porcentaje_retenido": round(len(df_tr) / 57181 * 100, 2),
        "motivo": "Comentarios demasiado breves sin señal semántica (< 3 palabras o < 12 letras)",
    })

    # Paso 5: Rating válido en {1..5}
    m5 = ~df_tr["rating"].isin([1, 2, 3, 4, 5, 1.0, 2.0, 3.0, 4.0, 5.0])
    e5 = int(m5.sum())
    df_tr = df_tr[~m5].copy()
    auditoria.append({
        "paso": "5_validar_calificacion_1_a_5",
        "registros_restantes": len(df_tr),
        "eliminados_en_paso": e5,
        "porcentaje_retenido": round(len(df_tr) / 57181 * 100, 2),
        "motivo": "Asegurar calificación válida 1..5",
    })

    # Verificar cero traslape con Oro 927
    assert len(set(df_tr["idx"]) & oro_ids) == 0, "FUGA DETECTADA entre entrenamiento y Oro 927!"

    cols_tr_out = [
        "idx", "parent_asin", "asin", "user_id", "rating", "tuvo_html", "n_palabras_alfa", "n_chars_alfa",
        "text_original", "text_limpio",
        "titulo_producto_en", "descripcion_breve_en", "descripcion_larga_en",
        "tiene_features", "tiene_description",
        "v1_qwen_7b", "v1_llama_8b", "v1_gemma_9b", "v1_voto_ensamble_7b9b", "v1_concordancia_7b9b",
    ]
    df_tr = df_tr.drop(columns=["_tn"]).reset_index(drop=True)
    df_tr[cols_tr_out].to_csv(DIR_DAT / "corpus_limpio_pasto_v2_52k.csv", index=False, encoding="utf-8-sig")

    df_aud = pd.DataFrame(auditoria)
    df_aud["html_saneado_pool"] = n_html_tr
    df_aud.to_csv(DIR_RES / "01_auditoria_limpieza_pasto_v2.csv", index=False, encoding="utf-8-sig")

    print("[5/5] Resumen Fase 1 Pasto v2:")
    print(df_aud[["paso", "registros_restantes", "eliminados_en_paso", "porcentaje_retenido"]].to_string(index=False))
    print(f"  ✓ HTML saneado en entrenamiento: {n_html_tr:,} ({n_html_tr/57181*100:.2f}%)")
    print(f"  ✓ Corpus limpio listo: {len(df_tr):,} filas | Oro 927 aislado: {len(df_oro)} filas | 0 traslape")
    print(f"  ✓ Tiempo total Fase 1: {time.perf_counter()-t_ini:.1f}s")


if __name__ == "__main__":
    main()
