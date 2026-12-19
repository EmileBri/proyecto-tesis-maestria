#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fase 1 (Vegetales): Extracción en streaming de metadatos de Amazon Reviews 2023
(title, features, description) desde full_patio_lawn_garden.7z, limpieza estricta
del corpus 'Seeds - Vegetables' (~125.9k reseñas) y separación ciega del estándar
de oro estratificado por estrellas (5,000 reseñas: 1,500 Neg / 2,000 Neu / 1,500 Pos)
en 100 formularios balanceados de 50 preguntas (F001..F100).

No modifica ningún archivo del corpus canónico 'Seeds - Grasses'.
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
RUTA_CSV_AMPLIADO = RAIZ / "datos" / "procesados" / "dataset_tesis_ampliado.csv"
RUTA_7Z = RAIZ / "datos" / "originales" / "amazon" / "full_patio_lawn_garden.7z"

DIR_VEG = RAIZ / "datos" / "vegetales"
DIR_ORO = DIR_VEG / "estandar_oro"
DIR_PSEUDO = DIR_VEG / "pseudoetiquetado"
DIR_RES = RAIZ / "resultados" / "vegetales"
for d in (DIR_VEG, DIR_ORO, DIR_PSEUDO, DIR_RES):
    d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<\s*(?:br|p|div|li)\s*/?\s*>", flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
PALABRA_ALFA_RE = re.compile(r"[A-Za-z]{2,}")
LETRAS_RE = re.compile(r"[A-Za-z]")


def limpiar_texto(texto: str) -> str:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    s = str(texto)
    # Decodificar HTML (doble unescape por casos como &amp;quot;)
    s = html.unescape(html.unescape(s))
    s = BR_RE.sub(" ", s)
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)
    # Normalizar espacios y saltos de línea
    s = WS_RE.sub(" ", s).strip()
    return s


def recortar_en_limite(texto: str, max_chars: int) -> str:
    if len(texto) <= max_chars:
        return texto
    corte = texto[:max_chars]
    # Preferir cierre de oración si queda suficientemente largo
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

    # Descripción breve (para el subtítulo gris en formularios humanos: ~180-220 chars)
    if feats_limp:
        breve_raw = " | ".join(feats_limp[:2])
        breve = recortar_en_limite(breve_raw, 220)
    elif desc_limp:
        breve = recortar_en_limite(" ".join(desc_limp), 220)
    else:
        cat_txt = " > ".join(categories[-2:]) if categories else "Vegetable Seeds & Plants"
        marca = f"Brand: {store}. " if store else ""
        breve = recortar_en_limite(f"{marca}Category: {cat_txt}.", 220)

    # Descripción larga (para el contexto del LLM: description + features sin duplicar, máx ~1,000 chars)
    bloques = []
    if desc_limp:
        bloques.append(" ".join(desc_limp))
    if feats_limp:
        bloques.append("Key features: " + " | ".join(feats_limp))
    if not bloques:
        cat_txt = " > ".join(categories[-3:]) if categories else "Vegetable Seeds & Plants"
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
        # Filtro ultra-rápido por bytes antes de json.loads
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
            print(f"    ... {leidas:,} líneas recorridas | encontrados {len(hallados):,}/{len(asins_objetivo):,} ({time.perf_counter()-t0:.1f}s)")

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
    print("=== FASE 1 VEGETALES: EXTRACCIÓN, LIMPIEZA ESTRICTA Y SEPARACIÓN DEL ORO (5,000) ===")

    # 1. Cargar subconjunto Seeds - Vegetables
    cols = [
        "parent_asin", "asin", "user_id", "rating", "review_title", "text",
        "timestamp", "verified_purchase", "helpful_vote", "product_title",
        "average_rating", "rating_number", "store", "categories", "categoria_tesis",
    ]
    print(f"[1/5] Cargando 'Seeds - Vegetables' desde {RUTA_CSV_AMPLIADO.name}...")
    df_all = pd.read_csv(RUTA_CSV_AMPLIADO, usecols=cols, low_memory=False)
    df = df_all[df_all["categoria_tesis"] == "Seeds - Vegetables"].copy().reset_index(drop=True)
    del df_all
    n_bruto = len(df)
    print(f"  ✓ Registros iniciales: {n_bruto:,} | Productos únicos (parent_asin): {df['parent_asin'].nunique():,}")

    # 2. Extraer metadatos ricos (features + description) desde el .7z
    asins_set = set(df["parent_asin"].dropna().astype(str).unique())
    df_meta = extraer_metadatos_streaming(asins_set)
    df_meta.to_csv(DIR_VEG / "meta_productos_vegetales.csv", index=False, encoding="utf-8-sig")

    # 3. Limpieza rigurosa paso a paso con tabla de auditoría
    print("[3/5] Aplicando preprocesamiento y limpieza de texto...")
    auditoria = [{"paso": "0_registros_brutos_seeds_vegetables", "registros_restantes": len(df), "eliminados_en_paso": 0, "motivo": "Subconjunto completo Seeds - Vegetables"}]

    # Detectar restos HTML antes de limpiar (para estadísticas de auditoría)
    raw_str = df["text"].fillna("").astype(str)
    n_con_html = int((raw_str.str.contains(r"<[^>]+>|&(?:amp|quot|lt|gt|#\d+);", regex=True)).sum())
    print(f"  • Reseñas con etiquetas o entidades HTML saneadas: {n_con_html:,} ({n_con_html/len(df)*100:.2f}%)")

    df["text_limpio"] = raw_str.apply(limpiar_texto)
    df["review_title_limpio"] = df["review_title"].fillna("").astype(str).apply(limpiar_texto)
    df["product_title_limpio"] = df["product_title"].fillna("").astype(str).apply(limpiar_texto)

    # Paso 1: Vacíos / nulos tras limpiar HTML y URLs
    mask_vacio = df["text_limpio"].str.len() == 0
    n_elim = int(mask_vacio.sum())
    df = df[~mask_vacio].copy()
    auditoria.append({"paso": "1_eliminar_vacios_y_nulos", "registros_restantes": len(df), "eliminados_en_paso": n_elim, "motivo": "Texto nulo o vacío tras remover HTML/URLs"})

    # Paso 2: Duplicados exactos (mismo usuario + producto + texto normalizado)
    df["_text_norm"] = df["text_limpio"].str.lower()
    mask_dup = df.duplicated(subset=["user_id", "parent_asin", "_text_norm"], keep="first")
    n_elim = int(mask_dup.sum())
    df = df[~mask_dup].copy()
    auditoria.append({"paso": "2_eliminar_duplicados_usuario_producto_texto", "registros_restantes": len(df), "eliminados_en_paso": n_elim, "motivo": "Reseña duplicada exacta por usuario y producto"})

    # Paso 3: Solo emojis, puntuación o números (0 palabras alfabéticas)
    n_pal_alfa = df["text_limpio"].apply(lambda s: len(PALABRA_ALFA_RE.findall(s)))
    n_chars_alfa = df["text_limpio"].apply(lambda s: len(LETRAS_RE.findall(s)))
    df["n_palabras_alfa"] = n_pal_alfa
    df["n_chars_alfa"] = n_chars_alfa

    mask_sin_texto = n_pal_alfa == 0
    n_elim = int(mask_sin_texto.sum())
    ej_emojis = df.loc[mask_sin_texto, "text_limpio"].head(5).tolist()
    df = df[~mask_sin_texto].copy()
    auditoria.append({"paso": "3_eliminar_solo_emojis_o_simbolos", "registros_restantes": len(df), "eliminados_en_paso": n_elim, "motivo": "Solo emojis, números o signos sin palabras alfabéticas"})

    # Paso 4: Comentarios ultra cortos (< 3 palabras alfabéticas o < 12 letras)
    mask_corto = (df["n_palabras_alfa"] < 3) | (df["n_chars_alfa"] < 12)
    n_elim = int(mask_corto.sum())
    ej_cortos = df.loc[mask_corto, "text_limpio"].head(8).tolist()
    df = df[~mask_corto].copy()
    auditoria.append({"paso": "4_eliminar_ultracortos_menor_3_palabras_o_12_letras", "registros_restantes": len(df), "eliminados_en_paso": n_elim, "motivo": "Comentarios demasiado breves sin señal semántica (< 3 palabras o < 12 letras)"})

    # Paso 5: Rating válido en {1, 2, 3, 4, 5}
    mask_rat_ok = df["rating"].isin([1.0, 2.0, 3.0, 4.0, 5.0])
    n_elim = int((~mask_rat_ok).sum())
    df = df[mask_rat_ok].copy()
    auditoria.append({"paso": "5_validar_calificacion_1_a_5", "registros_restantes": len(df), "eliminados_en_paso": n_elim, "motivo": "Asegurar calificación válida 1..5"})

    df = df.drop(columns=["_text_norm"]).reset_index(drop=True)

    # Cruzar con metadatos extraídos del .7z
    df = df.merge(df_meta, on="parent_asin", how="left")
    df["titulo_producto_en"] = df["meta_title_en"].fillna(df["product_title_limpio"]).where(
        df["meta_title_en"].fillna("").str.len() > 0, df["product_title_limpio"]
    )
    # Fallback si algún parent_asin no estuvo en meta
    falta_breve = df["descripcion_breve_en"].isna() | (df["descripcion_breve_en"].astype(str).str.strip() == "")
    df.loc[falta_breve, "descripcion_breve_en"] = "Category: " + df.loc[falta_breve, "categories"].fillna("Vegetables").astype(str)
    falta_larga = df["descripcion_larga_en"].isna() | (df["descripcion_larga_en"].astype(str).str.strip() == "")
    df.loc[falta_larga, "descripcion_larga_en"] = df.loc[falta_larga, "descripcion_breve_en"]

    # Identificador canónico único
    df.insert(0, "veg_id", np.arange(len(df), dtype=int))

    # Estrato de estrellas (solo para muestreo estratificado del estándar de oro)
    df["estrato_estrella"] = df["rating"].map({
        1.0: "Negativo_proxy_1_2",
        2.0: "Negativo_proxy_1_2",
        3.0: "Neutral_proxy_3",
        4.0: "Positivo_proxy_4_5",
        5.0: "Positivo_proxy_4_5",
    })

    df_aud = pd.DataFrame(auditoria)
    df_aud.to_csv(DIR_RES / "01_auditoria_limpieza_vegetales.csv", index=False, encoding="utf-8-sig")

    print("\n--- AUDITORÍA DE LIMPIEZA ---")
    print(df_aud.to_string(index=False))
    print(f"  Ejemplos eliminados solo emojis/símbolos: {ej_emojis}")
    print(f"  Ejemplos eliminados ultra-cortos: {ej_cortos}")
    print(f"  Cobertura features reales en reseñas limpias: {df['tiene_features'].fillna(False).mean()*100:.2f}%")
    print(f"  Cobertura description larga real en reseñas limpias: {df['tiene_description'].fillna(False).mean()*100:.2f}%")
    print(f"  Cobertura features O description real: {(df['tiene_features'].fillna(False) | df['tiene_description'].fillna(False)).mean()*100:.2f}%")

    # 4. Separar muestra del Estándar de Oro: 1,500 Neg (1-2★) + 2,000 Neu (3★) + 1,500 Pos (4-5★) = 5,000
    print("\n[4/5] Separando muestra de Estándar de Oro (1,500 Neg / 2,000 Neu / 1,500 Pos = 5,000, semilla 42)...")
    metas_oro = {
        "Negativo_proxy_1_2": 1500,
        "Neutral_proxy_3": 2000,
        "Positivo_proxy_4_5": 1500,
    }
    rng = np.random.default_rng(SEMILLA)
    partes_oro = {}
    for est, cuota in metas_oro.items():
        pool = df[df["estrato_estrella"] == est]
        assert len(pool) >= cuota, f"Estrato {est} solo tiene {len(pool)} < {cuota}"
        elegidos = pool.sample(n=cuota, random_state=SEMILLA).copy().reset_index(drop=True)
        partes_oro[est] = elegidos
        print(f"  ✓ {est:22s}: disponibles {len(pool):>7,} -> seleccionados {len(elegidos):,}")

    # Distribuir en 100 formularios balanceados de 50 preguntas (15 Neg + 20 Neu + 15 Pos por formulario)
    lotes_forms = []
    for f_idx in range(100):
        fid = f"F{f_idx + 1:03d}"
        b_neg = partes_oro["Negativo_proxy_1_2"].iloc[f_idx * 15 : (f_idx + 1) * 15]
        b_neu = partes_oro["Neutral_proxy_3"].iloc[f_idx * 20 : (f_idx + 1) * 20]
        b_pos = partes_oro["Positivo_proxy_4_5"].iloc[f_idx * 15 : (f_idx + 1) * 15]
        lote = pd.concat([b_neg, b_neu, b_pos], ignore_index=True)
        # Mezclar orden dentro de cada formulario con semilla reproducible
        lote = lote.sample(frac=1.0, random_state=SEMILLA + f_idx).reset_index(drop=True)
        lote.insert(0, "formulario_id", fid)
        lote.insert(1, "pregunta_num", np.arange(1, 51, dtype=int))
        lotes_forms.append(lote)

    df_oro = pd.concat(lotes_forms, ignore_index=True)
    assert len(df_oro) == 5000
    assert df_oro["veg_id"].nunique() == 5000

    # Resto del corpus para pseudoetiquetado masivo (aislamiento estricto del oro)
    ids_oro = set(df_oro["veg_id"].tolist())
    df_pseudo = df[~df["veg_id"].isin(ids_oro)].copy()
    assert len(set(df_pseudo["veg_id"]) & ids_oro) == 0
    assert len(df_oro) + len(df_pseudo) == len(df)

    # Ordenar df_pseudo por parent_asin para maximizar prefix caching en vLLM
    df_pseudo = df_pseudo.sort_values(["parent_asin", "veg_id"]).reset_index(drop=True)

    # 5. Guardar artefactos limpios
    print("\n[5/5] Guardando datasets limpios en datos/vegetales/...")
    cols_base = [
        "veg_id", "parent_asin", "asin", "rating", "estrato_estrella",
        "titulo_producto_en", "descripcion_breve_en", "descripcion_larga_en",
        "review_title_limpio", "text_limpio", "n_palabras_alfa",
        "tiene_features", "tiene_description",
    ]
    df[cols_base].to_csv(DIR_VEG / "corpus_vegetales_limpio.csv", index=False, encoding="utf-8-sig")

    cols_oro_full = ["formulario_id", "pregunta_num"] + cols_base
    df_oro[cols_oro_full].to_csv(DIR_ORO / "muestra_oro_5000_en.csv", index=False, encoding="utf-8-sig")

    # Llave privada de auditoría (con estrellas, separada del CSV ciego de formularios)
    df_oro[["formulario_id", "pregunta_num", "veg_id", "parent_asin", "rating", "estrato_estrella"]].to_csv(
        DIR_ORO / "llave_auditoria_oro_5000_privada.csv", index=False, encoding="utf-8-sig"
    )

    # Corpus para pseudoetiquetado masivo (sin rating en el prompt, ordenado por parent_asin)
    cols_pseudo = [
        "veg_id", "parent_asin", "rating", "estrato_estrella",
        "titulo_producto_en", "descripcion_larga_en", "text_limpio",
    ]
    df_pseudo[cols_pseudo].to_csv(DIR_PSEUDO / "corpus_para_etiquetar_vegetales.csv", index=False, encoding="utf-8-sig")

    # Archivo compacto solo con textos únicos del Oro para traducir rápido en Colab
    prods_oro = df_oro[["parent_asin", "titulo_producto_en", "descripcion_breve_en"]].drop_duplicates("parent_asin").reset_index(drop=True)
    prods_oro.to_csv(DIR_ORO / "productos_unicos_oro_para_traducir.csv", index=False, encoding="utf-8-sig")

    resumen = {
        "n_bruto": n_bruto,
        "n_con_html_saneado": n_con_html,
        "n_limpio_total": len(df),
        "pct_retenido": round(len(df) / n_bruto * 100.0, 2),
        "n_oro_5000": len(df_oro),
        "n_formularios_50": 100,
        "n_productos_unicos_oro": len(prods_oro),
        "n_para_pseudoetiquetar": len(df_pseudo),
        "n_productos_unicos_pseudo": int(df_pseudo["parent_asin"].nunique()),
        "cobertura_features_pct": round(float(df["tiene_features"].fillna(False).mean() * 100), 2),
        "cobertura_description_pct": round(float(df["tiene_description"].fillna(False).mean() * 100), 2),
        "cobertura_alguna_desc_pct": round(float((df["tiene_features"].fillna(False) | df["tiene_description"].fillna(False)).mean() * 100), 2),
        "distribucion_limpia_estratos": df["estrato_estrella"].value_counts().to_dict(),
        "distribucion_oro_estratos": df_oro["estrato_estrella"].value_counts().to_dict(),
        "distribucion_pseudo_estratos": df_pseudo["estrato_estrella"].value_counts().to_dict(),
        "tiempo_seg": round(time.perf_counter() - t_ini, 2),
    }
    with open(DIR_RES / "01_resumen_fase1_vegetales.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN FASE 1 COMPLETADA ===")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print("\nMuestra de producto + descripción breve (para formularios):")
    for _, r in prods_oro.head(3).iterrows():
        print(f"  [{r['parent_asin']}] {r['titulo_producto_en'][:90]}")
        print(f"    Breve: {r['descripcion_breve_en'][:150]}")


if __name__ == "__main__":
    main()
