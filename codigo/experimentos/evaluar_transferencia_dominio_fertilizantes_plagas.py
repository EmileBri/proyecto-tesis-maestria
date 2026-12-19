import os
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

def main():
    print("=" * 80)
    print("EVALUACIÓN FUERA DE DOMINIO (CROSS-DOMAIN ZERO-SHOT TRANSFER)")
    print("Modelo entrenado en 'Seeds - Grasses' evaluado en Fertilizantes, Tierras y Plaguicidas")
    print("=" * 80)

    raiz = Path(__file__).resolve().parent.parent
    ruta_dataset = raiz / "datos/procesados/dataset_tesis.csv"
    ruta_modelo = raiz / "codigo/demo_sentimientos_agricolas/modelo/tfidf_regresion_logistica.joblib"

    if not ruta_dataset.exists():
        raise FileNotFoundError(f"No se encontró dataset: {ruta_dataset}")
    if not ruta_modelo.exists():
        raise FileNotFoundError(f"No se encontró modelo: {ruta_modelo}")

    print("\n[1/3] Cargando modelo clásico entrenado en semillas (TF-IDF + RL)...")
    artefacto = joblib.load(ruta_modelo)
    modelo = artefacto["modelo"]
    print("✓ Modelo cargado con éxito.")

    print("\n[2/3] Muestreando 1,000 reseñas balanceadas por familia de insumos de dataset_tesis.csv...")
    # Cargar columnas necesarias
    cols = ["categoria_tesis", "rating", "text"]
    df = pd.read_csv(ruta_dataset, usecols=cols)
    df = df.dropna(subset=["text", "rating", "categoria_tesis"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 10]

    familias_evaluar = {
        "1. Semillas Césped (Dominio de Entrenamiento)": "Seeds - Grasses",
        "2. Fertilizantes y Nutrientes Vegetales (OOD)": "Fertilizers & Plant Food",
        "3. Control de Plagas y Repelentes (OOD)": "Pest Control - Repellents",
        "4. Tierras, Compost y Sustratos (OOD)": "Garden Soil"
    }

    resultados = []

    print("\n[3/3] Evaluando inferencia y concordancia con estrellas como proxy (1-2 Negativo, 3 Neutral, 4-5 Positivo)...")
    np.random.seed(42)

    for nombre_fam, cat_str in familias_evaluar.items():
        sub_df = df[df["categoria_tesis"] == cat_str]
        n_disp = len(sub_df)
        n_sample = min(1000, n_disp)
        
        # Muestreo estratificado por rating si es posible, o aleatorio
        muestra = sub_df.sample(n=n_sample, random_state=42).copy()
        
        # Proxy de sentimiento por estrellas: 1-2 Negativo, 3 Neutral, 4-5 Positivo
        muestra["polaridad_proxy"] = muestra["rating"].map({
            1.0: "Negativo", 2.0: "Negativo",
            3.0: "Neutral",
            4.0: "Positivo", 5.0: "Positivo"
        })

        predicciones = modelo.predict(muestra["text"].tolist())
        muestra["prediccion"] = predicciones

        # Exactitud proxy y acuerdo por clase
        acuerdo_proxy = (muestra["prediccion"] == muestra["polaridad_proxy"]).mean() * 100.0
        
        # Distribución de predicciones
        dist_pos = (muestra["prediccion"] == "Positivo").mean() * 100.0
        dist_neu = (muestra["prediccion"] == "Neutral").mean() * 100.0
        dist_neg = (muestra["prediccion"] == "Negativo").mean() * 100.0

        resultados.append({
            "Familia de Insumos": nombre_fam,
            "Total en Corpus": f"{n_disp:,}",
            "Muestra": n_sample,
            "Acuerdo con Proxy (%)": f"{acuerdo_proxy:.2f}%",
            "Pred. Positiva": f"{dist_pos:.1f}%",
            "Pred. Neutral": f"{dist_neu:.1f}%",
            "Pred. Negativa": f"{dist_neg:.1f}%"
        })

    res_df = pd.DataFrame(resultados)
    print("\n" + "=" * 80)
    print("TABLA DE RESULTADOS DE TRANSFERENCIA FUERA DE DOMINIO")
    print("=" * 80)
    print(res_df.to_string(index=False))
    print("=" * 80)

    out_csv = raiz / "resultados/reunion_2026_11_04/07_transferencia_dominio_4familias.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n✓ Resultados guardados en: {out_csv}")

if __name__ == "__main__":
    main()
