"""
Herramienta de auditoría y comparación de descargas de Google Forms por fecha.

Uso:
  python codigo/etiquetado/auditar_descargas_formularios.py [--corte_a FECHA_A] [--corte_b FECHA_B]

Por defecto, toma los dos cortes más recientes en:
  datos/estandar_oro/respuestas/descargas_por_fecha/
y reporta:
  - Respuestas nuevas detectadas por formulario
  - Datos de anotadores (nombre, correo, fecha y hora)
  - Distribución de polaridades
  - Exactitud y Kappa contra el estándar de oro de 927 casos
"""

import re
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIR_CORTES = PROJECT_ROOT / "datos/estandar_oro/respuestas/descargas_por_fecha"
GOLD_PATH = PROJECT_ROOT / "resultados/estandar_oro/estandar_oro_927.csv"

def obtener_cortes_disponibles():
    if not DIR_CORTES.exists():
        return []
    carpetas = [d for d in DIR_CORTES.iterdir() if d.is_dir() and not d.name.startswith(".")]
    return sorted(carpetas, key=lambda x: x.name)

def analizar_corte(dir_corte):
    respuestas = {}
    anotadores = {}
    archivos = sorted(dir_corte.glob("parte_*.csv"))
    
    for f in archivos:
        m = re.search(r"parte_(\d+)", f.name)
        if not m:
            continue
        p = int(m.group(1))
        fila_inicio = (p - 1) * 100
        
        df = pd.read_csv(f)
        user_col = [c for c in df.columns if "nombre" in c.lower() or "correo" in c.lower()]
        pol_cols = [c for c in df.columns if c.startswith("Polaridad")]
        
        for idx_row, row in df.iterrows():
            ts = str(row["Marca temporal"]).strip()
            user = str(row[user_col[0]]).strip() if user_col else "Anónimo"
            key_user = f"{user} ({ts})"
            
            if key_user not in anotadores:
                anotadores[key_user] = {"user": user, "ts": ts, "partes": set(), "votos": {}}
            anotadores[key_user]["partes"].add(p)
            
            for i, col in enumerate(pol_cols):
                global_pos = fila_inicio + i
                val = str(row[col]).strip()
                if val in ["Positivo", "Neutral", "Negativo"]:
                    anotadores[key_user]["votos"][global_pos] = val
                    
    return anotadores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corte_a", type=str, default=None, help="Nombre de carpeta del corte A (base)")
    parser.add_argument("--corte_b", type=str, default=None, help="Nombre de carpeta del corte B (reciente)")
    args = parser.parse_args()

    cortes = obtener_cortes_disponibles()
    if len(cortes) < 2:
        print(f"Se requieren al menos 2 cortes para comparar. Disponibles: {[c.name for c in cortes]}")
        return

    corte_a = DIR_CORTES / args.corte_a if args.corte_a else cortes[-2]
    corte_b = DIR_CORTES / args.corte_b if args.corte_b else cortes[-1]

    print(f"===============================================================")
    print(f"AUDITORÍA DE DESCARGAS DE FORMULARIOS: {corte_a.name} -> {corte_b.name}")
    print(f"===============================================================\n")

    anotadores_a = analizar_corte(corte_a)
    anotadores_b = analizar_corte(corte_b)

    nuevos_anotadores = [k for k in anotadores_b if k not in anotadores_a]
    print(f"Total envíos en corte A ({corte_a.name}): {len(anotadores_a)}")
    print(f"Total envíos en corte B ({corte_b.name}): {len(anotadores_b)}")
    print(f"Envíos nuevos detectados: {len(nuevos_anotadores)}\n")

    # Evaluar contra Gold Standard si existe
    df_gold = None
    if GOLD_PATH.exists():
        df_gold = pd.read_csv(GOLD_PATH).set_index("pos")

    for k in nuevos_anotadores:
        info = anotadores_b[k]
        votos = info["votos"]
        counts = Counter(votos.values())
        print(f"Anotador: {info['user']}")
        print(f"  Fecha/Hora: {info['ts']}")
        print(f"  Partes respondidas: {sorted(info['partes'])}")
        print(f"  Total reseñas votadas: {len(votos)}")
        print(f"  Distribución: {dict(counts)}")
        
        if df_gold is not None and len(votos) > 0:
            y_true, y_pred = [], []
            for pos, val in votos.items():
                if pos in df_gold.index:
                    y_true.append(df_gold.loc[pos, "voto_humano_final"])
                    y_pred.append(val)
            if y_true:
                acc = accuracy_score(y_true, y_pred)
                kappa = cohen_kappa_score(y_true, y_pred)
                print(f"  Calidad vs Estándar de Oro (n={len(y_true)}): Exactitud = {acc*100:.2f}%, Kappa = {kappa:.4f}")
        print()

if __name__ == "__main__":
    main()
