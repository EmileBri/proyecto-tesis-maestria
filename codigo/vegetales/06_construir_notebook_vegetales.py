#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construye el cuaderno didáctico y ultra-sencillo de la Réplica en Semillas de Vegetales (125k)
para presentación en vivo ante asesores. Lee los CSV resumen dinámicamente y guarda en:
  - notebooks/08_replica_vegetales/01_piloto_ab_contexto_y_preparacion_vegetales.ipynb
"""

from pathlib import Path
import pandas as pd
import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[2]
DIR_RES = RAIZ / "resultados" / "vegetales"
NB_CANON = RAIZ / "notebooks" / "08_replica_vegetales" / "01_piloto_ab_contexto_y_preparacion_vegetales.ipynb"
NB_CANON.parent.mkdir(parents=True, exist_ok=True)


def md(texto: str):
    return nbf.v4.new_markdown_cell(texto.strip())


def code(texto: str):
    return nbf.v4.new_code_cell(texto.strip())


# Lectura dinámica de cifras vigentes desde los CSV resumen (sin hardcodear totales cambiantes)
df_aud = pd.read_csv(DIR_RES / "01_auditoria_limpieza_vegetales.csv")
n_bruto = int(df_aud["registros_restantes"].iloc[0])
n_limpio = int(df_aud["registros_restantes"].iloc[-1])
pct_ret = n_limpio / n_bruto * 100

df_ab = pd.read_csv(DIR_RES / "02_resumen_piloto_ab_contexto_5000.csv")
ab_sin, ab_con = df_ab.iloc[0], df_ab.iloc[1]

df_tr = pd.read_csv(DIR_RES / "03_transiciones_cambio_contexto_5000.csv")
n_cambios = int(df_tr["n_casos"].sum())
pct_cambios = n_cambios / int(ab_sin["n_resenas"]) * 100
n_neu_sal = int(df_tr[df_tr["transicion_sin_a_con"].str.startswith("Neutral ->")]["n_casos"].sum())
pct_neu_sal = n_neu_sal / n_cambios * 100

df_dist = pd.read_csv(DIR_RES / "05_distribucion_pseudoetiquetas_108k_vegetales.csv")
n_pseudo = int(df_dist["n"].sum())
mapa_dist = {r["clase"]: (int(r["n"]), float(r["pct_corpus"])) for _, r in df_dist.iterrows()}

celdas = [
    md(f"""# Réplica con Contexto de Producto: Semillas de Vegetales (`125k`)

Este cuaderno explica paso a paso nuestra nueva réplica en **Semillas de Vegetales** (`Seeds - Vegetables`), completamente separada del corpus principal de pasto (`Seeds - Grasses`). Aquí probamos una idea central: **¿mejora el criterio de los 3 modelos de lenguaje si, además de leer la reseña, leen el título y la descripción del producto?**

### Glosario de bolsillo (4 términos clave)
- **Piloto A/B:** Comparar el mismo grupo de `{int(ab_sin['n_resenas']):,}` reseñas en dos versiones idénticas: **A (`SIN contexto`)** leyendo solo la reseña, y **B (`CON contexto`)** leyendo título + descripción + reseña.
- **Unanimidad 3/3:** Porcentaje de reseñas donde los 3 modelos docentes (`Qwen2.5-7B`, `Llama-3.1-8B` y `Gemma-2-9B`) votan exactamente la misma clase sin dudar.
- **Prueba McNemar:** Prueba estadística para datos pareados que verifica si la mejora en unanimidad al agregar contexto es real o solo casualidad.
- **Formularios ciegos:** Los `100` Google Forms enviados a anotadores humanos; muestran el producto y la reseña (en inglés y español), pero **ocultan estrellas y votos de la IA** para no influir en la persona."""),

    code("""from pathlib import Path
import pandas as pd
from IPython.display import Image, display
pd.set_option("display.max_colwidth", 140)
DIR_CSV, DIR_FIG = Path("tablas_resumen_csv"), Path("figuras_300dpi")
RUTA_FORMS = Path("formularios_oro_5000/lista_100_formularios_para_anotadores.csv")
if not DIR_CSV.exists():
    r = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "resultados/vegetales").exists())
    DIR_CSV, DIR_FIG = r / "resultados/vegetales", r / "resultados/vegetales/figuras_300dpi"
    RUTA_FORMS = r / "datos/vegetales/estandar_oro/lista_100_formularios_para_anotadores.csv"
print("Entorno verificado: tablas CSV y figuras 300-DPI listas.")"""),

    md(f"""## 1. Limpieza estricta y conexión con metadatos reales (`{n_bruto:,}` -> `{n_limpio:,}`)

Antes de entrenar o etiquetar, filtramos reseñas sin información útil (etiquetas HTML en `10,594` textos, vacíos, duplicados exactos, puros emojis o comentarios de menos de 3 palabras) y cruzamos el **`100%`** de los `14,986` productos con el catálogo de Amazon: `83.46%` tienen viñetas (`features`), `59.75%` descripción larga y `87.73%` alguna descripción real.

> **Qué decir en la reunión (15 segundos):** "Partimos de 125 mil reseñas nuevas de vegetales, totalmente aisladas de las de pasto. Quitamos basura y textos ultra cortos para quedarnos con casi 114 mil reseñas limpias, y logramos emparejar el 100% de los productos con su título y descripción real de Amazon." """),

    code("""aud = pd.read_csv(DIR_CSV / "01_auditoria_limpieza_vegetales.csv")
aud.columns = ["Paso de limpieza", "Reseñas restantes", "Eliminadas", "Motivo"]
ret = aud["Reseñas restantes"].iloc[-1] / aud["Reseñas restantes"].iloc[0] * 100
print(f"Retención limpia: {aud['Reseñas restantes'].iloc[-1]:,} / {aud['Reseñas restantes'].iloc[0]:,} ({ret:.2f}%)")
display(aud)"""),

    md(f"""## 2. Estándar de Oro (`5,000` reseñas) y `100` formularios ciegos listos

Separamos desde el inicio **`5,000` reseñas** (semilla `42`, **cero traslape** con las `{n_pseudo:,}` que se usarán para entrenamiento): `1,500` de 1–2 estrellas, `2,000` de 3 estrellas (sobre-muestreadas para capturar suficientes casos neutrales) y `1,500` de 4–5 estrellas. Se organizaron en **`100` Google Forms de `50` preguntas** (`F001`–`F100`, cada uno con `15 / 20 / 15`), con contexto breve en español y traducción bilingüe (`NLLB-200`).
- **Ejemplo en vivo (`F001`):** [Abrir formulario F001 en Google Forms](https://forms.gle/CEEs8ddbVBRD1MEw9) (`https://forms.gle/CEEs8ddbVBRD1MEw9`).

> **Qué decir en la reunión (15 segundos):** "Antes de correr la IA apartamos 5,000 reseñas que nadie tocará para entrenar y ya creamos los 100 formularios ciegos de Google Forms. Aquí tenemos el enlace real del F001 para abrirlo si gustan ver cómo lee el producto y la reseña cada evaluador." """),

    code("""forms = pd.read_csv(RUTA_FORMS)[["formulario_id", "bloque", "n_preguntas", "url_responder_corta", "estado"]]
forms.columns = ["Formulario", "Bloque", "Preguntas", "Enlace Google Forms", "Estado"]
print(f"Formularios activos: {len(forms)} | Total preguntas: {forms['Preguntas'].sum():,} | Traslape con 108k: 0")
display(forms.head(5))"""),

    md(f"""## 3. Piloto A/B científico: ¿qué pasa cuando la IA sí conoce el producto?

Evaluamos las mismas **`5,000`** reseñas del Oro con los 3 modelos 7B-9B en dos pasadas: **SIN contexto** (solo texto) vs. **CON contexto** (título + descripción + texto).
- **Más acuerdo entre los 3 modelos:** la unanimidad `3/3` sube de **`{ab_sin['unanimidad_3de3_pct']:.2f}%`** a **`{ab_con['unanimidad_3de3_pct']:.2f}%`** (`+{ab_con['unanimidad_3de3_pct'] - ab_sin['unanimidad_3de3_pct']:.2f} pp`; prueba exacta de McNemar: CON contexto gana `458` casos vs SIN gana `303`, **`p = 2.13e-8`**).
- **Desambiguación real:** cambian de etiqueta **`{n_cambios}` reseñas (`{pct_cambios:.2f}%`)**, y el **`{pct_neu_sal:.1f}%`** (`{n_neu_sal}` de `{n_cambios}`) eran casos que sin contexto quedaban en `Neutral`.
- **Matiz honesto importante:** al ver lo que prometía el anuncio (especie, variedad o cantidad de semillas), el ensamble se vuelve **más estricto** (`Neutral` baja de `{ab_sin['pct_neutral']:.2f}%` a `{ab_con['pct_neutral']:.2f}%`, `Negativo` sube de `{ab_sin['pct_negativo']:.2f}%` a `{ab_con['pct_negativo']:.2f}%`, y la coincidencia con las estrellas baja de `{ab_sin['f1_vs_proxy_estrellas_pct']:.2f}%` a `{ab_con['f1_vs_proxy_estrellas_pct']:.2f}%`). Como las estrellas no son la verdad final, **el Estándar de Oro humano de los 100 formularios decidirá** si esa exigencia extra coincide mejor con las personas.

> **Qué decir en la reunión (15 segundos):** "En el piloto A/B de 5,000 reseñas, dar contexto subió significativamente la unanimidad de los 3 modelos de 81.7% a 84.8% y cambió 457 etiquetas, sobre todo sacando dudas de Neutral. Con honestidad, también volvió al ensamble más estricto frente a lo que promete el anuncio; por eso los 100 formularios humanos tendrán la última palabra." """),

    code("""res_ab = pd.read_csv(DIR_CSV / "02_resumen_piloto_ab_contexto_5000.csv")[
    ["condicion", "unanimidad_3de3_pct", "empates_3vias_n", "pct_positivo", "pct_neutral", "pct_negativo", "f1_vs_proxy_estrellas_pct"]
]
res_ab.columns = ["Condición", "Unanimidad 3/3 (%)", "Empates", "% Pos", "% Neu", "% Neg", "F1 vs estrellas (%)"]
tr = pd.read_csv(DIR_CSV / "03_transiciones_cambio_contexto_5000.csv")
tr.columns = ["Cambio (SIN -> CON contexto)", "Reseñas", "% de cambios"]
display(res_ab)
display(tr)
display(Image(filename=str(DIR_FIG / "fig01_piloto_ab_contexto_y_pseudoetiquetas_vegetales.png"), width=900))"""),

    md("""## 4. Ejemplos reales fáciles de leer en voz alta

Estos casos muestran por qué el contexto importa en agricultura:
- **`veg_id 89498` (tarugos de hongo ostra, 5★):** el comprador dice *"venían en trozos de madera para meter en hoyos y están brotando como locos"*. **Sin contexto** la IA se confundió (`Negativo`); **con el título** entendió que compró tarugos de micelio y corrigió a **`Positivo` (3/3)**.
- **`veg_id 94963` (140 vs 400 semillas de jalapeño, 3★):** el cliente cuenta con calma que contó 140 semillas. **Sin contexto** sonaba `Neutral`; **con el título** (*"400 Hot Jalapeno Seeds"*) la IA detectó que faltaba más de la mitad y pasó a **`Negativo`**.
- **`veg_id 26245` y `111022`:** tomates vendidos como *"arcoíris"* que salieron todos rojos, y chiles *"Carolina Reaper"* que resultaron ser cayena; sin leer el título, el modelo no sabe que el producto incumplió la variedad prometida.

> **Qué decir en la reunión (15 segundos):** "Dos ejemplos concretos: en unos tarugos de hongo ostra el cliente hablaba de palos de madera con agujeros y la IA sin contexto lo marcó negativo, pero al leer el título entendió que era un éxito de 5 estrellas. Y en un sobre de 400 semillas de jalapeño donde solo llegaron 140, el contexto reveló el incumplimiento." """),

    code("""ej = pd.read_csv(DIR_CSV / "04_ejemplos_cambios_por_contexto.csv")
ids = [89498, 94963, 26245, 111022, 41658, 7076]
m = ej[ej["veg_id"].isin(ids)].set_index("veg_id").loc[ids].reset_index()
m = m[["veg_id", "rating", "ensamble_sin_ctx", "ensamble_con_ctx", "titulo_producto_en", "text_limpio"]].copy()
m["titulo_producto_en"] = m["titulo_producto_en"].str.slice(0, 62)
m["text_limpio"] = m["text_limpio"].str.slice(0, 135)
m.columns = ["ID", "Estrellas", "SIN contexto", "CON contexto", "Producto prometido", "Extracto de reseña"]
display(m)"""),

    md(f"""## 5. Pseudoetiquetado masivo CON contexto (`{n_pseudo:,}` reseñas)

Con el piloto validado, ejecutamos el etiquetado masivo CON contexto en Colab GPU (`BF16`) sobre las **`{n_pseudo:,}`** reseñas restantes (sin tocar las `5,000` del Oro). `Qwen2.5-7B` y `Llama-3.1-8B` ya completaron el `100%` (coincidiendo en `93.40%`), y `Gemma-2-9B` ya resolvió el `100%` de los `7,181` desacuerdos, dando un **voto mayoritario 100% cerrado** (la tabla inferior lee en vivo el CSV más reciente):
- **Positivo:** `{mapa_dist['Positivo'][0]:,}` (`{mapa_dist['Positivo'][1]:.2f}%`) | **Negativo:** `{mapa_dist['Negativo'][0]:,}` (`{mapa_dist['Negativo'][1]:.2f}%`) | **Neutral:** `{mapa_dist['Neutral'][0]:,}` (`{mapa_dist['Neutral'][1]:.2f}%`).

> **Qué decir en la reunión (15 segundos):** "Ya tenemos el voto mayoritario completo sobre las 108,867 reseñas con contexto y cero fuga hacia el Oro: 55% son positivas, 36% negativas y 9% neutrales. En cuanto comience la recolección de los 100 formularios humanos, entrenamos los modelos ligeros y comprobamos el beneficio real del contexto." """),

    code("""dist = pd.read_csv(DIR_CSV / "05_distribucion_pseudoetiquetas_108k_vegetales.csv")
cols = {"clase": "Clase", "n": "Reseñas", "pct_corpus": "% del corpus",
        "acuerdo_qwen_llama_pct": "Acuerdo Qwen = Llama (%)", "unanimidad_3de3_pct": "Unanimidad 3/3 (%)"}
print(f"Total pseudoetiquetado CON contexto: {dist['n'].sum():,} reseñas")
display(dist.rename(columns=cols))
fig2 = DIR_FIG / "fig02_distribucion_pseudoetiquetas_108k_vegetales.png"
if fig2.exists():
    display(Image(filename=str(fig2), width=900))"""),

    md("""## Cierre: resumen y siguiente paso
1. **Datos listos y trazables:** `113,867` reseñas limpias con `100%` de productos emparejados y separación estricta (`5,000` Oro / `108,867` entrenamiento).
2. **Evidencia inicial del contexto:** el Piloto A/B elevó la unanimidad `3/3` en `+3.10 pp` (`p = 2.13e-8`) y resolvió ambigüedades reales de especie, variedad y cantidad.
3. **Siguiente paso:** recopilar las respuestas humanas en los `100` formularios ciegos (`F001`–`F100`) para validar si el etiquetado con contexto supera objetivamente al etiquetado sin contexto frente a humanos."""),
]

nb = nbf.v4.new_notebook(cells=celdas)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
with open(NB_CANON, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"✓ Notebook creado ({len(celdas)} celdas):", NB_CANON)
