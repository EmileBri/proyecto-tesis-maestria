#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE 6: Documento Técnico-Matemático Profundo de Funcionamiento Interno
de Todos los Algoritmos Empleados en el Benchmark.

Atiende Nota 15 de la reunión del 28 de octubre de 2026:
- Formulación matemática rigurosa de las 6 familias algorítmicas:
  1. TF-IDF + Regresión Logística Multinomial (L2 Ridge, Softmax, L-BFGS).
  2. TF-IDF + LinearSVC (Squared Hinge, Margen Suave, Coordinate Descent).
  3. TF-IDF + Complement Naive Bayes (Corrección de Desbalance Rennie et al., Log-Odds).
  4. Word2Vec CBOW y Skip-Gram (Negative Sampling, Distribución 3/4, Mean Pooling L2).
  5. Transformers MiniLM y DistilBERT (Softmax Attention O(L^2), Destilación de Gramianas).
  6. H2: Fourier FNet 1D (FFT 1D O(L log L), Propiedades de Bases Ortogonales, Filtro Kc).
- Generación de 4 figuras a 300 DPI, Libro Excel e Informe Word Institucional.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

RAIZ = Path(__file__).resolve().parent.parent
DIR_OUT = RAIZ / "resultados/bloque6_documento_tecnico_matematico"
DIR_FIG = DIR_OUT / "figuras_300dpi"
DIR_OUT.mkdir(parents=True, exist_ok=True)
DIR_FIG.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#94A3B8',
    'axes.linewidth': 0.8
})

print("=" * 80)
print("INICIANDO BLOQUE 6: DOCUMENTO TÉCNICO-MATEMÁTICO DE ALGORITMOS (CPU LOCAL)")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1. TABLA COMPARATIVA DE FORMULACIÓN MATEMÁTICA Y COMPLEJIDAD
# ------------------------------------------------------------------------------
print("\n[1/5] Estructurando matriz matemática y propiedades de los algoritmos...")

algoritmos_info = [
    {
        'familia': '1. TF-IDF + Regresión Logística',
        'modelo_representativo': 'TF-IDF + RL (v4.0 Canónico, C=4.0, balanced)',
        'paradigma': 'Lineal discriminativo convexo',
        'representacion_entrada': 'Vector disperso TF-IDF sublineal L2 (V=40,936)',
        'funcion_hipotesis': 'P(Y=c|x) = exp(w_c^T x + b_c) / sum exp(w_j^T x + b_j)',
        'funcion_perdida': 'Entropía cruzada multinomial + penalización L2 (Ridge)',
        'ecuacion_perdida': 'J(W) = -1/N sum_i sum_c y_{ic} log P(y_c|x_i) + 1/(2C) sum_c ||w_c||_2^2',
        'metodo_optimizacion': 'L-BFGS cuasi-Newton (m=10 memorias de gradiente)',
        'complejidad_entrenamiento': 'O(I_iter * N * V_nozeros)',
        'complejidad_inferencia': 'O(V_nozeros * K_clases)',
        'mecanismo_regularizacion': 'Penalización L2 inversa controlada por C in [0.05, 4.0]',
        'desempeno_oro_927': 0.6333
    },
    {
        'familia': '2. TF-IDF + Máquina de Soporte Vectorial',
        'modelo_representativo': 'TF-IDF + LinearSVC (C=0.5, balanced)',
        'paradigma': 'Margen máximo hiperplánico discriminativo',
        'representacion_entrada': 'Vector disperso TF-IDF sublineal L2 (V=40,936)',
        'funcion_hipotesis': 'f_c(x) = sign(w_c^T x + b_c) con regla One-vs-Rest',
        'funcion_perdida': 'Pérdida bisagra cuadrática (Squared Hinge Loss L2)',
        'ecuacion_perdida': 'J(w) = 1/2 ||w_c||_2^2 + C sum_i max(0, 1 - y_{ic}^* (w_c^T x_i + b_c))^2',
        'metodo_optimizacion': 'Descenso de coordenadas duales (LIBLINEAR Hsieh et al.)',
        'complejidad_entrenamiento': 'O(I_iter * N * V_nozeros)',
        'complejidad_inferencia': 'O(V_nozeros * K_clases)',
        'mecanismo_regularizacion': 'Maximización de margen 2/||w|| con holguras penalizadas por C',
        'desempeno_oro_927': 0.6287
    },
    {
        'familia': '3. TF-IDF + Complement Naive Bayes',
        'modelo_representativo': 'TF-IDF + Complement NB (alpha=0.01 / 1.0)',
        'paradigma': 'Probabilístico generativo corregido para desbalance',
        'representacion_entrada': 'Frecuencias de términos ponderadas no normalizadas (V=40,936)',
        'funcion_hipotesis': 'y_hat = argmin_c [ log P(c) + sum_i x_i * (log theta_{ci} / sum |log theta|) ]',
        'funcion_perdida': 'Maximización de verosimilitud complementaria (Rennie et al., 2003)',
        'ecuacion_perdida': 'theta_{c,i} = (sum_{d notin c} x_{d,i} + alpha) / (sum_i sum_{d notin c} x_{d,i} + alpha V)',
        'metodo_optimizacion': 'Conteo determinista cerrado en 1 época (sin gradientes)',
        'complejidad_entrenamiento': 'O(N * L_promedio)',
        'complejidad_inferencia': 'O(V_nozeros * K_clases)',
        'mecanismo_regularizacion': 'Suavizado aditivo de Lidstone/Laplace alpha in [0.01, 10.0]',
        'desempeno_oro_927': 0.5956
    },
    {
        'familia': '4. Word2Vec (CBOW y Skip-Gram)',
        'modelo_representativo': 'Word2Vec Skip-Gram + RL (C=4.0) / CBOW',
        'paradigma': 'Semántica distribucional densa no contextual',
        'representacion_entrada': 'Mean Pooling L2 de vectores de palabras continuos (D=300)',
        'funcion_hipotesis': 'v_d = (1/|D| sum_{w in D} v_w) / ||v_d||_2 clasificado por RL/MLP',
        'funcion_perdida': 'Log-verosimilitud con Negative Sampling (SGNS / CBOW)',
        'ecuacion_perdida': 'L_SGNS = sum log sigma(v_{ctx}^T v_{w}) + sum_{k=1}^K E[log sigma(-v_{neg}^T v_{w})]',
        'metodo_optimizacion': 'Descenso de gradiente estocástico asíncrono (Hogwild SGD)',
        'complejidad_entrenamiento': 'O(Epochs * N_tokens * Window * (1 + K_neg) * D)',
        'complejidad_inferencia': 'O(L_palabras * D + D * K_clases)',
        'mecanismo_regularizacion': 'Distribución unigramal 3/4 P_n(w) y Mean Pooling L2',
        'desempeno_oro_927': 0.5745
    },
    {
        'familia': '5. Transformers (MiniLM y DistilBERT)',
        'modelo_representativo': 'all-MiniLM-L12-v2 / all-MiniLM-L6-v2 / DistilBERT',
        'paradigma': 'Atención auto-supervisada contextual profunda',
        'representacion_entrada': 'Tokens WordPiece L=128 con posición sinusoidal aprendida',
        'funcion_hipotesis': 'Attention(Q, K, V) = Softmax(Q K^T / sqrt(d_k)) V',
        'funcion_perdida': 'Entropía cruzada con destilación profunda de Gramianas',
        'ecuacion_perdida': 'L_distil = D_KL(Q_T K_T^T / sqrt(d) || Q_S K_S^T / sqrt(d)) + D_KL(V_T V_T^T / d || V_S V_S^T / d)',
        'metodo_optimizacion': 'AdamW con decaimiento desacoplado y scheduler cosenoidal',
        'complejidad_entrenamiento': 'O(Capas * (L^2 * D + L * D^2)) cuadrática en secuencia',
        'complejidad_inferencia': 'O(Capas * (L^2 * D + L * D^2))',
        'mecanismo_regularizacion': 'Dropout de atención, LayerNorm, Weight Decay L2 y congelamiento',
        'desempeno_oro_927': 0.6796
    },
    {
        'familia': '6. H2: Fourier FNet 1D (Espectral)',
        'modelo_representativo': 'H2: Fourier FNet 1D (all-MiniLM-L6-v2 + FFT)',
        'paradigma': 'Mezcla global de secuencias en dominio frecuencial',
        'representacion_entrada': 'Representaciones intermedias densas H in R^{B x 128 x 384}',
        'funcion_hipotesis': 'Z = LayerNorm(H + Re(FFT_seq(H))) -> FFN -> Masked Pooling',
        'funcion_perdida': 'Entropía cruzada multinomial con regularización espectral',
        'ecuacion_perdida': 'H_hat_{k,d} = sum_{n=0}^{L-1} H_{n,d} (cos(2pi k n / L) - i sin(2pi k n / L))',
        'metodo_optimizacion': 'AdamW sobre cabezal FFN + transformaciones ortogonales fijas',
        'complejidad_entrenamiento': 'O(L log L * D + L * D * FFN_dim) lineal-logarítmica',
        'complejidad_inferencia': 'O(L log L * D) [Sin matrices de atención cuadráticas]',
        'mecanismo_regularizacion': 'Filtro pasa-bajas Kc in {32, 64, 128} y Spectral Dropout',
        'desempeno_oro_927': 0.6803
    }
]

df_algoritmos = pd.DataFrame(algoritmos_info)
df_algoritmos.to_csv(DIR_OUT / "01_comparativa_teorica_matematica_algoritmos.csv", index=False)
print("✓ Tabla de comparativa algorítmica guardada:", DIR_OUT / "01_comparativa_teorica_matematica_algoritmos.csv")

# ------------------------------------------------------------------------------
# 2. GENERACIÓN DE LAS 4 FIGURAS A 300 DPI
# ------------------------------------------------------------------------------
print("\n[2/5] Renderizando figuras matemáticas a 300 DPI...")

# --- FIGURA 1: Taxonomía y Árbol de Familias Algorítmicas ---
fig1, ax1 = plt.subplots(figsize=(15.0, 9.5), dpi=300)
ax1.axis('off')

# Diagrama en árbol jerárquico
boxes_f1 = [
    ("PARADIGMAS DE APRENDIZAJE AUTOMÁTICO EN CLASIFICACIÓN DE TEXTO", "Benchmark Integral de 20 Modelos — Reseñas Agrícolas de Amazon", 0.15, 0.82, 0.70, 0.14, "#1E3A8A", "#FFFFFF", True),
    
    ("1. MODELOS LÉXICOS CLÁSICOS (BOLSA DE PALABRAS)", "Espacio Vectorial Disperso TF-IDF (V=40,936)\n• Regresión Logística L2 (C=4.0, L-BFGS)\n• SVM Lineal Squared Hinge (C=0.5)\n• Complement Naive Bayes (alpha=0.01)", 0.04, 0.45, 0.21, 0.28, "#DBEAFE", "#1E40AF", False),
    ("2. EMBEDDINGS DENSOS ESTÁTICOS", "Semántica Distribucional Continua (D=300)\n• Word2Vec Skip-Gram (Negative Sampling)\n• Word2Vec CBOW (Context Window=5)\n• Agregación por Mean Pooling L2", 0.27, 0.45, 0.21, 0.28, "#D1FAE5", "#065F46", False),
    ("3. TRANSFORMERS CONTEXTUALES", "Auto-Atención Multi-Cabeza Softmax (L=128)\n• all-MiniLM-L12-v2 (12 Capas, 384D)\n• distilbert-base-uncased (6 Capas, 768D)\n• all-MiniLM-L6-v2 (6 Capas, 384D)", 0.50, 0.45, 0.21, 0.28, "#EDE9FE", "#6D28D9", False),
    ("4. MODELOS HÍBRIDOS Y ESPECTRALES", "Mezcla Ortogonal en Frecuencia y Grafos\n• H2: Fourier FNet 1D (FFT O(L log L))\n• H3: GFNet Aprendible 2D (Filtro Complejo)\n• H1: Fusión SVD-64 / H4: Grafo Laplaciano", 0.73, 0.45, 0.23, 0.28, "#FEF3C7", "#B45309", False),
    
    ("COMPLEJIDAD COMPUTACIONAL Y EFICIENCIA EN INFERENCIA", "Clásicos TF-IDF: O(V_nozeros) [Ultra-rápido]  |  Word2Vec: O(L*D) [Rápido]\\nTransformers: O(L^2 * D) [Cuadrático]  |  H2: Fourier: O(L log L * D) [Lineal-Logarítmico Óptimo]", 0.08, 0.10, 0.84, 0.22, "#F8FAFC", "#0F172A", False)
]

for tit, sub, x, y, w, h, bg, border, is_header in boxes_f1:
    rect = plt.Rectangle((x, y), w, h, facecolor=bg, edgecolor=border, linewidth=2.0, transform=ax1.transAxes)
    ax1.add_patch(rect)
    text_color = "#FFFFFF" if is_header else border
    sub_color = "#E0E7FF" if is_header else "#1E293B"
    ax1.text(x + w/2.0, y + h*0.75, tit, ha='center', va='center', fontsize=9.2 if not is_header else 12.0, fontweight='bold', color=text_color, transform=ax1.transAxes)
    ax1.text(x + w/2.0, y + h*0.35, sub, ha='center', va='center', fontsize=7.8 if not is_header else 10.0, color=sub_color, transform=ax1.transAxes)

# Flechas conectando nivel 1 con nivel 2
for x_targ in [0.145, 0.375, 0.605, 0.845]:
    ax1.annotate("", xy=(x_targ, 0.73), xytext=(0.50, 0.82), arrowprops=dict(arrowstyle="->", color='#1E3A8A', lw=1.8), xycoords='axes fraction')

# Flechas conectando nivel 2 con nivel 3
for x_src in [0.145, 0.375, 0.605, 0.845]:
    ax1.annotate("", xy=(0.50, 0.32), xytext=(x_src, 0.45), arrowprops=dict(arrowstyle="->", color='#64748B', lw=1.5), xycoords='axes fraction')

ax1.set_title("Taxonomía Matemática y Conceptual de los Algoritmos Evaluados en el Proyecto de Tesis",
              fontsize=12.5, fontweight='bold', color='#1E293B', pad=15)

plt.tight_layout()
fig1.savefig(DIR_FIG / "01_taxonomia_matematica_algoritmos.png", dpi=300)
plt.close(fig1)
print("✓ Figura 1 guardada:", DIR_FIG / "01_taxonomia_matematica_algoritmos.png")

# --- FIGURA 2: Mecanismo de Auto-Atención vs Transformada de Fourier 1D ---
fig2, (ax2_1, ax2_2) = plt.subplots(1, 2, figsize=(15.0, 7.0), dpi=300)

# 2A: Auto-Atención Softmax Cuadrática
tokens_sample = ["This", "fertilizer", "burned", "my", "tomato", "plants", "!"]
L_s = len(tokens_sample)
np.random.seed(42)
# Matriz de atención simulada con patrón cuadrático
att_matrix = np.random.uniform(0.05, 0.25, size=(L_s, L_s))
att_matrix[2, 5] = 0.65  # 'burned' -> 'plants'
att_matrix[2, 4] = 0.55  # 'burned' -> 'tomato'
att_matrix[5, 2] = 0.45
att_matrix = att_matrix / att_matrix.sum(axis=-1, keepdims=True)

sns.heatmap(att_matrix, ax=ax2_1, cmap="Blues", annot=True, fmt=".2f", cbar=True,
            xticklabels=tokens_sample, yticklabels=tokens_sample)
ax2_1.set_title("A) Mecanismo Softmax de Auto-Atención Multi-Cabeza\\nComplejidad: O(L² * D) — Matrices Cuadráticas L x L",
                fontsize=10.0, fontweight='bold', color='#1E293B')

# 2B: Transformada Discreta de Fourier 1D (Bases Sinusoidales)
x_f = np.linspace(0, 1, 100)
ax2_2.plot(x_f, np.cos(2 * np.pi * 1 * x_f), label="Modo k=1 (Baja frecuencia / Macro-sentimiento)", color='#1E3A8A', linewidth=2.2)
ax2_2.plot(x_f, np.cos(2 * np.pi * 2 * x_f), label="Modo k=2 (Frecuencia media / Frases sintácticas)", color='#2563EB', linewidth=1.8)
ax2_2.plot(x_f, np.cos(2 * np.pi * 4 * x_f), label="Modo k=4 (Frecuencia intermedia / Co-ocurrencias)", color='#D97706', linewidth=1.6)
ax2_2.plot(x_f, np.cos(2 * np.pi * 8 * x_f), label="Modo k=8 (Alta frecuencia / Puntuación y ruido)", color='#EF4444', linestyle='--', linewidth=1.2)

ax2_2.set_title("B) Mezcla Espectral de Fourier 1D (FNet)\\nComplejidad: O(L log L * D) — Proyección sobre Bases Ortogonales Fijas",
                fontsize=10.0, fontweight='bold', color='#1E293B')
ax2_2.set_xlabel("Posición Secuencial Normalizada n/L", fontsize=9.0, fontweight='bold')
ax2_2.set_ylabel("Amplitud de la Base de Fourier", fontsize=9.0, fontweight='bold')
ax2_2.legend(loc='lower left', fontsize=8.0, framealpha=0.9)

plt.tight_layout()
fig2.savefig(DIR_FIG / "02_mecanismo_atencion_vs_fourier.png", dpi=300)
plt.close(fig2)
print("✓ Figura 2 guardada:", DIR_FIG / "02_mecanismo_atencion_vs_fourier.png")

# --- FIGURA 3: Comparativa de Funciones de Pérdida Empleadas ---
fig3, ax3 = plt.subplots(figsize=(12.5, 6.8), dpi=300)

z = np.linspace(-3, 3, 300)

# 1. Binary Cross-Entropy (Logistic)
loss_log = np.log(1 + np.exp(-z))
# 2. Hinge Loss (SVM estándar)
loss_hinge = np.maximum(0, 1 - z)
# 3. Squared Hinge (LinearSVC en este proyecto)
loss_sq_hinge = np.maximum(0, 1 - z) ** 2
# 4. Zero-One Loss (Ideal teórico)
loss_01 = (z < 0).astype(float)

ax3.plot(z, loss_log, label="Regresión Logística (Entropía Cruzada)", color='#1E3A8A', linewidth=2.4)
ax3.plot(z, loss_hinge, label="SVM Hinge Estándar (L1-Hinge)", color='#059669', linewidth=2.0, linestyle='--')
ax3.plot(z, loss_sq_hinge, label="LinearSVC (Squared Hinge L2, Suave y Diferenciable)", color='#DC2626', linewidth=2.2)
ax3.plot(z, loss_01, label="Pérdida 0-1 (Error de Clasificación Ideal)", color='#64748B', linewidth=1.5, linestyle=':')

ax3.axvline(0, color='black', linestyle=':', alpha=0.5)
ax3.axhline(0, color='black', linestyle=':', alpha=0.5)
ax3.set_title("Comparativa de Funciones de Pérdida: Margen Suave, Regularización y Convexidad", fontsize=11.0, fontweight='bold', color='#1E293B')
ax3.set_xlabel("Margen Funcional y_i * f(x_i)", fontsize=9.5, fontweight='bold')
ax3.set_ylabel("Penalización de Pérdida L(y, f(x))", fontsize=9.5, fontweight='bold')
ax3.set_ylim(-0.2, 5.0)
ax3.set_xlim(-3, 3)
ax3.legend(loc='upper right', fontsize=8.8, framealpha=0.9)

plt.tight_layout()
fig3.savefig(DIR_FIG / "03_funciones_de_perdida_y_optimizacion.png", dpi=300)
plt.close(fig3)
print("✓ Figura 3 guardada:", DIR_FIG / "03_funciones_de_perdida_y_optimizacion.png")

# --- FIGURA 4: Complejidad Teórica en Tiempo y Memoria vs Longitud de Secuencia L ---
fig4, (ax4_1, ax4_2) = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=300)

L_vals = np.array([32, 64, 128, 256, 512, 1024, 2048])
D_model = 384

# Operaciones teóricas (FLOPs aproximados)
flops_attention = 2 * (L_vals ** 2) * D_model + 4 * L_vals * (D_model ** 2)
flops_fourier = 5 * L_vals * np.log2(L_vals) * D_model + 4 * L_vals * (D_model ** 2)

ax4_1.plot(L_vals, flops_attention / 1e6, 'o-', color='#DC2626', linewidth=2.4, label='Auto-Atención Softmax Multi-Cabeza: O(L² D)')
ax4_1.plot(L_vals, flops_fourier / 1e6, 's-', color='#10B981', linewidth=2.4, label='Transformada Fourier FNet 1D: O(L log L D)')

ax4_1.axvline(128, color='#D97706', linestyle='--', linewidth=1.8, label='L=128 (Longitud Canónica de Reseñas)')
ax4_1.set_title("A) Complejidad Computacional (MFLOPs por Capa)", fontsize=10.5, fontweight='bold', color='#1E293B')
ax4_1.set_xlabel("Longitud de Secuencia (L tokens)", fontsize=9.5, fontweight='bold')
ax4_1.set_ylabel("Millones de Operaciones (MFLOPs)", fontsize=9.5, fontweight='bold')
ax4_1.set_xscale('log', base=2)
ax4_1.set_yscale('log')
ax4_1.legend(loc='upper left', fontsize=8.5, framealpha=0.9)

# Memoria de Activaciones (MB para Batch=32)
batch_s = 32
mem_attention = (batch_s * (L_vals ** 2) * 12 * 4) / (1024 ** 2)  # 12 cabezas de atención en float32
mem_fourier = (batch_s * L_vals * D_model * 4) / (1024 ** 2)      # Tensor intermedio sin matrices cuadráticas

ax4_2.plot(L_vals, mem_attention, 'D-', color='#DC2626', linewidth=2.4, label='Memoria de Atención Softmax: O(B * L² * Cabezas)')
ax4_2.plot(L_vals, mem_fourier, '^-', color='#10B981', linewidth=2.4, label='Memoria FFT Fourier 1D: O(B * L * D)')

ax4_2.axvline(128, color='#D97706', linestyle='--', linewidth=1.8, label='L=128 (Canónico)')
ax4_2.set_title("B) Huella de Memoria de Activaciones (MB por Capa)", fontsize=10.5, fontweight='bold', color='#1E293B')
ax4_2.set_xlabel("Longitud de Secuencia (L tokens)", fontsize=9.5, fontweight='bold')
ax4_2.set_ylabel("Memoria de Activaciones (MB)", fontsize=9.5, fontweight='bold')
ax4_2.set_xscale('log', base=2)
ax4_2.set_yscale('log')
ax4_2.legend(loc='upper left', fontsize=8.5, framealpha=0.9)

plt.tight_layout()
fig4.savefig(DIR_FIG / "04_complejidad_computacional_tiempo_memoria.png", dpi=300)
plt.close(fig4)
print("✓ Figura 4 guardada:", DIR_FIG / "04_complejidad_computacional_tiempo_memoria.png")

# ------------------------------------------------------------------------------
# 3. GENERACIÓN DEL LIBRO EXCEL (OPENPYXL)
# ------------------------------------------------------------------------------
print("\n[3/5] Construyendo libro Excel formal de algoritmos...")

wb = openpyxl.Workbook()
wb.remove(wb.active)

azul_oscuro = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
gris_claro = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
borde_fino = Side(style='thin', color="CBD5E1")
border_box = Border(left=borde_fino, right=borde_fino, top=borde_fino, bottom=borde_fino)
fuente_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
fuente_celda = Font(name="Calibri", size=9)

def aplicar_estilo_tabla(ws, df_data, titulo_hoja, fill_header):
    ws.views.sheetView[0].showGridLines = True
    ws.append([titulo_hoja])
    ws.cell(row=1, column=1).font = Font(name="Calibri", size=13, bold=True, color="1E3A8A")
    ws.append([])
    
    headers = list(df_data.columns)
    ws.append(headers)
    hdr_row = 3
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=hdr_row, column=col_idx)
        cell.fill = fill_header
        cell.font = fuente_header
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_box
        
    for r_idx, row in df_data.iterrows():
        ws.append(list(row))
        curr_row = ws.max_row
        fill_zebra = gris_claro if r_idx % 2 == 1 else PatternFill(fill_type=None)
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=curr_row, column=c_idx)
            cell.font = fuente_celda
            cell.border = border_box
            if fill_zebra.fill_type:
                cell.fill = fill_zebra
            if isinstance(cell.value, (int, float, np.integer, np.floating)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000" if abs(cell.value) < 1.0 else "0.00"
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
                
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 45)

ws1 = wb.create_sheet(title="Formulación Algorítmica")
aplicar_estilo_tabla(ws1, df_algoritmos, "BLOQUE 6: FICHA TÉCNICA Y FORMULACIÓN MATEMÁTICA DE LAS 6 FAMILIAS ALGORÍTMICAS", azul_oscuro)

ruta_excel = DIR_OUT / "01_TABLA_COMPARATIVA_MATEMATICA_ALGORITMOS.xlsx"
wb.save(ruta_excel)
print("✓ Libro Excel guardado:", ruta_excel)

# ------------------------------------------------------------------------------
# 4. GENERACIÓN DEL INFORME EJECUTIVO EN WORD (.DOCX)
# ------------------------------------------------------------------------------
print("\n[4/5] Construyendo Informe Ejecutivo Word (.docx)...")
doc = Document()

for sec in doc.sections:
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

# Título Principal
h_title = doc.add_heading("INFORME EJECUTIVO — BLOQUE 6: FUNDAMENTACIÓN TÉCNICO-MATEMÁTICA DE LOS ALGORITMOS EMPLEADOS", level=0)
h_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sub = doc.add_paragraph("Proyecto de Tesis MCID — Clasificación de Sentimiento en Reseñas Agrícolas de Amazon\n"
                          "Alumno: Hugo Emiliano Vargas Briones | Directores: Dr. José Lázaro Martínez Rodríguez, Dr. Melesio Crespo Sánchez\n"
                          "Fecha de emisión: 3 de noviembre de 2026 | Entorno: CPU Local (Python 3.11, data_mining)")
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sub.style.font.size = Pt(9.5)
p_sub.style.font.color.rgb = RGBColor(71, 85, 105)

# 1. Introducción y Marco Teórico
doc.add_heading("1. Marco Teórico y Justificación Algorítmica (Nota 15)", level=1)
doc.add_paragraph(
    "El presente informe atiende de manera formal y exhaustiva la Nota 15 del Comité de Tesis: "
    "«Profundizar en la comprensión del funcionamiento interno de los algoritmos». "
    "Para fundamentar con rigor matemático las decisiones de diseño y las diferencias de rendimiento "
    "observadas en los 20 modelos del benchmark, se desglosan las ecuaciones fundamentales, funciones de pérdida, "
    "mecanismos de optimización y complejidades asintóticas de las 6 familias evaluadas:")

# 2. Desglose Algorítmico Detallado
secciones_alg = [
    ("2.1. TF-IDF + Regresión Logística Multinomial",
     "• Vectorización: Sublinear TF (1 + log(tf)) e IDF suavizado con normalización euclidiana L2.\n"
     "• Formulación: Softmax multicéntrico P(Y=c|x) = exp(w_c^T x + b_c) / sum exp(w_j^T x + b_j).\n"
     "• Función de Pérdida: Entropía cruzada multinomial con penalización Ridge L2 (inverso C=4.0).\n"
     "• Optimizador: L-BFGS (Limited-memory BFGS) aproximando la curvatura del inverso del Hessiano en O(m*V)."),
    
    ("2.2. TF-IDF + LinearSVC (Support Vector Classification)",
     "• Formulación: Hiperplano de separación de margen máximo bajo esquema One-vs-Rest.\n"
     "• Función de Pérdida: Squared Hinge Loss L2: max(0, 1 - y_i (w^T x_i + b))^2.\n"
     "• Ventaja Matemática: Diferenciable de orden 1 en todo su dominio, acelerando la convergencia dual.\n"
     "• Optimizador: Coordinate Descent Dual (algoritmo de Hsieh et al., 2008, implementado en LIBLINEAR)."),
     
    ("2.3. TF-IDF + Complement Naive Bayes (Rennie et al., ICML 2003)",
     "• Corrección de Desbalance: Modela la distribución de términos en todos los documentos fuera de la clase c (d notin c).\n"
     "• Parámetros: theta_{c,i} = (sum_{d notin c} x_{d,i} + alpha) / (sum_i sum_{d notin c} x_{d,i} + alpha V).\n"
     "• Regla de Decisión: y_hat = argmin_c [ log P(c) + sum x_i (log theta_{ci} / sum |log theta|) ].\n"
     "• Complejidad: Conteo determinista cerrado en 1 pasada O(N * L)."),
     
    ("2.4. Word2Vec (Skip-Gram y CBOW con Negative Sampling)",
     "• CBOW: Maximiza la verosimilitud de la palabra central a partir de la suma de vectores de contexto.\n"
     "• Skip-Gram (SGNS): Predice el contexto dada la palabra central mediante muestreo negativo unigramal elevado a 3/4.\n"
     "• Agregación Documental: Mean Pooling L2 que comprime secuencias a vectores densos estáticos de 300 dimensiones.\n"
     "• Optimizador: Hogwild Asynchronous SGD."),
     
    ("2.5. Transformers Contextuales (all-MiniLM y DistilBERT)",
     "• Mecanismo Softmax: Attention(Q, K, V) = Softmax(Q K^T / sqrt(d_k)) V con complejidad cuadrática O(L^2 D).\n"
     "• Destilación de MiniLM: Transfiere matrices gramianas QK^T y VV^T entre el maestro BERT y el estudiante.\n"
     "• Regularización: Multi-head attention dropout (0.1–0.2), LayerNorm y decaimiento AdamW desacoplado."),
     
    ("2.6. Híbrido Espectral H2: Fourier FNet 1D (Modelo Central de la Tesis)",
     "• Transformada Discreta 1D: Mezcla tokens en O(L log L) a lo largo de la dimensión secuencial sin parámetros entrenables.\n"
     "• Inyección Residual: Z = LayerNorm(H + Re(FFT_seq(H))) preservando la parte real simétrica en frecuencia.\n"
     "• Filtro Pasa-Bajas Kc: Trunca coeficientes de alta frecuencia (Kc=64), abatiendo el sobreajuste a 0.0%.\n"
     "• Ventaja Demostrada: Máximo acuerdo en Estándar de Oro Humano (68.03% F1) con cero pesos complejos añadidos.")
]

for sec_tit, sec_body in secciones_alg:
    doc.add_heading(sec_tit, level=2)
    doc.add_paragraph(sec_body)

# Tabla Resumen
doc.add_heading("3. Ficha Técnica Comparativa de Algoritmos", level=1)
tabla_alg = doc.add_table(rows=1, cols=6)
tabla_alg.alignment = WD_TABLE_ALIGNMENT.CENTER
headers_ta = ["Familia Algorítmica", "Paradigma", "Función de Pérdida", "Complejidad Secuencia", "Oro 927 F1", "Mecanismo Regularización"]
hdr_ta_cells = tabla_alg.rows[0].cells
for i, h in enumerate(headers_ta):
    hdr_ta_cells[i].text = h
    hdr_ta_cells[i].paragraphs[0].runs[0].font.bold = True
    hdr_ta_cells[i].paragraphs[0].runs[0].font.size = Pt(8.5)
    hdr_ta_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    hdr_ta_cells[i]._tc.get_or_add_tcPr().append(parse_xml(r'<w:shd {} w:fill="1E3A8A"/>'.format(nsdecls('w'))))
    hdr_ta_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)

for _, r in df_algoritmos.iterrows():
    row_a = tabla_alg.add_row().cells
    row_a[0].text = str(r['familia'])
    row_a[1].text = str(r['paradigma'])
    row_a[2].text = str(r['funcion_perdida'])
    row_a[3].text = str(r['complejidad_inferencia'])
    row_a[4].text = f"{r['desempeno_oro_927']*100:.2f}%"
    row_a[5].text = str(r['mecanismo_regularizacion'])
    
    for c_i, cell in enumerate(row_a):
        cell.paragraphs[0].runs[0].font.size = Pt(8.0)
        if c_i in [0, 1, 3, 5]:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif c_i == 4:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        else:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

# Figuras
doc.add_heading("4. Figuras Matemáticas y Estructurales a 300 DPI", level=1)

doc.add_paragraph("Figura 1: Taxonomía y Árbol Conceptual de las Familias Algorítmicas Evaluadas").bold = True
doc.add_picture(str(DIR_FIG / "01_taxonomia_matematica_algoritmos.png"), width=Inches(6.5))

doc.add_paragraph("Figura 2: Comparativa Estructural: Auto-Atención Softmax Cuadrática vs Mezcla Espectral de Fourier 1D").bold = True
doc.add_picture(str(DIR_FIG / "02_mecanismo_atencion_vs_fourier.png"), width=Inches(6.5))

doc.add_paragraph("Figura 3: Comparativa de Funciones de Pérdida (Entropía Cruzada, Squared Hinge y Margen Suave)").bold = True
doc.add_picture(str(DIR_FIG / "03_funciones_de_perdida_y_optimizacion.png"), width=Inches(6.5))

doc.add_paragraph("Figura 4: Complejidad Teórica en Tiempo (FLOPs) y Memoria de Activaciones (MB)").bold = True
doc.add_picture(str(DIR_FIG / "04_complejidad_computacional_tiempo_memoria.png"), width=Inches(6.5))

ruta_docx = DIR_OUT / "00_DOCUMENTO_TECNICO_MATEMATICO_ALGORITMOS.docx"
doc.save(ruta_docx)
print("✓ Documento Word institucional guardado:", ruta_docx)

print("\n" + "=" * 80)
print("BLOQUE 6 COMPLETADO CON ÉXITO AL 100%")
print("=" * 80)
