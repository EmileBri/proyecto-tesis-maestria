#!/usr/bin/env bash
set -uo pipefail

SESS="${1:-pasto_v2_52k}"
IN_LOC="datos/pasto_v2/pasto_v2_52k_input.csv.gz"
CKPT_LOC="datos/pasto_v2/ckpt_pasto_v2_52k.csv.gz"
FINAL_LOC="datos/pasto_v2/pasto_v2_pseudoetiquetas_52k.csv.gz"
PY="${PY:-python3}"

subir_insumos() {
  local s="$1"
  if ! ~/.local/bin/colab ls -s "$s" /content 2>/dev/null | grep -q "pasto_v2_52k_input.csv.gz"; then
    ~/.local/bin/colab upload -s "$s" "$IN_LOC" /content/pasto_v2_52k_input.csv.gz
  fi
  if [ -s "$CKPT_LOC" ]; then
    ~/.local/bin/colab upload -s "$s" "$CKPT_LOC" /content/pasto_v2_pseudoetiquetas_52k.csv.gz
  fi
}

asegurar_sesion() {
  if ~/.local/bin/colab sessions 2>/dev/null | grep -q "\[$SESS\]"; then
    return 0
  fi
  echo ">>> Sesión $SESS no activa; asignando nueva GPU (A100 -> L4 -> T4)..."
  for intento in 1 2 3 4 5; do
    for spec in "A100" "L4"; do
      if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=10 ~/.local/bin/colab new -s "$SESS" --gpu "$spec" 2>&1; then
        subir_insumos "$SESS"
        return 0
      fi
    done
    if [ "$intento" -ge 2 ]; then
      echo ">>> A100 y L4 sin cupo temporal (intento $intento); probando T4 (NF4-4bit FP16)..."
      if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=10 ~/.local/bin/colab new -s "$SESS" --gpu "T4" 2>&1; then
        subir_insumos "$SESS"
        return 0
      fi
    fi
    echo ">>> Sin cupo GPU en intento $intento; esperando 45 s..."
    sleep 45
  done
  return 1
}

for iter in $(seq 1 35); do
  echo "=== [CICLO $iter/35] $(date) ==="
  if ! asegurar_sesion; then
    echo ">>> No se pudo asignar GPU en 5 intentos; esperando 60 s..."
    sleep 60
    continue
  fi

  subir_insumos "$SESS"

  if ~/.local/bin/colab exec -s "$SESS" --timeout 5400 -f codigo/pasto_v2/03_pseudoetiquetar_52k_con_contexto_colab.py; then
    ~/.local/bin/colab download -s "$SESS" /content/pasto_v2_pseudoetiquetas_52k.csv.gz "$CKPT_LOC" || true
  else
    echo ">>> [aviso] colab exec cayó; respaldando checkpoint y reiniciando kernel..."
    ~/.local/bin/colab download -s "$SESS" /content/pasto_v2_pseudoetiquetas_52k.csv.gz "$CKPT_LOC" 2>/dev/null || true
    ~/.local/bin/colab restart-kernel -s "$SESS" 2>/dev/null || true
    sleep 15
    continue
  fi

  if [ ! -s "$CKPT_LOC" ]; then
    echo ">>> [aviso] Checkpoint aún no descargado; reintentando..."
    sleep 10
    continue
  fi

  STATUS=$($PY -c "
import pandas as pd
df = pd.read_csv('$CKPT_LOC')
ok = 'voto_ensamble_7b9b' in df.columns and df['voto_ensamble_7b9b'].notna().all()
q = int(df['qwen_7b_etiqueta'].notna().sum()) if 'qwen_7b_etiqueta' in df.columns else 0
l = int(df['llama_8b_etiqueta'].notna().sum()) if 'llama_8b_etiqueta' in df.columns else 0
g = int(df['gemma_9b_etiqueta'].notna().sum()) if 'gemma_9b_etiqueta' in df.columns else 0
print(f'DONE={ok} q={q} l={l} g={g}')
")
  echo ">>> Respaldo local verificado: $STATUS"
  if echo "$STATUS" | grep -q "DONE=True"; then
    cp "$CKPT_LOC" "$FINAL_LOC"
    ~/.local/bin/colab stop -s "$SESS"
    echo "=== FASE 2B PASTO v2 COMPLETADA 100% Y COLAB APAGADO ==="
    ~/.local/bin/colab sessions
    ~/.local/bin/colab usage
    exit 0
  fi
done
echo "ERROR: Se alcanzó el máximo de ciclos sin completar." >&2
~/.local/bin/colab stop -s "$SESS" >/dev/null 2>&1 || true
exit 1
