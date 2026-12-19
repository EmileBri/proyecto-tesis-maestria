#!/usr/bin/env bash
set -uo pipefail

SESS="${1:-veg_chunked}"
CKPT_LOC="datos/vegetales/pseudoetiquetado/ckpt_108k_parcial.csv.gz"
FINAL_LOC="datos/vegetales/pseudoetiquetado/vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz"
PY="${PY:-python3}"

subir_insumos() {
  local s="$1"
  if ! ~/.local/bin/colab ls -s "$s" /content 2>/dev/null | grep -q "veg_inputs.tar.gz"; then
    ~/.local/bin/colab upload -s "$s" /tmp/veg_inputs.tar.gz /content/veg_inputs.tar.gz
  fi
  if [ -s "$CKPT_LOC" ]; then
    ~/.local/bin/colab upload -s "$s" "$CKPT_LOC" /content/vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz
  fi
}

asegurar_sesion() {
  if ~/.local/bin/colab sessions 2>/dev/null | grep -q "\[$SESS\]"; then
    return 0
  fi
  echo ">>> Sesión $SESS no activa; asignando nueva GPU (A100 -> L4)..."
  for spec in "A100" "L4"; do
    if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=15 ~/.local/bin/colab new -s "$SESS" --gpu "$spec" 2>&1; then
      subir_insumos "$SESS"
      return 0
    fi
  done
  return 1
}

subir_insumos "$SESS"

for iter in $(seq 1 30); do
  echo "=== [CICLO $iter/30] $(date) ==="
  if ! asegurar_sesion; then
    echo ">>> Sin cupo GPU ahora; esperando 60 s..."
    sleep 60
    continue
  fi

  if ~/.local/bin/colab exec -s "$SESS" --timeout 600 -f codigo/vegetales/03_pseudoetiquetar_108k_con_contexto_colab.py; then
    ~/.local/bin/colab download -s "$SESS" /content/vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz "$CKPT_LOC" || true
  else
    echo ">>> [aviso] colab exec cayó (posible reciclaje WebSocket); verificando sesión y recuperando..."
    ~/.local/bin/colab download -s "$SESS" /content/vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz "$CKPT_LOC" 2>/dev/null || true
    ~/.local/bin/colab restart-kernel -s "$SESS" 2>/dev/null || true
    sleep 15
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
    echo "=== COMPLETADO 100% Y COLAB APAGADO ==="
    ~/.local/bin/colab sessions
    ~/.local/bin/colab usage
    exit 0
  fi
done
echo "ERROR: Se alcanzó el máximo de ciclos sin completar." >&2
exit 1
