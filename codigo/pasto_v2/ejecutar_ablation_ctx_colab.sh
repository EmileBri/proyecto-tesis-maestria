#!/usr/bin/env bash
set -uo pipefail

SESS="${1:-pasto_v2_ctx}"
BUNDLE="datos/pasto_v2/fase4_ctx_gpu_bundle.tar.gz"
OUT_LOC="resultados/pasto_v2"
PY="${PY:-python3}"
COLAB="${COLAB:-colab}"

mkdir -p "$OUT_LOC"

py_call() {
  local tmax="$1"
  shift
  "$PY" -c "
import os, signal, subprocess, sys
tmax = float(sys.argv[1])
p = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    sys.exit(p.wait(timeout=tmax))
except subprocess.TimeoutExpired:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        p.kill()
    sys.exit(124)
" "$tmax" "$@"
}

ejecutar_con_watchdog() {
  local s="$1"
  "$PY" -u -c "
import codecs, os, select, signal, subprocess, sys, time
cmd = sys.argv[1:]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
fd = proc.stdout.fileno()
dec = codecs.getincrementaldecoder('utf-8')('replace')
last_act = time.monotonic()
err_at = None
tail = ''
eof = False

def kill_pg():
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass

while not eof:
    rlist, _, _ = select.select([fd], [], [], 1.0)
    now = time.monotonic()
    if rlist:
        chunk = os.read(fd, 4096)
        if not chunk:
            eof = True
        else:
            txt = dec.decode(chunk, final=False)
            if txt:
                sys.stdout.write(txt)
                sys.stdout.flush()
                last_act = now
                tail = (tail + txt)[-2500:]
                if ('RuntimeError: Connection was lost.' in tail or 'WebSocketConnectionClosedException' in tail) and err_at is None:
                    err_at = now
    if err_at is not None and (now - err_at) >= 15.0 and proc.poll() is None:
        kill_pg()
        proc.wait(timeout=10)
        sys.exit(124)
    if (now - last_act) >= 360.0 and proc.poll() is None:
        kill_pg()
        proc.wait(timeout=10)
        sys.exit(124)

rem = dec.decode(b'', final=True)
if rem:
    sys.stdout.write(rem)
    sys.stdout.flush()
try:
    rc = proc.wait(timeout=15)
except subprocess.TimeoutExpired:
    kill_pg()
    rc = 124
sys.exit(rc)
" "$COLAB" exec -s "$s" --timeout 1800 -f codigo/pasto_v2/11b_entrenar_ablation_contexto_colab.py
}

estado_local() {
  "$PY" -c "
import os, pandas as pd
r_p = '$OUT_LOC/07_ablation_contexto_entrada_resumen.csv'
o_p = '$OUT_LOC/07_ablation_contexto_entrada_oro927_preds.csv'
if not (os.path.exists(r_p) and os.path.exists(o_p) and os.path.getsize(r_p) > 0 and os.path.getsize(o_p) > 0):
    print('0 0')
    raise SystemExit(0)
r = pd.read_csv(r_p)
cols = set(pd.read_csv(o_p, nrows=1).columns)
valid = {s for s in r['slug'].dropna().astype(str) if f'pred_{s}_ctx' in cols}
print(f'{len(valid)} {int(len(valid) >= 6)}')
"
}

subir_insumos() {
  local s="$1"
  if ! py_call 45 "$COLAB" ls -s "$s" /content 2>/dev/null | grep -q "fase4_ctx_gpu_bundle.tar.gz"; then
    py_call 120 "$COLAB" upload -s "$s" "$BUNDLE" /content/fase4_ctx_gpu_bundle.tar.gz
  fi
  local archivos=(07_ablation_contexto_entrada_10folds.csv 07_ablation_contexto_entrada_resumen.csv 07_ablation_contexto_entrada_oro927_preds.csv)
  local hay_csv=0
  for f in "${archivos[@]}"; do
    if [ -s "$OUT_LOC/$f" ]; then hay_csv=1; break; fi
  done
  if [ "$hay_csv" -eq 1 ]; then
    printf "import os\nos.makedirs('/content/pasto_v2_ctx_out', exist_ok=True)\n" | py_call 45 "$COLAB" exec -s "$s" --timeout 30 -f /dev/stdin >/dev/null 2>&1 || true
    for f in "${archivos[@]}"; do
      if [ -s "$OUT_LOC/$f" ]; then
        py_call 90 "$COLAB" upload -s "$s" "$OUT_LOC/$f" "/content/pasto_v2_ctx_out/$f" || true
      fi
    done
  fi
}

descargar_salidas() {
  local s="$1"
  for f in 07_ablation_contexto_entrada_10folds.csv 07_ablation_contexto_entrada_resumen.csv 07_ablation_contexto_entrada_oro927_preds.csv; do
    py_call 90 "$COLAB" download -s "$s" "/content/pasto_v2_ctx_out/$f" "$OUT_LOC/$f" 2>/dev/null || true
  done
}

limpiar_huerfanos() {
  for ep in $("$COLAB" sessions 2>/dev/null | awk '/^\[\?\]/{print $2}'); do
    echo ">>> Liberando sesión huérfana $ep..."
    py_call 45 "$COLAB" stop -s "$ep" >/dev/null 2>&1 || true
  done
}

asegurar_sesion() {
  if py_call 30 "$COLAB" sessions 2>/dev/null | grep -q "\[$SESS\]"; then
    return 0
  fi
  limpiar_huerfanos
  echo ">>> Solicitando GPU en Colab Pro (A100 -> L4 -> T4)..."
  for intento in 1 2 3 4; do
    if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=10 py_call 120 "$COLAB" new -s "$SESS" --gpu A100 2>&1; then
      return 0
    fi
    limpiar_huerfanos
    if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=10 py_call 120 "$COLAB" new -s "$SESS" --gpu L4 2>&1; then
      return 0
    fi
    limpiar_huerfanos
    if [ "$intento" -ge 2 ]; then
      if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=10 py_call 120 "$COLAB" new -s "$SESS" --gpu T4 2>&1; then
        return 0
      fi
      limpiar_huerfanos
    fi
    sleep 30
  done
  return 1
}

read -r VALID_PREV DONE_PREV <<< "$(estado_local)"
if [ "$DONE_PREV" -eq 1 ]; then
  echo "=== ABLACIÓN DE CONTEXTO YA COMPLETA (6/6) ==="
  py_call 45 "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  "$COLAB" sessions
  "$COLAB" usage
  exit 0
fi

CONSEC_FAIL=0
for iter in $(seq 1 20); do
  echo "=== [FASE 4B CICLO $iter/20 | validas=$VALID_PREV/6 | fail=$CONSEC_FAIL] $(date) ==="
  if ! asegurar_sesion; then
    sleep 45
    continue
  fi
  subir_insumos "$SESS"

  if ejecutar_con_watchdog "$SESS"; then
    descargar_salidas "$SESS"
    CONSEC_FAIL=0
  else
    echo ">>> [aviso] ejecución interrumpida; descargando checkpoints..."
    descargar_salidas "$SESS"
    read -r VALID_NOW DONE_NOW <<< "$(estado_local)"
    if [ "$VALID_NOW" -gt "$VALID_PREV" ] || [ "$DONE_NOW" -eq 1 ]; then
      CONSEC_FAIL=0
    else
      CONSEC_FAIL=$((CONSEC_FAIL + 1))
    fi
    if [ "$DONE_NOW" -eq 1 ]; then
      py_call 45 "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
      echo "=== FASE 4B COMPLETADA 6/6 Y COLAB APAGADO ==="
      "$COLAB" sessions
      "$COLAB" usage
      exit 0
    fi
    if [ "$CONSEC_FAIL" -eq 1 ]; then
      py_call 45 "$COLAB" restart-kernel -s "$SESS" >/dev/null 2>&1 || true
      sleep 10
    elif [ "$CONSEC_FAIL" -ge 2 ]; then
      py_call 45 "$COLAB" stop --all >/dev/null 2>&1 || true
      CONSEC_FAIL=0
      sleep 15
    fi
    VALID_PREV="$VALID_NOW"
    continue
  fi

  read -r VALID_NOW DONE_NOW <<< "$(estado_local)"
  VALID_PREV="$VALID_NOW"
  echo ">>> Configuraciones completadas: $VALID_NOW / 6"
  if [ "$DONE_NOW" -eq 1 ]; then
    py_call 45 "$COLAB" stop --all >/dev/null 2>&1 || true
    echo "=== FASE 4B COMPLETADA 6/6 Y COLAB APAGADO ==="
    "$COLAB" sessions
    "$COLAB" usage
    exit 0
  fi
done

echo "ERROR: Fase 4B no completó 6/6 en 20 ciclos." >&2
py_call 45 "$COLAB" stop --all >/dev/null 2>&1 || true
exit 1
