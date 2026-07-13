#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Caminhos do repositório
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "$REPO_ROOT"

echo "===================================================="
echo "BATERIA FINAL LIMPA V3 - TCC MIDDLEWARE LLM"
echo "===================================================="
echo "[INFO] Repositório: $REPO_ROOT"

# ============================================================
# Ambiente Python
# ============================================================

if [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
  echo "[INFO] Ativando ambiente virtual local: $REPO_ROOT/.venv"
  source "$REPO_ROOT/.venv/bin/activate"
elif [ -f "$HOME/tcc_middleware/venv/bin/activate" ]; then
  echo "[INFO] Ativando ambiente virtual antigo: $HOME/tcc_middleware/venv"
  source "$HOME/tcc_middleware/venv/bin/activate"
else
  echo "[AVISO] Nenhum ambiente virtual encontrado. Usando python3 do sistema."
fi

# Permite importar src/middleware.py como módulo middleware.
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

# ============================================================
# Configurações gerais
# ============================================================

URL_MIDDLEWARE_HEALTH="http://127.0.0.1:8000/health"

MODEL_NAME="${MODEL_NAME:-gemma-4-e4b}"
MCP=4

TOTAL_BURST=50
REPETICOES_BURST=3
REPETICOES_OPEN_LOOP=3

TIMEOUT_CLIENTE=300
TIMEOUT_BACKEND_MIDDLEWARE=240

PERFIS_BURST=("curto" "medio" "longo")
ESTRATEGIAS=("pass_through" "semaforo" "fifo" "batch_estatico" "batch_dinamico")

# Formato: perfil|rate|duration
# curto: carga leve e alta taxa
# medio: carga intermediária
# longo: carga pesada, taxa menor para evitar um cenário extremo de estresse
OPEN_LOOP_CONFIGS=(
  "curto|10|60"
  "medio|1|60"
  "longo|0.3|180"
)

DATA_BATERIA=$(date +"%Y-%m-%d_%H-%M-%S")
SAIDA_DIR="resultados_bateria_final_limpa_v3_${DATA_BATERIA}"
LOG_DIR="logs_bateria_final"

mkdir -p "$SAIDA_DIR"
mkdir -p "$LOG_DIR"

# ============================================================
# Funções auxiliares
# ============================================================

parar_middleware() {
  echo "[INFO] Parando possíveis middlewares antigos..."
  pkill -f "uvicorn middleware:app" || true
  sleep 3
}

pausa_pos_execucao_burst() {
  local perfil="$1"

  if [ "$perfil" = "longo" ]; then
    echo "[INFO] Pausa pós-burst longo..."
    sleep 60
  elif [ "$perfil" = "medio" ]; then
    echo "[INFO] Pausa pós-burst médio..."
    sleep 30
  else
    echo "[INFO] Pausa pós-burst curto..."
    sleep 15
  fi
}

pausa_pos_execucao_open_loop() {
  local perfil="$1"

  if [ "$perfil" = "longo" ]; then
    echo "[INFO] Pausa pós-open-loop longo..."
    sleep 90
  elif [ "$perfil" = "medio" ]; then
    echo "[INFO] Pausa pós-open-loop médio..."
    sleep 45
  else
    echo "[INFO] Pausa pós-open-loop curto..."
    sleep 30
  fi
}

iniciar_middleware() {
  local estrategia="$1"

  parar_middleware

  echo ""
  echo "===================================================="
  echo "Iniciando middleware"
  echo "Estratégia: $estrategia"
  echo "Modelo: $MODEL_NAME"
  echo "Timeout backend middleware: ${TIMEOUT_BACKEND_MIDDLEWARE}s"
  echo "===================================================="

  MIDDLEWARE_STRATEGY="$estrategia" \
  MODELO_LLM="$MODEL_NAME" \
  TIMEOUT_HTTP_BACKEND="$TIMEOUT_BACKEND_MIDDLEWARE" \
  LIMITE_CONCORRENCIA_BACKEND=4 \
  NUM_WORKERS_FIFO=4 \
  BATCH_ESTATICO_TAMANHO_MAX=4 \
  BATCH_ESTATICO_TIMEOUT_MS=50 \
  BATCH_DINAMICO_LIMIAR_ALTO=8 \
  BATCH_DINAMICO_LIMIAR_MEDIO=3 \
  BATCH_DINAMICO_LOTE_ALTO=4 \
  BATCH_DINAMICO_LOTE_MEDIO=3 \
  BATCH_DINAMICO_LOTE_BAIXO=2 \
  BATCH_DINAMICO_TIMEOUT_ALTO_MS=10 \
  BATCH_DINAMICO_TIMEOUT_MEDIO_MS=30 \
  BATCH_DINAMICO_TIMEOUT_BAIXO_MS=50 \
  uvicorn middleware:app --host 127.0.0.1 --port 8000 \
    > "${LOG_DIR}/middleware_final_limpa_v3_${estrategia}_${DATA_BATERIA}.log" 2>&1 &

  MIDDLEWARE_PID=$!
  echo "[INFO] PID middleware: $MIDDLEWARE_PID"

  sleep 5

  if ! kill -0 "$MIDDLEWARE_PID" 2>/dev/null; then
    echo "[ERRO] Middleware morreu ao iniciar. Log:"
    cat "${LOG_DIR}/middleware_final_limpa_v3_${estrategia}_${DATA_BATERIA}.log"
    exit 1
  fi

  echo "[INFO] Verificando /health..."
  HEALTH=$(curl -s "$URL_MIDDLEWARE_HEALTH")
  echo "$HEALTH"
  echo ""

  if ! echo "$HEALTH" | grep -q "\"estrategia\":\"$estrategia\""; then
    echo "[ERRO] Estratégia esperada: $estrategia"
    echo "[ERRO] Health retornou: $HEALTH"
    echo "[ERRO] Abortando para não coletar resultado errado."
    exit 1
  fi

  echo "[OK] Middleware iniciou com estratégia correta: $estrategia"
}

trap parar_middleware EXIT

# ============================================================
# Execução da bateria
# ============================================================

echo ""
echo "[1/7] Limpando middleware antigo e verificando LM Studio..."
parar_middleware

curl -s http://127.0.0.1:1234/v1/models > /dev/null
echo "[OK] LM Studio respondeu em /v1/models"

echo ""
echo "[2/7] Warm-up direto curto..."
python3 scripts/gerador_carga_final.py \
  --target direto \
  --total 5 \
  --perfil curto \
  --modo burst \
  --mcp "$MCP" \
  --model "$MODEL_NAME" \
  --timeout 120 \
  --cenario "warmup_direto_final_limpa_v3_${MODEL_NAME}" \
  --saida-dir "$SAIDA_DIR"

sleep 10

echo ""
echo "[3/7] BURST direto | perfis curto, médio e longo | c${TOTAL_BURST}"

for perfil in "${PERFIS_BURST[@]}"; do
  for rep in $(seq 1 "$REPETICOES_BURST"); do
    echo ""
    echo ">>> BURST DIRETO | perfil=$perfil | total=$TOTAL_BURST | timeout=$TIMEOUT_CLIENTE | rep=$rep/$REPETICOES_BURST"

    python3 scripts/gerador_carga_final.py \
      --target direto \
      --total "$TOTAL_BURST" \
      --perfil "$perfil" \
      --modo burst \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "final_limpa_v3_burst_direto_${perfil}_c${TOTAL_BURST}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao_burst "$perfil"
  done
done

echo ""
echo "[4/7] BURST middleware | todas as estratégias | perfis curto, médio e longo | c${TOTAL_BURST}"

for estrategia in "${ESTRATEGIAS[@]}"; do
  iniciar_middleware "$estrategia"

  echo "[INFO] Warm-up middleware estratégia=$estrategia"
  python3 scripts/gerador_carga_final.py \
    --target middleware \
    --total 5 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 120 \
    --cenario "warmup_${estrategia}_final_limpa_v3_${MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10

  for perfil in "${PERFIS_BURST[@]}"; do
    for rep in $(seq 1 "$REPETICOES_BURST"); do
      echo ""
      echo ">>> BURST MIDDLEWARE | estrategia=$estrategia | perfil=$perfil | total=$TOTAL_BURST | client_timeout=$TIMEOUT_CLIENTE | backend_timeout=$TIMEOUT_BACKEND_MIDDLEWARE | rep=$rep/$REPETICOES_BURST"

      python3 scripts/gerador_carga_final.py \
        --target middleware \
        --total "$TOTAL_BURST" \
        --perfil "$perfil" \
        --modo burst \
        --mcp "$MCP" \
        --model "$MODEL_NAME" \
        --timeout "$TIMEOUT_CLIENTE" \
        --cenario "final_limpa_v3_burst_${estrategia}_${perfil}_c${TOTAL_BURST}_rep${rep}" \
        --saida-dir "$SAIDA_DIR"

      pausa_pos_execucao_burst "$perfil"
    done
  done

  parar_middleware

  echo "[INFO] Pausa entre estratégias burst..."
  sleep 60
done

echo ""
echo "[5/7] OPEN-LOOP direto | perfis curto, médio e longo"

for config in "${OPEN_LOOP_CONFIGS[@]}"; do
  IFS="|" read -r perfil rate duration <<< "$config"

  for rep in $(seq 1 "$REPETICOES_OPEN_LOOP"); do
    echo ""
    echo ">>> OPEN-LOOP DIRETO | perfil=$perfil | rate=$rate req/s | duration=${duration}s | timeout=$TIMEOUT_CLIENTE | rep=$rep/$REPETICOES_OPEN_LOOP"

    python3 scripts/gerador_carga_final.py \
      --target direto \
      --perfil "$perfil" \
      --modo open_loop \
      --rate "$rate" \
      --duration "$duration" \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "final_limpa_v3_openloop_direto_${perfil}_rate${rate}_d${duration}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao_open_loop "$perfil"
  done
done

echo ""
echo "[6/7] OPEN-LOOP middleware | todas as estratégias | perfis curto, médio e longo"

for estrategia in "${ESTRATEGIAS[@]}"; do
  iniciar_middleware "$estrategia"

  echo "[INFO] Warm-up middleware open-loop estratégia=$estrategia"
  python3 scripts/gerador_carga_final.py \
    --target middleware \
    --total 5 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 120 \
    --cenario "warmup_openloop_${estrategia}_final_limpa_v3_${MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10

  for config in "${OPEN_LOOP_CONFIGS[@]}"; do
    IFS="|" read -r perfil rate duration <<< "$config"

    for rep in $(seq 1 "$REPETICOES_OPEN_LOOP"); do
      echo ""
      echo ">>> OPEN-LOOP MIDDLEWARE | estrategia=$estrategia | perfil=$perfil | rate=$rate req/s | duration=${duration}s | client_timeout=$TIMEOUT_CLIENTE | backend_timeout=$TIMEOUT_BACKEND_MIDDLEWARE | rep=$rep/$REPETICOES_OPEN_LOOP"

      python3 scripts/gerador_carga_final.py \
        --target middleware \
        --perfil "$perfil" \
        --modo open_loop \
        --rate "$rate" \
        --duration "$duration" \
        --mcp "$MCP" \
        --model "$MODEL_NAME" \
        --timeout "$TIMEOUT_CLIENTE" \
        --cenario "final_limpa_v3_openloop_${estrategia}_${perfil}_rate${rate}_d${duration}_rep${rep}" \
        --saida-dir "$SAIDA_DIR"

      pausa_pos_execucao_open_loop "$perfil"
    done
  done

  parar_middleware

  echo "[INFO] Pausa entre estratégias open-loop..."
  sleep 60
done

echo ""
echo "[7/7] Finalizando..."
parar_middleware

echo ""
echo "===================================================="
echo "[OK] Bateria final limpa V3 concluída."
echo "Resultados em: $SAIDA_DIR"
echo "Logs em: $LOG_DIR"
echo "===================================================="