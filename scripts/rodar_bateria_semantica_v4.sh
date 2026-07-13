#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Caminhos do repositório
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "$REPO_ROOT"

echo "===================================================="
echo "BATERIA SEMÂNTICA V4 - TCC MIDDLEWARE LLM"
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

# Total lógico de requisições por cenário.
# 48 divide bem por 2, 4 e 8.
TOTAL_BURST=48

REPETICOES_BURST=3

# Timeouts maiores porque batching semântico pode gerar prompts e respostas maiores.
TIMEOUT_CLIENTE=600
TIMEOUT_BACKEND_MIDDLEWARE=540

# Perfis:
# - curto, medio e longo: desempenho controlado;
# - heterogeneo: robustez semântica com perguntas de tipos diferentes.
PERFIS_BURST=("curto" "medio" "longo" "heterogeneo")

# Tamanhos de lote semântico.
SEMANTIC_BATCH_SIZES=(2 4 8)

# Configuração da estratégia semantic_batch.
SEMANTIC_BATCH_TIMEOUT_MS=200
SEMANTIC_BATCH_MAX_TOKENS_MARGIN=1024
SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO=4096

# Número de workers semânticos.
# Usar 1 evita dividir a formação dos lotes entre múltiplos workers e torna
# a análise do tamanho dos lotes mais controlada.
NUM_WORKERS_SEMANTIC_BATCH=1

DATA_BATERIA=$(date +"%Y-%m-%d_%H-%M-%S")
SAIDA_DIR="resultados_bateria_semantica_v4_${DATA_BATERIA}"
LOG_DIR="logs_bateria_semantica"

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

pausa_pos_execucao() {
  local perfil="$1"

  if [ "$perfil" = "longo" ]; then
    echo "[INFO] Pausa pós-execução perfil longo..."
    sleep 90
  elif [ "$perfil" = "medio" ]; then
    echo "[INFO] Pausa pós-execução perfil médio..."
    sleep 45
  elif [ "$perfil" = "heterogeneo" ]; then
    echo "[INFO] Pausa pós-execução perfil heterogêneo..."
    sleep 60
  else
    echo "[INFO] Pausa pós-execução perfil curto..."
    sleep 20
  fi
}

iniciar_middleware_pass_through() {
  parar_middleware

  echo ""
  echo "===================================================="
  echo "Iniciando middleware"
  echo "Estratégia: pass_through"
  echo "Modelo: $MODEL_NAME"
  echo "Timeout backend middleware: ${TIMEOUT_BACKEND_MIDDLEWARE}s"
  echo "===================================================="

  MIDDLEWARE_STRATEGY="pass_through" \
  MODELO_LLM="$MODEL_NAME" \
  TIMEOUT_HTTP_BACKEND="$TIMEOUT_BACKEND_MIDDLEWARE" \
  LIMITE_CONCORRENCIA_BACKEND=4 \
  uvicorn middleware:app --host 127.0.0.1 --port 8000 \
    > "${LOG_DIR}/middleware_v4_pass_through_${DATA_BATERIA}.log" 2>&1 &

  MIDDLEWARE_PID=$!
  echo "[INFO] PID middleware: $MIDDLEWARE_PID"

  sleep 5

  if ! kill -0 "$MIDDLEWARE_PID" 2>/dev/null; then
    echo "[ERRO] Middleware morreu ao iniciar. Log:"
    cat "${LOG_DIR}/middleware_v4_pass_through_${DATA_BATERIA}.log"
    exit 1
  fi

  echo "[INFO] Verificando /health..."
  HEALTH=$(curl -s "$URL_MIDDLEWARE_HEALTH")
  echo "$HEALTH"
  echo ""

  if ! echo "$HEALTH" | grep -q "\"estrategia\":\"pass_through\""; then
    echo "[ERRO] Estratégia esperada: pass_through"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  echo "[OK] Middleware iniciou com estratégia pass_through"
}

iniciar_middleware_semantic_batch() {
  local batch_size="$1"

  parar_middleware

  echo ""
  echo "===================================================="
  echo "Iniciando middleware"
  echo "Estratégia: semantic_batch"
  echo "Tamanho máximo do lote semântico: $batch_size"
  echo "Modelo: $MODEL_NAME"
  echo "Timeout backend middleware: ${TIMEOUT_BACKEND_MIDDLEWARE}s"
  echo "Workers semantic batch: ${NUM_WORKERS_SEMANTIC_BATCH}"
  echo "===================================================="

  MIDDLEWARE_STRATEGY="semantic_batch" \
  MODELO_LLM="$MODEL_NAME" \
  TIMEOUT_HTTP_BACKEND="$TIMEOUT_BACKEND_MIDDLEWARE" \
  LIMITE_CONCORRENCIA_BACKEND=4 \
  SEMANTIC_BATCH_TAMANHO_MAX="$batch_size" \
  SEMANTIC_BATCH_TIMEOUT_MS="$SEMANTIC_BATCH_TIMEOUT_MS" \
  NUM_WORKERS_SEMANTIC_BATCH="$NUM_WORKERS_SEMANTIC_BATCH" \
  SEMANTIC_BATCH_MAX_TOKENS_MARGIN="$SEMANTIC_BATCH_MAX_TOKENS_MARGIN" \
  SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO="$SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO" \
  SEMANTIC_BATCH_INCLUIR_PERFIL=1 \
  uvicorn middleware:app --host 127.0.0.1 --port 8000 \
    > "${LOG_DIR}/middleware_v4_semantic_b${batch_size}_${DATA_BATERIA}.log" 2>&1 &

  MIDDLEWARE_PID=$!
  echo "[INFO] PID middleware: $MIDDLEWARE_PID"

  sleep 5

  if ! kill -0 "$MIDDLEWARE_PID" 2>/dev/null; then
    echo "[ERRO] Middleware morreu ao iniciar. Log:"
    cat "${LOG_DIR}/middleware_v4_semantic_b${batch_size}_${DATA_BATERIA}.log"
    exit 1
  fi

  echo "[INFO] Verificando /health..."
  HEALTH=$(curl -s "$URL_MIDDLEWARE_HEALTH")
  echo "$HEALTH"
  echo ""

  if ! echo "$HEALTH" | grep -q "\"estrategia\":\"semantic_batch\""; then
    echo "[ERRO] Estratégia esperada: semantic_batch"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  if ! echo "$HEALTH" | grep -q "\"tamanho_max\":$batch_size"; then
    echo "[ERRO] Tamanho de lote semântico esperado: $batch_size"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  echo "[OK] Middleware iniciou com semantic_batch tamanho=$batch_size"
}

rodar_warmup_direto() {
  echo ""
  echo "[WARM-UP] Direto curto"

  python3 scripts/gerador_carga_final.py \
    --target direto \
    --total 5 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 120 \
    --cenario "warmup_direto_semantica_v4_${MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10
}

rodar_warmup_middleware() {
  local estrategia_nome="$1"
  local extra_cenario="$2"

  echo ""
  echo "[WARM-UP] Middleware estratégia=$estrategia_nome"

  python3 scripts/gerador_carga_final.py \
    --target middleware \
    --total 5 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 120 \
    --cenario "warmup_${estrategia_nome}_${extra_cenario}_semantica_v4_${MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10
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
echo "[2/7] Warm-up direto..."
rodar_warmup_direto

echo ""
echo "[3/7] BURST direto individual | perfis curto, médio, longo e heterogêneo | c${TOTAL_BURST}"

for perfil in "${PERFIS_BURST[@]}"; do
  for rep in $(seq 1 "$REPETICOES_BURST"); do
    echo ""
    echo ">>> V4 BURST DIRETO | perfil=$perfil | total=$TOTAL_BURST | timeout=$TIMEOUT_CLIENTE | rep=$rep/$REPETICOES_BURST"

    python3 scripts/gerador_carga_final.py \
      --target direto \
      --total "$TOTAL_BURST" \
      --perfil "$perfil" \
      --modo burst \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "semantica_v4_burst_direto_${perfil}_c${TOTAL_BURST}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao "$perfil"
  done
done

echo ""
echo "[4/7] BURST pass-through individual via middleware | perfis curto, médio, longo e heterogêneo | c${TOTAL_BURST}"

iniciar_middleware_pass_through
rodar_warmup_middleware "pass_through" "individual"

for perfil in "${PERFIS_BURST[@]}"; do
  for rep in $(seq 1 "$REPETICOES_BURST"); do
    echo ""
    echo ">>> V4 BURST PASS-THROUGH | perfil=$perfil | total=$TOTAL_BURST | timeout=$TIMEOUT_CLIENTE | rep=$rep/$REPETICOES_BURST"

    python3 scripts/gerador_carga_final.py \
      --target middleware \
      --total "$TOTAL_BURST" \
      --perfil "$perfil" \
      --modo burst \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "semantica_v4_burst_pass_through_${perfil}_c${TOTAL_BURST}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao "$perfil"
  done
done

parar_middleware
echo "[INFO] Pausa após pass-through..."
sleep 60

echo ""
echo "[5/7] BURST semantic_batch | lotes 2, 4 e 8 | perfis curto, médio, longo e heterogêneo | c${TOTAL_BURST}"

for batch_size in "${SEMANTIC_BATCH_SIZES[@]}"; do
  iniciar_middleware_semantic_batch "$batch_size"
  rodar_warmup_middleware "semantic_batch" "b${batch_size}"

  for perfil in "${PERFIS_BURST[@]}"; do
    for rep in $(seq 1 "$REPETICOES_BURST"); do
      echo ""
      echo ">>> V4 BURST SEMANTIC_BATCH | batch_size=$batch_size | perfil=$perfil | total=$TOTAL_BURST | client_timeout=$TIMEOUT_CLIENTE | backend_timeout=$TIMEOUT_BACKEND_MIDDLEWARE | rep=$rep/$REPETICOES_BURST"

      python3 scripts/gerador_carga_final.py \
        --target middleware \
        --total "$TOTAL_BURST" \
        --perfil "$perfil" \
        --modo burst \
        --mcp "$MCP" \
        --model "$MODEL_NAME" \
        --timeout "$TIMEOUT_CLIENTE" \
        --cenario "semantica_v4_burst_semantic_b${batch_size}_${perfil}_c${TOTAL_BURST}_rep${rep}" \
        --saida-dir "$SAIDA_DIR"

      pausa_pos_execucao "$perfil"
    done
  done

  parar_middleware

  echo "[INFO] Pausa entre tamanhos de lote semântico..."
  sleep 90
done

echo ""
echo "[6/7] Teste extra curto de robustez semântica heterogênea com mais requisições"

# Este teste extra foca apenas no perfil heterogêneo, porque ele é útil para
# avaliar preservação de IDs, JSON válido e mistura de respostas.
TOTAL_HETEROGENEO_EXTRA=96
REPETICOES_HETEROGENEO_EXTRA=2

for batch_size in "${SEMANTIC_BATCH_SIZES[@]}"; do
  iniciar_middleware_semantic_batch "$batch_size"
  rodar_warmup_middleware "semantic_batch" "b${batch_size}_heterogeneo_extra"

  for rep in $(seq 1 "$REPETICOES_HETEROGENEO_EXTRA"); do
    echo ""
    echo ">>> V4 ROBUSTEZ HETEROGÊNEA | batch_size=$batch_size | total=$TOTAL_HETEROGENEO_EXTRA | rep=$rep/$REPETICOES_HETEROGENEO_EXTRA"

    python3 scripts/gerador_carga_final.py \
      --target middleware \
      --total "$TOTAL_HETEROGENEO_EXTRA" \
      --perfil heterogeneo \
      --modo burst \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "semantica_v4_robustez_semantic_b${batch_size}_heterogeneo_c${TOTAL_HETEROGENEO_EXTRA}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao "heterogeneo"
  done

  parar_middleware

  echo "[INFO] Pausa entre testes extras de robustez..."
  sleep 90
done

echo ""
echo "[7/7] Finalização"

parar_middleware

echo ""
echo "===================================================="
echo "BATERIA SEMÂNTICA V4 FINALIZADA"
echo "Saída: $SAIDA_DIR"
echo "Logs:  $LOG_DIR"
echo "===================================================="
echo ""
echo "Próximo passo:"
echo "1. Conferir se há erros nos CSVs *_resumo.csv"
echo "2. Verificar taxas semantic_json_valido_batches_rate"
echo "3. Verificar semantic_respostas_encontradas_rate"
echo "4. Verificar semantic_ids_faltantes_total"
echo "5. Depois rodar o script de análise V4"
echo ""