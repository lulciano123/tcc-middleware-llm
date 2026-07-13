#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Caminhos do repositório
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "$REPO_ROOT"

echo "===================================================="
echo "ESTRESSE SEMÂNTICO V4.1 - TCC MIDDLEWARE LLM"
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
# URLs e modelo
# ============================================================

URL_LM_STUDIO_MODELS="http://127.0.0.1:1234/v1/models"
URL_MIDDLEWARE_HEALTH="http://127.0.0.1:8000/health"

# O nome pode ser sobrescrito ao executar:
# MODEL_NAME=nome-do-modelo ./scripts/rodar_estresse_semantico_v4.sh
MODEL_NAME="${MODEL_NAME:-gemma-4-e4b}"

# Versão segura do nome para pastas, logs e nomes de cenários.
# Exemplo: google/gemma-4-e4b -> google_gemma-4-e4b
SAFE_MODEL_NAME=$(printf '%s' "$MODEL_NAME" | sed 's#[/ :]#_#g')

# Mantido fixo para permitir comparação controlada entre modelos.
MCP=4

# ============================================================
# Desenho experimental
# ============================================================

# O total de requisições lógicas será igual ao tamanho configurado
# do lote. Assim, cada execução tenta produzir exatamente uma
# chamada física contendo todas as requisições do cenário.
BATCH_SIZES=(4 8 12 16 20 24 32)

REPETICOES=3

PERFIL="estresse_semantico"

# Apenas um worker para evitar que diferentes workers dividam a
# fila e formem lotes menores que o tamanho configurado.
NUM_WORKERS_SEMANTIC_BATCH=1

# As requisições chegam em burst, portanto 500 ms é suficiente
# para permitir que o lote seja preenchido.
SEMANTIC_BATCH_TIMEOUT_MS=500

# A margem e o teto abaixo reduzem o risco de atribuir ao modelo
# uma falha causada apenas por max_tokens insuficiente.
SEMANTIC_BATCH_MAX_TOKENS_MARGIN=4096
SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO=8192

# Timeouts elevados para não interromper artificialmente lotes grandes.
TIMEOUT_CLIENTE=900
TIMEOUT_BACKEND_MIDDLEWARE=840

# ============================================================
# Saída
# ============================================================

DATA_BATERIA=$(date +"%Y-%m-%d_%H-%M-%S")

SAIDA_DIR="resultados_estresse_semantico_v4_${SAFE_MODEL_NAME}_${DATA_BATERIA}"
LOG_DIR="logs_estresse_semantico"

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
  local batch_size="$1"

  if [ "$batch_size" -ge 20 ]; then
    echo "[INFO] Pausa pós-execução batch_size=$batch_size..."
    sleep 90
  elif [ "$batch_size" -ge 12 ]; then
    echo "[INFO] Pausa pós-execução batch_size=$batch_size..."
    sleep 60
  else
    echo "[INFO] Pausa pós-execução batch_size=$batch_size..."
    sleep 30
  fi
}

iniciar_middleware_semantic_batch() {
  local batch_size="$1"
  local arquivo_log

  arquivo_log="${LOG_DIR}/middleware_estresse_v4_${SAFE_MODEL_NAME}_b${batch_size}_${DATA_BATERIA}.log"

  parar_middleware

  echo ""
  echo "===================================================="
  echo "Iniciando middleware para estresse semântico"
  echo "Estratégia: semantic_batch"
  echo "Modelo: $MODEL_NAME"
  echo "Batch size semântico: $batch_size"
  echo "Workers semantic batch: $NUM_WORKERS_SEMANTIC_BATCH"
  echo "Timeout backend: ${TIMEOUT_BACKEND_MIDDLEWARE}s"
  echo "Margem de max_tokens: $SEMANTIC_BATCH_MAX_TOKENS_MARGIN"
  echo "Teto de max_tokens: $SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO"
  echo "Log: $arquivo_log"
  echo "===================================================="

  MIDDLEWARE_STRATEGY="semantic_batch" \
  MODELO_LLM="$MODEL_NAME" \
  TIMEOUT_HTTP_BACKEND="$TIMEOUT_BACKEND_MIDDLEWARE" \
  LIMITE_CONCORRENCIA_BACKEND="$MCP" \
  SEMANTIC_BATCH_TAMANHO_MAX="$batch_size" \
  SEMANTIC_BATCH_TIMEOUT_MS="$SEMANTIC_BATCH_TIMEOUT_MS" \
  NUM_WORKERS_SEMANTIC_BATCH="$NUM_WORKERS_SEMANTIC_BATCH" \
  SEMANTIC_BATCH_MAX_TOKENS_MARGIN="$SEMANTIC_BATCH_MAX_TOKENS_MARGIN" \
  SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO="$SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO" \
  SEMANTIC_BATCH_INCLUIR_PERFIL=1 \
  uvicorn middleware:app --host 127.0.0.1 --port 8000 \
    > "$arquivo_log" 2>&1 &

  MIDDLEWARE_PID=$!

  echo "[INFO] PID middleware: $MIDDLEWARE_PID"

  sleep 5

  if ! kill -0 "$MIDDLEWARE_PID" 2>/dev/null; then
    echo "[ERRO] Middleware morreu durante a inicialização."
    echo "[ERRO] Conteúdo do log:"
    cat "$arquivo_log"
    exit 1
  fi

  echo "[INFO] Verificando endpoint /health..."

  HEALTH=$(curl -fsS "$URL_MIDDLEWARE_HEALTH")

  echo "$HEALTH"
  echo ""

  if ! echo "$HEALTH" | grep -q "\"estrategia\":\"semantic_batch\""; then
    echo "[ERRO] Estratégia esperada: semantic_batch"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  if ! echo "$HEALTH" | grep -q "\"tamanho_max\":$batch_size"; then
    echo "[ERRO] Tamanho máximo esperado: $batch_size"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  if ! echo "$HEALTH" | grep -q "\"num_workers\":$NUM_WORKERS_SEMANTIC_BATCH"; then
    echo "[ERRO] Número de workers esperado: $NUM_WORKERS_SEMANTIC_BATCH"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  if ! echo "$HEALTH" | grep -q "\"max_tokens_absoluto\":$SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO"; then
    echo "[ERRO] Teto de max_tokens esperado: $SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO"
    echo "[ERRO] Health retornou: $HEALTH"
    exit 1
  fi

  echo "[OK] Middleware iniciado corretamente:"
  echo "     estratégia=semantic_batch"
  echo "     batch_size=$batch_size"
  echo "     workers=$NUM_WORKERS_SEMANTIC_BATCH"
}

rodar_warmup_direto() {
  echo ""
  echo "[WARM-UP] Acesso direto ao modelo"

  python3 scripts/gerador_carga_final.py \
    --target direto \
    --total 5 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 300 \
    --cenario "warmup_direto_estresse_semantico_v4_${SAFE_MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10
}

rodar_warmup_middleware() {
  local batch_size="$1"

  echo ""
  echo "[WARM-UP] Middleware semantic_batch b${batch_size}"

  # O warm-up não precisa preencher o lote configurado. Seu objetivo
  # é apenas inicializar o modelo e validar a comunicação.
  python3 scripts/gerador_carga_final.py \
    --target middleware \
    --total 4 \
    --perfil curto \
    --modo burst \
    --mcp "$MCP" \
    --model "$MODEL_NAME" \
    --timeout 300 \
    --cenario "warmup_semantic_batch_b${batch_size}_estresse_semantico_v4_${SAFE_MODEL_NAME}" \
    --saida-dir "$SAIDA_DIR"

  sleep 10
}

# Garante o encerramento do middleware mesmo em caso de interrupção.
trap parar_middleware EXIT

# ============================================================
# Verificações iniciais
# ============================================================

echo ""
echo "[1/5] Limpando middleware antigo e verificando LM Studio..."

parar_middleware

if ! curl -fsS "$URL_LM_STUDIO_MODELS" > /dev/null; then
  echo "[ERRO] O LM Studio não respondeu em:"
  echo "       $URL_LM_STUDIO_MODELS"
  echo ""
  echo "Confira se:"
  echo "- o LM Studio está aberto;"
  echo "- o servidor local está iniciado;"
  echo "- o modelo está carregado;"
  echo "- a porta utilizada é 1234."
  exit 1
fi

echo "[OK] LM Studio respondeu em /v1/models"

echo ""
echo "[2/5] Configuração da bateria"
echo "Modelo: $MODEL_NAME"
echo "Nome seguro: $SAFE_MODEL_NAME"
echo "MCP: $MCP"
echo "Perfil: $PERFIL"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Repetições: $REPETICOES"
echo "Workers semantic batch: $NUM_WORKERS_SEMANTIC_BATCH"
echo "Timeout de formação: ${SEMANTIC_BATCH_TIMEOUT_MS} ms"
echo "Margem max_tokens: $SEMANTIC_BATCH_MAX_TOKENS_MARGIN"
echo "Teto max_tokens: $SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO"
echo "Timeout cliente: ${TIMEOUT_CLIENTE}s"
echo "Timeout backend: ${TIMEOUT_BACKEND_MIDDLEWARE}s"
echo "Saída: $SAIDA_DIR"

# ============================================================
# Warm-up
# ============================================================

echo ""
echo "[3/5] Warm-up direto"

rodar_warmup_direto

# ============================================================
# Bateria experimental
# ============================================================

echo ""
echo "[4/5] Rodando estresse semântico por tamanho de lote"

for batch_size in "${BATCH_SIZES[@]}"; do
  iniciar_middleware_semantic_batch "$batch_size"
  rodar_warmup_middleware "$batch_size"

  for rep in $(seq 1 "$REPETICOES"); do
    echo ""
    echo "===================================================="
    echo "ESTRESSE SEMÂNTICO V4.1"
    echo "Modelo: $MODEL_NAME"
    echo "Batch size: $batch_size"
    echo "Total lógico: $batch_size"
    echo "Perfil: $PERFIL"
    echo "Repetição: $rep/$REPETICOES"
    echo "===================================================="

    python3 scripts/gerador_carga_final.py \
      --target middleware \
      --total "$batch_size" \
      --perfil "$PERFIL" \
      --modo burst \
      --mcp "$MCP" \
      --model "$MODEL_NAME" \
      --timeout "$TIMEOUT_CLIENTE" \
      --cenario "estresse_semantico_v4_model-${SAFE_MODEL_NAME}_semantic_b${batch_size}_c${batch_size}_rep${rep}" \
      --saida-dir "$SAIDA_DIR"

    pausa_pos_execucao "$batch_size"
  done

  parar_middleware

  echo "[INFO] Pausa entre tamanhos de lote..."
  sleep 60
done

# ============================================================
# Finalização
# ============================================================

echo ""
echo "[5/5] Finalização"

parar_middleware

echo ""
echo "===================================================="
echo "ESTRESSE SEMÂNTICO V4.1 FINALIZADO"
echo "Modelo: $MODEL_NAME"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Repetições: $REPETICOES"
echo "Saída: $SAIDA_DIR"
echo "Logs: $LOG_DIR"
echo "===================================================="
echo ""
echo "Próximos passos:"
echo "1. Rodar a análise específica do estresse semântico."
echo "2. Identificar o maior lote com 100% de sucesso estrutural."
echo "3. Repetir a bateria com um modelo menor."
echo "4. Comparar capacidade, latência e confiabilidade entre modelos."
echo ""