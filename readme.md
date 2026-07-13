# Middleware para Gerenciamento de Requisições em Servidores Locais de LLMs

Este repositório contém o código desenvolvido para o Trabalho de Conclusão de Curso em Ciência da Computação na UFPel.

O projeto implementa um middleware em Python para gerenciamento de requisições direcionadas a servidores locais de LLMs, avaliando estratégias externas de controle de admissão, despacho e batching semântico.

O middleware atua entre o cliente e um servidor local compatível com a API da OpenAI, utilizado neste trabalho por meio do LM Studio.

## Objetivo

Avaliar como diferentes estratégias de gerenciamento externo de requisições afetam latência, throughput, comportamento da fila e confiabilidade estrutural em servidores locais de LLMs.

O projeto não modifica o motor interno de inferência do backend. As estratégias implementadas operam no nível da aplicação, antes do envio das requisições ao servidor local.

## Estratégias avaliadas

Na bateria V3, foram avaliadas estratégias externas aplicadas a chamadas individuais:

- acesso direto ao backend;
- pass-through;
- controle de concorrência por semáforo;
- fila FIFO;
- despacho agrupado com janela fixa;
- despacho adaptativo baseado na fila.

Na bateria V4, foi avaliado o batching semântico, em que múltiplas requisições lógicas são combinadas em um único prompt estruturado e enviadas em uma única chamada física ao backend.

Na bateria V4.1, foi realizado um teste de estresse do batching semântico com diferentes tamanhos de lote e diferentes modelos.

## Estrutura do repositório

```text
src/
  middleware.py

scripts/
  gerador_carga_final.py
  rodar_bateria_final_limpa_v3.sh
  rodar_bateria_semantica_v4.sh
  rodar_estresse_semantico_v4.sh

analysis/
  analise_bateria_final_limpa_v3.py
  analise_bateria_semantica_v4.py
  analise_estresse_semantico_v4.py
  gerar_graficos_tabelas_v3.py
  gerar_graficos_semantica_v4.py
  gerar_graficos_estresse_semantico_v4.py

resultados/
  v3_admissao_despacho/
  v4_batching_semantico/
  v4_1_estresse_semantico/

tests/
  teste_api_batching.py
  teste_streaming_ttft_tpot.py
```

## Requisitos

O projeto utiliza Python 3.10 ou superior.

As dependências principais estão em:

```text
requirements.txt
```

Instalação recomendada:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Backend local

Os experimentos consideram um servidor local de LLM exposto por uma API compatível com o formato da OpenAI.

Configuração padrão usada no projeto:

```text
Backend: LM Studio
URL: http://127.0.0.1:1234/v1/chat/completions
Modelo padrão: gemma-4-e4b
```

Antes de rodar os experimentos, o LM Studio deve estar aberto, com o servidor local iniciado e o modelo carregado.

## Executando o middleware

O middleware pode ser iniciado manualmente pela raiz do repositório:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"

MIDDLEWARE_STRATEGY=semaforo \
MODELO_LLM=gemma-4-e4b \
uvicorn middleware:app --host 127.0.0.1 --port 8000
```

Endpoint principal:

```text
POST http://127.0.0.1:8000/chat
```

Endpoint de verificação:

```text
GET http://127.0.0.1:8000/health
```

## Variáveis de ambiente principais

```text
MIDDLEWARE_STRATEGY
MODELO_LLM
URL_LM_STUDIO
TIMEOUT_HTTP_BACKEND
LIMITE_CONCORRENCIA_BACKEND

NUM_WORKERS_FIFO

BATCH_ESTATICO_TAMANHO_MAX
BATCH_ESTATICO_TIMEOUT_MS

BATCH_DINAMICO_LIMIAR_ALTO
BATCH_DINAMICO_LIMIAR_MEDIO
BATCH_DINAMICO_LOTE_ALTO
BATCH_DINAMICO_LOTE_MEDIO
BATCH_DINAMICO_LOTE_BAIXO

SEMANTIC_BATCH_TAMANHO_MAX
SEMANTIC_BATCH_TIMEOUT_MS
NUM_WORKERS_SEMANTIC_BATCH
SEMANTIC_BATCH_MAX_TOKENS_MARGIN
SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO
```

## Gerador de carga

O script principal de geração de carga é:

```bash
python3 scripts/gerador_carga_final.py
```

Exemplo de execução direta contra o backend:

```bash
python3 scripts/gerador_carga_final.py \
  --target direto \
  --total 50 \
  --perfil curto \
  --modo burst \
  --mcp 4 \
  --model gemma-4-e4b \
  --cenario teste_direto_curto \
  --saida-dir resultados_teste
```

Exemplo de execução via middleware:

```bash
python3 scripts/gerador_carga_final.py \
  --target middleware \
  --total 50 \
  --perfil curto \
  --modo burst \
  --mcp 4 \
  --model gemma-4-e4b \
  --cenario teste_middleware_curto \
  --saida-dir resultados_teste
```

## Baterias experimentais

### V3 — Controle de admissão e despacho

```bash
bash scripts/rodar_bateria_final_limpa_v3.sh
```

Essa bateria avalia:

- acesso direto;
- pass-through;
- semáforo;
- FIFO;
- despacho agrupado com janela fixa;
- despacho adaptativo baseado na fila.

### V4 — Batching semântico

```bash
bash scripts/rodar_bateria_semantica_v4.sh
```

Essa bateria avalia o agrupamento semântico de múltiplas requisições lógicas em uma única chamada ao backend.

### V4.1 — Estresse semântico

```bash
bash scripts/rodar_estresse_semantico_v4.sh
```

Também é possível alterar o modelo pela variável de ambiente:

```bash
MODEL_NAME=google/gemma-4-e2b bash scripts/rodar_estresse_semantico_v4.sh
```

## Análises

### Análise V3

```bash
python3 analysis/analise_bateria_final_limpa_v3.py --pasta resultados_bateria_final_limpa_v3_YYYY-MM-DD_HH-MM-SS
```

Geração de gráficos e tabelas V3:

```bash
python3 analysis/gerar_graficos_tabelas_v3.py --pasta resultados_bateria_final_limpa_v3_YYYY-MM-DD_HH-MM-SS
```

### Análise V4

```bash
python3 analysis/analise_bateria_semantica_v4.py --pasta resultados_bateria_semantica_v4_YYYY-MM-DD_HH-MM-SS
```

Geração de gráficos e tabelas V4:

```bash
python3 analysis/gerar_graficos_semantica_v4.py \
  --pasta resultados_bateria_semantica_v4_YYYY-MM-DD_HH-MM-SS/analise_semantica_v4
```

### Análise V4.1

```bash
python3 analysis/analise_estresse_semantico_v4.py --pasta resultados_estresse_semantico_v4_MODELO_YYYY-MM-DD_HH-MM-SS
```

Geração de gráficos e tabelas comparativas V4.1:

```bash
python3 analysis/gerar_graficos_estresse_semantico_v4.py
```

## Testes diagnósticos

### Teste de suporte a batching na API

```bash
python3 tests/teste_api_batching.py
```

Esse teste verifica se a API local trata múltiplas mensagens ou múltiplos prompts como lote independente ou como contexto de uma única conversa.

### Teste de TTFT e TPOT

```bash
python3 tests/teste_streaming_ttft_tpot.py
```

Esse teste mede TTFT e TPOT aproximados no acesso direto com streaming.

O middleware atual retorna a resposta completa, portanto não expõe TTFT real sem implementar proxy de streaming.

## Resultados consolidados

A pasta `resultados/` contém os artefatos consolidados utilizados na análise final:

```text
resultados/v3_admissao_despacho/
resultados/v4_batching_semantico/
resultados/v4_1_estresse_semantico/
```

Resultados brutos, logs completos e saídas temporárias não são versionados no repositório principal.

## Observação metodológica

As estratégias V3 atuam como mecanismos externos de admissão e despacho de requisições. Elas não representam batching nativo interno do motor de inferência.

O batching semântico da V4 atua no nível da aplicação: o middleware combina múltiplas requisições lógicas em um único prompt estruturado, envia uma única chamada física ao backend e depois separa as respostas por identificadores lógicos.

## Validação rápida

Para verificar sintaxe dos arquivos principais:

```bash
python3 -m py_compile src/middleware.py
python3 -m py_compile scripts/gerador_carga_final.py
python3 -m py_compile analysis/*.py
python3 -m py_compile tests/*.py
bash -n scripts/*.sh
```

## Autor

Luciano Ludwig Heling

Trabalho de Conclusão de Curso — Ciência da Computação  
Universidade Federal de Pelotas — UFPel