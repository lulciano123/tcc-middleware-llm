from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional, Any
import asyncio
import json
import os
import re
import time

from fastapi import FastAPI, Request
from pydantic import BaseModel
import httpx


# ============================================================
# Configurações principais
# ============================================================

URL_LM_STUDIO = os.getenv(
    "URL_LM_STUDIO",
    "http://127.0.0.1:1234/v1/chat/completions"
)

MODELO_PADRAO = os.getenv("MODELO_LLM", "gemma-4-e4b")

# Estratégias aceitas:
# pass_through, semaforo, fifo, batch_estatico, batch_dinamico, semantic_batch
#
# Observação conceitual:
# - batch_estatico e batch_dinamico foram mantidos por compatibilidade com a V3.
#   Eles NÃO implementam batching nativo do motor de inferência. Eles apenas
#   agrupam o despacho de requisições HTTP individuais.
# - semantic_batch implementa batching semântico no nível da aplicação: várias
#   requisições lógicas são combinadas em uma única chamada HTTP física.
ESTRATEGIA = os.getenv("MIDDLEWARE_STRATEGY", "semaforo").strip().lower()

ALIASES_ESTRATEGIA = {
    "pass-through": "pass_through",
    "passthrough": "pass_through",
    "pass_through": "pass_through",

    "semaphore": "semaforo",
    "semáforo": "semaforo",
    "semaforo": "semaforo",

    "fifo": "fifo",

    # Nomes antigos mantidos para compatibilidade com os resultados V3.
    "batch-estatico": "batch_estatico",
    "batch_estatico": "batch_estatico",
    "batch_static": "batch_estatico",
    "janela_fixa": "batch_estatico",
    "despacho_janela_fixa": "batch_estatico",

    "batch-dinamico": "batch_dinamico",
    "batch_dinamico": "batch_dinamico",
    "batch_dynamic": "batch_dinamico",
    "adaptativo_fila": "batch_dinamico",
    "despacho_adaptativo": "batch_dinamico",

    # Nova estratégia V4.
    "semantic-batch": "semantic_batch",
    "semantic_batch": "semantic_batch",
    "batch_semantico": "semantic_batch",
    "batching_semantico": "semantic_batch",
    "prompt_batch": "semantic_batch",
    "prompt-batch": "semantic_batch",
}

ESTRATEGIA = ALIASES_ESTRATEGIA.get(ESTRATEGIA, ESTRATEGIA)

ESTRATEGIAS_VALIDAS = {
    "pass_through",
    "semaforo",
    "fifo",
    "batch_estatico",
    "batch_dinamico",
    "semantic_batch",
}

if ESTRATEGIA not in ESTRATEGIAS_VALIDAS:
    raise RuntimeError(
        f"Estratégia inválida: {ESTRATEGIA}. "
        f"Use uma destas: {sorted(ESTRATEGIAS_VALIDAS)}"
    )

# Este valor deve ser mantido coerente com a configuração do LM Studio.
# Ex.: se o LM Studio estiver com Max Concurrent Predictions = 4,
# usar 4 torna a comparação mais controlada.
LIMITE_CONCORRENCIA_BACKEND = int(os.getenv("LIMITE_CONCORRENCIA_BACKEND", "4"))

# FIFO
NUM_WORKERS_FIFO = int(os.getenv("NUM_WORKERS_FIFO", "4"))

# Despacho agrupado com janela fixa.
# Nomes antigos mantidos para compatibilidade com scripts V3.
BATCH_ESTATICO_TAMANHO_MAX = int(os.getenv("BATCH_ESTATICO_TAMANHO_MAX", "4"))
BATCH_ESTATICO_TIMEOUT_MS = int(os.getenv("BATCH_ESTATICO_TIMEOUT_MS", "50"))

# Despacho adaptativo baseado na fila.
# Nomes antigos mantidos para compatibilidade com scripts V3.
BATCH_DINAMICO_LIMIAR_ALTO = int(os.getenv("BATCH_DINAMICO_LIMIAR_ALTO", "8"))
BATCH_DINAMICO_LIMIAR_MEDIO = int(os.getenv("BATCH_DINAMICO_LIMIAR_MEDIO", "3"))

BATCH_DINAMICO_LOTE_ALTO = int(os.getenv("BATCH_DINAMICO_LOTE_ALTO", "4"))
BATCH_DINAMICO_LOTE_MEDIO = int(os.getenv("BATCH_DINAMICO_LOTE_MEDIO", "3"))
BATCH_DINAMICO_LOTE_BAIXO = int(os.getenv("BATCH_DINAMICO_LOTE_BAIXO", "2"))

BATCH_DINAMICO_TIMEOUT_ALTO_MS = int(os.getenv("BATCH_DINAMICO_TIMEOUT_ALTO_MS", "10"))
BATCH_DINAMICO_TIMEOUT_MEDIO_MS = int(os.getenv("BATCH_DINAMICO_TIMEOUT_MEDIO_MS", "30"))
BATCH_DINAMICO_TIMEOUT_BAIXO_MS = int(os.getenv("BATCH_DINAMICO_TIMEOUT_BAIXO_MS", "50"))

# Batching semântico V4.
SEMANTIC_BATCH_TAMANHO_MAX = int(os.getenv("SEMANTIC_BATCH_TAMANHO_MAX", "4"))
SEMANTIC_BATCH_TIMEOUT_MS = int(os.getenv("SEMANTIC_BATCH_TIMEOUT_MS", "200"))
NUM_WORKERS_SEMANTIC_BATCH = int(os.getenv("NUM_WORKERS_SEMANTIC_BATCH", "4"))

# O max_tokens da chamada agregada precisa crescer com o tamanho do lote para
# não truncar artificialmente as respostas. A regra usada aqui é:
# soma dos max_tokens individuais + margem, limitada por um teto absoluto.
SEMANTIC_BATCH_MAX_TOKENS_MARGIN = int(os.getenv("SEMANTIC_BATCH_MAX_TOKENS_MARGIN", "64"))
SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO = int(os.getenv("SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO", "4096"))

# Controla se o prompt agregado inclui o perfil de cada requisição.
SEMANTIC_BATCH_INCLUIR_PERFIL = os.getenv("SEMANTIC_BATCH_INCLUIR_PERFIL", "1") == "1"

TIMEOUT_HTTP_BACKEND = float(os.getenv("TIMEOUT_HTTP_BACKEND", "120.0"))


# ============================================================
# Modelos de entrada e estrutura interna
# ============================================================

class ChatRequest(BaseModel):
    id_teste: int
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.0
    perfil: Optional[str] = None
    model: Optional[str] = None


@dataclass
class RequisicaoPendente:
    id_teste: int
    prompt: str
    max_tokens: int
    temperature: float
    perfil: Optional[str]
    model: str

    ordem_chegada: int
    timestamp_chegada_epoch: float
    tempo_chegada_perf: float
    tamanho_fila_chegada: Optional[int]

    future: asyncio.Future


# ============================================================
# Funções auxiliares gerais
# ============================================================

async def proxima_ordem(app: FastAPI, nome: str) -> int:
    """
    Incrementa contadores globais de forma segura:
    - ordem_chegada
    - ordem_despacho
    - ordem_conclusao
    - batch_id
    """

    async with app.state.lock_contadores:
        valor = getattr(app.state, nome)
        setattr(app.state, nome, valor + 1)
        return valor


def id_logico_requisicao(req: RequisicaoPendente) -> str:
    return f"req_{req.id_teste:04d}"


def arredondar(valor: Optional[float]) -> Optional[float]:
    if valor is None:
        return None
    return round(valor, 6)


def dividir_tokens(valor: Any, divisor: int) -> int:
    try:
        valor_int = int(valor or 0)
    except Exception:
        return 0

    if divisor <= 0:
        return valor_int

    return int(round(valor_int / divisor))


def montar_payload_lm_studio(req: RequisicaoPendente) -> dict[str, Any]:
    return {
        "model": req.model,
        "messages": [
            {
                "role": "user",
                "content": req.prompt
            }
        ],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens
    }


def selecionar_parametros_batch_dinamico(tamanho_fila_observado: int) -> tuple[int, int, str]:
    """
    Retorna:
    - tamanho alvo do lote
    - timeout máximo em ms
    - classe da fila observada

    Esta estratégia é mantida por compatibilidade com a V3. Ela não implementa
    batching nativo; apenas ajusta o despacho de chamadas HTTP individuais.
    """

    if tamanho_fila_observado >= BATCH_DINAMICO_LIMIAR_ALTO:
        return (
            BATCH_DINAMICO_LOTE_ALTO,
            BATCH_DINAMICO_TIMEOUT_ALTO_MS,
            "alta"
        )

    if tamanho_fila_observado >= BATCH_DINAMICO_LIMIAR_MEDIO:
        return (
            BATCH_DINAMICO_LOTE_MEDIO,
            BATCH_DINAMICO_TIMEOUT_MEDIO_MS,
            "media"
        )

    if tamanho_fila_observado >= 1:
        return (
            BATCH_DINAMICO_LOTE_BAIXO,
            BATCH_DINAMICO_TIMEOUT_BAIXO_MS,
            "baixa"
        )

    return 1, BATCH_DINAMICO_TIMEOUT_BAIXO_MS, "vazia"


async def criar_requisicao_pendente(
    app: FastAPI,
    body: ChatRequest,
    tamanho_fila_chegada: Optional[int],
) -> RequisicaoPendente:
    loop = asyncio.get_running_loop()

    ordem_chegada = await proxima_ordem(app, "contador_chegada")

    return RequisicaoPendente(
        id_teste=body.id_teste,
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        perfil=body.perfil,
        model=body.model or MODELO_PADRAO,

        ordem_chegada=ordem_chegada,
        timestamp_chegada_epoch=time.time(),
        tempo_chegada_perf=time.perf_counter(),
        tamanho_fila_chegada=tamanho_fila_chegada,

        future=loop.create_future()
    )


# ============================================================
# Chamada individual ao backend
# ============================================================

async def chamar_backend(
    app: FastAPI,
    req: RequisicaoPendente,
    worker_id: Optional[str] = None,
    batch_id: Optional[int] = None,
    batch_size: Optional[int] = None,
    classe_fila_batch: Optional[str] = None,
    tamanho_fila_observado_batch: Optional[int] = None,
) -> dict[str, Any]:
    """
    Encaminha uma requisição individual ao LM Studio.

    Importante:
    - Esta função sempre envia uma chamada HTTP individual.
    - Nas estratégias batch_estatico e batch_dinamico, o agrupamento é apenas
      de despacho no middleware; não há batching nativo no motor de inferência.
    - Não há retry/backoff na bateria principal.
    """

    ordem_despacho = await proxima_ordem(app, "contador_despacho")
    timestamp_despacho_epoch = time.time()
    tempo_despacho_perf = time.perf_counter()

    payload = montar_payload_lm_studio(req)

    inicio_backend = time.perf_counter()
    backend_http_status = None

    try:
        response = await app.state.http_client.post(
            URL_LM_STUDIO,
            json=payload
        )

        fim_backend = time.perf_counter()
        backend_http_status = response.status_code

        if response.status_code >= 400:
            ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
            fim_total = time.perf_counter()

            return {
                "id_teste": req.id_teste,
                "status": "erro_http_backend",
                "erro": response.text,
                "backend_http_status": backend_http_status,

                "estrategia": ESTRATEGIA,
                "perfil": req.perfil,
                "model": req.model,

                "resposta": "",
                "finish_reason": "erro",
                "content_vazio": True,

                "ordem_chegada": req.ordem_chegada,
                "ordem_despacho": ordem_despacho,
                "ordem_conclusao": ordem_conclusao,

                "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
                "timestamp_despacho_epoch": timestamp_despacho_epoch,
                "timestamp_conclusao_epoch": time.time(),

                "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
                "tempo_backend": arredondar(fim_backend - inicio_backend),
                "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),

                "tamanho_fila_chegada": req.tamanho_fila_chegada,
                "worker_id": worker_id,
                "batch_id": batch_id,
                "batch_size": batch_size,
                "classe_fila_batch": classe_fila_batch,
                "tamanho_fila_observado_batch": tamanho_fila_observado_batch,

                "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
                "retry": False,
                "backoff": False,

                "semantic_batch": False,

                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }
            }

        dados = response.json()
        choice = dados.get("choices", [{}])[0]
        mensagem = choice.get("message", {})
        usage = dados.get("usage", {})

        content = mensagem.get("content", "")
        if content is None:
            content = ""
        content = content.strip()

        ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
        fim_total = time.perf_counter()

        return {
            "id_teste": req.id_teste,
            "status": "ok",
            "erro": None,
            "backend_http_status": backend_http_status,

            "estrategia": ESTRATEGIA,
            "perfil": req.perfil,
            "model": req.model,

            "resposta": content,
            "finish_reason": choice.get("finish_reason", "N/A"),
            "content_vazio": content == "",

            "ordem_chegada": req.ordem_chegada,
            "ordem_despacho": ordem_despacho,
            "ordem_conclusao": ordem_conclusao,

            "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
            "timestamp_despacho_epoch": timestamp_despacho_epoch,
            "timestamp_conclusao_epoch": time.time(),

            "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
            "tempo_backend": arredondar(fim_backend - inicio_backend),
            "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),

            "tamanho_fila_chegada": req.tamanho_fila_chegada,
            "worker_id": worker_id,
            "batch_id": batch_id,
            "batch_size": batch_size,
            "classe_fila_batch": classe_fila_batch,
            "tamanho_fila_observado_batch": tamanho_fila_observado_batch,

            "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
            "retry": False,
            "backoff": False,

            "semantic_batch": False,

            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0)
            }
        }

    except httpx.TimeoutException as e:
        ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
        fim_total = time.perf_counter()

        return {
            "id_teste": req.id_teste,
            "status": "timeout_backend",
            "erro": str(e),
            "backend_http_status": backend_http_status,

            "estrategia": ESTRATEGIA,
            "perfil": req.perfil,
            "model": req.model,

            "resposta": "",
            "finish_reason": "timeout",
            "content_vazio": True,

            "ordem_chegada": req.ordem_chegada,
            "ordem_despacho": ordem_despacho,
            "ordem_conclusao": ordem_conclusao,

            "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
            "timestamp_despacho_epoch": timestamp_despacho_epoch,
            "timestamp_conclusao_epoch": time.time(),

            "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
            "tempo_backend": None,
            "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),

            "tamanho_fila_chegada": req.tamanho_fila_chegada,
            "worker_id": worker_id,
            "batch_id": batch_id,
            "batch_size": batch_size,
            "classe_fila_batch": classe_fila_batch,
            "tamanho_fila_observado_batch": tamanho_fila_observado_batch,

            "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
            "retry": False,
            "backoff": False,

            "semantic_batch": False,

            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }

    except httpx.RequestError as e:
        ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
        fim_total = time.perf_counter()

        return {
            "id_teste": req.id_teste,
            "status": "erro_conexao_backend",
            "erro": str(e),
            "backend_http_status": backend_http_status,

            "estrategia": ESTRATEGIA,
            "perfil": req.perfil,
            "model": req.model,

            "resposta": "",
            "finish_reason": "erro_conexao",
            "content_vazio": True,

            "ordem_chegada": req.ordem_chegada,
            "ordem_despacho": ordem_despacho,
            "ordem_conclusao": ordem_conclusao,

            "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
            "timestamp_despacho_epoch": timestamp_despacho_epoch,
            "timestamp_conclusao_epoch": time.time(),

            "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
            "tempo_backend": None,
            "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),

            "tamanho_fila_chegada": req.tamanho_fila_chegada,
            "worker_id": worker_id,
            "batch_id": batch_id,
            "batch_size": batch_size,
            "classe_fila_batch": classe_fila_batch,
            "tamanho_fila_observado_batch": tamanho_fila_observado_batch,

            "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
            "retry": False,
            "backoff": False,

            "semantic_batch": False,

            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }


# ============================================================
# Batching semântico V4
# ============================================================

def montar_prompt_semantic_batch(lote: list[RequisicaoPendente], batch_id: int) -> str:
    tarefas = []

    for posicao, req in enumerate(lote, start=1):
        item = {
            "id": id_logico_requisicao(req),
            "ordem_no_lote": posicao,
            "pergunta": req.prompt,
        }

        if SEMANTIC_BATCH_INCLUIR_PERFIL:
            item["perfil"] = req.perfil

        tarefas.append(item)

    tarefas_json = json.dumps(tarefas, ensure_ascii=False, indent=2)

    return f"""
Você receberá uma lista de tarefas independentes.

Regras obrigatórias:
- Responda exclusivamente em JSON válido.
- Não escreva texto antes ou depois do JSON.
- Não use Markdown.
- Não altere os IDs recebidos.
- Não invente IDs novos.
- Não junte respostas de tarefas diferentes.
- Para cada tarefa de entrada, gere exatamente uma resposta correspondente.
- O campo "resposta" deve conter apenas a resposta daquela tarefa.

Identificador do lote: semantic_batch_{batch_id}

Tarefas:
{tarefas_json}

Formato obrigatório da resposta:
{{
  "respostas": [
    {{
      "id": "req_0001",
      "resposta": "resposta da tarefa req_0001"
    }},
    {{
      "id": "req_0002",
      "resposta": "resposta da tarefa req_0002"
    }}
  ]
}}
""".strip()


def max_tokens_semantic_batch(lote: list[RequisicaoPendente]) -> int:
    soma = sum(max(1, int(req.max_tokens)) for req in lote)
    valor = soma + SEMANTIC_BATCH_MAX_TOKENS_MARGIN
    return min(valor, SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO)


def montar_payload_lm_studio_semantic(lote: list[RequisicaoPendente], prompt_agregado: str) -> dict[str, Any]:
    primeiro = lote[0]

    # Na bateria, todas as requisições do lote devem usar o mesmo modelo e
    # temperatura. Caso chegue algo diferente, o primeiro item define a chamada
    # física enviada ao backend.
    return {
        "model": primeiro.model,
        "messages": [
            {
                "role": "user",
                "content": prompt_agregado,
            }
        ],
        "temperature": primeiro.temperature,
        "max_tokens": max_tokens_semantic_batch(lote),
    }


def remover_cercas_markdown(texto: str) -> str:
    texto = texto.strip()

    if texto.startswith("```"):
        texto = re.sub(r"^```(?:json)?\s*", "", texto, flags=re.IGNORECASE)
        texto = re.sub(r"\s*```$", "", texto)

    return texto.strip()


def tentar_parse_json(texto: str) -> tuple[Optional[Any], Optional[str]]:
    """
    Tenta extrair JSON da resposta do modelo.

    O ideal é o modelo retornar exatamente o JSON. Mesmo assim, esta função
    tenta ser um pouco tolerante com cercas Markdown ou texto extra, porque isso
    também será medido como sinal de fragilidade do batching semântico.
    """

    if not texto or not texto.strip():
        return None, "resposta_vazia"

    candidatos = []
    limpo = remover_cercas_markdown(texto)
    candidatos.append(limpo)

    # Tenta extrair um objeto JSON dentro de texto extra.
    ini_obj = limpo.find("{")
    fim_obj = limpo.rfind("}")
    if ini_obj != -1 and fim_obj != -1 and fim_obj > ini_obj:
        candidatos.append(limpo[ini_obj:fim_obj + 1])

    # Tenta extrair uma lista JSON dentro de texto extra.
    ini_arr = limpo.find("[")
    fim_arr = limpo.rfind("]")
    if ini_arr != -1 and fim_arr != -1 and fim_arr > ini_arr:
        candidatos.append(limpo[ini_arr:fim_arr + 1])

    erros = []

    for candidato in candidatos:
        try:
            return json.loads(candidato), None
        except Exception as e:
            erros.append(str(e))

    return None, "json_invalido: " + " | ".join(erros[:3])


def normalizar_respostas_semanticas(dados: Any) -> tuple[dict[str, str], list[str], Optional[str]]:
    """
    Converte a resposta agregada do modelo em um mapa id -> resposta.

    Formatos aceitos:
    - {"respostas": [{"id": "req_0001", "resposta": "..."}]}
    - [{"id": "req_0001", "resposta": "..."}]

    Campos alternativos tolerados:
    - source/request_id/id_tarefa no lugar de id
    - response/answer no lugar de resposta
    """

    if isinstance(dados, dict):
        itens = dados.get("respostas")
        if itens is None:
            itens = dados.get("responses")
        if itens is None:
            itens = dados.get("answers")
    elif isinstance(dados, list):
        itens = dados
    else:
        return {}, [], "raiz_json_nao_eh_objeto_ou_lista"

    if not isinstance(itens, list):
        return {}, [], "campo_respostas_nao_eh_lista"

    respostas: dict[str, str] = {}
    ids_recebidos: list[str] = []

    for item in itens:
        if not isinstance(item, dict):
            continue

        identificador = (
            item.get("id")
            or item.get("source")
            or item.get("request_id")
            or item.get("id_tarefa")
        )

        resposta = (
            item.get("resposta")
            if item.get("resposta") is not None
            else item.get("response")
        )

        if resposta is None:
            resposta = item.get("answer")

        if identificador is None:
            continue

        identificador_str = str(identificador).strip()
        resposta_str = "" if resposta is None else str(resposta).strip()

        ids_recebidos.append(identificador_str)
        respostas[identificador_str] = resposta_str

    return respostas, ids_recebidos, None


def campos_semanticos_comuns(
    *,
    batch_id: int,
    batch_size: int,
    prompt_agregado: str,
    resposta_bruta: str,
    json_valido: bool,
    parse_error: Optional[str],
    ids_esperados: list[str],
    ids_recebidos: list[str],
    usage_total: dict[str, Any],
    max_tokens_chamada: int,
    tempo_formacao_lote: Optional[float],
) -> dict[str, Any]:
    ids_esperados_set = set(ids_esperados)
    ids_recebidos_set = set(ids_recebidos)

    ids_faltantes = sorted(ids_esperados_set - ids_recebidos_set)
    ids_extras = sorted(ids_recebidos_set - ids_esperados_set)

    return {
        "semantic_batch": True,
        "semantic_batch_id": batch_id,
        "semantic_batch_size": batch_size,
        "semantic_prompt_agregado_chars": len(prompt_agregado),
        "semantic_resposta_bruta_chars": len(resposta_bruta or ""),
        "semantic_json_valido": json_valido,
        "semantic_parse_error": parse_error,
        "semantic_ids_esperados": ",".join(ids_esperados),
        "semantic_ids_recebidos": ",".join(ids_recebidos),
        "semantic_ids_faltantes": ",".join(ids_faltantes),
        "semantic_ids_extras": ",".join(ids_extras),
        "semantic_qtd_ids_esperados": len(ids_esperados),
        "semantic_qtd_ids_recebidos": len(ids_recebidos),
        "semantic_qtd_ids_faltantes": len(ids_faltantes),
        "semantic_qtd_ids_extras": len(ids_extras),
        "semantic_prompt_tokens_total_chamada": usage_total.get("prompt_tokens", 0),
        "semantic_completion_tokens_total_chamada": usage_total.get("completion_tokens", 0),
        "semantic_total_tokens_total_chamada": usage_total.get("total_tokens", 0),
        "semantic_max_tokens_chamada": max_tokens_chamada,
        "semantic_tempo_formacao_lote": arredondar(tempo_formacao_lote),
    }


async def chamar_backend_semantic_batch(
    app: FastAPI,
    lote: list[RequisicaoPendente],
    worker_id: str,
    batch_id: int,
    classe_fila_batch: str,
    tamanho_fila_observado_batch: int,
) -> list[dict[str, Any]]:
    """
    Envia várias requisições lógicas como uma única chamada HTTP física.

    Esta é a estratégia V4 de batching semântico. Ela não é batching nativo do
    motor de inferência. O agrupamento acontece no nível do prompt/aplicação.
    """

    batch_size = len(lote)
    ids_esperados = [id_logico_requisicao(req) for req in lote]

    ordem_despacho = await proxima_ordem(app, "contador_despacho")
    timestamp_despacho_epoch = time.time()
    tempo_despacho_perf = time.perf_counter()

    tempo_formacao_lote = None
    if lote:
        primeira_chegada = min(req.tempo_chegada_perf for req in lote)
        tempo_formacao_lote = tempo_despacho_perf - primeira_chegada

    prompt_agregado = montar_prompt_semantic_batch(lote, batch_id)
    payload = montar_payload_lm_studio_semantic(lote, prompt_agregado)
    max_tokens_chamada = payload.get("max_tokens", 0)

    inicio_backend = time.perf_counter()
    backend_http_status = None
    resposta_bruta = ""
    finish_reason = "N/A"
    usage_total: dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    try:
        response = await app.state.http_client.post(
            URL_LM_STUDIO,
            json=payload
        )

        fim_backend = time.perf_counter()
        backend_http_status = response.status_code

        if response.status_code >= 400:
            resultados = []
            comuns = campos_semanticos_comuns(
                batch_id=batch_id,
                batch_size=batch_size,
                prompt_agregado=prompt_agregado,
                resposta_bruta=response.text,
                json_valido=False,
                parse_error="erro_http_backend",
                ids_esperados=ids_esperados,
                ids_recebidos=[],
                usage_total=usage_total,
                max_tokens_chamada=max_tokens_chamada,
                tempo_formacao_lote=tempo_formacao_lote,
            )

            for req in lote:
                ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
                fim_total = time.perf_counter()
                resultado = {
                    "id_teste": req.id_teste,
                    "status": "erro_http_backend",
                    "erro": response.text,
                    "backend_http_status": backend_http_status,
                    "estrategia": ESTRATEGIA,
                    "perfil": req.perfil,
                    "model": req.model,
                    "resposta": "",
                    "finish_reason": "erro",
                    "content_vazio": True,
                    "ordem_chegada": req.ordem_chegada,
                    "ordem_despacho": ordem_despacho,
                    "ordem_conclusao": ordem_conclusao,
                    "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
                    "timestamp_despacho_epoch": timestamp_despacho_epoch,
                    "timestamp_conclusao_epoch": time.time(),
                    "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
                    "tempo_backend": arredondar(fim_backend - inicio_backend),
                    "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),
                    "tamanho_fila_chegada": req.tamanho_fila_chegada,
                    "worker_id": worker_id,
                    "batch_id": batch_id,
                    "batch_size": batch_size,
                    "classe_fila_batch": classe_fila_batch,
                    "tamanho_fila_observado_batch": tamanho_fila_observado_batch,
                    "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
                    "retry": False,
                    "backoff": False,
                    "semantic_id_logico": id_logico_requisicao(req),
                    "semantic_resposta_encontrada": False,
                    "semantic_resposta_vazia": True,
                    "usage": usage_total,
                }
                resultado.update(comuns)
                resultados.append(resultado)

            return resultados

        dados = response.json()
        choice = dados.get("choices", [{}])[0]
        mensagem = choice.get("message", {})
        usage_total = dados.get("usage", {}) or usage_total

        resposta_bruta = mensagem.get("content", "")
        if resposta_bruta is None:
            resposta_bruta = ""
        resposta_bruta = resposta_bruta.strip()
        finish_reason = choice.get("finish_reason", "N/A")

        dados_json, erro_json = tentar_parse_json(resposta_bruta)
        json_valido = dados_json is not None and erro_json is None

        respostas_map: dict[str, str] = {}
        ids_recebidos: list[str] = []
        erro_estrutura = None

        if json_valido:
            respostas_map, ids_recebidos, erro_estrutura = normalizar_respostas_semanticas(dados_json)
            if erro_estrutura is not None:
                json_valido = False
        else:
            erro_estrutura = erro_json

        parse_error = erro_estrutura

        comuns = campos_semanticos_comuns(
            batch_id=batch_id,
            batch_size=batch_size,
            prompt_agregado=prompt_agregado,
            resposta_bruta=resposta_bruta,
            json_valido=json_valido,
            parse_error=parse_error,
            ids_esperados=ids_esperados,
            ids_recebidos=ids_recebidos,
            usage_total=usage_total,
            max_tokens_chamada=max_tokens_chamada,
            tempo_formacao_lote=tempo_formacao_lote,
        )

        resultados = []

        for req in lote:
            id_logico = id_logico_requisicao(req)
            resposta_individual = respostas_map.get(id_logico, "").strip()
            resposta_encontrada = id_logico in respostas_map
            resposta_vazia = resposta_individual == ""

            if not json_valido:
                status = "erro_semantic_json"
                erro = parse_error or "json_invalido"
            elif not resposta_encontrada:
                status = "erro_semantic_id_ausente"
                erro = f"ID lógico ausente na resposta: {id_logico}"
            elif resposta_vazia:
                status = "erro_semantic_resposta_vazia"
                erro = f"Resposta vazia para o ID lógico: {id_logico}"
            else:
                status = "ok"
                erro = None

            ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
            fim_total = time.perf_counter()

            resultado = {
                "id_teste": req.id_teste,
                "status": status,
                "erro": erro,
                "backend_http_status": backend_http_status,

                "estrategia": ESTRATEGIA,
                "perfil": req.perfil,
                "model": req.model,

                "resposta": resposta_individual,
                "finish_reason": finish_reason,
                "content_vazio": resposta_vazia,

                "ordem_chegada": req.ordem_chegada,
                "ordem_despacho": ordem_despacho,
                "ordem_conclusao": ordem_conclusao,

                "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
                "timestamp_despacho_epoch": timestamp_despacho_epoch,
                "timestamp_conclusao_epoch": time.time(),

                "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
                "tempo_backend": arredondar(fim_backend - inicio_backend),
                "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),

                "tamanho_fila_chegada": req.tamanho_fila_chegada,
                "worker_id": worker_id,
                "batch_id": batch_id,
                "batch_size": batch_size,
                "classe_fila_batch": classe_fila_batch,
                "tamanho_fila_observado_batch": tamanho_fila_observado_batch,

                "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
                "retry": False,
                "backoff": False,

                "semantic_id_logico": id_logico,
                "semantic_resposta_encontrada": resposta_encontrada,
                "semantic_resposta_vazia": resposta_vazia,

                # Para manter as colunas antigas em escala lógica, a usage padrão
                # recebe uma estimativa dividida pelo tamanho do lote. Os totais
                # reais da chamada física ficam nos campos semantic_*.
                "usage": {
                    "prompt_tokens": dividir_tokens(usage_total.get("prompt_tokens", 0), batch_size),
                    "completion_tokens": dividir_tokens(usage_total.get("completion_tokens", 0), batch_size),
                    "total_tokens": dividir_tokens(usage_total.get("total_tokens", 0), batch_size),
                }
            }

            resultado.update(comuns)
            resultados.append(resultado)

        return resultados

    except httpx.TimeoutException as e:
        fim_total_backend = time.perf_counter()
        comuns = campos_semanticos_comuns(
            batch_id=batch_id,
            batch_size=batch_size,
            prompt_agregado=prompt_agregado,
            resposta_bruta="",
            json_valido=False,
            parse_error="timeout_backend",
            ids_esperados=ids_esperados,
            ids_recebidos=[],
            usage_total=usage_total,
            max_tokens_chamada=max_tokens_chamada,
            tempo_formacao_lote=tempo_formacao_lote,
        )

        resultados = []
        for req in lote:
            ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
            fim_total = time.perf_counter()
            resultado = {
                "id_teste": req.id_teste,
                "status": "timeout_backend",
                "erro": str(e),
                "backend_http_status": backend_http_status,
                "estrategia": ESTRATEGIA,
                "perfil": req.perfil,
                "model": req.model,
                "resposta": "",
                "finish_reason": "timeout",
                "content_vazio": True,
                "ordem_chegada": req.ordem_chegada,
                "ordem_despacho": ordem_despacho,
                "ordem_conclusao": ordem_conclusao,
                "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
                "timestamp_despacho_epoch": timestamp_despacho_epoch,
                "timestamp_conclusao_epoch": time.time(),
                "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
                "tempo_backend": None,
                "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),
                "tamanho_fila_chegada": req.tamanho_fila_chegada,
                "worker_id": worker_id,
                "batch_id": batch_id,
                "batch_size": batch_size,
                "classe_fila_batch": classe_fila_batch,
                "tamanho_fila_observado_batch": tamanho_fila_observado_batch,
                "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
                "retry": False,
                "backoff": False,
                "semantic_id_logico": id_logico_requisicao(req),
                "semantic_resposta_encontrada": False,
                "semantic_resposta_vazia": True,
                "usage": usage_total,
            }
            resultado.update(comuns)
            resultados.append(resultado)

        print(
            f"[MIDDLEWARE] Timeout no semantic_batch: "
            f"batch_id={batch_id}, tamanho={batch_size}, "
            f"tempo={fim_total_backend - inicio_backend:.3f}s"
        )

        return resultados

    except httpx.RequestError as e:
        comuns = campos_semanticos_comuns(
            batch_id=batch_id,
            batch_size=batch_size,
            prompt_agregado=prompt_agregado,
            resposta_bruta="",
            json_valido=False,
            parse_error="erro_conexao_backend",
            ids_esperados=ids_esperados,
            ids_recebidos=[],
            usage_total=usage_total,
            max_tokens_chamada=max_tokens_chamada,
            tempo_formacao_lote=tempo_formacao_lote,
        )

        resultados = []
        for req in lote:
            ordem_conclusao = await proxima_ordem(app, "contador_conclusao")
            fim_total = time.perf_counter()
            resultado = {
                "id_teste": req.id_teste,
                "status": "erro_conexao_backend",
                "erro": str(e),
                "backend_http_status": backend_http_status,
                "estrategia": ESTRATEGIA,
                "perfil": req.perfil,
                "model": req.model,
                "resposta": "",
                "finish_reason": "erro_conexao",
                "content_vazio": True,
                "ordem_chegada": req.ordem_chegada,
                "ordem_despacho": ordem_despacho,
                "ordem_conclusao": ordem_conclusao,
                "timestamp_chegada_epoch": req.timestamp_chegada_epoch,
                "timestamp_despacho_epoch": timestamp_despacho_epoch,
                "timestamp_conclusao_epoch": time.time(),
                "tempo_espera_middleware": arredondar(tempo_despacho_perf - req.tempo_chegada_perf),
                "tempo_backend": None,
                "tempo_total_middleware": arredondar(fim_total - req.tempo_chegada_perf),
                "tamanho_fila_chegada": req.tamanho_fila_chegada,
                "worker_id": worker_id,
                "batch_id": batch_id,
                "batch_size": batch_size,
                "classe_fila_batch": classe_fila_batch,
                "tamanho_fila_observado_batch": tamanho_fila_observado_batch,
                "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
                "retry": False,
                "backoff": False,
                "semantic_id_logico": id_logico_requisicao(req),
                "semantic_resposta_encontrada": False,
                "semantic_resposta_vazia": True,
                "usage": usage_total,
            }
            resultado.update(comuns)
            resultados.append(resultado)

        return resultados


def classificar_lote_semantico(tamanho_fila_observado: int) -> str:
    if tamanho_fila_observado >= SEMANTIC_BATCH_TAMANHO_MAX:
        return "cheio"
    if tamanho_fila_observado > 1:
        return "parcial"
    return "unitario"


# ============================================================
# Trabalhadores assíncronos
# ============================================================

async def trabalhador_fifo(app: FastAPI, worker_id: int):
    nome_worker = f"fifo-{worker_id}"
    print(f"[MIDDLEWARE] Worker FIFO iniciado: {nome_worker}")

    while True:
        req = await app.state.fila_requisicoes.get()

        try:
            resultado = await chamar_backend(
                app=app,
                req=req,
                worker_id=nome_worker,
                batch_id=None,
                batch_size=None
            )

            if not req.future.done():
                req.future.set_result(resultado)

        except Exception as e:
            if not req.future.done():
                req.future.set_result({
                    "id_teste": req.id_teste,
                    "status": "erro_worker_fifo",
                    "erro": str(e),
                    "estrategia": ESTRATEGIA
                })

        finally:
            app.state.fila_requisicoes.task_done()


async def trabalhador_batch_estatico(app: FastAPI, worker_id: int):
    nome_worker = f"batch-estatico-{worker_id}"
    print(f"[MIDDLEWARE] Worker despacho agrupado com janela fixa iniciado: {nome_worker}")

    timeout_s = BATCH_ESTATICO_TIMEOUT_MS / 1000.0

    while True:
        primeiro = await app.state.fila_requisicoes.get()
        lote = [primeiro]

        deadline = time.perf_counter() + timeout_s

        while len(lote) < BATCH_ESTATICO_TAMANHO_MAX:
            restante = deadline - time.perf_counter()
            if restante <= 0:
                break

            try:
                proximo = await asyncio.wait_for(
                    app.state.fila_requisicoes.get(),
                    timeout=restante
                )
                lote.append(proximo)
            except asyncio.TimeoutError:
                break

        batch_id = await proxima_ordem(app, "contador_batch")
        batch_size = len(lote)

        print(
            f"[MIDDLEWARE] Despacho agrupado com janela fixa formado: "
            f"batch_id={batch_id}, tamanho={batch_size}"
        )

        try:
            tarefas = [
                chamar_backend(
                    app=app,
                    req=req,
                    worker_id=nome_worker,
                    batch_id=batch_id,
                    batch_size=batch_size
                )
                for req in lote
            ]

            resultados = await asyncio.gather(*tarefas)

            for req, resultado in zip(lote, resultados):
                if not req.future.done():
                    req.future.set_result(resultado)

        except Exception as e:
            for req in lote:
                if not req.future.done():
                    req.future.set_result({
                        "id_teste": req.id_teste,
                        "status": "erro_worker_batch_estatico",
                        "erro": str(e),
                        "estrategia": ESTRATEGIA,
                        "batch_id": batch_id,
                        "batch_size": batch_size
                    })

        finally:
            for _ in lote:
                app.state.fila_requisicoes.task_done()


async def trabalhador_batch_dinamico(app: FastAPI, worker_id: int):
    nome_worker = f"batch-dinamico-{worker_id}"
    print(f"[MIDDLEWARE] Worker despacho adaptativo baseado na fila iniciado: {nome_worker}")

    while True:
        primeiro = await app.state.fila_requisicoes.get()

        # Inclui a primeira requisição já retirada da fila.
        tamanho_fila_observado = 1 + app.state.fila_requisicoes.qsize()

        lote_alvo, timeout_ms, classe_fila = selecionar_parametros_batch_dinamico(
            tamanho_fila_observado
        )

        timeout_s = timeout_ms / 1000.0
        deadline = time.perf_counter() + timeout_s

        lote = [primeiro]

        while len(lote) < lote_alvo:
            restante = deadline - time.perf_counter()
            if restante <= 0:
                break

            try:
                proximo = await asyncio.wait_for(
                    app.state.fila_requisicoes.get(),
                    timeout=restante
                )
                lote.append(proximo)
            except asyncio.TimeoutError:
                break

        batch_id = await proxima_ordem(app, "contador_batch")
        batch_size = len(lote)

        print(
            f"[MIDDLEWARE] Despacho adaptativo formado: "
            f"batch_id={batch_id}, classe={classe_fila}, "
            f"fila_observada={tamanho_fila_observado}, "
            f"alvo={lote_alvo}, tamanho={batch_size}, timeout_ms={timeout_ms}"
        )

        try:
            tarefas = [
                chamar_backend(
                    app=app,
                    req=req,
                    worker_id=nome_worker,
                    batch_id=batch_id,
                    batch_size=batch_size,
                    classe_fila_batch=classe_fila,
                    tamanho_fila_observado_batch=tamanho_fila_observado
                )
                for req in lote
            ]

            resultados = await asyncio.gather(*tarefas)

            for req, resultado in zip(lote, resultados):
                if not req.future.done():
                    req.future.set_result(resultado)

        except Exception as e:
            for req in lote:
                if not req.future.done():
                    req.future.set_result({
                        "id_teste": req.id_teste,
                        "status": "erro_worker_batch_dinamico",
                        "erro": str(e),
                        "estrategia": ESTRATEGIA,
                        "batch_id": batch_id,
                        "batch_size": batch_size,
                        "classe_fila_batch": classe_fila,
                        "tamanho_fila_observado_batch": tamanho_fila_observado
                    })

        finally:
            for _ in lote:
                app.state.fila_requisicoes.task_done()


async def trabalhador_semantic_batch(app: FastAPI, worker_id: int):
    nome_worker = f"semantic-batch-{worker_id}"
    print(f"[MIDDLEWARE] Worker batching semântico iniciado: {nome_worker}")

    timeout_s = SEMANTIC_BATCH_TIMEOUT_MS / 1000.0

    while True:
        primeiro = await app.state.fila_requisicoes.get()
        lote = [primeiro]

        deadline = time.perf_counter() + timeout_s

        while len(lote) < SEMANTIC_BATCH_TAMANHO_MAX:
            restante = deadline - time.perf_counter()
            if restante <= 0:
                break

            try:
                proximo = await asyncio.wait_for(
                    app.state.fila_requisicoes.get(),
                    timeout=restante
                )
                lote.append(proximo)
            except asyncio.TimeoutError:
                break

        batch_id = await proxima_ordem(app, "contador_batch")
        batch_size = len(lote)
        tamanho_fila_observado = batch_size + app.state.fila_requisicoes.qsize()
        classe_lote = classificar_lote_semantico(batch_size)

        print(
            f"[MIDDLEWARE] Batching semântico formado: "
            f"batch_id={batch_id}, tamanho={batch_size}, "
            f"fila_observada={tamanho_fila_observado}, worker={nome_worker}"
        )

        try:
            resultados = await chamar_backend_semantic_batch(
                app=app,
                lote=lote,
                worker_id=nome_worker,
                batch_id=batch_id,
                classe_fila_batch=classe_lote,
                tamanho_fila_observado_batch=tamanho_fila_observado,
            )

            for req, resultado in zip(lote, resultados):
                if not req.future.done():
                    req.future.set_result(resultado)

        except Exception as e:
            for req in lote:
                if not req.future.done():
                    req.future.set_result({
                        "id_teste": req.id_teste,
                        "status": "erro_worker_semantic_batch",
                        "erro": str(e),
                        "estrategia": ESTRATEGIA,
                        "batch_id": batch_id,
                        "batch_size": batch_size,
                        "semantic_batch": True,
                        "semantic_id_logico": id_logico_requisicao(req),
                    })

        finally:
            for _ in lote:
                app.state.fila_requisicoes.task_done()


# ============================================================
# Ciclo de vida do FastAPI
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(timeout=TIMEOUT_HTTP_BACKEND)
    app.state.backend_semaphore = asyncio.Semaphore(LIMITE_CONCORRENCIA_BACKEND)

    app.state.lock_contadores = asyncio.Lock()
    app.state.contador_chegada = 1
    app.state.contador_despacho = 1
    app.state.contador_conclusao = 1
    app.state.contador_batch = 1

    app.state.fila_requisicoes = asyncio.Queue()
    app.state.worker_tasks = []

    print("=" * 70)
    print("[MIDDLEWARE] Inicializando middleware")
    print(f"[MIDDLEWARE] Estratégia ativa: {ESTRATEGIA}")
    print(f"[MIDDLEWARE] Backend: {URL_LM_STUDIO}")
    print(f"[MIDDLEWARE] Modelo padrão: {MODELO_PADRAO}")
    print(f"[MIDDLEWARE] Timeout HTTP backend: {TIMEOUT_HTTP_BACKEND}s")
    print(f"[MIDDLEWARE] Limite externo de concorrência: {LIMITE_CONCORRENCIA_BACKEND}")

    if ESTRATEGIA == "batch_estatico":
        print(
            "[MIDDLEWARE] Interpretação: despacho agrupado com janela fixa "
            "de chamadas HTTP individuais."
        )
    elif ESTRATEGIA == "batch_dinamico":
        print(
            "[MIDDLEWARE] Interpretação: despacho adaptativo baseado na fila "
            "de chamadas HTTP individuais."
        )
    elif ESTRATEGIA == "semantic_batch":
        print(
            "[MIDDLEWARE] Interpretação: batching semântico no nível da "
            "aplicação. Várias requisições lógicas viram uma chamada HTTP física."
        )
        print(f"[MIDDLEWARE] SEMANTIC_BATCH_TAMANHO_MAX={SEMANTIC_BATCH_TAMANHO_MAX}")
        print(f"[MIDDLEWARE] SEMANTIC_BATCH_TIMEOUT_MS={SEMANTIC_BATCH_TIMEOUT_MS}")
        print(f"[MIDDLEWARE] NUM_WORKERS_SEMANTIC_BATCH={NUM_WORKERS_SEMANTIC_BATCH}")
        print(f"[MIDDLEWARE] SEMANTIC_BATCH_MAX_TOKENS_MARGIN={SEMANTIC_BATCH_MAX_TOKENS_MARGIN}")
        print(f"[MIDDLEWARE] SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO={SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO}")

    print("=" * 70)

    if ESTRATEGIA == "fifo":
        for i in range(NUM_WORKERS_FIFO):
            task = asyncio.create_task(trabalhador_fifo(app, i + 1))
            app.state.worker_tasks.append(task)

    elif ESTRATEGIA == "batch_estatico":
        task = asyncio.create_task(trabalhador_batch_estatico(app, 1))
        app.state.worker_tasks.append(task)

    elif ESTRATEGIA == "batch_dinamico":
        task = asyncio.create_task(trabalhador_batch_dinamico(app, 1))
        app.state.worker_tasks.append(task)

    elif ESTRATEGIA == "semantic_batch":
        for i in range(NUM_WORKERS_SEMANTIC_BATCH):
            task = asyncio.create_task(trabalhador_semantic_batch(app, i + 1))
            app.state.worker_tasks.append(task)

    yield

    print("[MIDDLEWARE] Encerrando middleware...")

    for task in app.state.worker_tasks:
        task.cancel()

    if app.state.worker_tasks:
        await asyncio.gather(*app.state.worker_tasks, return_exceptions=True)

    await app.state.http_client.aclose()

    print("[MIDDLEWARE] Cliente HTTP encerrado.")
    print("[MIDDLEWARE] Middleware encerrado.")


app = FastAPI(
    title="Middleware Local para LLM",
    description="Protótipo de middleware com estratégias de gerenciamento e batching semântico de requisições",
    version="1.1.0",
    lifespan=lifespan
)


# ============================================================
# Endpoints
# ============================================================

@app.get("/")
async def raiz():
    return {
        "status": "ok",
        "mensagem": "Middleware FastAPI em execução",
        "estrategia": ESTRATEGIA
    }


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "servico": "middleware",
        "backend": URL_LM_STUDIO,
        "modelo_padrao": MODELO_PADRAO,
        "versao": "1.1.0",
        "http_client": "reutilizavel",
        "estrategia": ESTRATEGIA,
        "limite_concorrencia_backend": LIMITE_CONCORRENCIA_BACKEND,
        "num_workers_fifo": NUM_WORKERS_FIFO,
        "batch_estatico": {
            "interpretacao": "despacho agrupado com janela fixa de chamadas HTTP individuais",
            "tamanho_max": BATCH_ESTATICO_TAMANHO_MAX,
            "timeout_ms": BATCH_ESTATICO_TIMEOUT_MS
        },
        "batch_dinamico": {
            "interpretacao": "despacho adaptativo baseado na fila de chamadas HTTP individuais",
            "limiar_alto": BATCH_DINAMICO_LIMIAR_ALTO,
            "limiar_medio": BATCH_DINAMICO_LIMIAR_MEDIO,
            "lote_alto": BATCH_DINAMICO_LOTE_ALTO,
            "lote_medio": BATCH_DINAMICO_LOTE_MEDIO,
            "lote_baixo": BATCH_DINAMICO_LOTE_BAIXO,
            "timeout_alto_ms": BATCH_DINAMICO_TIMEOUT_ALTO_MS,
            "timeout_medio_ms": BATCH_DINAMICO_TIMEOUT_MEDIO_MS,
            "timeout_baixo_ms": BATCH_DINAMICO_TIMEOUT_BAIXO_MS
        },
        "semantic_batch": {
            "interpretacao": "batching semântico no nível da aplicação/prompt",
            "tamanho_max": SEMANTIC_BATCH_TAMANHO_MAX,
            "timeout_ms": SEMANTIC_BATCH_TIMEOUT_MS,
            "num_workers": NUM_WORKERS_SEMANTIC_BATCH,
            "max_tokens_margin": SEMANTIC_BATCH_MAX_TOKENS_MARGIN,
            "max_tokens_absoluto": SEMANTIC_BATCH_MAX_TOKENS_ABSOLUTO,
            "inclui_perfil": SEMANTIC_BATCH_INCLUIR_PERFIL,
        },
        "fila_atual": app.state.fila_requisicoes.qsize()
    }


@app.post("/chat")
async def chat(request_body: ChatRequest, request: Request):
    """
    Endpoint principal do middleware.

    Estratégias:
    - pass_through: encaminha diretamente ao backend.
    - semaforo: aguarda liberação de semáforo antes de enviar ao backend.
    - fifo: coloca em fila FIFO e aguarda worker processar.
    - batch_estatico: despacho agrupado com janela fixa. Mantido por
      compatibilidade com a V3. Cada item ainda vira uma chamada HTTP individual.
    - batch_dinamico: despacho adaptativo baseado na fila. Mantido por
      compatibilidade com a V3. Cada item ainda vira uma chamada HTTP individual.
    - semantic_batch: batching semântico. Várias requisições lógicas são
      combinadas em uma única chamada HTTP física ao LM Studio.

    Não há retry/backoff na bateria principal.
    """

    app_obj = request.app

    if ESTRATEGIA == "pass_through":
        req = await criar_requisicao_pendente(
            app=app_obj,
            body=request_body,
            tamanho_fila_chegada=None
        )

        return await chamar_backend(
            app=app_obj,
            req=req,
            worker_id="pass-through",
            batch_id=None,
            batch_size=None
        )

    if ESTRATEGIA == "semaforo":
        req = await criar_requisicao_pendente(
            app=app_obj,
            body=request_body,
            tamanho_fila_chegada=None
        )

        async with app_obj.state.backend_semaphore:
            return await chamar_backend(
                app=app_obj,
                req=req,
                worker_id="semaforo",
                batch_id=None,
                batch_size=None
            )

    if ESTRATEGIA in {"fifo", "batch_estatico", "batch_dinamico", "semantic_batch"}:
        tamanho_fila_chegada = app_obj.state.fila_requisicoes.qsize()

        req = await criar_requisicao_pendente(
            app=app_obj,
            body=request_body,
            tamanho_fila_chegada=tamanho_fila_chegada
        )

        await app_obj.state.fila_requisicoes.put(req)

        resultado = await req.future
        return resultado

    return {
        "status": "erro",
        "erro": f"Estratégia não reconhecida: {ESTRATEGIA}"
    }