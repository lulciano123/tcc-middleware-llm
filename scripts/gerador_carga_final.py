import argparse
import asyncio
import csv
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx

try:
    import psutil
except ImportError:
    psutil = None


PERFIS = {
    "curto": {
        "prompt": "Responda apenas com a palavra OK. ID: {id_teste}",
        "max_tokens": 32,
        "classe": "curto_padronizado",
    },
    "medio": {
        "prompt": (
            "Explique em um parágrafo curto o que é inferência em modelos "
            "de linguagem. ID: {id_teste}"
        ),
        "max_tokens": 160,
        "classe": "medio_padronizado",
    },
    "longo": {
        "prompt": (
            "Explique em três parágrafos o que é inferência em modelos de "
            "linguagem, destacando prefill, decode e concorrência. "
            "ID: {id_teste}"
        ),
        "max_tokens": 512,
        "classe": "longo_padronizado",
    },
}


PROMPTS_HETEROGENEOS = [
    {
        "classe": "matematica_simples",
        "prompt": "Quanto é dois mais dois? Responda de forma direta. ID: {id_teste}",
        "max_tokens": 64,
    },
    {
        "classe": "factual_historia",
        "prompt": "Qual era a capital da antiga Mesopotâmia? Responda em um parágrafo. ID: {id_teste}",
        "max_tokens": 192,
    },
    {
        "classe": "conceito_juridico",
        "prompt": "O que é um projeto de lei? Explique de forma simples. ID: {id_teste}",
        "max_tokens": 192,
    },
    {
        "classe": "vendas",
        "prompt": (
            "Você é um consultor de vendas e deve oferecer um seguro automóvel "
            "para um executivo com uma frota de caminhonetes. Ele possui diversos "
            "tipos de carro e já possui seguro de vida e de imóvel. Gere pelo menos "
            "4 argumentos estruturados em bullet points. ID: {id_teste}"
        ),
        "max_tokens": 384,
    },
    {
        "classe": "programacao",
        "prompt": (
            "Como implementar threads usando a biblioteca pthreads em C++? "
            "Explique os passos principais e inclua um exemplo curto. ID: {id_teste}"
        ),
        "max_tokens": 448,
    },
    {
        "classe": "receita",
        "prompt": "Me dê uma receita de massa ao molho carbonara. ID: {id_teste}",
        "max_tokens": 384,
    },
    {
        "classe": "saude_orientacao",
        "prompt": (
            "Estou com uma mancha branca nas costas. Como devo proceder para avaliar "
            "isso com segurança? Não dê diagnóstico definitivo; oriente de forma segura. "
            "ID: {id_teste}"
        ),
        "max_tokens": 448,
    },
    {
        "classe": "conceito_tecnico",
        "prompt": (
            "Explique o que é latência p95 em sistemas computacionais e por que ela é "
            "importante em servidores de inferência. ID: {id_teste}"
        ),
        "max_tokens": 256,
    },
]


# Perfil usado na bateria V4.1: estresse de batching semântico.
# As perguntas são heterogêneas, mas pedem respostas curtas para reduzir o risco
# de truncamento e focar na capacidade de preservar IDs e manter JSON válido.
PROMPTS_ESTRESSE_SEMANTICO = [
    {
        "classe": "matematica",
        "prompt": "Responda em no máximo duas frases: quanto é 17 + 25? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "factual_geografia",
        "prompt": "Responda em no máximo duas frases: qual é a capital do Japão? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "conceito_computacao",
        "prompt": "Responda em no máximo duas frases: o que é uma fila FIFO? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "programacao",
        "prompt": "Responda em no máximo duas frases: para que serve uma thread em programação? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "banco_dados",
        "prompt": "Responda em no máximo duas frases: o que é uma chave primária em banco de dados? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "redes",
        "prompt": "Responda em no máximo duas frases: o que é latência em redes de computadores? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "sistemas_operacionais",
        "prompt": "Responda em no máximo duas frases: o que é escalonamento de processos? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "ia",
        "prompt": "Responda em no máximo duas frases: o que é inferência em modelos de linguagem? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "historia",
        "prompt": "Responda em no máximo duas frases: quem foi Dom Pedro II? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "biologia",
        "prompt": "Responda em no máximo duas frases: qual é a função dos glóbulos vermelhos? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "saude_segura",
        "prompt": "Responda em no máximo duas frases: quando devo procurar um dermatologista para avaliar uma mancha na pele? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "culinaria",
        "prompt": "Responda em no máximo duas frases: cite dois ingredientes comuns em uma carbonara tradicional. ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "vendas",
        "prompt": "Responda em no máximo duas frases: cite um argumento para vender seguro automóvel a uma empresa com frota. ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "juridico_basico",
        "prompt": "Responda em no máximo duas frases: o que é um projeto de lei? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "estatistica",
        "prompt": "Responda em no máximo duas frases: o que significa percentil 95? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "engenharia_software",
        "prompt": "Responda em no máximo duas frases: o que é teste de carga? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "seguranca",
        "prompt": "Responda em no máximo duas frases: o que é autenticação em sistemas computacionais? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "devops",
        "prompt": "Responda em no máximo duas frases: para que serve um log de aplicação? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "hardware",
        "prompt": "Responda em no máximo duas frases: qual é a função da VRAM em uma GPU? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "llm_local",
        "prompt": "Responda em no máximo duas frases: por que executar um LLM localmente pode ser útil? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "python",
        "prompt": "Responda em no máximo duas frases: para que serve asyncio em Python? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "api",
        "prompt": "Responda em no máximo duas frases: o que é uma API HTTP? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "filas",
        "prompt": "Responda em no máximo duas frases: o que é backpressure em sistemas distribuídos? ID: {id_teste}",
        "max_tokens": 96,
    },
    {
        "classe": "tokens",
        "prompt": "Responda em no máximo duas frases: o que são tokens em um modelo de linguagem? ID: {id_teste}",
        "max_tokens": 96,
    },
]


COLUNAS_RESULTADOS = [
    "id",
    "target",
    "cenario",
    "perfil",
    "prompt_classe",
    "modo_carga",
    "concorrencia_configurada",
    "rate_req_s",
    "duration_s",
    "max_concurrent_predictions",
    "model",
    "max_tokens",
    "temperature",

    "status",
    "erro",
    "backend_http_status",

    "tempo_resposta_cliente",
    "tempo_espera_middleware",
    "tempo_backend",
    "tempo_total_middleware",

    "estrategia",
    "limite_concorrencia_backend",
    "worker_id",

    "ordem_chegada",
    "ordem_despacho",
    "ordem_conclusao",
    "timestamp_chegada_epoch",
    "timestamp_despacho_epoch",
    "timestamp_conclusao_epoch",

    "tamanho_fila_chegada",
    "batch_id",
    "batch_size",
    "classe_fila_batch",
    "tamanho_fila_observado_batch",

    "finish_reason",
    "content_vazio",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",

    "retry",
    "backoff",

    # Campos específicos da V4 / batching semântico.
    "semantic_batch",
    "semantic_id_logico",
    "semantic_batch_id",
    "semantic_batch_size",
    "semantic_resposta_encontrada",
    "semantic_resposta_vazia",
    "semantic_json_valido",
    "semantic_parse_error",
    "semantic_ids_esperados",
    "semantic_ids_recebidos",
    "semantic_ids_faltantes",
    "semantic_ids_extras",
    "semantic_qtd_ids_esperados",
    "semantic_qtd_ids_recebidos",
    "semantic_qtd_ids_faltantes",
    "semantic_qtd_ids_extras",
    "semantic_prompt_agregado_chars",
    "semantic_resposta_bruta_chars",
    "semantic_prompt_tokens_total_chamada",
    "semantic_completion_tokens_total_chamada",
    "semantic_total_tokens_total_chamada",
    "semantic_max_tokens_chamada",
    "semantic_tempo_formacao_lote",
]


COLUNAS_MONITOR = [
    "timestamp_epoch",
    "elapsed_s",
    "gpu_busy_percent",
    "vram_used_bytes",
    "vram_total_bytes",
    "vram_used_mib",
    "vram_total_mib",
    "vram_used_percent",
    "ram_used_mib",
    "ram_total_mib",
    "ram_used_percent",
]


class HardwareMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._start_perf = 0.0
        self.gpu_device_path = self._detectar_gpu_sysfs()

    def _detectar_gpu_sysfs(self) -> Optional[Path]:
        base = Path("/sys/class/drm")

        candidatos = sorted(base.glob("card*/device"))

        for candidato in candidatos:
            gpu_busy = candidato / "gpu_busy_percent"
            vram_used = candidato / "mem_info_vram_used"
            vram_total = candidato / "mem_info_vram_total"

            if gpu_busy.exists() and vram_used.exists() and vram_total.exists():
                return candidato

        return None

    def _ler_int(self, path: Path) -> Optional[int]:
        try:
            return int(path.read_text().strip())
        except Exception:
            return None

    def _sample(self) -> dict[str, Any]:
        now = time.time()
        elapsed = time.perf_counter() - self._start_perf

        gpu_busy_percent = None
        vram_used_bytes = None
        vram_total_bytes = None

        if self.gpu_device_path is not None:
            gpu_busy_percent = self._ler_int(self.gpu_device_path / "gpu_busy_percent")
            vram_used_bytes = self._ler_int(self.gpu_device_path / "mem_info_vram_used")
            vram_total_bytes = self._ler_int(self.gpu_device_path / "mem_info_vram_total")

        vram_used_mib = None
        vram_total_mib = None
        vram_used_percent = None

        if vram_used_bytes is not None:
            vram_used_mib = vram_used_bytes / (1024 ** 2)

        if vram_total_bytes is not None:
            vram_total_mib = vram_total_bytes / (1024 ** 2)

        if vram_used_bytes is not None and vram_total_bytes:
            vram_used_percent = (vram_used_bytes / vram_total_bytes) * 100

        ram_used_mib = None
        ram_total_mib = None
        ram_used_percent = None

        if psutil is not None:
            mem = psutil.virtual_memory()
            ram_used_mib = mem.used / (1024 ** 2)
            ram_total_mib = mem.total / (1024 ** 2)
            ram_used_percent = mem.percent

        return {
            "timestamp_epoch": now,
            "elapsed_s": round(elapsed, 6),
            "gpu_busy_percent": gpu_busy_percent,
            "vram_used_bytes": vram_used_bytes,
            "vram_total_bytes": vram_total_bytes,
            "vram_used_mib": round(vram_used_mib, 2) if vram_used_mib is not None else None,
            "vram_total_mib": round(vram_total_mib, 2) if vram_total_mib is not None else None,
            "vram_used_percent": round(vram_used_percent, 2) if vram_used_percent is not None else None,
            "ram_used_mib": round(ram_used_mib, 2) if ram_used_mib is not None else None,
            "ram_total_mib": round(ram_total_mib, 2) if ram_total_mib is not None else None,
            "ram_used_percent": round(ram_used_percent, 2) if ram_used_percent is not None else None,
        }

    async def _loop(self):
        while self._running:
            self.samples.append(self._sample())
            await asyncio.sleep(self.interval_s)

    async def start(self):
        self.samples = []
        self._running = True
        self._start_perf = time.perf_counter()
        self.samples.append(self._sample())
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        self.samples.append(self._sample())
        self._running = False

        if self._task is not None:
            await self._task

    def salvar_csv(self, caminho: Path):
        with caminho.open("w", newline="", encoding="utf-8") as arquivo:
            writer = csv.DictWriter(arquivo, fieldnames=COLUNAS_MONITOR)
            writer.writeheader()
            writer.writerows(self.samples)

    def resumo(self) -> dict[str, Any]:
        if not self.samples:
            return {}

        def valores(nome: str):
            return [
                s[nome]
                for s in self.samples
                if s.get(nome) is not None
            ]

        gpu = valores("gpu_busy_percent")
        vram_mib = valores("vram_used_mib")
        vram_pct = valores("vram_used_percent")
        ram_pct = valores("ram_used_percent")

        return {
            "gpu_busy_percent_media": round(statistics.mean(gpu), 2) if gpu else None,
            "gpu_busy_percent_max": max(gpu) if gpu else None,
            "vram_used_mib_media": round(statistics.mean(vram_mib), 2) if vram_mib else None,
            "vram_used_mib_max": round(max(vram_mib), 2) if vram_mib else None,
            "vram_used_percent_media": round(statistics.mean(vram_pct), 2) if vram_pct else None,
            "vram_used_percent_max": max(vram_pct) if vram_pct else None,
            "ram_used_percent_media": round(statistics.mean(ram_pct), 2) if ram_pct else None,
            "ram_used_percent_max": max(ram_pct) if ram_pct else None,
            "gpu_device_path": str(self.gpu_device_path) if self.gpu_device_path else None,
            "num_amostras_hardware": len(self.samples),
        }


def calcular_p95(tempos: list[float]) -> Optional[float]:
    if not tempos:
        return None

    tempos_ordenados = sorted(tempos)

    if len(tempos_ordenados) == 1:
        return tempos_ordenados[0]

    indice = math.ceil(0.95 * len(tempos_ordenados)) - 1
    indice = max(0, min(indice, len(tempos_ordenados) - 1))

    return tempos_ordenados[indice]


def to_float(valor: Any) -> Optional[float]:
    if valor is None or valor == "":
        return None

    try:
        return float(valor)
    except Exception:
        return None


def to_bool(valor: Any) -> Optional[bool]:
    if valor is None or valor == "":
        return None

    if isinstance(valor, bool):
        return valor

    if isinstance(valor, (int, float)):
        return bool(valor)

    texto = str(valor).strip().lower()
    if texto in {"1", "true", "t", "sim", "yes", "y"}:
        return True
    if texto in {"0", "false", "f", "nao", "não", "no", "n"}:
        return False

    return None


async def obter_estrategia_middleware(url_middleware: str, timeout: float) -> str:
    health_url = url_middleware.rstrip("/").replace("/chat", "/health")

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(health_url)
            response.raise_for_status()
            dados = response.json()
            return dados.get("estrategia", "middleware")
    except Exception:
        return "middleware_desconhecido"


def montar_prompt(perfil: str, id_teste: int) -> tuple[str, int, str]:
    if perfil == "heterogeneo":
        config = PROMPTS_HETEROGENEOS[(id_teste - 1) % len(PROMPTS_HETEROGENEOS)]
        prompt = config["prompt"].format(id_teste=id_teste)
        max_tokens = config["max_tokens"]
        classe = config["classe"]
        return prompt, max_tokens, classe

    if perfil == "estresse_semantico":
        config = PROMPTS_ESTRESSE_SEMANTICO[(id_teste - 1) % len(PROMPTS_ESTRESSE_SEMANTICO)]
        prompt = config["prompt"].format(id_teste=id_teste)
        max_tokens = config["max_tokens"]
        classe = config["classe"]
        return prompt, max_tokens, classe

    config = PERFIS[perfil]
    prompt = config["prompt"].format(id_teste=id_teste)
    max_tokens = config["max_tokens"]
    classe = config.get("classe", perfil)
    return prompt, max_tokens, classe


async def disparar_middleware(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    id_teste: int,
    estrategia_detectada: str,
) -> dict[str, Any]:
    prompt, max_tokens_perfil, prompt_classe = montar_prompt(args.perfil, id_teste)
    max_tokens = args.max_tokens if args.max_tokens is not None else max_tokens_perfil

    payload = {
        "id_teste": id_teste,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "perfil": args.perfil,
        "model": args.model,
    }

    resultado = base_resultado(args, id_teste, estrategia_detectada, max_tokens, prompt_classe)

    inicio_req = time.perf_counter()

    try:
        response = await client.post(
            args.url_middleware,
            json=payload,
            timeout=args.timeout,
        )

        fim_req = time.perf_counter()
        tempo_req = fim_req - inicio_req

        backend_http_status = response.status_code

        if response.status_code >= 400:
            resultado.update({
                "status": "erro_http_middleware",
                "erro": response.text,
                "backend_http_status": backend_http_status,
                "tempo_resposta_cliente": round(tempo_req, 6),
            })
            return resultado

        dados = response.json()
        usage = dados.get("usage", {})

        resultado.update({
            "status": dados.get("status", "ok"),
            "erro": dados.get("erro"),
            "backend_http_status": dados.get("backend_http_status", backend_http_status),

            "tempo_resposta_cliente": round(tempo_req, 6),
            "tempo_espera_middleware": dados.get("tempo_espera_middleware"),
            "tempo_backend": dados.get("tempo_backend"),
            "tempo_total_middleware": dados.get("tempo_total_middleware"),

            "estrategia": dados.get("estrategia", estrategia_detectada),
            "limite_concorrencia_backend": dados.get("limite_concorrencia_backend"),
            "worker_id": dados.get("worker_id"),

            "ordem_chegada": dados.get("ordem_chegada"),
            "ordem_despacho": dados.get("ordem_despacho"),
            "ordem_conclusao": dados.get("ordem_conclusao"),
            "timestamp_chegada_epoch": dados.get("timestamp_chegada_epoch"),
            "timestamp_despacho_epoch": dados.get("timestamp_despacho_epoch"),
            "timestamp_conclusao_epoch": dados.get("timestamp_conclusao_epoch"),

            "tamanho_fila_chegada": dados.get("tamanho_fila_chegada"),
            "batch_id": dados.get("batch_id"),
            "batch_size": dados.get("batch_size"),
            "classe_fila_batch": dados.get("classe_fila_batch"),
            "tamanho_fila_observado_batch": dados.get("tamanho_fila_observado_batch"),

            "finish_reason": dados.get("finish_reason"),
            "content_vazio": dados.get("content_vazio"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),

            "retry": dados.get("retry", False),
            "backoff": dados.get("backoff", False),

            "semantic_batch": dados.get("semantic_batch"),
            "semantic_id_logico": dados.get("semantic_id_logico"),
            "semantic_batch_id": dados.get("semantic_batch_id"),
            "semantic_batch_size": dados.get("semantic_batch_size"),
            "semantic_resposta_encontrada": dados.get("semantic_resposta_encontrada"),
            "semantic_resposta_vazia": dados.get("semantic_resposta_vazia"),
            "semantic_json_valido": dados.get("semantic_json_valido"),
            "semantic_parse_error": dados.get("semantic_parse_error"),
            "semantic_ids_esperados": dados.get("semantic_ids_esperados"),
            "semantic_ids_recebidos": dados.get("semantic_ids_recebidos"),
            "semantic_ids_faltantes": dados.get("semantic_ids_faltantes"),
            "semantic_ids_extras": dados.get("semantic_ids_extras"),
            "semantic_qtd_ids_esperados": dados.get("semantic_qtd_ids_esperados"),
            "semantic_qtd_ids_recebidos": dados.get("semantic_qtd_ids_recebidos"),
            "semantic_qtd_ids_faltantes": dados.get("semantic_qtd_ids_faltantes"),
            "semantic_qtd_ids_extras": dados.get("semantic_qtd_ids_extras"),
            "semantic_prompt_agregado_chars": dados.get("semantic_prompt_agregado_chars"),
            "semantic_resposta_bruta_chars": dados.get("semantic_resposta_bruta_chars"),
            "semantic_prompt_tokens_total_chamada": dados.get("semantic_prompt_tokens_total_chamada"),
            "semantic_completion_tokens_total_chamada": dados.get("semantic_completion_tokens_total_chamada"),
            "semantic_total_tokens_total_chamada": dados.get("semantic_total_tokens_total_chamada"),
            "semantic_max_tokens_chamada": dados.get("semantic_max_tokens_chamada"),
            "semantic_tempo_formacao_lote": dados.get("semantic_tempo_formacao_lote"),
        })

        print(
            f"[OK] #{id_teste:03d} middleware/{resultado['estrategia']} "
            f"{tempo_req:.3f}s"
        )

    except Exception as e:
        fim_req = time.perf_counter()
        resultado.update({
            "status": "erro_cliente",
            "erro": str(e),
            "tempo_resposta_cliente": round(fim_req - inicio_req, 6),
        })

        print(f"[ERRO] #{id_teste:03d} middleware: {e}")

    return resultado


async def disparar_direto(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    id_teste: int,
) -> dict[str, Any]:
    prompt, max_tokens_perfil, prompt_classe = montar_prompt(args.perfil, id_teste)
    max_tokens = args.max_tokens if args.max_tokens is not None else max_tokens_perfil

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": args.temperature,
        "max_tokens": max_tokens,
    }

    resultado = base_resultado(args, id_teste, "direto", max_tokens, prompt_classe)

    inicio_req = time.perf_counter()

    try:
        response = await client.post(
            args.url_backend,
            json=payload,
            timeout=args.timeout,
        )

        fim_req = time.perf_counter()
        tempo_req = fim_req - inicio_req

        if response.status_code >= 400:
            resultado.update({
                "status": "erro_http_backend",
                "erro": response.text,
                "backend_http_status": response.status_code,
                "tempo_resposta_cliente": round(tempo_req, 6),
                "tempo_backend": round(tempo_req, 6),
            })
            return resultado

        dados = response.json()
        choice = dados.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        usage = dados.get("usage", {})

        resultado.update({
            "status": "ok",
            "erro": None,
            "backend_http_status": response.status_code,

            "tempo_resposta_cliente": round(tempo_req, 6),
            "tempo_espera_middleware": 0.0,
            "tempo_backend": round(tempo_req, 6),
            "tempo_total_middleware": None,

            "finish_reason": choice.get("finish_reason"),
            "content_vazio": not bool(str(content).strip()),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),

            "retry": False,
            "backoff": False,
        })

        print(f"[OK] #{id_teste:03d} direto {tempo_req:.3f}s")

    except Exception as e:
        fim_req = time.perf_counter()
        resultado.update({
            "status": "erro_cliente",
            "erro": str(e),
            "tempo_resposta_cliente": round(fim_req - inicio_req, 6),
        })

        print(f"[ERRO] #{id_teste:03d} direto: {e}")

    return resultado


def base_resultado(
    args: argparse.Namespace,
    id_teste: int,
    estrategia: str,
    max_tokens: int,
    prompt_classe: str,
) -> dict[str, Any]:
    return {
        "id": id_teste,
        "target": args.target,
        "cenario": args.cenario,
        "perfil": args.perfil,
        "prompt_classe": prompt_classe,
        "modo_carga": args.modo,
        "concorrencia_configurada": args.total if args.modo == "burst" else None,
        "rate_req_s": args.rate if args.modo == "open_loop" else None,
        "duration_s": args.duration if args.modo == "open_loop" else None,
        "max_concurrent_predictions": args.mcp,
        "model": args.model,
        "max_tokens": max_tokens,
        "temperature": args.temperature,

        "status": "erro",
        "erro": "",
        "backend_http_status": None,

        "tempo_resposta_cliente": None,
        "tempo_espera_middleware": None,
        "tempo_backend": None,
        "tempo_total_middleware": None,

        "estrategia": estrategia,
        "limite_concorrencia_backend": None,
        "worker_id": None,

        "ordem_chegada": None,
        "ordem_despacho": None,
        "ordem_conclusao": None,
        "timestamp_chegada_epoch": None,
        "timestamp_despacho_epoch": None,
        "timestamp_conclusao_epoch": None,

        "tamanho_fila_chegada": None,
        "batch_id": None,
        "batch_size": None,
        "classe_fila_batch": None,
        "tamanho_fila_observado_batch": None,

        "finish_reason": None,
        "content_vazio": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,

        "retry": False,
        "backoff": False,

        "semantic_batch": False,
        "semantic_id_logico": None,
        "semantic_batch_id": None,
        "semantic_batch_size": None,
        "semantic_resposta_encontrada": None,
        "semantic_resposta_vazia": None,
        "semantic_json_valido": None,
        "semantic_parse_error": None,
        "semantic_ids_esperados": None,
        "semantic_ids_recebidos": None,
        "semantic_ids_faltantes": None,
        "semantic_ids_extras": None,
        "semantic_qtd_ids_esperados": None,
        "semantic_qtd_ids_recebidos": None,
        "semantic_qtd_ids_faltantes": None,
        "semantic_qtd_ids_extras": None,
        "semantic_prompt_agregado_chars": None,
        "semantic_resposta_bruta_chars": None,
        "semantic_prompt_tokens_total_chamada": None,
        "semantic_completion_tokens_total_chamada": None,
        "semantic_total_tokens_total_chamada": None,
        "semantic_max_tokens_chamada": None,
        "semantic_tempo_formacao_lote": None,
    }


async def rodar_burst(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    estrategia_detectada: str,
) -> list[dict[str, Any]]:
    tarefas = []

    for id_teste in range(1, args.total + 1):
        if args.target == "middleware":
            tarefas.append(
                asyncio.create_task(
                    disparar_middleware(client, args, id_teste, estrategia_detectada)
                )
            )
        else:
            tarefas.append(
                asyncio.create_task(
                    disparar_direto(client, args, id_teste)
                )
            )

    return await asyncio.gather(*tarefas)


async def rodar_open_loop(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    estrategia_detectada: str,
) -> list[dict[str, Any]]:
    intervalo = 1.0 / args.rate
    inicio = time.perf_counter()
    proximo_envio = inicio
    id_teste = 1
    tarefas = []

    while time.perf_counter() - inicio < args.duration:
        if args.target == "middleware":
            tarefa = asyncio.create_task(
                disparar_middleware(client, args, id_teste, estrategia_detectada)
            )
        else:
            tarefa = asyncio.create_task(
                disparar_direto(client, args, id_teste)
            )

        tarefas.append(tarefa)
        id_teste += 1

        proximo_envio += intervalo
        espera = proximo_envio - time.perf_counter()

        if espera > 0:
            await asyncio.sleep(espera)
        else:
            await asyncio.sleep(0)

    return await asyncio.gather(*tarefas)


def salvar_csv_resultados(resultados: list[dict[str, Any]], caminho: Path):
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=COLUNAS_RESULTADOS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(resultados)


def calcular_resumo_semantico(resultados: list[dict[str, Any]]) -> dict[str, Any]:
    semanticos = [r for r in resultados if to_bool(r.get("semantic_batch")) is True]

    if not semanticos:
        return {
            "semantic_total_requisicoes_logicas": 0,
            "semantic_total_batches": 0,
            "semantic_batch_size_medio": None,
            "semantic_batch_size_min": None,
            "semantic_batch_size_max": None,
            "semantic_json_valido_batches": None,
            "semantic_json_valido_batches_rate": None,
            "semantic_respostas_encontradas": None,
            "semantic_respostas_encontradas_rate": None,
            "semantic_respostas_vazias": None,
            "semantic_ids_faltantes_total": None,
            "semantic_ids_extras_total": None,
            "semantic_erros_parsing_batches": None,
            "semantic_tempo_formacao_lote_medio": None,
            "semantic_prompt_agregado_chars_medio": None,
            "semantic_resposta_bruta_chars_medio": None,
            "semantic_prompt_tokens_total_chamada_medio": None,
            "semantic_completion_tokens_total_chamada_medio": None,
            "semantic_total_tokens_total_chamada_medio": None,
            "semantic_max_tokens_chamada_medio": None,
        }

    def chave_batch(r: dict[str, Any]):
        return r.get("semantic_batch_id") or r.get("batch_id") or f"req_{r.get('id')}"

    batches: dict[Any, dict[str, Any]] = {}
    for r in semanticos:
        chave = chave_batch(r)
        if chave not in batches:
            batches[chave] = r

    linhas_batch = list(batches.values())

    tamanhos = [
        v for v in (to_float(r.get("semantic_batch_size") or r.get("batch_size")) for r in linhas_batch)
        if v is not None
    ]

    json_validos = [
        to_bool(r.get("semantic_json_valido"))
        for r in linhas_batch
        if to_bool(r.get("semantic_json_valido")) is not None
    ]

    respostas_encontradas = [
        to_bool(r.get("semantic_resposta_encontrada"))
        for r in semanticos
        if to_bool(r.get("semantic_resposta_encontrada")) is not None
    ]

    respostas_vazias = [
        to_bool(r.get("semantic_resposta_vazia"))
        for r in semanticos
        if to_bool(r.get("semantic_resposta_vazia")) is not None
    ]

    tempos_formacao = [
        v for v in (to_float(r.get("semantic_tempo_formacao_lote")) for r in linhas_batch)
        if v is not None
    ]

    prompt_chars = [
        v for v in (to_float(r.get("semantic_prompt_agregado_chars")) for r in linhas_batch)
        if v is not None
    ]

    resposta_chars = [
        v for v in (to_float(r.get("semantic_resposta_bruta_chars")) for r in linhas_batch)
        if v is not None
    ]

    prompt_tokens_chamada = [
        v for v in (to_float(r.get("semantic_prompt_tokens_total_chamada")) for r in linhas_batch)
        if v is not None
    ]

    completion_tokens_chamada = [
        v for v in (to_float(r.get("semantic_completion_tokens_total_chamada")) for r in linhas_batch)
        if v is not None
    ]

    total_tokens_chamada = [
        v for v in (to_float(r.get("semantic_total_tokens_total_chamada")) for r in linhas_batch)
        if v is not None
    ]

    max_tokens_chamada = [
        v for v in (to_float(r.get("semantic_max_tokens_chamada")) for r in linhas_batch)
        if v is not None
    ]

    ids_faltantes_total = sum(
        int(to_float(r.get("semantic_qtd_ids_faltantes")) or 0)
        for r in linhas_batch
    )

    ids_extras_total = sum(
        int(to_float(r.get("semantic_qtd_ids_extras")) or 0)
        for r in linhas_batch
    )

    erros_parsing_batches = len([
        r for r in linhas_batch
        if r.get("semantic_parse_error") not in (None, "", "None")
    ])

    return {
        "semantic_total_requisicoes_logicas": len(semanticos),
        "semantic_total_batches": len(linhas_batch),
        "semantic_batch_size_medio": round(statistics.mean(tamanhos), 6) if tamanhos else None,
        "semantic_batch_size_min": min(tamanhos) if tamanhos else None,
        "semantic_batch_size_max": max(tamanhos) if tamanhos else None,
        "semantic_json_valido_batches": sum(1 for v in json_validos if v is True) if json_validos else None,
        "semantic_json_valido_batches_rate": round(sum(1 for v in json_validos if v is True) / len(json_validos), 6) if json_validos else None,
        "semantic_respostas_encontradas": sum(1 for v in respostas_encontradas if v is True) if respostas_encontradas else None,
        "semantic_respostas_encontradas_rate": round(sum(1 for v in respostas_encontradas if v is True) / len(respostas_encontradas), 6) if respostas_encontradas else None,
        "semantic_respostas_vazias": sum(1 for v in respostas_vazias if v is True) if respostas_vazias else None,
        "semantic_ids_faltantes_total": ids_faltantes_total,
        "semantic_ids_extras_total": ids_extras_total,
        "semantic_erros_parsing_batches": erros_parsing_batches,
        "semantic_tempo_formacao_lote_medio": round(statistics.mean(tempos_formacao), 6) if tempos_formacao else None,
        "semantic_prompt_agregado_chars_medio": round(statistics.mean(prompt_chars), 2) if prompt_chars else None,
        "semantic_resposta_bruta_chars_medio": round(statistics.mean(resposta_chars), 2) if resposta_chars else None,
        "semantic_prompt_tokens_total_chamada_medio": round(statistics.mean(prompt_tokens_chamada), 2) if prompt_tokens_chamada else None,
        "semantic_completion_tokens_total_chamada_medio": round(statistics.mean(completion_tokens_chamada), 2) if completion_tokens_chamada else None,
        "semantic_total_tokens_total_chamada_medio": round(statistics.mean(total_tokens_chamada), 2) if total_tokens_chamada else None,
        "semantic_max_tokens_chamada_medio": round(statistics.mean(max_tokens_chamada), 2) if max_tokens_chamada else None,
    }


def calcular_resumo(
    resultados: list[dict[str, Any]],
    tempo_total: float,
    hardware_resumo: dict[str, Any],
) -> dict[str, Any]:
    sucessos = [r for r in resultados if r.get("status") == "ok"]
    erros = [r for r in resultados if r.get("status") != "ok"]

    tempos_cliente = [
        v for v in (to_float(r.get("tempo_resposta_cliente")) for r in sucessos)
        if v is not None
    ]

    tempos_espera = [
        v for v in (to_float(r.get("tempo_espera_middleware")) for r in sucessos)
        if v is not None
    ]

    tempos_backend = [
        v for v in (to_float(r.get("tempo_backend")) for r in sucessos)
        if v is not None
    ]

    tempos_middleware = [
        v for v in (to_float(r.get("tempo_total_middleware")) for r in sucessos)
        if v is not None
    ]

    tamanhos_fila = [
        v for v in (to_float(r.get("tamanho_fila_chegada")) for r in sucessos)
        if v is not None
    ]

    tamanhos_lote = [
        v for v in (to_float(r.get("batch_size")) for r in sucessos)
        if v is not None
    ]

    total = len(resultados)
    total_sucesso = len(sucessos)
    total_erros = len(erros)

    resumo = {
        "target": resultados[0].get("target") if resultados else None,
        "cenario": resultados[0].get("cenario") if resultados else None,
        "perfil": resultados[0].get("perfil") if resultados else None,
        "modo_carga": resultados[0].get("modo_carga") if resultados else None,
        "estrategia": resultados[0].get("estrategia") if resultados else None,
        "max_concurrent_predictions": resultados[0].get("max_concurrent_predictions") if resultados else None,

        "total_requisicoes": total,
        "sucessos": total_sucesso,
        "erros": total_erros,
        "taxa_sucesso": round(total_sucesso / total, 6) if total else 0,

        "tempo_total_execucao": round(tempo_total, 6),
        "throughput_total": round(total / tempo_total, 6) if tempo_total > 0 else None,
        "throughput_sucesso": round(total_sucesso / tempo_total, 6) if tempo_total > 0 else None,

        "latencia_media": round(statistics.mean(tempos_cliente), 6) if tempos_cliente else None,
        "latencia_min": round(min(tempos_cliente), 6) if tempos_cliente else None,
        "latencia_max": round(max(tempos_cliente), 6) if tempos_cliente else None,
        "latencia_p95": round(calcular_p95(tempos_cliente), 6) if tempos_cliente else None,

        "tempo_espera_middleware_media": round(statistics.mean(tempos_espera), 6) if tempos_espera else None,
        "tempo_backend_media": round(statistics.mean(tempos_backend), 6) if tempos_backend else None,
        "tempo_total_middleware_media": round(statistics.mean(tempos_middleware), 6) if tempos_middleware else None,

        "fila_media_chegada": round(statistics.mean(tamanhos_fila), 6) if tamanhos_fila else None,
        "fila_max_chegada": max(tamanhos_fila) if tamanhos_fila else None,

        "batch_size_medio": round(statistics.mean(tamanhos_lote), 6) if tamanhos_lote else None,
        "batch_size_min": min(tamanhos_lote) if tamanhos_lote else None,
        "batch_size_max": max(tamanhos_lote) if tamanhos_lote else None,
        "total_batches": len(set(
            r.get("batch_id")
            for r in sucessos
            if r.get("batch_id") not in (None, "", 0)
        )),

        "content_vazio": len([r for r in sucessos if r.get("content_vazio") is True]),
    }

    resumo.update(calcular_resumo_semantico(resultados))
    resumo.update(hardware_resumo)

    return resumo


def salvar_resumo(resumo: dict[str, Any], caminho: Path):
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=list(resumo.keys()))
        writer.writeheader()
        writer.writerow(resumo)


def imprimir_resumo(resumo: dict[str, Any]):
    print("\n================ RESUMO DA EXECUÇÃO ================")
    print(f"Target:              {resumo.get('target')}")
    print(f"Cenário:             {resumo.get('cenario')}")
    print(f"Perfil:              {resumo.get('perfil')}")
    print(f"Modo de carga:        {resumo.get('modo_carga')}")
    print(f"Estratégia:           {resumo.get('estrategia')}")
    print(f"Total requisições:    {resumo.get('total_requisicoes')}")
    print(f"Sucessos:             {resumo.get('sucessos')}")
    print(f"Erros:                {resumo.get('erros')}")
    print(f"Taxa de sucesso:      {resumo.get('taxa_sucesso')}")
    print(f"Tempo total:          {resumo.get('tempo_total_execucao')}s")
    print(f"Throughput sucesso:   {resumo.get('throughput_sucesso')} req/s")
    print(f"Latência média:       {resumo.get('latencia_media')}s")
    print(f"Latência p95:         {resumo.get('latencia_p95')}s")
    print(f"Tempo espera médio:   {resumo.get('tempo_espera_middleware_media')}s")
    print(f"Tempo backend médio:  {resumo.get('tempo_backend_media')}s")
    print(f"Fila média chegada:   {resumo.get('fila_media_chegada')}")
    print(f"Batch médio:          {resumo.get('batch_size_medio')}")

    if resumo.get("semantic_total_requisicoes_logicas", 0):
        print("---------------- BATCHING SEMÂNTICO ----------------")
        print(f"Req. lógicas semânticas: {resumo.get('semantic_total_requisicoes_logicas')}")
        print(f"Batches semânticos:      {resumo.get('semantic_total_batches')}")
        print(f"Tam. médio batch sem.:   {resumo.get('semantic_batch_size_medio')}")
        print(f"JSON válido por batch:   {resumo.get('semantic_json_valido_batches_rate')}")
        print(f"Resp. encontradas rate:  {resumo.get('semantic_respostas_encontradas_rate')}")
        print(f"IDs faltantes total:     {resumo.get('semantic_ids_faltantes_total')}")
        print(f"Erros parsing batches:   {resumo.get('semantic_erros_parsing_batches')}")
        print(f"Formação lote média:     {resumo.get('semantic_tempo_formacao_lote_medio')}s")

    print(f"GPU média/max:        {resumo.get('gpu_busy_percent_media')}% / {resumo.get('gpu_busy_percent_max')}%")
    print(f"VRAM média/max:       {resumo.get('vram_used_mib_media')} MiB / {resumo.get('vram_used_mib_max')} MiB")
    print("====================================================\n")


async def main():
    args = parse_args()

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    data = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    estrategia_detectada = "direto"
    if args.target == "middleware":
        estrategia_detectada = await obter_estrategia_middleware(
            args.url_middleware,
            args.timeout,
        )

    nome_base = (
        f"{data}_"
        f"target-{args.target}_"
        f"estrategia-{estrategia_detectada}_"
        f"perfil-{args.perfil}_"
        f"modo-{args.modo}_"
        f"c{args.total if args.modo == 'burst' else 'rate' + str(args.rate)}_"
        f"mcp{args.mcp}_"
        f"{args.cenario}"
    )

    arquivo_resultados = saida_dir / f"{nome_base}_requisicoes.csv"
    arquivo_monitor = saida_dir / f"{nome_base}_hardware.csv"
    arquivo_resumo = saida_dir / f"{nome_base}_resumo.csv"
    arquivo_config = saida_dir / f"{nome_base}_config.json"

    config_json = vars(args).copy()
    config_json["estrategia_detectada"] = estrategia_detectada
    config_json["data_execucao"] = data
    config_json["perfis_disponiveis"] = list(PERFIS.keys()) + ["heterogeneo", "estresse_semantico"]
    config_json["prompts_heterogeneos"] = PROMPTS_HETEROGENEOS if args.perfil == "heterogeneo" else None
    config_json["prompts_estresse_semantico"] = PROMPTS_ESTRESSE_SEMANTICO if args.perfil == "estresse_semantico" else None

    with arquivo_config.open("w", encoding="utf-8") as arquivo:
        json.dump(config_json, arquivo, indent=2, ensure_ascii=False)

    print("====================================================")
    print("Iniciando gerador de carga final")
    print(f"Target:              {args.target}")
    print(f"Estratégia detectada: {estrategia_detectada}")
    print(f"Perfil:              {args.perfil}")
    print(f"Modo:                {args.modo}")
    print(f"Total burst:          {args.total}")
    print(f"Rate open-loop:       {args.rate} req/s")
    print(f"Duração open-loop:    {args.duration}s")
    print(f"MCP informado:        {args.mcp}")
    print(f"Saída:                {saida_dir}")
    print("====================================================\n")

    monitor = HardwareMonitor(interval_s=args.monitor_interval)

    limits = httpx.Limits(
        max_connections=args.max_connections,
        max_keepalive_connections=args.max_keepalive_connections,
    )

    inicio = time.perf_counter()

    await monitor.start()

    async with httpx.AsyncClient(limits=limits) as client:
        if args.modo == "burst":
            resultados = await rodar_burst(client, args, estrategia_detectada)
        else:
            resultados = await rodar_open_loop(client, args, estrategia_detectada)

    await monitor.stop()

    fim = time.perf_counter()
    tempo_total = fim - inicio

    monitor.salvar_csv(arquivo_monitor)
    salvar_csv_resultados(resultados, arquivo_resultados)

    resumo = calcular_resumo(
        resultados=resultados,
        tempo_total=tempo_total,
        hardware_resumo=monitor.resumo(),
    )

    salvar_resumo(resumo, arquivo_resumo)
    imprimir_resumo(resumo)

    print(f"[OK] Resultados por requisição: {arquivo_resultados}")
    print(f"[OK] Monitoramento hardware:   {arquivo_monitor}")
    print(f"[OK] Resumo da execução:       {arquivo_resumo}")
    print(f"[OK] Configuração:             {arquivo_config}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gerador de carga final para experimentos do middleware de LLM."
    )

    parser.add_argument(
        "--target",
        choices=["middleware", "direto"],
        default="middleware",
        help="Destino das requisições: middleware ou direto no LM Studio.",
    )

    parser.add_argument(
        "--url-middleware",
        default="http://127.0.0.1:8000/chat",
        help="URL do endpoint /chat do middleware.",
    )

    parser.add_argument(
        "--url-backend",
        default="http://127.0.0.1:1234/v1/chat/completions",
        help="URL direta do endpoint local do LM Studio.",
    )

    parser.add_argument(
        "--model",
        default="gemma-4-e4b",
        help="Nome do modelo informado no payload.",
    )

    parser.add_argument(
        "--perfil",
        choices=["curto", "medio", "longo", "heterogeneo", "estresse_semantico"],
        default="curto",
        help="Perfil de prompt/resposta utilizado no teste.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Sobrescreve o max_tokens definido pelo perfil.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperatura de geração.",
    )

    parser.add_argument(
        "--modo",
        choices=["burst", "open_loop"],
        default="burst",
        help="Modo de geração de carga.",
    )

    parser.add_argument(
        "--total",
        type=int,
        default=50,
        help="Número de requisições no modo burst.",
    )

    parser.add_argument(
        "--rate",
        type=float,
        default=10.0,
        help="Taxa de envio em req/s no modo open_loop.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Duração do modo open_loop em segundos.",
    )

    parser.add_argument(
        "--mcp",
        type=int,
        default=4,
        help="Max Concurrent Predictions configurado manualmente no LM Studio.",
    )

    parser.add_argument(
        "--cenario",
        default="teste",
        help="Nome livre do cenário experimental.",
    )

    parser.add_argument(
        "--saida-dir",
        default="resultados_bateria_final",
        help="Diretório de saída dos CSVs.",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Timeout HTTP por requisição.",
    )

    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=0.5,
        help="Intervalo de coleta do monitoramento de hardware.",
    )

    parser.add_argument(
        "--max-connections",
        type=int,
        default=200,
        help="Máximo de conexões HTTP no cliente.",
    )

    parser.add_argument(
        "--max-keepalive-connections",
        type=int,
        default=50,
        help="Máximo de conexões keep-alive.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main())