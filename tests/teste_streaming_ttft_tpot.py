import argparse
import asyncio
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx


PROMPTS = {
    "curto": "Responda apenas com a palavra OK.",
    "medio": "Explique em um parágrafo curto o que é inferência em modelos de linguagem.",
    "longo": (
        "Explique em três parágrafos o que é inferência em modelos de linguagem, "
        "destacando as fases de prefill, decode e geração token a token."
    ),
}


def extrair_texto_delta(dados: dict[str, Any]) -> tuple[str, str]:
    """
    Extrai texto emitido em streaming.

    Alguns backends compatíveis com OpenAI podem retornar texto em:
    - choices[0].delta.content
    - choices[0].delta.reasoning_content
    - choices[0].message.content
    - choices[0].message.reasoning_content
    """

    choices = dados.get("choices", [])
    if not choices:
        return "", ""

    choice = choices[0]

    delta = choice.get("delta", {}) or {}
    message = choice.get("message", {}) or {}

    texto_final = ""
    texto_raciocinio = ""

    for campo in ("content", "text"):
        valor = delta.get(campo)
        if isinstance(valor, str) and valor:
            texto_final += valor

    for campo in ("reasoning_content", "reasoning"):
        valor = delta.get(campo)
        if isinstance(valor, str) and valor:
            texto_raciocinio += valor

    for campo in ("content", "text"):
        valor = message.get(campo)
        if isinstance(valor, str) and valor:
            texto_final += valor

    for campo in ("reasoning_content", "reasoning"):
        valor = message.get(campo)
        if isinstance(valor, str) and valor:
            texto_raciocinio += valor

    return texto_final, texto_raciocinio


def salvar_debug_streaming(
    saida_dir: Path,
    id_teste: int,
    perfil: str,
    linhas_debug: list[str],
):
    debug_dir = saida_dir / "debug_streaming"
    debug_dir.mkdir(parents=True, exist_ok=True)

    caminho = debug_dir / f"debug_streaming_perfil-{perfil}_exec-{id_teste}.txt"
    caminho.write_text("\n".join(linhas_debug), encoding="utf-8")


async def medir_streaming_backend(
    client: httpx.AsyncClient,
    *,
    id_teste: int,
    perfil: str,
    model: str,
    url_backend: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    salvar_debug: bool,
    saida_dir: Path,
) -> dict[str, Any]:
    prompt = PROMPTS[perfil]

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    inicio = time.perf_counter()
    primeiro_chunk: Optional[float] = None
    primeiro_texto: Optional[float] = None
    fim: Optional[float] = None

    partes_content = []
    partes_reasoning = []
    linhas_debug = []

    linhas_stream = 0
    chunks_com_content = 0
    chunks_com_reasoning = 0
    chunks_com_texto_total = 0

    erro = ""
    status_code = None

    try:
        async with client.stream(
            "POST",
            url_backend,
            json=payload,
            timeout=timeout,
        ) as response:
            status_code = response.status_code

            if response.status_code >= 400:
                texto_erro = await response.aread()
                fim = time.perf_counter()

                return {
                    "id_teste": id_teste,
                    "target": "direto_streaming",
                    "perfil": perfil,
                    "status": "erro_http",
                    "http_status": status_code,
                    "erro": texto_erro.decode("utf-8", errors="ignore"),
                    "ttft_primeiro_chunk": None,
                    "ttft_primeiro_texto": None,
                    "tpot_aproximado_por_palavra": None,
                    "tpot_aproximado_por_chunk": None,
                    "tempo_total": round(fim - inicio, 6),
                    "linhas_stream": 0,
                    "chunks_com_content": 0,
                    "chunks_com_reasoning": 0,
                    "chunks_com_texto_total": 0,
                    "palavras_aproximadas": 0,
                    "content_vazio": True,
                    "reasoning_vazio": True,
                    "texto_total_vazio": True,
                    "amostra_content": "",
                    "amostra_reasoning": "",
                }

            async for linha in response.aiter_lines():
                if not linha:
                    continue

                linhas_stream += 1

                if salvar_debug and len(linhas_debug) < 40:
                    linhas_debug.append(linha)

                if linha.startswith("data: "):
                    linha = linha[len("data: "):]

                if linha.strip() == "[DONE]":
                    break

                if primeiro_chunk is None:
                    primeiro_chunk = time.perf_counter()

                try:
                    dados = json.loads(linha)
                except Exception:
                    continue

                texto_content, texto_reasoning = extrair_texto_delta(dados)

                if texto_content:
                    partes_content.append(texto_content)
                    chunks_com_content += 1
                    chunks_com_texto_total += 1

                    if primeiro_texto is None:
                        primeiro_texto = time.perf_counter()

                if texto_reasoning:
                    partes_reasoning.append(texto_reasoning)
                    chunks_com_reasoning += 1
                    chunks_com_texto_total += 1

                    if primeiro_texto is None:
                        primeiro_texto = time.perf_counter()

            fim = time.perf_counter()

    except Exception as e:
        fim = time.perf_counter()
        erro = str(e)

    if salvar_debug:
        salvar_debug_streaming(
            saida_dir=saida_dir,
            id_teste=id_teste,
            perfil=perfil,
            linhas_debug=linhas_debug,
        )

    texto_content_final = "".join(partes_content).strip()
    texto_reasoning_final = "".join(partes_reasoning).strip()

    # Para estimar ritmo de geração, considera qualquer texto efetivamente emitido.
    texto_total = (texto_content_final + " " + texto_reasoning_final).strip()

    tempo_total = fim - inicio if fim is not None else None
    ttft_primeiro_chunk = primeiro_chunk - inicio if primeiro_chunk is not None else None
    ttft_primeiro_texto = primeiro_texto - inicio if primeiro_texto is not None else None

    palavras_aproximadas = len(texto_total.split())

    if (
        ttft_primeiro_texto is not None
        and tempo_total is not None
        and palavras_aproximadas > 0
    ):
        tpot_palavra = (tempo_total - ttft_primeiro_texto) / palavras_aproximadas
    else:
        tpot_palavra = None

    if (
        ttft_primeiro_texto is not None
        and tempo_total is not None
        and chunks_com_texto_total > 0
    ):
        tpot_chunk = (tempo_total - ttft_primeiro_texto) / chunks_com_texto_total
    else:
        tpot_chunk = None

    return {
        "id_teste": id_teste,
        "target": "direto_streaming",
        "perfil": perfil,
        "status": "ok" if not erro else "erro_cliente",
        "http_status": status_code,
        "erro": erro,
        "ttft_primeiro_chunk": round(ttft_primeiro_chunk, 6) if ttft_primeiro_chunk is not None else None,
        "ttft_primeiro_texto": round(ttft_primeiro_texto, 6) if ttft_primeiro_texto is not None else None,
        "tpot_aproximado_por_palavra": round(tpot_palavra, 6) if tpot_palavra is not None else None,
        "tpot_aproximado_por_chunk": round(tpot_chunk, 6) if tpot_chunk is not None else None,
        "tempo_total": round(tempo_total, 6) if tempo_total is not None else None,
        "linhas_stream": linhas_stream,
        "chunks_com_content": chunks_com_content,
        "chunks_com_reasoning": chunks_com_reasoning,
        "chunks_com_texto_total": chunks_com_texto_total,
        "palavras_aproximadas": palavras_aproximadas,
        "content_vazio": texto_content_final == "",
        "reasoning_vazio": texto_reasoning_final == "",
        "texto_total_vazio": texto_total == "",
        "amostra_content": texto_content_final[:120],
        "amostra_reasoning": texto_reasoning_final[:120],
    }


async def medir_nao_streaming_middleware(
    client: httpx.AsyncClient,
    *,
    id_teste: int,
    perfil: str,
    model: str,
    url_middleware: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> dict[str, Any]:
    """
    O middleware atual retorna a resposta completa, não stream.
    Portanto, não mede TTFT/TPOT real via middleware.
    Esta medição serve apenas para comparar a latência total do pass-through.
    """

    payload = {
        "id_teste": id_teste,
        "prompt": PROMPTS[perfil],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "perfil": perfil,
        "model": model,
    }

    inicio = time.perf_counter()

    try:
        response = await client.post(
            url_middleware,
            json=payload,
            timeout=timeout,
        )

        fim = time.perf_counter()

        if response.status_code >= 400:
            return {
                "id_teste": id_teste,
                "target": "middleware_nao_streaming",
                "perfil": perfil,
                "status": "erro_http",
                "http_status": response.status_code,
                "erro": response.text,
                "ttft_primeiro_chunk": None,
                "ttft_primeiro_texto": None,
                "tpot_aproximado_por_palavra": None,
                "tpot_aproximado_por_chunk": None,
                "tempo_total": round(fim - inicio, 6),
                "tempo_backend": None,
                "tempo_espera_middleware": None,
                "content_vazio": True,
            }

        dados = response.json()

        return {
            "id_teste": id_teste,
            "target": "middleware_nao_streaming",
            "perfil": perfil,
            "status": dados.get("status", "ok"),
            "http_status": dados.get("backend_http_status"),
            "erro": dados.get("erro"),
            "ttft_primeiro_chunk": None,
            "ttft_primeiro_texto": None,
            "tpot_aproximado_por_palavra": None,
            "tpot_aproximado_por_chunk": None,
            "tempo_total": round(fim - inicio, 6),
            "tempo_backend": dados.get("tempo_backend"),
            "tempo_espera_middleware": dados.get("tempo_espera_middleware"),
            "content_vazio": dados.get("content_vazio"),
        }

    except Exception as e:
        fim = time.perf_counter()

        return {
            "id_teste": id_teste,
            "target": "middleware_nao_streaming",
            "perfil": perfil,
            "status": "erro_cliente",
            "http_status": None,
            "erro": str(e),
            "ttft_primeiro_chunk": None,
            "ttft_primeiro_texto": None,
            "tpot_aproximado_por_palavra": None,
            "tpot_aproximado_por_chunk": None,
            "tempo_total": round(fim - inicio, 6),
            "tempo_backend": None,
            "tempo_espera_middleware": None,
            "content_vazio": True,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Teste diagnóstico para medir TTFT e TPOT aproximados via streaming "
            "no backend local e comparar com a latência total do middleware não streaming."
        )
    )

    parser.add_argument(
        "--model",
        default=os.getenv("MODEL_NAME", "gemma-4-e4b"),
        help="Nome do modelo carregado no LM Studio.",
    )

    parser.add_argument(
        "--url-backend",
        default=os.getenv("URL_BACKEND", "http://127.0.0.1:1234/v1/chat/completions"),
        help="Endpoint /v1/chat/completions do backend local.",
    )

    parser.add_argument(
        "--url-middleware",
        default=os.getenv("URL_MIDDLEWARE", "http://127.0.0.1:8000/chat"),
        help="Endpoint /chat do middleware.",
    )

    parser.add_argument(
        "--perfil",
        choices=["curto", "medio", "longo"],
        default="medio",
        help="Perfil de prompt usado no teste.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Número máximo de tokens gerados.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperatura de geração.",
    )

    parser.add_argument(
        "--repeticoes",
        type=int,
        default=3,
        help="Número de repetições por alvo.",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("TIMEOUT_HTTP", "120.0")),
        help="Timeout HTTP em segundos.",
    )

    parser.add_argument(
        "--saida-dir",
        default="tests/resultados_ttft_tpot",
        help="Diretório de saída dos CSVs e arquivos de debug.",
    )

    parser.add_argument(
        "--testar-middleware",
        action="store_true",
        help="Também mede a latência total do middleware não streaming.",
    )

    parser.add_argument(
        "--debug-stream",
        action="store_true",
        help="Salva uma amostra das primeiras linhas SSE retornadas pelo backend.",
    )

    return parser.parse_args()


async def main_async(args: argparse.Namespace):
    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    data = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    arquivo_csv = saida_dir / f"{data}_teste_ttft_tpot_perfil-{args.perfil}.csv"

    resultados = []

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        for i in range(1, args.repeticoes + 1):
            print(f"[DIRETO STREAMING] Execução {i}/{args.repeticoes}")

            r1 = await medir_streaming_backend(
                client=client,
                id_teste=i,
                perfil=args.perfil,
                model=args.model,
                url_backend=args.url_backend,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                salvar_debug=args.debug_stream,
                saida_dir=saida_dir,
            )

            resultados.append(r1)

            print(
                f"  status={r1['status']} "
                f"ttft_chunk={r1['ttft_primeiro_chunk']} "
                f"ttft_texto={r1['ttft_primeiro_texto']} "
                f"tpot_palavra={r1['tpot_aproximado_por_palavra']} "
                f"tpot_chunk={r1['tpot_aproximado_por_chunk']} "
                f"total={r1['tempo_total']} "
                f"content_vazio={r1['content_vazio']} "
                f"reasoning_vazio={r1['reasoning_vazio']} "
                f"texto_total_vazio={r1['texto_total_vazio']}"
            )

        if args.testar_middleware:
            for i in range(1, args.repeticoes + 1):
                print(f"[MIDDLEWARE NÃO STREAMING] Execução {i}/{args.repeticoes}")

                r2 = await medir_nao_streaming_middleware(
                    client=client,
                    id_teste=i,
                    perfil=args.perfil,
                    model=args.model,
                    url_middleware=args.url_middleware,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout=args.timeout,
                )

                resultados.append(r2)

                print(
                    f"  status={r2['status']} "
                    f"total={r2['tempo_total']} "
                    f"backend={r2['tempo_backend']} "
                    f"espera={r2['tempo_espera_middleware']} "
                    f"vazio={r2['content_vazio']}"
                )

    colunas = sorted({chave for r in resultados for chave in r.keys()})

    with arquivo_csv.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=colunas)
        writer.writeheader()
        writer.writerows(resultados)

    print(f"\n[OK] Resultados salvos em: {arquivo_csv}")
    print("\nObservação metodológica:")
    print(
        "TTFT/TPOT foram medidos no acesso direto com streaming. "
        "O middleware atual retorna resposta completa, portanto não expõe TTFT real "
        "sem implementar proxy de streaming no próprio middleware. "
        "Quando o backend emite reasoning_content, ele é contabilizado como texto "
        "gerado para estimar o início e o ritmo da geração."
    )


def main():
    args = parse_args()

    print("====================================================")
    print("TESTE DIAGNÓSTICO TTFT/TPOT")
    print("====================================================")
    print(f"Modelo:          {args.model}")
    print(f"URL backend:     {args.url_backend}")
    print(f"URL middleware:  {args.url_middleware}")
    print(f"Perfil:          {args.perfil}")
    print(f"Max tokens:      {args.max_tokens}")
    print(f"Repetições:      {args.repeticoes}")
    print(f"Timeout:         {args.timeout}s")
    print(f"Saída:           {args.saida_dir}")
    print(f"Testar middleware: {args.testar_middleware}")
    print("====================================================")

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()