import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Teste diagnóstico para verificar se a API local do LM Studio "
            "oferece suporte a múltiplos prompts independentes ou se o trabalho "
            "deve usar múltiplas chamadas HTTP assíncronas."
        )
    )

    parser.add_argument(
        "--model",
        default=os.getenv("MODEL_NAME", "gemma-4-e4b"),
        help="Nome do modelo carregado no LM Studio.",
    )

    parser.add_argument(
        "--url-chat",
        default=os.getenv("URL_CHAT", "http://127.0.0.1:1234/v1/chat/completions"),
        help="Endpoint /v1/chat/completions do LM Studio.",
    )

    parser.add_argument(
        "--url-completions",
        default=os.getenv("URL_COMPLETIONS", "http://127.0.0.1:1234/v1/completions"),
        help="Endpoint /v1/completions do LM Studio.",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("TIMEOUT_HTTP", "120.0")),
        help="Timeout HTTP em segundos.",
    )

    parser.add_argument(
        "--saida",
        default="tests/resultado_teste_api_batching.json",
        help="Arquivo JSON de saída.",
    )

    return parser.parse_args()


async def testar_chat_messages_multiplos_users(
    client: httpx.AsyncClient,
    model: str,
    url_chat: str,
) -> dict[str, Any]:
    print("\n====================================================")
    print("TESTE 1: /v1/chat/completions com várias mensagens user")
    print("Objetivo: verificar se a API trata como lote ou como histórico de conversa.")
    print("====================================================")

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Responda apenas: A"},
            {"role": "user", "content": "Responda apenas: B"},
            {"role": "user", "content": "Responda apenas: C"},
        ],
        "temperature": 0.0,
        "max_tokens": 20,
    }

    inicio = time.perf_counter()

    try:
        response = await client.post(url_chat, json=payload)
        tempo = time.perf_counter() - inicio

        print(f"HTTP status: {response.status_code}")
        print(f"Tempo: {tempo:.4f}s")

        if response.status_code >= 400:
            print("Resposta de erro:")
            print(response.text)
            return {
                "teste": "chat_multiplos_users",
                "suporta_lote_independente": False,
                "observacao": "Endpoint retornou erro HTTP.",
                "status_code": response.status_code,
                "tempo": tempo,
            }

        dados = response.json()
        choices = dados.get("choices", [])
        content = ""

        if choices:
            content = choices[0].get("message", {}).get("content", "")

        print(f"Número de choices retornadas: {len(choices)}")
        print(f"Conteúdo retornado: {content!r}")

        suporta_lote = len(choices) > 1

        if suporta_lote:
            observacao = "Endpoint retornou múltiplas choices; possível suporte a lote."
        else:
            observacao = (
                "Endpoint retornou uma única resposta. As várias mensagens user "
                "foram tratadas como histórico/contexto de uma conversa, não como "
                "prompts independentes em lote."
            )

        print(f"Conclusão: {observacao}")

        return {
            "teste": "chat_multiplos_users",
            "suporta_lote_independente": suporta_lote,
            "observacao": observacao,
            "status_code": response.status_code,
            "tempo": tempo,
            "num_choices": len(choices),
            "content": content,
        }

    except Exception as e:
        print(f"Erro no teste: {e}")
        return {
            "teste": "chat_multiplos_users",
            "suporta_lote_independente": False,
            "observacao": f"Erro de execução: {e}",
            "status_code": None,
            "tempo": None,
        }


async def testar_completions_prompt_array(
    client: httpx.AsyncClient,
    model: str,
    url_completions: str,
) -> dict[str, Any]:
    print("\n====================================================")
    print("TESTE 2: /v1/completions com prompt como array")
    print("Objetivo: verificar se o endpoint legado aceita múltiplos prompts.")
    print("====================================================")

    payload = {
        "model": model,
        "prompt": [
            "Responda apenas: A",
            "Responda apenas: B",
            "Responda apenas: C",
        ],
        "temperature": 0.0,
        "max_tokens": 20,
    }

    inicio = time.perf_counter()

    try:
        response = await client.post(url_completions, json=payload)
        tempo = time.perf_counter() - inicio

        print(f"HTTP status: {response.status_code}")
        print(f"Tempo: {tempo:.4f}s")

        if response.status_code >= 400:
            print("Resposta de erro:")
            print(response.text)
            return {
                "teste": "completions_prompt_array",
                "suporta_lote_independente": False,
                "observacao": (
                    "Endpoint /v1/completions não aceitou prompt como array "
                    "ou não está disponível."
                ),
                "status_code": response.status_code,
                "tempo": tempo,
            }

        dados = response.json()
        choices = dados.get("choices", [])

        print(f"Número de choices retornadas: {len(choices)}")

        for idx, choice in enumerate(choices):
            texto = choice.get("text", "")
            print(f"Choice {idx}: {texto!r}")

        suporta_lote = len(choices) > 1

        if suporta_lote:
            observacao = (
                "Endpoint /v1/completions retornou múltiplas choices para prompt array. "
                "Isso sugere suporte a múltiplos prompts nesse endpoint específico."
            )
        else:
            observacao = (
                "Endpoint /v1/completions não retornou múltiplas respostas independentes."
            )

        print(f"Conclusão: {observacao}")

        return {
            "teste": "completions_prompt_array",
            "suporta_lote_independente": suporta_lote,
            "observacao": observacao,
            "status_code": response.status_code,
            "tempo": tempo,
            "num_choices": len(choices),
        }

    except Exception as e:
        print(f"Erro no teste: {e}")
        return {
            "teste": "completions_prompt_array",
            "suporta_lote_independente": False,
            "observacao": f"Erro de execução: {e}",
            "status_code": None,
            "tempo": None,
        }


async def testar_varias_chamadas_http_concorrentes(
    client: httpx.AsyncClient,
    model: str,
    url_chat: str,
) -> dict[str, Any]:
    print("\n====================================================")
    print("TESTE 3: várias chamadas HTTP concorrentes")
    print("Objetivo: confirmar o modo usado no trabalho.")
    print("====================================================")

    async def chamada(i: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": f"Responda apenas: {i}"}
            ],
            "temperature": 0.0,
            "max_tokens": 20,
        }

        inicio = time.perf_counter()
        response = await client.post(url_chat, json=payload)
        tempo = time.perf_counter() - inicio

        if response.status_code >= 400:
            return {
                "id": i,
                "status": response.status_code,
                "tempo": tempo,
                "content": "",
                "erro": response.text,
            }

        dados = response.json()
        content = dados.get("choices", [{}])[0].get("message", {}).get("content", "")

        return {
            "id": i,
            "status": response.status_code,
            "tempo": tempo,
            "content": content,
            "erro": "",
        }

    inicio_total = time.perf_counter()
    resultados = await asyncio.gather(*(chamada(i) for i in range(1, 4)))
    tempo_total = time.perf_counter() - inicio_total

    for r in resultados:
        print(
            f"Requisição {r['id']}: HTTP {r['status']}, "
            f"tempo={r['tempo']:.4f}s, resposta={r['content']!r}"
        )

    print(f"Tempo total das 3 chamadas concorrentes: {tempo_total:.4f}s")

    return {
        "teste": "varias_chamadas_http_concorrentes",
        "observacao": (
            "Modo utilizado no trabalho: múltiplas chamadas HTTP independentes "
            "disparadas de forma assíncrona."
        ),
        "tempo_total": tempo_total,
        "resultados": resultados,
    }


async def main_async(args: argparse.Namespace):
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        resultados = []

        resultados.append(
            await testar_chat_messages_multiplos_users(
                client=client,
                model=args.model,
                url_chat=args.url_chat,
            )
        )

        resultados.append(
            await testar_completions_prompt_array(
                client=client,
                model=args.model,
                url_completions=args.url_completions,
            )
        )

        resultados.append(
            await testar_varias_chamadas_http_concorrentes(
                client=client,
                model=args.model,
                url_chat=args.url_chat,
            )
        )

    print("\n====================================================")
    print("RESUMO FINAL")
    print("====================================================")
    print(json.dumps(resultados, indent=2, ensure_ascii=False))

    caminho_saida = Path(args.saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)

    with caminho_saida.open("w", encoding="utf-8") as arquivo:
        json.dump(resultados, arquivo, indent=2, ensure_ascii=False)

    print(f"\n[OK] Resultado salvo em {caminho_saida}")


def main():
    args = parse_args()

    print("====================================================")
    print("TESTE DIAGNÓSTICO DE BATCHING NA API LOCAL")
    print("====================================================")
    print(f"Modelo:          {args.model}")
    print(f"URL chat:        {args.url_chat}")
    print(f"URL completions: {args.url_completions}")
    print(f"Timeout:         {args.timeout}s")
    print(f"Saída:           {args.saida}")
    print("====================================================")

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()