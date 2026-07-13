from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np


COLUNAS_NUMERICAS_RESUMO = [
    "max_concurrent_predictions",
    "total_requisicoes",
    "sucessos",
    "erros",
    "taxa_sucesso",
    "tempo_total_execucao",
    "throughput_total",
    "throughput_sucesso",
    "latencia_media",
    "latencia_min",
    "latencia_max",
    "latencia_p95",
    "tempo_espera_middleware_media",
    "tempo_backend_media",
    "tempo_total_middleware_media",
    "fila_media_chegada",
    "fila_max_chegada",
    "batch_size_medio",
    "batch_size_min",
    "batch_size_max",
    "total_batches",
    "content_vazio",
    "semantic_total_requisicoes_logicas",
    "semantic_total_batches",
    "semantic_batch_size_medio",
    "semantic_batch_size_min",
    "semantic_batch_size_max",
    "semantic_json_valido_batches",
    "semantic_json_valido_batches_rate",
    "semantic_respostas_encontradas",
    "semantic_respostas_encontradas_rate",
    "semantic_respostas_vazias",
    "semantic_ids_faltantes_total",
    "semantic_ids_extras_total",
    "semantic_erros_parsing_batches",
    "semantic_tempo_formacao_lote_medio",
    "semantic_prompt_agregado_chars_medio",
    "semantic_resposta_bruta_chars_medio",
    "semantic_prompt_tokens_total_chamada_medio",
    "semantic_completion_tokens_total_chamada_medio",
    "semantic_total_tokens_total_chamada_medio",
    "semantic_max_tokens_chamada_medio",
    "gpu_busy_percent_media",
    "gpu_busy_percent_max",
    "vram_used_mib_media",
    "vram_used_mib_max",
    "vram_used_percent_media",
    "vram_used_percent_max",
    "ram_used_percent_media",
    "ram_used_percent_max",
    "num_amostras_hardware",
]


COLUNAS_REQUISICOES_INTERESSE = [
    "id",
    "cenario",
    "perfil",
    "prompt_classe",
    "status",
    "erro",
    "finish_reason",
    "tempo_resposta_cliente",
    "tempo_espera_middleware",
    "tempo_backend",
    "batch_id",
    "batch_size",
    "semantic_batch",
    "semantic_batch_id",
    "semantic_batch_size",
    "semantic_id_logico",
    "semantic_json_valido",
    "semantic_parse_error",
    "semantic_resposta_encontrada",
    "semantic_resposta_vazia",
    "semantic_ids_esperados",
    "semantic_ids_recebidos",
    "semantic_ids_faltantes",
    "semantic_ids_extras",
    "semantic_qtd_ids_faltantes",
    "semantic_qtd_ids_extras",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "semantic_prompt_tokens_total_chamada",
    "semantic_completion_tokens_total_chamada",
    "semantic_total_tokens_total_chamada",
    "semantic_max_tokens_chamada",
    "semantic_tempo_formacao_lote",
]


def encontrar_pasta_mais_recente() -> Path:
    pastas = sorted(Path(".").glob("resultados_estresse_semantico_v4_*"))

    if not pastas:
        raise FileNotFoundError(
            "Nenhuma pasta resultados_estresse_semantico_v4_* encontrada."
        )

    return pastas[-1]


def carregar_resumos(pasta: Path) -> pd.DataFrame:
    arquivos = sorted(pasta.glob("*_resumo.csv"))

    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo *_resumo.csv encontrado em {pasta}")

    dfs = []

    for arquivo in arquivos:
        df = pd.read_csv(arquivo)
        df["arquivo_origem"] = arquivo.name
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def carregar_requisicoes(pasta: Path) -> pd.DataFrame:
    arquivos = sorted(pasta.glob("*_requisicoes.csv"))

    dfs = []

    for arquivo in arquivos:
        try:
            df = pd.read_csv(arquivo)
        except Exception as e:
            print(f"[AVISO] Não foi possível ler {arquivo}: {e}")
            continue

        df["arquivo_origem"] = arquivo.name
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


def to_num(df: pd.DataFrame, coluna: str, default=np.nan) -> pd.Series:
    if coluna in df.columns:
        return pd.to_numeric(df[coluna], errors="coerce")

    return pd.Series(default, index=df.index)


def to_bool_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "1": True,
            "sim": True,
            "yes": True,
            "false": False,
            "0": False,
            "nao": False,
            "não": False,
            "no": False,
            "nan": np.nan,
            "none": np.nan,
            "": np.nan,
        })
    )


def extrair_info_cenario(cenario: str) -> dict:
    texto = str(cenario)

    # Exemplo:
    # estresse_semantico_v4_model-gemma-4-e4b_semantic_b24_c24_rep3
    match = re.search(
        r"estresse_semantico_v4_model-(?P<modelo>.+?)_semantic_b(?P<batch>\d+)_c(?P<total>\d+)_rep(?P<rep>\d+)",
        texto,
    )

    if match:
        return {
            "modelo": match.group("modelo"),
            "batch_size_configurado": int(match.group("batch")),
            "total_logico_configurado": int(match.group("total")),
            "rep": int(match.group("rep")),
            "eh_execucao_estresse": True,
        }

    return {
        "modelo": None,
        "batch_size_configurado": np.nan,
        "total_logico_configurado": np.nan,
        "rep": np.nan,
        "eh_execucao_estresse": False,
    }


def normalizar_resumos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for coluna in ["target", "cenario", "perfil", "modo_carga", "estrategia", "arquivo_origem"]:
        if coluna in df.columns:
            df[coluna] = df[coluna].astype(str)

    for coluna in COLUNAS_NUMERICAS_RESUMO:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    infos = df["cenario"].apply(extrair_info_cenario).apply(pd.Series)
    df = pd.concat([df, infos], axis=1)

    df["eh_warmup"] = df["cenario"].str.contains("warmup", case=False, na=False)
    df["execucao_valida_estresse"] = (
        df["eh_execucao_estresse"]
        & ~df["eh_warmup"]
        & (df["estrategia"] == "semantic_batch")
        & (df["perfil"] == "estresse_semantico")
    )

    df["json_ok"] = to_num(df, "semantic_json_valido_batches_rate", 0).fillna(0) == 1
    df["respostas_ok"] = to_num(df, "semantic_respostas_encontradas_rate", 0).fillna(0) == 1
    df["ids_faltantes_ok"] = to_num(df, "semantic_ids_faltantes_total", 0).fillna(0) == 0
    df["ids_extras_ok"] = to_num(df, "semantic_ids_extras_total", 0).fillna(0) == 0
    df["parsing_ok"] = to_num(df, "semantic_erros_parsing_batches", 0).fillna(0) == 0
    df["sem_erros"] = to_num(df, "erros", 0).fillna(0) == 0
    df["taxa_sucesso_ok"] = to_num(df, "taxa_sucesso", 0).fillna(0) == 1

    df["sucesso_estrutural"] = (
        df["taxa_sucesso_ok"]
        & df["sem_erros"]
        & df["json_ok"]
        & df["respostas_ok"]
        & df["ids_faltantes_ok"]
        & df["ids_extras_ok"]
        & df["parsing_ok"]
    )

    df["possivel_pressao_vram"] = to_num(df, "vram_used_percent_max", 0).fillna(0) >= 90
    df["possivel_pressao_ram"] = to_num(df, "ram_used_percent_max", 0).fillna(0) >= 90
    df["gpu_muito_alta"] = to_num(df, "gpu_busy_percent_max", 0).fillna(0) >= 98

    return df


def normalizar_requisicoes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    for coluna in ["cenario", "perfil", "estrategia", "status", "finish_reason", "arquivo_origem"]:
        if coluna in df.columns:
            df[coluna] = df[coluna].astype(str)

    infos = df["cenario"].apply(extrair_info_cenario).apply(pd.Series)
    df = pd.concat([df, infos], axis=1)

    for coluna in [
        "semantic_qtd_ids_faltantes",
        "semantic_qtd_ids_extras",
        "semantic_prompt_tokens_total_chamada",
        "semantic_completion_tokens_total_chamada",
        "semantic_total_tokens_total_chamada",
        "semantic_max_tokens_chamada",
        "tempo_resposta_cliente",
        "tempo_backend",
        "batch_size",
        "semantic_batch_size",
    ]:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    if "semantic_json_valido" in df.columns:
        df["semantic_json_valido_bool"] = to_bool_series(df["semantic_json_valido"])
    else:
        df["semantic_json_valido_bool"] = np.nan

    if "semantic_resposta_encontrada" in df.columns:
        df["semantic_resposta_encontrada_bool"] = to_bool_series(df["semantic_resposta_encontrada"])
    else:
        df["semantic_resposta_encontrada_bool"] = np.nan

    if "semantic_resposta_vazia" in df.columns:
        df["semantic_resposta_vazia_bool"] = to_bool_series(df["semantic_resposta_vazia"])
    else:
        df["semantic_resposta_vazia_bool"] = np.nan

    if "finish_reason" in df.columns:
        df["finish_reason_length"] = df["finish_reason"].astype(str).str.lower() == "length"
    else:
        df["finish_reason_length"] = False

    if "status" in df.columns:
        df["status_ok"] = df["status"].astype(str) == "ok"
    else:
        df["status_ok"] = False

    df["linha_alerta"] = (
        (~df["status_ok"])
        | (df["finish_reason_length"])
        | (df["semantic_json_valido_bool"] == False)
        | (df["semantic_resposta_encontrada_bool"] == False)
        | (df["semantic_resposta_vazia_bool"] == True)
        | (df["semantic_qtd_ids_faltantes"].fillna(0) > 0)
        | (df["semantic_qtd_ids_extras"].fillna(0) > 0)
    )

    return df


def filtrar_execucoes_validas(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["execucao_valida_estresse"]].copy()


def consolidar_por_batch(df: pd.DataFrame) -> pd.DataFrame:
    grupos = [
        "modelo",
        "batch_size_configurado",
        "total_logico_configurado",
    ]

    aggs = {
        "execucoes": ("arquivo_origem", "count"),
        "repeticoes": ("rep", "nunique"),

        "total_requisicoes_media": ("total_requisicoes", "mean"),
        "sucessos_media": ("sucessos", "mean"),
        "erros_media": ("erros", "mean"),
        "taxa_sucesso_media": ("taxa_sucesso", "mean"),
        "taxa_sucesso_min": ("taxa_sucesso", "min"),

        "sucesso_estrutural_execucoes": ("sucesso_estrutural", "sum"),
        "sucesso_estrutural_rate": ("sucesso_estrutural", "mean"),

        "json_valido_rate_media": ("semantic_json_valido_batches_rate", "mean"),
        "json_valido_rate_min": ("semantic_json_valido_batches_rate", "min"),

        "respostas_encontradas_rate_media": ("semantic_respostas_encontradas_rate", "mean"),
        "respostas_encontradas_rate_min": ("semantic_respostas_encontradas_rate", "min"),

        "ids_faltantes_total_media": ("semantic_ids_faltantes_total", "mean"),
        "ids_faltantes_total_max": ("semantic_ids_faltantes_total", "max"),

        "ids_extras_total_media": ("semantic_ids_extras_total", "mean"),
        "ids_extras_total_max": ("semantic_ids_extras_total", "max"),

        "erros_parsing_media": ("semantic_erros_parsing_batches", "mean"),
        "erros_parsing_max": ("semantic_erros_parsing_batches", "max"),

        "latencia_media_media": ("latencia_media", "mean"),
        "latencia_media_min": ("latencia_media", "min"),
        "latencia_media_max": ("latencia_media", "max"),

        "latencia_p95_media": ("latencia_p95", "mean"),
        "latencia_p95_min": ("latencia_p95", "min"),
        "latencia_p95_max": ("latencia_p95", "max"),

        "throughput_sucesso_media": ("throughput_sucesso", "mean"),
        "tempo_backend_media": ("tempo_backend_media", "mean"),
        "tempo_total_execucao_media": ("tempo_total_execucao", "mean"),

        "prompt_tokens_chamada_media": ("semantic_prompt_tokens_total_chamada_medio", "mean"),
        "completion_tokens_chamada_media": ("semantic_completion_tokens_total_chamada_medio", "mean"),
        "total_tokens_chamada_media": ("semantic_total_tokens_total_chamada_medio", "mean"),
        "max_tokens_chamada_media": ("semantic_max_tokens_chamada_medio", "mean"),

        "gpu_max_media": ("gpu_busy_percent_max", "mean"),
        "vram_percent_max_media": ("vram_used_percent_max", "mean"),
        "ram_percent_max_media": ("ram_used_percent_max", "mean"),
    }

    consolidado = (
        df
        .groupby(grupos, dropna=False)
        .agg(**aggs)
        .reset_index()
        .sort_values(["modelo", "batch_size_configurado"])
        .reset_index(drop=True)
    )

    consolidado["todas_repeticoes_com_sucesso_estrutural"] = (
        consolidado["sucesso_estrutural_execucoes"] == consolidado["execucoes"]
    )

    consolidado["criterio_lote_sem_falha"] = consolidado["todas_repeticoes_com_sucesso_estrutural"]

    return consolidado


def calcular_maior_lote_sem_falha(consolidado: pd.DataFrame) -> pd.DataFrame:
    linhas = []

    for modelo, sub in consolidado.groupby("modelo", dropna=False):
        sub_ok = sub[sub["criterio_lote_sem_falha"]].copy()

        if sub_ok.empty:
            maior = None
        else:
            maior = int(sub_ok["batch_size_configurado"].max())

        total_testados = sorted(int(x) for x in sub["batch_size_configurado"].dropna().unique())

        linhas.append({
            "modelo": modelo,
            "maior_lote_sem_falha": maior,
            "lotes_testados": ", ".join(str(x) for x in total_testados),
            "num_lotes_testados": len(total_testados),
            "observacao": (
                f"Modelo suportou todos os lotes até {maior} sem falha estrutural."
                if maior == max(total_testados)
                else (
                    f"Maior lote sem falha estrutural: {maior}."
                    if maior is not None
                    else "Nenhum lote testado teve 100% de sucesso estrutural."
                )
            ),
        })

    return pd.DataFrame(linhas)


def consolidar_alertas_requisicoes(df_req: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df_req.empty:
        return pd.DataFrame(), pd.DataFrame()

    validas = df_req[df_req["eh_execucao_estresse"]].copy()

    alertas = validas[validas["linha_alerta"]].copy()

    if not alertas.empty:
        cols = [c for c in COLUNAS_REQUISICOES_INTERESSE + [
            "modelo",
            "batch_size_configurado",
            "total_logico_configurado",
            "rep",
            "finish_reason_length",
            "linha_alerta",
            "arquivo_origem",
        ] if c in alertas.columns]

        alertas = alertas[cols].copy()

    grupos = [
        "modelo",
        "batch_size_configurado",
        "total_logico_configurado",
        "rep",
    ]

    if validas.empty:
        return alertas, pd.DataFrame()

    resumo_req = (
        validas
        .groupby(grupos, dropna=False)
        .agg(
            requisicoes=("arquivo_origem", "count"),
            status_ok_rate=("status_ok", "mean"),
            linhas_alerta=("linha_alerta", "sum"),
            finish_reason_length_total=("finish_reason_length", "sum"),
            json_valido_rate=("semantic_json_valido_bool", "mean"),
            respostas_encontradas_rate=("semantic_resposta_encontrada_bool", "mean"),
            respostas_vazias_total=("semantic_resposta_vazia_bool", "sum"),
            ids_faltantes_total=("semantic_qtd_ids_faltantes", "max"),
            ids_extras_total=("semantic_qtd_ids_extras", "max"),
            tempo_resposta_cliente_media=("tempo_resposta_cliente", "mean"),
            tempo_backend_media=("tempo_backend", "mean"),
            prompt_tokens_chamada_max=("semantic_prompt_tokens_total_chamada", "max"),
            completion_tokens_chamada_max=("semantic_completion_tokens_total_chamada", "max"),
            total_tokens_chamada_max=("semantic_total_tokens_total_chamada", "max"),
            max_tokens_chamada_max=("semantic_max_tokens_chamada", "max"),
        )
        .reset_index()
        .sort_values(["modelo", "batch_size_configurado", "rep"])
        .reset_index(drop=True)
    )

    return alertas, resumo_req


def gerar_tabela_publicacao(consolidado: pd.DataFrame) -> pd.DataFrame:
    if consolidado.empty:
        return consolidado

    colunas = [
        "modelo",
        "batch_size_configurado",
        "execucoes",
        "total_requisicoes_media",
        "taxa_sucesso_media",
        "sucesso_estrutural_rate",
        "json_valido_rate_media",
        "respostas_encontradas_rate_media",
        "ids_faltantes_total_max",
        "erros_parsing_max",
        "latencia_media_media",
        "latencia_p95_media",
        "throughput_sucesso_media",
        "tempo_backend_media",
        "prompt_tokens_chamada_media",
        "completion_tokens_chamada_media",
        "total_tokens_chamada_media",
        "max_tokens_chamada_media",
        "criterio_lote_sem_falha",
    ]

    colunas = [c for c in colunas if c in consolidado.columns]

    tabela = consolidado[colunas].copy()

    renomear = {
        "modelo": "Modelo",
        "batch_size_configurado": "Tamanho do lote",
        "execucoes": "Execuções",
        "total_requisicoes_media": "Req. lógicas",
        "taxa_sucesso_media": "Taxa de sucesso",
        "sucesso_estrutural_rate": "Sucesso estrutural",
        "json_valido_rate_media": "JSON válido",
        "respostas_encontradas_rate_media": "IDs respondidos",
        "ids_faltantes_total_max": "Máx. IDs faltantes",
        "erros_parsing_max": "Máx. erros parsing",
        "latencia_media_media": "Latência média (s)",
        "latencia_p95_media": "p95 (s)",
        "throughput_sucesso_media": "Throughput (req/s)",
        "tempo_backend_media": "Backend médio (s)",
        "prompt_tokens_chamada_media": "Prompt tokens",
        "completion_tokens_chamada_media": "Completion tokens",
        "total_tokens_chamada_media": "Total tokens",
        "max_tokens_chamada_media": "Max tokens chamada",
        "criterio_lote_sem_falha": "Lote sem falha",
    }

    tabela = tabela.rename(columns=renomear)

    for coluna in tabela.columns:
        if tabela[coluna].dtype.kind in "fc":
            tabela[coluna] = tabela[coluna].round(4)

    return tabela


def gerar_latex_tabela(tabela: pd.DataFrame, caminho: Path):
    if tabela.empty:
        caminho.write_text("% Tabela vazia.\n", encoding="utf-8")
        return

    latex = tabela.to_latex(
        index=False,
        escape=False,
        float_format="%.4f",
        caption="Resultados do estresse de batching semântico por tamanho de lote.",
        label="tab:estresse-batching-semantico",
    )

    caminho.write_text(latex, encoding="utf-8")


def salvar_excel(saida_dir: Path, tabelas: dict[str, pd.DataFrame]) -> Path | None:
    caminho = saida_dir / "analise_estresse_semantico_v4.xlsx"

    try:
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            for nome, tabela in tabelas.items():
                tabela.to_excel(writer, sheet_name=nome[:31], index=False)

        return caminho

    except ModuleNotFoundError:
        print("[AVISO] openpyxl não instalado. Excel não gerado.")
        return None


def gerar_resumo_textual(
    saida_dir: Path,
    consolidado: pd.DataFrame,
    maior_lote: pd.DataFrame,
    alertas: pd.DataFrame,
):
    caminho = saida_dir / "resumo_interpretacao_estresse_semantico_v4.txt"

    linhas = []
    linhas.append("Resumo automático — Estresse semântico V4.1")
    linhas.append("=" * 70)
    linhas.append("")

    if consolidado.empty:
        linhas.append("Nenhuma execução válida encontrada.")
    else:
        for modelo, sub in consolidado.groupby("modelo", dropna=False):
            linhas.append(f"Modelo: {modelo}")
            linhas.append("-" * 70)

            for _, row in sub.sort_values("batch_size_configurado").iterrows():
                lote = int(row["batch_size_configurado"])
                sucesso = row.get("taxa_sucesso_media")
                estrutural = row.get("sucesso_estrutural_rate")
                json_rate = row.get("json_valido_rate_media")
                ids_rate = row.get("respostas_encontradas_rate_media")
                lat = row.get("latencia_media_media")
                p95 = row.get("latencia_p95_media")
                ok = row.get("criterio_lote_sem_falha")

                linhas.append(
                    f"Batch {lote}: "
                    f"taxa_sucesso={sucesso:.4f}, "
                    f"sucesso_estrutural={estrutural:.4f}, "
                    f"json={json_rate:.4f}, "
                    f"ids={ids_rate:.4f}, "
                    f"lat_media={lat:.4f}s, "
                    f"p95={p95:.4f}s, "
                    f"sem_falha={bool(ok)}"
                )

            linhas.append("")

    if not maior_lote.empty:
        linhas.append("Maior lote sem falha estrutural")
        linhas.append("-" * 70)

        for _, row in maior_lote.iterrows():
            linhas.append(
                f"{row['modelo']}: {row['maior_lote_sem_falha']} "
                f"(testados: {row['lotes_testados']})"
            )
            linhas.append(f"Observação: {row['observacao']}")

        linhas.append("")

    if alertas.empty:
        linhas.append("Alertas: nenhum alerta por requisição encontrado.")
    else:
        linhas.append(f"Alertas: {len(alertas)} linhas de requisição com alerta.")
        linhas.append("Ver detalhes_requisicoes_alertas_estresse_v4.csv.")

    linhas.append("")
    linhas.append("Interpretação geral:")
    linhas.append(
        "Este experimento avalia o limite operacional do batching semântico, "
        "variando o número de requisições lógicas agrupadas em uma única chamada "
        "física ao servidor local de LLM. O critério de lote sem falha exige 100% "
        "de sucesso, JSON válido, respostas encontradas para todos os IDs, ausência "
        "de IDs faltantes/extras e ausência de erros de parsing em todas as repetições."
    )

    caminho.write_text("\n".join(linhas), encoding="utf-8")
    return caminho


def main():
    parser = argparse.ArgumentParser(
        description="Análise específica da bateria de estresse semântico V4.1."
    )

    parser.add_argument(
        "--pasta",
        default=None,
        help="Pasta resultados_estresse_semantico_v4_*. Se omitido, usa a mais recente.",
    )

    parser.add_argument(
        "--sem-requisicoes",
        action="store_true",
        help="Não carregar arquivos *_requisicoes.csv.",
    )

    args = parser.parse_args()

    pasta = Path(args.pasta) if args.pasta else encontrar_pasta_mais_recente()

    if not pasta.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

    print("====================================================")
    print("ANÁLISE ESTRESSE SEMÂNTICO V4.1")
    print("====================================================")
    print(f"Pasta de entrada: {pasta}")

    saida_dir = pasta / "analise_estresse_semantico_v4"
    saida_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Carregando resumos...")
    df_raw = carregar_resumos(pasta)
    df_norm = normalizar_resumos(df_raw)
    df_validas = filtrar_execucoes_validas(df_norm)

    print(f"[INFO] Resumos carregados: {len(df_raw)}")
    print(f"[INFO] Execuções válidas de estresse: {len(df_validas)}")

    consolidado = consolidar_por_batch(df_validas)
    maior_lote = calcular_maior_lote_sem_falha(consolidado)
    tabela_publicacao = gerar_tabela_publicacao(consolidado)

    alertas_requisicoes = pd.DataFrame()
    resumo_requisicoes = pd.DataFrame()

    if not args.sem_requisicoes:
        print("[INFO] Carregando requisições...")
        df_req_raw = carregar_requisicoes(pasta)
        df_req_norm = normalizar_requisicoes(df_req_raw)
        alertas_requisicoes, resumo_requisicoes = consolidar_alertas_requisicoes(df_req_norm)

        print(f"[INFO] Requisições carregadas: {len(df_req_norm)}")
        print(f"[INFO] Alertas por requisição: {len(alertas_requisicoes)}")

    tabelas = {
        "resumo_por_execucao_estresse_v4": df_validas,
        "consolidado_por_batch_v4": consolidado,
        "maior_lote_sem_falha_v4": maior_lote,
        "tabela_publicacao_v4": tabela_publicacao,
    }

    if not resumo_requisicoes.empty:
        tabelas["resumo_requisicoes_v4"] = resumo_requisicoes

    if not alertas_requisicoes.empty:
        tabelas["detalhes_requisicoes_alertas_v4"] = alertas_requisicoes

    print("[INFO] Salvando CSVs...")

    caminhos_csv = {}

    for nome, tabela in tabelas.items():
        caminho = saida_dir / f"{nome}.csv"
        tabela.to_csv(caminho, index=False)
        caminhos_csv[nome] = caminho

    caminho_latex = saida_dir / "tabela_estresse_semantico_v4.tex"
    gerar_latex_tabela(tabela_publicacao, caminho_latex)

    print("[INFO] Salvando Excel...")
    caminho_excel = salvar_excel(saida_dir, tabelas)

    caminho_txt = gerar_resumo_textual(
        saida_dir=saida_dir,
        consolidado=consolidado,
        maior_lote=maior_lote,
        alertas=alertas_requisicoes,
    )

    print("")
    print("====================================================")
    print("ANÁLISE CONCLUÍDA")
    print("====================================================")
    print(f"Saída: {saida_dir}")
    print("Arquivos principais:")

    for nome, caminho in caminhos_csv.items():
        print(f"- {nome}: {caminho}")

    print(f"- LaTeX: {caminho_latex}")

    if caminho_excel:
        print(f"- Excel: {caminho_excel}")

    print(f"- Resumo textual: {caminho_txt}")

    if not maior_lote.empty:
        print("")
        print("Maior lote sem falha estrutural:")
        print(maior_lote.to_string(index=False))

    print("====================================================")


if __name__ == "__main__":
    main()