from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np


ORDEM_CONFIGURACOES = [
    "direto",
    "pass_through",
    "semantic_b2",
    "semantic_b4",
    "semantic_b8",
]


COLUNAS_NUMERICAS_BASE = [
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


COLUNAS_NUMERICAS_SEMANTICAS = [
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
]


COLUNAS_REQUISICOES_SEMANTICAS = [
    "semantic_batch",
    "semantic_resposta_encontrada",
    "semantic_resposta_vazia",
    "semantic_json_valido",
    "semantic_batch_id",
    "semantic_batch_size",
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


def encontrar_pasta_mais_recente() -> Path:
    pastas = sorted(Path(".").glob("resultados_bateria_semantica_v4_*"))

    if not pastas:
        raise FileNotFoundError("Nenhuma pasta resultados_bateria_semantica_v4_* encontrada.")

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


def carregar_requisicoes_com_alerta(pasta: Path) -> pd.DataFrame:
    arquivos = sorted(pasta.glob("*_requisicoes.csv"))
    dfs = []

    for arquivo in arquivos:
        try:
            df = pd.read_csv(arquivo)
        except Exception as e:
            print(f"[AVISO] Não foi possível ler {arquivo}: {e}")
            continue

        df["arquivo_origem"] = arquivo.name

        for coluna in COLUNAS_REQUISICOES_SEMANTICAS:
            if coluna not in df.columns:
                df[coluna] = np.nan

        if "status" not in df.columns:
            df["status"] = ""

        filtro = (
            (df["status"].astype(str) != "ok")
            | (df["semantic_json_valido"].astype(str).str.lower().isin(["false", "0"]))
            | (df["semantic_resposta_encontrada"].astype(str).str.lower().isin(["false", "0"]))
            | (df["semantic_resposta_vazia"].astype(str).str.lower().isin(["true", "1"]))
            | (pd.to_numeric(df["semantic_qtd_ids_faltantes"], errors="coerce").fillna(0) > 0)
            | (pd.to_numeric(df["semantic_qtd_ids_extras"], errors="coerce").fillna(0) > 0)
        )

        alertas = df[filtro].copy()

        if not alertas.empty:
            dfs.append(alertas)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


def serie_num(df: pd.DataFrame, coluna: str, padrao: float = np.nan) -> pd.Series:
    if coluna in df.columns:
        return pd.to_numeric(df[coluna], errors="coerce")

    return pd.Series(padrao, index=df.index)


def extrair_rep(cenario: str):
    match = re.search(r"_rep(\d+)", str(cenario))
    return int(match.group(1)) if match else np.nan


def extrair_c_total(cenario: str):
    match = re.search(r"_c(\d+)", str(cenario))
    return int(match.group(1)) if match else np.nan


def extrair_semantic_batch_param(cenario: str):
    match = re.search(r"_semantic_b(\d+)_", str(cenario))
    return int(match.group(1)) if match else np.nan


def extrair_tipo_execucao(cenario: str) -> str:
    cenario = str(cenario).lower()

    if "warmup" in cenario:
        return "warmup"

    if "robustez" in cenario:
        return "robustez"

    if "semantica_v4" in cenario:
        return "desempenho"

    return "outro"


def definir_configuracao(row: pd.Series) -> str:
    target = str(row.get("target", ""))
    estrategia = str(row.get("estrategia", ""))
    batch_param = row.get("semantic_batch_param")

    if target == "direto":
        return "direto"

    if estrategia == "pass_through":
        return "pass_through"

    if estrategia == "semantic_batch":
        if pd.notna(batch_param):
            return f"semantic_b{int(batch_param)}"
        return "semantic_batch"

    return estrategia


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    colunas_texto = [
        "target",
        "cenario",
        "perfil",
        "modo_carga",
        "estrategia",
        "arquivo_origem",
        "gpu_device_path",
    ]

    for coluna in colunas_texto:
        if coluna in df.columns:
            df[coluna] = df[coluna].astype(str)

    for coluna in COLUNAS_NUMERICAS_BASE + COLUNAS_NUMERICAS_SEMANTICAS:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    df["eh_warmup"] = df["cenario"].str.contains("warmup", case=False, na=False)
    df["eh_semantica_v4"] = df["cenario"].str.contains("semantica_v4", case=False, na=False)

    df["rep"] = df["cenario"].apply(extrair_rep)
    df["total_logico_configurado"] = df["cenario"].apply(extrair_c_total)
    df["semantic_batch_param"] = df["cenario"].apply(extrair_semantic_batch_param)
    df["tipo_execucao"] = df["cenario"].apply(extrair_tipo_execucao)
    df["configuracao"] = df.apply(definir_configuracao, axis=1)

    df["configuracao_ordem"] = df["configuracao"].apply(
        lambda x: ORDEM_CONFIGURACOES.index(x) if x in ORDEM_CONFIGURACOES else 999
    )

    df["uso_alto_gpu"] = serie_num(df, "gpu_busy_percent_max") >= 98
    df["pressao_alta_vram"] = serie_num(df, "vram_used_percent_max") >= 90
    df["pressao_alta_ram"] = serie_num(df, "ram_used_percent_max") >= 90
    df["execucao_com_falhas"] = serie_num(df, "erros", 0).fillna(0) > 0

    df["falha_semantica"] = (
        (serie_num(df, "semantic_json_valido_batches_rate", 1).fillna(1) < 1)
        | (serie_num(df, "semantic_respostas_encontradas_rate", 1).fillna(1) < 1)
        | (serie_num(df, "semantic_ids_faltantes_total", 0).fillna(0) > 0)
        | (serie_num(df, "semantic_ids_extras_total", 0).fillna(0) > 0)
        | (serie_num(df, "semantic_erros_parsing_batches", 0).fillna(0) > 0)
    )

    df["possivel_saturacao_critica_hardware"] = (
        df["pressao_alta_vram"] | df["pressao_alta_ram"]
    )

    return df


def filtrar_execucoes_validas(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df["eh_semantica_v4"]
        & ~df["eh_warmup"]
        & df["modo_carga"].isin(["burst", "open_loop"])
    ].copy()


def consolidar(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    grupos = [
        "tipo_execucao",
        "modo_carga",
        "perfil",
        "total_logico_configurado",
        "target",
        "estrategia",
        "semantic_batch_param",
        "configuracao",
    ]

    metricas = [
        c for c in (COLUNAS_NUMERICAS_BASE + COLUNAS_NUMERICAS_SEMANTICAS)
        if c in df.columns
    ]

    aggs = {
        "execucoes": ("arquivo_origem", "count"),
    }

    for metrica in metricas:
        aggs[f"{metrica}_media_execucoes"] = (metrica, "mean")
        aggs[f"{metrica}_desvio_execucoes"] = (metrica, "std")
        aggs[f"{metrica}_min_execucoes"] = (metrica, "min")
        aggs[f"{metrica}_max_execucoes"] = (metrica, "max")

    consolidado = (
        df
        .groupby(grupos, dropna=False)
        .agg(**aggs)
        .reset_index()
    )

    consolidado["configuracao_ordem"] = consolidado["configuracao"].apply(
        lambda x: ORDEM_CONFIGURACOES.index(x) if x in ORDEM_CONFIGURACOES else 999
    )

    consolidado = consolidado.sort_values(
        [
            "tipo_execucao",
            "modo_carga",
            "perfil",
            "total_logico_configurado",
            "configuracao_ordem",
        ]
    ).reset_index(drop=True)

    return consolidado


def criar_comparacao(consolidado: pd.DataFrame, baseline_config: str) -> pd.DataFrame:
    if consolidado.empty:
        return consolidado

    chaves = [
        "tipo_execucao",
        "modo_carga",
        "perfil",
        "total_logico_configurado",
    ]

    baseline = consolidado[consolidado["configuracao"] == baseline_config].copy()

    if baseline.empty:
        return pd.DataFrame()

    cols_baseline = chaves + [
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "taxa_sucesso_media_execucoes",
    ]

    cols_baseline = [c for c in cols_baseline if c in baseline.columns]

    baseline = baseline[cols_baseline].rename(
        columns={
            "latencia_media_media_execucoes": f"{baseline_config}_latencia_media",
            "latencia_p95_media_execucoes": f"{baseline_config}_latencia_p95",
            "throughput_sucesso_media_execucoes": f"{baseline_config}_throughput_sucesso",
            "taxa_sucesso_media_execucoes": f"{baseline_config}_taxa_sucesso",
        }
    )

    comparacao = consolidado.merge(baseline, on=chaves, how="left")

    comparacao[f"delta_latencia_media_vs_{baseline_config}"] = (
        comparacao["latencia_media_media_execucoes"]
        - comparacao[f"{baseline_config}_latencia_media"]
    )

    comparacao[f"delta_latencia_p95_vs_{baseline_config}"] = (
        comparacao["latencia_p95_media_execucoes"]
        - comparacao[f"{baseline_config}_latencia_p95"]
    )

    comparacao[f"delta_throughput_vs_{baseline_config}"] = (
        comparacao["throughput_sucesso_media_execucoes"]
        - comparacao[f"{baseline_config}_throughput_sucesso"]
    )

    comparacao[f"delta_taxa_sucesso_vs_{baseline_config}"] = (
        comparacao["taxa_sucesso_media_execucoes"]
        - comparacao[f"{baseline_config}_taxa_sucesso"]
    )

    colunas = chaves + [
        "target",
        "estrategia",
        "semantic_batch_param",
        "configuracao",
        "execucoes",
        "total_requisicoes_media_execucoes",
        "sucessos_media_execucoes",
        "erros_media_execucoes",
        "taxa_sucesso_media_execucoes",
        f"{baseline_config}_taxa_sucesso",
        f"delta_taxa_sucesso_vs_{baseline_config}",
        "latencia_media_media_execucoes",
        f"{baseline_config}_latencia_media",
        f"delta_latencia_media_vs_{baseline_config}",
        "latencia_p95_media_execucoes",
        f"{baseline_config}_latencia_p95",
        f"delta_latencia_p95_vs_{baseline_config}",
        "throughput_sucesso_media_execucoes",
        f"{baseline_config}_throughput_sucesso",
        f"delta_throughput_vs_{baseline_config}",
        "tempo_espera_middleware_media_media_execucoes",
        "tempo_backend_media_media_execucoes",
        "semantic_total_batches_media_execucoes",
        "semantic_batch_size_medio_media_execucoes",
        "semantic_json_valido_batches_rate_media_execucoes",
        "semantic_respostas_encontradas_rate_media_execucoes",
        "semantic_ids_faltantes_total_media_execucoes",
        "semantic_erros_parsing_batches_media_execucoes",
    ]

    colunas = [c for c in colunas if c in comparacao.columns]

    comparacao["configuracao_ordem"] = comparacao["configuracao"].apply(
        lambda x: ORDEM_CONFIGURACOES.index(x) if x in ORDEM_CONFIGURACOES else 999
    )

    return (
        comparacao[colunas + ["configuracao_ordem"]]
        .sort_values(chaves + ["configuracao_ordem"])
        .drop(columns=["configuracao_ordem"])
        .reset_index(drop=True)
    )


def ranking_semantic(consolidado: pd.DataFrame) -> pd.DataFrame:
    df = consolidado[consolidado["estrategia"] == "semantic_batch"].copy()

    if df.empty:
        return df

    grupos = [
        "tipo_execucao",
        "modo_carga",
        "perfil",
        "total_logico_configurado",
    ]

    df["ranking_taxa_sucesso"] = (
        df.groupby(grupos)["taxa_sucesso_media_execucoes"]
        .rank(method="min", ascending=False)
    )

    df["ranking_json_valido"] = (
        df.groupby(grupos)["semantic_json_valido_batches_rate_media_execucoes"]
        .rank(method="min", ascending=False)
    )

    df["ranking_respostas_encontradas"] = (
        df.groupby(grupos)["semantic_respostas_encontradas_rate_media_execucoes"]
        .rank(method="min", ascending=False)
    )

    df["ranking_latencia_media"] = (
        df.groupby(grupos)["latencia_media_media_execucoes"]
        .rank(method="min", ascending=True)
    )

    df["ranking_p95"] = (
        df.groupby(grupos)["latencia_p95_media_execucoes"]
        .rank(method="min", ascending=True)
    )

    df["ranking_throughput"] = (
        df.groupby(grupos)["throughput_sucesso_media_execucoes"]
        .rank(method="min", ascending=False)
    )

    colunas = grupos + [
        "configuracao",
        "semantic_batch_param",
        "execucoes",
        "total_requisicoes_media_execucoes",
        "sucessos_media_execucoes",
        "erros_media_execucoes",
        "taxa_sucesso_media_execucoes",
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "tempo_espera_middleware_media_media_execucoes",
        "tempo_backend_media_media_execucoes",
        "semantic_total_batches_media_execucoes",
        "semantic_batch_size_medio_media_execucoes",
        "semantic_json_valido_batches_rate_media_execucoes",
        "semantic_respostas_encontradas_rate_media_execucoes",
        "semantic_ids_faltantes_total_media_execucoes",
        "semantic_ids_extras_total_media_execucoes",
        "semantic_erros_parsing_batches_media_execucoes",
        "semantic_tempo_formacao_lote_medio_media_execucoes",
        "ranking_taxa_sucesso",
        "ranking_json_valido",
        "ranking_respostas_encontradas",
        "ranking_latencia_media",
        "ranking_p95",
        "ranking_throughput",
    ]

    colunas = [c for c in colunas if c in df.columns]

    return df[colunas].sort_values(
        grupos + [
            "ranking_taxa_sucesso",
            "ranking_json_valido",
            "ranking_respostas_encontradas",
            "ranking_latencia_media",
            "ranking_p95",
            "ranking_throughput",
        ]
    ).reset_index(drop=True)


def gerar_alertas(df: pd.DataFrame) -> pd.DataFrame:
    colunas = [
        "arquivo_origem",
        "target",
        "cenario",
        "tipo_execucao",
        "perfil",
        "modo_carga",
        "estrategia",
        "configuracao",
        "rep",
        "total_logico_configurado",
        "semantic_batch_param",
        "total_requisicoes",
        "sucessos",
        "erros",
        "taxa_sucesso",
        "latencia_media",
        "latencia_p95",
        "throughput_sucesso",
        "semantic_total_batches",
        "semantic_batch_size_medio",
        "semantic_json_valido_batches_rate",
        "semantic_respostas_encontradas_rate",
        "semantic_ids_faltantes_total",
        "semantic_ids_extras_total",
        "semantic_erros_parsing_batches",
        "gpu_busy_percent_max",
        "uso_alto_gpu",
        "vram_used_mib_max",
        "vram_used_percent_max",
        "pressao_alta_vram",
        "ram_used_percent_max",
        "pressao_alta_ram",
        "execucao_com_falhas",
        "falha_semantica",
        "possivel_saturacao_critica_hardware",
    ]

    colunas = [c for c in colunas if c in df.columns]

    filtro = (
        df["uso_alto_gpu"]
        | df["pressao_alta_vram"]
        | df["pressao_alta_ram"]
        | df["execucao_com_falhas"]
        | df["falha_semantica"]
    )

    return df[filtro][colunas].copy()


def selecionar_colunas_resumo(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    colunas = [
        "tipo_execucao",
        "perfil",
        "total_logico_configurado",
        "target",
        "estrategia",
        "configuracao",
        "semantic_batch_param",
        "execucoes",
        "total_requisicoes_media_execucoes",
        "sucessos_media_execucoes",
        "erros_media_execucoes",
        "taxa_sucesso_media_execucoes",
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "tempo_espera_middleware_media_media_execucoes",
        "tempo_backend_media_media_execucoes",
        "batch_size_medio_media_execucoes",
        "total_batches_media_execucoes",
        "semantic_total_batches_media_execucoes",
        "semantic_batch_size_medio_media_execucoes",
        "semantic_json_valido_batches_rate_media_execucoes",
        "semantic_respostas_encontradas_rate_media_execucoes",
        "semantic_ids_faltantes_total_media_execucoes",
        "semantic_ids_extras_total_media_execucoes",
        "semantic_erros_parsing_batches_media_execucoes",
        "semantic_tempo_formacao_lote_medio_media_execucoes",
        "semantic_prompt_agregado_chars_medio_media_execucoes",
        "semantic_resposta_bruta_chars_medio_media_execucoes",
        "semantic_prompt_tokens_total_chamada_medio_media_execucoes",
        "semantic_completion_tokens_total_chamada_medio_media_execucoes",
        "semantic_total_tokens_total_chamada_medio_media_execucoes",
        "gpu_busy_percent_max_media_execucoes",
        "vram_used_percent_max_media_execucoes",
        "ram_used_percent_max_media_execucoes",
    ]

    colunas = [c for c in colunas if c in df.columns]

    return df[colunas].copy()


def salvar_csvs(saida_dir: Path, tabelas: dict[str, pd.DataFrame]):
    caminhos = {}

    for nome, tabela in tabelas.items():
        caminho = saida_dir / f"{nome}.csv"
        tabela.to_csv(caminho, index=False)
        caminhos[nome] = caminho

    return caminhos


def salvar_excel(saida_dir: Path, tabelas: dict[str, pd.DataFrame]) -> Path | None:
    caminho = saida_dir / "analise_bateria_semantica_v4.xlsx"

    try:
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            for nome, tabela in tabelas.items():
                tabela.to_excel(writer, sheet_name=nome[:31], index=False)

        return caminho

    except ModuleNotFoundError:
        print("[AVISO] openpyxl não instalado. Excel não gerado.")
        return None


def gerar_resumo_textual(saida_dir: Path, tabelas: dict[str, pd.DataFrame]) -> Path:
    caminho = saída = saida_dir / "resumo_interpretacao_semantica_v4.txt"

    consolidado_resumo = tabelas.get("resumo_consolidado_v4", pd.DataFrame())
    alertas = tabelas.get("alertas_v4", pd.DataFrame())
    ranking = tabelas.get("ranking_semantic_v4", pd.DataFrame())

    linhas = []
    linhas.append("Resumo automático da bateria semântica V4")
    linhas.append("=" * 60)
    linhas.append("")

    if consolidado_resumo.empty:
        linhas.append("Nenhum dado consolidado encontrado.")
    else:
        linhas.append(f"Total de linhas consolidadas: {len(consolidado_resumo)}")
        linhas.append("")

        for tipo in sorted(consolidado_resumo["tipo_execucao"].dropna().unique()):
            sub = consolidado_resumo[consolidado_resumo["tipo_execucao"] == tipo]
            linhas.append(f"Tipo de execução: {tipo}")
            linhas.append(f"  Configurações avaliadas: {', '.join(sorted(sub['configuracao'].dropna().unique()))}")
            linhas.append(f"  Perfis avaliados: {', '.join(sorted(sub['perfil'].dropna().unique()))}")
            linhas.append("")

    if not ranking.empty:
        linhas.append("Melhores configurações semantic_batch por perfil, considerando ranking de latência média:")
        linhas.append("")

        for _, row in ranking[ranking["ranking_latencia_media"] == 1].iterrows():
            linhas.append(
                f"- {row.get('tipo_execucao')} | perfil={row.get('perfil')} | "
                f"config={row.get('configuracao')} | "
                f"lat_media={row.get('latencia_media_media_execucoes')} | "
                f"p95={row.get('latencia_p95_media_execucoes')} | "
                f"json_rate={row.get('semantic_json_valido_batches_rate_media_execucoes')} | "
                f"resp_rate={row.get('semantic_respostas_encontradas_rate_media_execucoes')}"
            )

        linhas.append("")

    if alertas.empty:
        linhas.append("Alertas: nenhum alerta crítico registrado.")
    else:
        linhas.append(f"Alertas: {len(alertas)} execuções ou linhas com falha, erro semântico ou pressão de hardware.")
        linhas.append("Verificar alertas_v4.csv e detalhes_requisicoes_alertas_v4.csv.")

    linhas.append("")
    linhas.append("Observação:")
    linhas.append(
        "A V4 deve ser interpretada como avaliação de batching semântico no nível da aplicação. "
        "Cada requisição lógica continua sendo medida individualmente, mas várias requisições "
        "podem ser agregadas em uma única chamada física ao backend."
    )

    caminho.write_text("\n".join(linhas), encoding="utf-8")
    return caminho


def main():
    parser = argparse.ArgumentParser(
        description="Análise consolidada da bateria semântica V4."
    )

    parser.add_argument(
        "--pasta",
        default=None,
        help="Pasta resultados_bateria_semantica_v4_*. Se omitido, usa a mais recente.",
    )

    parser.add_argument(
        "--sem-requisicoes",
        action="store_true",
        help="Não carregar arquivos *_requisicoes.csv para extrair alertas detalhados.",
    )

    args = parser.parse_args()

    if args.pasta:
        pasta = Path(args.pasta)
    else:
        pasta = encontrar_pasta_mais_recente()

    if not pasta.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

    print("====================================================")
    print("ANÁLISE BATERIA SEMÂNTICA V4")
    print("====================================================")
    print(f"Pasta de entrada: {pasta}")

    saida_dir = pasta / "analise_semantica_v4"
    saida_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Carregando resumos...")
    df_raw = carregar_resumos(pasta)
    df_norm = normalizar(df_raw)
    df_validas = filtrar_execucoes_validas(df_norm)

    print(f"[INFO] Resumos carregados: {len(df_raw)}")
    print(f"[INFO] Execuções válidas V4: {len(df_validas)}")

    consolidado = consolidar(df_validas)
    resumo_consolidado = selecionar_colunas_resumo(consolidado)

    desempenho = resumo_consolidado[
        resumo_consolidado["tipo_execucao"] == "desempenho"
    ].copy() if not resumo_consolidado.empty else pd.DataFrame()

    robustez = resumo_consolidado[
        resumo_consolidado["tipo_execucao"] == "robustez"
    ].copy() if not resumo_consolidado.empty else pd.DataFrame()

    comparacao_direto = criar_comparacao(consolidado, "direto")
    comparacao_pass = criar_comparacao(consolidado, "pass_through")
    ranking = ranking_semantic(consolidado)
    alertas = gerar_alertas(df_validas)

    detalhes_requisicoes_alertas = pd.DataFrame()

    if not args.sem_requisicoes:
        print("[INFO] Carregando alertas por requisição...")
        detalhes_requisicoes_alertas = carregar_requisicoes_com_alerta(pasta)
        print(f"[INFO] Linhas de alerta por requisição: {len(detalhes_requisicoes_alertas)}")

    tabelas = {
        "resumo_por_execucao_v4": df_validas,
        "consolidado_v4": consolidado,
        "resumo_consolidado_v4": resumo_consolidado,
        "desempenho_v4": desempenho,
        "robustez_v4": robustez,
        "comparacao_com_direto_v4": comparacao_direto,
        "comparacao_com_pass_through_v4": comparacao_pass,
        "ranking_semantic_v4": ranking,
        "alertas_v4": alertas,
    }

    if not detalhes_requisicoes_alertas.empty:
        tabelas["detalhes_requisicoes_alertas_v4"] = detalhes_requisicoes_alertas

    print("[INFO] Salvando CSVs...")
    caminhos = salvar_csvs(saida_dir, tabelas)

    print("[INFO] Salvando Excel...")
    excel = salvar_excel(saida_dir, tabelas)

    resumo_txt = gerar_resumo_textual(saida_dir, tabelas)

    print("")
    print("====================================================")
    print("ANÁLISE CONCLUÍDA")
    print("====================================================")
    print(f"Saída: {saida_dir}")
    print("Arquivos principais:")

    for nome, caminho in caminhos.items():
        print(f"- {nome}: {caminho}")

    if excel:
        print(f"- Excel: {excel}")

    print(f"- Resumo textual: {resumo_txt}")
    print("====================================================")


if __name__ == "__main__":
    main()