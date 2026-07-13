from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np


ORDEM_ESTRATEGIAS = [
    "direto",
    "pass_through",
    "semaforo",
    "fifo",
    "batch_estatico",
    "batch_dinamico",
]


def encontrar_pasta_mais_recente() -> Path:
    pastas = sorted(Path(".").glob("resultados_bateria_final_limpa_v3_*"))

    if not pastas:
        raise FileNotFoundError("Nenhuma pasta resultados_bateria_final_limpa_v3_* encontrada.")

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


def serie_num(df: pd.DataFrame, coluna: str, padrao: float = np.nan) -> pd.Series:
    if coluna in df.columns:
        return pd.to_numeric(df[coluna], errors="coerce")

    return pd.Series(padrao, index=df.index)


def extrair_rep(cenario: str):
    match = re.search(r"_rep(\d+)", str(cenario))
    return int(match.group(1)) if match else np.nan


def extrair_c_burst(cenario: str):
    match = re.search(r"_c(\d+)", str(cenario))
    return int(match.group(1)) if match else np.nan


def extrair_open_loop_rate(cenario: str):
    match = re.search(r"_rate([0-9]+(?:\.[0-9]+)?)_d", str(cenario))
    return float(match.group(1)) if match else np.nan


def extrair_open_loop_duration(cenario: str):
    match = re.search(r"_rate[0-9]+(?:\.[0-9]+)?_d(\d+)", str(cenario))
    return int(match.group(1)) if match else np.nan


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

    colunas_numericas = [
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

    for coluna in colunas_numericas:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    df["eh_warmup"] = df["cenario"].str.contains("warmup", case=False, na=False)
    df["eh_final_limpa_v3"] = df["cenario"].str.contains("final_limpa_v3", case=False, na=False)

    df["rep"] = df["cenario"].apply(extrair_rep)
    df["burst_c"] = df["cenario"].apply(extrair_c_burst)
    df["open_loop_rate"] = df["cenario"].apply(extrair_open_loop_rate)
    df["open_loop_duration"] = df["cenario"].apply(extrair_open_loop_duration)

    df["open_loop_total_teorico"] = df["open_loop_rate"] * df["open_loop_duration"]

    df["uso_alto_gpu"] = serie_num(df, "gpu_busy_percent_max") >= 98
    df["pressao_alta_vram"] = serie_num(df, "vram_used_percent_max") >= 90
    df["pressao_alta_ram"] = serie_num(df, "ram_used_percent_max") >= 90
    df["execucao_com_falhas"] = serie_num(df, "erros", 0).fillna(0) > 0

    df["possivel_saturacao_critica_hardware"] = (
        df["pressao_alta_vram"] | df["pressao_alta_ram"]
    )

    df["estrategia_ordem"] = df["estrategia"].apply(
        lambda x: ORDEM_ESTRATEGIAS.index(x) if x in ORDEM_ESTRATEGIAS else 999
    )

    return df


def filtrar_execucoes_validas(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df["eh_final_limpa_v3"]
        & ~df["eh_warmup"]
        & df["modo_carga"].isin(["burst", "open_loop"])
    ].copy()


def consolidar(df: pd.DataFrame, modo: str) -> pd.DataFrame:
    df_modo = df[df["modo_carga"] == modo].copy()

    if df_modo.empty:
        return df_modo

    if modo == "burst":
        grupos = [
            "modo_carga",
            "perfil",
            "burst_c",
            "target",
            "estrategia",
        ]
    else:
        grupos = [
            "modo_carga",
            "perfil",
            "open_loop_rate",
            "open_loop_duration",
            "open_loop_total_teorico",
            "target",
            "estrategia",
        ]

    metricas = [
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
        "max_concurrent_predictions",
    ]

    metricas = [m for m in metricas if m in df_modo.columns]

    aggs = {
        "execucoes": ("arquivo_origem", "count"),
    }

    for metrica in metricas:
        aggs[f"{metrica}_media_execucoes"] = (metrica, "mean")
        aggs[f"{metrica}_desvio_execucoes"] = (metrica, "std")
        aggs[f"{metrica}_min_execucoes"] = (metrica, "min")
        aggs[f"{metrica}_max_execucoes"] = (metrica, "max")

    consolidado = (
        df_modo
        .groupby(grupos, dropna=False)
        .agg(**aggs)
        .reset_index()
    )

    consolidado["estrategia_ordem"] = consolidado["estrategia"].apply(
        lambda x: ORDEM_ESTRATEGIAS.index(x) if x in ORDEM_ESTRATEGIAS else 999
    )

    sort_cols = ["modo_carga", "perfil"]

    if modo == "burst":
        sort_cols += ["burst_c"]
    else:
        sort_cols += ["open_loop_rate", "open_loop_duration"]

    sort_cols += ["target", "estrategia_ordem"]

    consolidado = consolidado.sort_values(sort_cols).reset_index(drop=True)

    return consolidado


def ranking_middleware(consolidado: pd.DataFrame, modo: str) -> pd.DataFrame:
    df = consolidado[consolidado["target"] == "middleware"].copy()

    if df.empty:
        return df

    if modo == "burst":
        grupos = ["perfil", "burst_c"]
    else:
        grupos = ["perfil", "open_loop_rate", "open_loop_duration"]

    df["ranking_taxa_sucesso"] = (
        df.groupby(grupos)["taxa_sucesso_media_execucoes"]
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

    colunas = [
        "modo_carga",
        "perfil",
        "burst_c",
        "open_loop_rate",
        "open_loop_duration",
        "open_loop_total_teorico",
        "estrategia",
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
        "fila_media_chegada_media_execucoes",
        "fila_max_chegada_media_execucoes",
        "batch_size_medio_media_execucoes",
        "gpu_busy_percent_max_media_execucoes",
        "vram_used_percent_max_media_execucoes",
        "ranking_taxa_sucesso",
        "ranking_latencia_media",
        "ranking_p95",
        "ranking_throughput",
    ]

    colunas = [c for c in colunas if c in df.columns]

    sort_cols = grupos + [
        "ranking_taxa_sucesso",
        "ranking_latencia_media",
        "ranking_p95",
        "ranking_throughput",
    ]

    return df[colunas].sort_values(sort_cols).reset_index(drop=True)


def comparar_com_direto(consolidado: pd.DataFrame, modo: str) -> pd.DataFrame:
    df = consolidado.copy()

    if df.empty:
        return df

    if modo == "burst":
        chaves = ["modo_carga", "perfil", "burst_c"]
    else:
        chaves = [
            "modo_carga",
            "perfil",
            "open_loop_rate",
            "open_loop_duration",
        ]

    diretos = df[df["target"] == "direto"].copy()

    if diretos.empty:
        return pd.DataFrame()

    cols_direto = chaves + [
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "taxa_sucesso_media_execucoes",
    ]

    cols_direto = [c for c in cols_direto if c in diretos.columns]

    diretos = diretos[cols_direto].rename(
        columns={
            "latencia_media_media_execucoes": "direto_latencia_media",
            "latencia_p95_media_execucoes": "direto_latencia_p95",
            "throughput_sucesso_media_execucoes": "direto_throughput_sucesso",
            "taxa_sucesso_media_execucoes": "direto_taxa_sucesso",
        }
    )

    comparacao = df.merge(diretos, on=chaves, how="left")

    comparacao["delta_latencia_media_vs_direto"] = (
        comparacao["latencia_media_media_execucoes"] - comparacao["direto_latencia_media"]
    )

    comparacao["delta_latencia_p95_vs_direto"] = (
        comparacao["latencia_p95_media_execucoes"] - comparacao["direto_latencia_p95"]
    )

    comparacao["delta_throughput_vs_direto"] = (
        comparacao["throughput_sucesso_media_execucoes"] - comparacao["direto_throughput_sucesso"]
    )

    comparacao["delta_taxa_sucesso_vs_direto"] = (
        comparacao["taxa_sucesso_media_execucoes"] - comparacao["direto_taxa_sucesso"]
    )

    colunas = chaves + [
        "target",
        "estrategia",
        "execucoes",
        "total_requisicoes_media_execucoes",
        "sucessos_media_execucoes",
        "erros_media_execucoes",
        "taxa_sucesso_media_execucoes",
        "direto_taxa_sucesso",
        "delta_taxa_sucesso_vs_direto",
        "latencia_media_media_execucoes",
        "direto_latencia_media",
        "delta_latencia_media_vs_direto",
        "latencia_p95_media_execucoes",
        "direto_latencia_p95",
        "delta_latencia_p95_vs_direto",
        "throughput_sucesso_media_execucoes",
        "direto_throughput_sucesso",
        "delta_throughput_vs_direto",
        "tempo_espera_middleware_media_media_execucoes",
        "tempo_backend_media_media_execucoes",
        "gpu_busy_percent_max_media_execucoes",
        "vram_used_percent_max_media_execucoes",
    ]

    colunas = [c for c in colunas if c in comparacao.columns]

    comparacao["estrategia_ordem"] = comparacao["estrategia"].apply(
        lambda x: ORDEM_ESTRATEGIAS.index(x) if x in ORDEM_ESTRATEGIAS else 999
    )

    return comparacao[colunas + ["estrategia_ordem"]].sort_values(
        chaves + ["target", "estrategia_ordem"]
    ).drop(columns=["estrategia_ordem"]).reset_index(drop=True)


def gerar_alertas(df: pd.DataFrame) -> pd.DataFrame:
    colunas = [
        "arquivo_origem",
        "target",
        "cenario",
        "perfil",
        "modo_carga",
        "estrategia",
        "rep",
        "burst_c",
        "open_loop_rate",
        "open_loop_duration",
        "total_requisicoes",
        "sucessos",
        "erros",
        "taxa_sucesso",
        "latencia_media",
        "latencia_p95",
        "throughput_sucesso",
        "gpu_busy_percent_max",
        "uso_alto_gpu",
        "vram_used_mib_max",
        "vram_used_percent_max",
        "pressao_alta_vram",
        "ram_used_percent_max",
        "pressao_alta_ram",
        "execucao_com_falhas",
        "possivel_saturacao_critica_hardware",
    ]

    colunas = [c for c in colunas if c in df.columns]

    filtro = (
        df["uso_alto_gpu"]
        | df["pressao_alta_vram"]
        | df["pressao_alta_ram"]
        | df["execucao_com_falhas"]
    )

    return df[filtro][colunas].copy()


def salvar_excel(saida_dir: Path, tabelas: dict[str, pd.DataFrame]) -> Path | None:
    caminho = saida_dir / "analise_bateria_final_limpa_v3.xlsx"

    try:
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            for nome, tabela in tabelas.items():
                tabela.to_excel(writer, sheet_name=nome[:31], index=False)

        return caminho

    except ModuleNotFoundError:
        print("[AVISO] openpyxl não instalado. Excel não gerado.")
        return None


def salvar_csvs(saida_dir: Path, tabelas: dict[str, pd.DataFrame]):
    caminhos = {}

    for nome, tabela in tabelas.items():
        caminho = saida_dir / f"{nome}.csv"
        tabela.to_csv(caminho, index=False)
        caminhos[nome] = caminho

    return caminhos


def selecionar_colunas_resumo(df: pd.DataFrame, modo: str) -> pd.DataFrame:
    if df.empty:
        return df

    if modo == "burst":
        colunas = [
            "perfil",
            "burst_c",
            "target",
            "estrategia",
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
            "gpu_busy_percent_max_media_execucoes",
            "vram_used_percent_max_media_execucoes",
        ]
    else:
        colunas = [
            "perfil",
            "open_loop_rate",
            "open_loop_duration",
            "open_loop_total_teorico",
            "target",
            "estrategia",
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
            "gpu_busy_percent_max_media_execucoes",
            "vram_used_percent_max_media_execucoes",
        ]

    colunas = [c for c in colunas if c in df.columns]
    return df[colunas]


def imprimir_visao_rapida(
    df_validas: pd.DataFrame,
    burst: pd.DataFrame,
    open_loop: pd.DataFrame,
    ranking_burst: pd.DataFrame,
    ranking_open_loop: pd.DataFrame,
    alertas: pd.DataFrame,
):
    print("\n================ VISÃO RÁPIDA - BATERIA FINAL LIMPA V3 ================")

    print("\n--- Contagem geral ---")
    print(f"Execuções válidas sem warm-up: {len(df_validas)}")
    print(df_validas.groupby(["modo_carga", "perfil"]).size().to_string())

    print("\n--- Burst consolidado ---")
    if not burst.empty:
        print(selecionar_colunas_resumo(burst, "burst").to_string(index=False))
    else:
        print("[AVISO] Sem dados burst.")

    print("\n--- Open-loop consolidado ---")
    if not open_loop.empty:
        print(selecionar_colunas_resumo(open_loop, "open_loop").to_string(index=False))
    else:
        print("[AVISO] Sem dados open-loop.")

    print("\n--- Ranking burst middleware ---")
    if not ranking_burst.empty:
        print(ranking_burst.to_string(index=False))
    else:
        print("[AVISO] Ranking burst vazio.")

    print("\n--- Ranking open-loop middleware ---")
    if not ranking_open_loop.empty:
        print(ranking_open_loop.to_string(index=False))
    else:
        print("[AVISO] Ranking open-loop vazio.")

    print("\n--- Alertas ---")
    if alertas.empty:
        print("[OK] Nenhum alerta.")
    else:
        print(alertas.to_string(index=False))

        criticos = alertas[
            alertas["possivel_saturacao_critica_hardware"] == True
        ]

        falhas = alertas[
            alertas["execucao_com_falhas"] == True
        ]

        if criticos.empty:
            print("\n[OK] Nenhuma execução apresentou saturação crítica de VRAM/RAM.")
        else:
            print("\n[ATENÇÃO] Há execução com possível saturação crítica de VRAM/RAM.")

        if falhas.empty:
            print("[OK] Nenhuma execução apresentou erros/timeouts.")
        else:
            print("[ATENÇÃO] Há execuções com erros/timeouts.")

    print("========================================================================\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pasta",
        default=None,
        help="Pasta resultados_bateria_final_limpa_v3_*. Se omitida, usa a mais recente.",
    )

    args = parser.parse_args()

    pasta = Path(args.pasta) if args.pasta else encontrar_pasta_mais_recente()

    print(f"[INFO] Usando pasta: {pasta}")

    df = carregar_resumos(pasta)
    df = normalizar(df)
    df_validas = filtrar_execucoes_validas(df)

    burst = consolidar(df_validas, "burst")
    open_loop = consolidar(df_validas, "open_loop")

    ranking_burst = ranking_middleware(burst, "burst")
    ranking_open_loop = ranking_middleware(open_loop, "open_loop")

    comparacao_burst = comparar_com_direto(burst, "burst")
    comparacao_open_loop = comparar_com_direto(open_loop, "open_loop")

    alertas = gerar_alertas(df_validas)

    saida_dir = pasta / "analise_v3"
    saida_dir.mkdir(exist_ok=True)

    tabelas = {
        "resumo_por_execucao_v3": df_validas,
        "resumo_burst_v3": burst,
        "resumo_open_loop_v3": open_loop,
        "ranking_burst_middleware_v3": ranking_burst,
        "ranking_open_loop_middleware_v3": ranking_open_loop,
        "comparacao_burst_com_direto_v3": comparacao_burst,
        "comparacao_open_loop_com_direto_v3": comparacao_open_loop,
        "alertas_v3": alertas,
    }

    caminhos = salvar_csvs(saida_dir, tabelas)
    caminho_excel = salvar_excel(saida_dir, tabelas)

    print("\n[OK] Arquivos CSV gerados:")
    for caminho in caminhos.values():
        print(f"- {caminho}")

    if caminho_excel is not None:
        print(f"- {caminho_excel}")

    imprimir_visao_rapida(
        df_validas=df_validas,
        burst=burst,
        open_loop=open_loop,
        ranking_burst=ranking_burst,
        ranking_open_loop=ranking_open_loop,
        alertas=alertas,
    )


if __name__ == "__main__":
    main()
