from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configurações
# ============================================================

DPI = 200

CONFIG_ORDEM = [
    "direto",
    "pass_through",
    "semantic_b2",
    "semantic_b4",
    "semantic_b8",
]

CONFIG_LABELS = {
    "direto": "Direto",
    "pass_through": "Pass-through",
    "semantic_b2": "Lote sem. 2",
    "semantic_b4": "Lote sem. 4",
    "semantic_b8": "Lote sem. 8",
}

PERFIL_ORDEM = [
    "curto",
    "medio",
    "longo",
    "heterogeneo",
]

PERFIL_LABELS = {
    "curto": "Curto",
    "medio": "Médio",
    "longo": "Longo",
    "heterogeneo": "Heterogêneo",
}

COLUNAS_NUMERICAS = [
    "total_logico_configurado",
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


# ============================================================
# Utilitários
# ============================================================

def encontrar_pasta_mais_recente() -> Path:
    pastas = sorted(
        Path(".").glob("resultados_bateria_semantica_v4_*/analise_semantica_v4"),
        key=lambda p: p.stat().st_mtime,
    )

    pastas_validas = [
        p for p in pastas
        if (p / "resumo_consolidado_v4.csv").exists()
    ]

    if not pastas_validas:
        raise FileNotFoundError(
            "Nenhuma pasta resultados_bateria_semantica_v4_*/analise_semantica_v4 "
            "com resumo_consolidado_v4.csv foi encontrada."
        )

    return pastas_validas[-1]


def preparar_saida(caminho: Path):
    caminho.mkdir(parents=True, exist_ok=True)


def config_ordem(config: str) -> int:
    if config in CONFIG_ORDEM:
        return CONFIG_ORDEM.index(config)
    return 999


def perfil_ordem(perfil: str) -> int:
    if perfil in PERFIL_ORDEM:
        return PERFIL_ORDEM.index(perfil)
    return 999


def config_label(config: str) -> str:
    return CONFIG_LABELS.get(config, config)


def perfil_label(perfil: str) -> str:
    return PERFIL_LABELS.get(perfil, perfil)


def aplicar_grade(ax):
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def salvar_fig(fig, caminho: Path):
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def salvar_latex(tabela: pd.DataFrame, caminho: Path, caption: str, label: str):
    latex = tabela.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        float_format="%.4f",
    )

    caminho.write_text(latex, encoding="utf-8")


def arredondar_tabela(df: pd.DataFrame, casas: int = 4) -> pd.DataFrame:
    df = df.copy()

    for coluna in df.columns:
        if df[coluna].dtype.kind in "fc":
            df[coluna] = df[coluna].round(casas)

    return df


# ============================================================
# Carregamento e normalização
# ============================================================

def carregar_csv(pasta: Path, nome: str) -> pd.DataFrame:
    caminho = pasta / nome

    if not caminho.exists():
        return pd.DataFrame()

    return pd.read_csv(caminho)


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for coluna in [
        "tipo_execucao",
        "perfil",
        "target",
        "estrategia",
        "configuracao",
    ]:
        if coluna in df.columns:
            df[coluna] = df[coluna].astype(str)

    for coluna in COLUNAS_NUMERICAS:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    if "perfil" in df.columns:
        df["perfil_label"] = df["perfil"].apply(perfil_label)
        df["perfil_ordem"] = df["perfil"].apply(perfil_ordem)
    else:
        df["perfil_label"] = ""
        df["perfil_ordem"] = 999

    if "configuracao" in df.columns:
        df["config_label"] = df["configuracao"].apply(config_label)
        df["config_ordem"] = df["configuracao"].apply(config_ordem)
    else:
        df["config_label"] = ""
        df["config_ordem"] = 999

    return df


def carregar_dados(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    resumo = carregar_csv(pasta, "resumo_consolidado_v4.csv")
    desempenho = carregar_csv(pasta, "desempenho_v4.csv")
    robustez = carregar_csv(pasta, "robustez_v4.csv")

    if resumo.empty:
        raise FileNotFoundError(f"Arquivo resumo_consolidado_v4.csv não encontrado em {pasta}")

    resumo = normalizar(resumo)
    desempenho = normalizar(desempenho) if not desempenho.empty else pd.DataFrame()
    robustez = normalizar(robustez) if not robustez.empty else pd.DataFrame()

    if desempenho.empty:
        desempenho = resumo[resumo["tipo_execucao"] == "desempenho"].copy()

    if robustez.empty:
        robustez = resumo[resumo["tipo_execucao"] == "robustez"].copy()

    desempenho = desempenho.sort_values(
        ["perfil_ordem", "config_ordem", "total_logico_configurado"]
    ).reset_index(drop=True)

    robustez = robustez.sort_values(
        ["perfil_ordem", "config_ordem", "total_logico_configurado"]
    ).reset_index(drop=True)

    return resumo, desempenho, robustez


# ============================================================
# Gráficos genéricos
# ============================================================

def grafico_barras_agrupadas(
    df: pd.DataFrame,
    saida: Path,
    metrica: str,
    titulo: str,
    ylabel: str,
    nome_arquivo: str,
    ylim: tuple[float, float] | None = None,
    somente_semantic: bool = False,
):
    if df.empty or metrica not in df.columns:
        print(f"[AVISO] Não foi possível gerar {nome_arquivo}: métrica ausente.")
        return

    dados = df.copy()

    if somente_semantic:
        dados = dados[dados["configuracao"].astype(str).str.startswith("semantic")].copy()

    if dados.empty:
        print(f"[AVISO] Não foi possível gerar {nome_arquivo}: dados vazios.")
        return

    dados = dados.sort_values(["perfil_ordem", "config_ordem"])

    pivot = dados.pivot_table(
        index="perfil_label",
        columns="config_label",
        values=metrica,
        aggfunc="mean",
    )

    perfis_ordenados = [
        PERFIL_LABELS[p]
        for p in PERFIL_ORDEM
        if PERFIL_LABELS[p] in pivot.index
    ]

    configs_ordenadas = [
        CONFIG_LABELS[c]
        for c in CONFIG_ORDEM
        if CONFIG_LABELS[c] in pivot.columns
    ]

    pivot = pivot.reindex(index=perfis_ordenados, columns=configs_ordenadas)

    fig, ax = plt.subplots(figsize=(11, 5.8))

    pivot.plot(kind="bar", ax=ax)

    ax.set_title(titulo)
    ax.set_xlabel("Perfil")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    aplicar_grade(ax)
    ax.legend(title="Configuração", loc="best")
    ax.tick_params(axis="x", rotation=0)

    salvar_fig(fig, saida / nome_arquivo)


def grafico_linhas_semantic_por_lote(
    df: pd.DataFrame,
    saida: Path,
    metrica: str,
    titulo: str,
    ylabel: str,
    nome_arquivo: str,
    ylim: tuple[float, float] | None = None,
):
    if df.empty or metrica not in df.columns:
        print(f"[AVISO] Não foi possível gerar {nome_arquivo}: métrica ausente.")
        return

    dados = df[df["configuracao"].astype(str).str.startswith("semantic")].copy()

    if dados.empty:
        print(f"[AVISO] Não foi possível gerar {nome_arquivo}: sem dados semantic_batch.")
        return

    dados["batch_semantico"] = pd.to_numeric(
        dados["semantic_batch_param"],
        errors="coerce",
    )

    dados = dados.dropna(subset=["batch_semantico"])

    fig, ax = plt.subplots(figsize=(9, 5.2))

    for perfil, sub in dados.sort_values(["perfil_ordem", "batch_semantico"]).groupby("perfil", sort=False):
        ax.plot(
            sub["batch_semantico"],
            sub[metrica],
            marker="o",
            linewidth=2,
            label=perfil_label(perfil),
        )

    ax.set_title(titulo)
    ax.set_xlabel("Tamanho do lote semântico")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xticks(sorted(dados["batch_semantico"].dropna().unique()))
    aplicar_grade(ax)
    ax.legend(title="Perfil")

    salvar_fig(fig, saida / nome_arquivo)


def grafico_robustez_por_batch(
    robustez: pd.DataFrame,
    saida: Path,
    metrica: str,
    titulo: str,
    ylabel: str,
    nome_arquivo: str,
    ylim: tuple[float, float] | None = None,
):
    if robustez.empty or metrica not in robustez.columns:
        print(f"[AVISO] Não foi possível gerar {nome_arquivo}: dados ausentes.")
        return

    dados = robustez.copy()
    dados["batch_semantico"] = pd.to_numeric(
        dados["semantic_batch_param"],
        errors="coerce",
    )

    dados = dados.dropna(subset=["batch_semantico"]).sort_values("batch_semantico")

    fig, ax = plt.subplots(figsize=(8.5, 5))

    ax.plot(
        dados["batch_semantico"],
        dados[metrica],
        marker="o",
        linewidth=2,
    )

    ax.set_title(titulo)
    ax.set_xlabel("Tamanho do lote semântico")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xticks(sorted(dados["batch_semantico"].dropna().unique()))
    aplicar_grade(ax)

    salvar_fig(fig, saida / nome_arquivo)


# ============================================================
# Gráficos específicos V4
# ============================================================

def gerar_graficos_desempenho(desempenho: pd.DataFrame, saida: Path):
    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="latencia_media_media_execucoes",
        titulo="Latência média por perfil e configuração",
        ylabel="Latência média (s)",
        nome_arquivo="grafico_v4_latencia_media.png",
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="latencia_p95_media_execucoes",
        titulo="Latência p95 por perfil e configuração",
        ylabel="Latência p95 (s)",
        nome_arquivo="grafico_v4_latencia_p95.png",
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="throughput_sucesso_media_execucoes",
        titulo="Throughput por perfil e configuração",
        ylabel="Throughput de sucesso (req/s)",
        nome_arquivo="grafico_v4_throughput.png",
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="taxa_sucesso_media_execucoes",
        titulo="Taxa de sucesso por perfil e configuração",
        ylabel="Taxa de sucesso",
        nome_arquivo="grafico_v4_taxa_sucesso.png",
        ylim=(0, 1.08),
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="tempo_backend_media_media_execucoes",
        titulo="Tempo médio de backend por perfil e configuração",
        ylabel="Tempo médio de backend (s)",
        nome_arquivo="grafico_v4_tempo_backend.png",
    )


def gerar_graficos_semantic(desempenho: pd.DataFrame, saida: Path):
    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="semantic_json_valido_batches_rate_media_execucoes",
        titulo="JSON válido no batching semântico por perfil",
        ylabel="Taxa de batches com JSON válido",
        nome_arquivo="grafico_v4_semantic_json_valido.png",
        ylim=(0, 1.08),
        somente_semantic=True,
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="semantic_respostas_encontradas_rate_media_execucoes",
        titulo="IDs respondidos no batching semântico por perfil",
        ylabel="Taxa de respostas encontradas",
        nome_arquivo="grafico_v4_semantic_ids_respondidos.png",
        ylim=(0, 1.08),
        somente_semantic=True,
    )

    grafico_barras_agrupadas(
        df=desempenho,
        saida=saida,
        metrica="semantic_ids_faltantes_total_media_execucoes",
        titulo="IDs faltantes no batching semântico por perfil",
        ylabel="Média de IDs faltantes por execução",
        nome_arquivo="grafico_v4_semantic_ids_faltantes.png",
        somente_semantic=True,
    )

    grafico_linhas_semantic_por_lote(
        df=desempenho,
        saida=saida,
        metrica="latencia_media_media_execucoes",
        titulo="Latência média do semantic batch por lote",
        ylabel="Latência média (s)",
        nome_arquivo="grafico_v4_semantic_latencia_por_lote.png",
    )

    grafico_linhas_semantic_por_lote(
        df=desempenho,
        saida=saida,
        metrica="taxa_sucesso_media_execucoes",
        titulo="Taxa de sucesso do semantic batch por lote",
        ylabel="Taxa de sucesso",
        nome_arquivo="grafico_v4_semantic_sucesso_por_lote.png",
        ylim=(0, 1.08),
    )

    grafico_linhas_semantic_por_lote(
        df=desempenho,
        saida=saida,
        metrica="throughput_sucesso_media_execucoes",
        titulo="Throughput do semantic batch por lote",
        ylabel="Throughput de sucesso (req/s)",
        nome_arquivo="grafico_v4_semantic_throughput_por_lote.png",
    )


def gerar_graficos_robustez(robustez: pd.DataFrame, saida: Path):
    grafico_robustez_por_batch(
        robustez=robustez,
        saida=saida,
        metrica="taxa_sucesso_media_execucoes",
        titulo="Robustez heterogênea: taxa de sucesso por lote",
        ylabel="Taxa de sucesso",
        nome_arquivo="grafico_v4_robustez_taxa_sucesso.png",
        ylim=(0, 1.08),
    )

    grafico_robustez_por_batch(
        robustez=robustez,
        saida=saida,
        metrica="semantic_json_valido_batches_rate_media_execucoes",
        titulo="Robustez heterogênea: JSON válido por lote",
        ylabel="Taxa de JSON válido",
        nome_arquivo="grafico_v4_robustez_json_valido.png",
        ylim=(0, 1.08),
    )

    grafico_robustez_por_batch(
        robustez=robustez,
        saida=saida,
        metrica="semantic_respostas_encontradas_rate_media_execucoes",
        titulo="Robustez heterogênea: IDs respondidos por lote",
        ylabel="Taxa de IDs respondidos",
        nome_arquivo="grafico_v4_robustez_ids_respondidos.png",
        ylim=(0, 1.08),
    )

    grafico_robustez_por_batch(
        robustez=robustez,
        saida=saida,
        metrica="latencia_media_media_execucoes",
        titulo="Robustez heterogênea: latência média por lote",
        ylabel="Latência média (s)",
        nome_arquivo="grafico_v4_robustez_latencia_media.png",
    )

    grafico_robustez_por_batch(
        robustez=robustez,
        saida=saida,
        metrica="latencia_p95_media_execucoes",
        titulo="Robustez heterogênea: p95 por lote",
        ylabel="Latência p95 (s)",
        nome_arquivo="grafico_v4_robustez_p95.png",
    )


# ============================================================
# Tabelas
# ============================================================

def tabela_desempenho(desempenho: pd.DataFrame) -> pd.DataFrame:
    colunas = [
        "perfil_label",
        "config_label",
        "execucoes",
        "total_requisicoes_media_execucoes",
        "taxa_sucesso_media_execucoes",
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "tempo_espera_middleware_media_media_execucoes",
        "tempo_backend_media_media_execucoes",
    ]

    colunas = [c for c in colunas if c in desempenho.columns]

    tabela = desempenho[colunas].copy()

    tabela = tabela.rename(columns={
        "perfil_label": "Perfil",
        "config_label": "Configuração",
        "execucoes": "Execuções",
        "total_requisicoes_media_execucoes": "Req. lógicas",
        "taxa_sucesso_media_execucoes": "Taxa sucesso",
        "latencia_media_media_execucoes": "Latência média (s)",
        "latencia_p95_media_execucoes": "p95 (s)",
        "throughput_sucesso_media_execucoes": "Throughput (req/s)",
        "tempo_espera_middleware_media_media_execucoes": "Espera middleware (s)",
        "tempo_backend_media_media_execucoes": "Backend médio (s)",
    })

    return arredondar_tabela(tabela)


def tabela_semantic(desempenho: pd.DataFrame) -> pd.DataFrame:
    dados = desempenho[desempenho["configuracao"].astype(str).str.startswith("semantic")].copy()

    colunas = [
        "perfil_label",
        "config_label",
        "semantic_batch_size_medio_media_execucoes",
        "semantic_total_batches_media_execucoes",
        "taxa_sucesso_media_execucoes",
        "semantic_json_valido_batches_rate_media_execucoes",
        "semantic_respostas_encontradas_rate_media_execucoes",
        "semantic_ids_faltantes_total_media_execucoes",
        "semantic_ids_extras_total_media_execucoes",
        "semantic_erros_parsing_batches_media_execucoes",
        "latencia_media_media_execucoes",
        "throughput_sucesso_media_execucoes",
    ]

    colunas = [c for c in colunas if c in dados.columns]

    tabela = dados[colunas].copy()

    tabela = tabela.rename(columns={
        "perfil_label": "Perfil",
        "config_label": "Configuração",
        "semantic_batch_size_medio_media_execucoes": "Tam. lote médio",
        "semantic_total_batches_media_execucoes": "Batches",
        "taxa_sucesso_media_execucoes": "Taxa sucesso",
        "semantic_json_valido_batches_rate_media_execucoes": "JSON válido",
        "semantic_respostas_encontradas_rate_media_execucoes": "IDs respondidos",
        "semantic_ids_faltantes_total_media_execucoes": "IDs faltantes",
        "semantic_ids_extras_total_media_execucoes": "IDs extras",
        "semantic_erros_parsing_batches_media_execucoes": "Erros parsing",
        "latencia_media_media_execucoes": "Latência média (s)",
        "throughput_sucesso_media_execucoes": "Throughput (req/s)",
    })

    return arredondar_tabela(tabela)


def tabela_robustez(robustez: pd.DataFrame) -> pd.DataFrame:
    if robustez.empty:
        return pd.DataFrame()

    dados = robustez.copy()

    colunas = [
        "config_label",
        "total_logico_configurado",
        "execucoes",
        "taxa_sucesso_media_execucoes",
        "latencia_media_media_execucoes",
        "latencia_p95_media_execucoes",
        "throughput_sucesso_media_execucoes",
        "semantic_json_valido_batches_rate_media_execucoes",
        "semantic_respostas_encontradas_rate_media_execucoes",
        "semantic_ids_faltantes_total_media_execucoes",
        "semantic_erros_parsing_batches_media_execucoes",
    ]

    colunas = [c for c in colunas if c in dados.columns]

    tabela = dados[colunas].copy()

    tabela = tabela.rename(columns={
        "config_label": "Configuração",
        "total_logico_configurado": "Req. lógicas",
        "execucoes": "Execuções",
        "taxa_sucesso_media_execucoes": "Taxa sucesso",
        "latencia_media_media_execucoes": "Latência média (s)",
        "latencia_p95_media_execucoes": "p95 (s)",
        "throughput_sucesso_media_execucoes": "Throughput (req/s)",
        "semantic_json_valido_batches_rate_media_execucoes": "JSON válido",
        "semantic_respostas_encontradas_rate_media_execucoes": "IDs respondidos",
        "semantic_ids_faltantes_total_media_execucoes": "IDs faltantes",
        "semantic_erros_parsing_batches_media_execucoes": "Erros parsing",
    })

    return arredondar_tabela(tabela)


def salvar_tabelas(desempenho: pd.DataFrame, robustez: pd.DataFrame, saida: Path):
    tab_desempenho = tabela_desempenho(desempenho)
    tab_semantic = tabela_semantic(desempenho)
    tab_robustez = tabela_robustez(robustez)

    tab_desempenho.to_csv(saida / "tabela_v4_desempenho.csv", index=False)
    tab_semantic.to_csv(saida / "tabela_v4_semantic_batch.csv", index=False)

    salvar_latex(
        tab_desempenho,
        saida / "tabela_v4_desempenho.tex",
        caption="Resultados da bateria V4 por perfil e configuração.",
        label="tab:v4-desempenho",
    )

    salvar_latex(
        tab_semantic,
        saida / "tabela_v4_semantic_batch.tex",
        caption="Métricas estruturais do batching semântico na bateria V4.",
        label="tab:v4-semantic-batch",
    )

    if not tab_robustez.empty:
        tab_robustez.to_csv(saida / "tabela_v4_robustez.csv", index=False)

        salvar_latex(
            tab_robustez,
            saida / "tabela_v4_robustez.tex",
            caption="Resultados do teste extra de robustez heterogênea da V4.",
            label="tab:v4-robustez",
        )

    return tab_desempenho, tab_semantic, tab_robustez


def salvar_excel(
    saida: Path,
    resumo: pd.DataFrame,
    desempenho: pd.DataFrame,
    robustez: pd.DataFrame,
    tab_desempenho: pd.DataFrame,
    tab_semantic: pd.DataFrame,
    tab_robustez: pd.DataFrame,
):
    caminho = saida / "graficos_tabelas_semantica_v4.xlsx"

    try:
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            resumo.to_excel(writer, sheet_name="resumo_consolidado", index=False)
            desempenho.to_excel(writer, sheet_name="desempenho", index=False)

            if not robustez.empty:
                robustez.to_excel(writer, sheet_name="robustez", index=False)

            tab_desempenho.to_excel(writer, sheet_name="tab_desempenho", index=False)
            tab_semantic.to_excel(writer, sheet_name="tab_semantic", index=False)

            if not tab_robustez.empty:
                tab_robustez.to_excel(writer, sheet_name="tab_robustez", index=False)

        return caminho

    except ModuleNotFoundError:
        print("[AVISO] openpyxl não instalado. Excel não gerado.")
        return None


def gerar_resumo_textual(desempenho: pd.DataFrame, robustez: pd.DataFrame, saida: Path):
    caminho = saida / "resumo_graficos_semantica_v4.txt"

    linhas = []
    linhas.append("Resumo dos gráficos e tabelas — Bateria semântica V4")
    linhas.append("=" * 70)
    linhas.append("")

    if desempenho.empty:
        linhas.append("Nenhum dado de desempenho encontrado.")
    else:
        linhas.append("Configurações avaliadas:")
        for config in CONFIG_ORDEM:
            if config in desempenho["configuracao"].unique():
                linhas.append(f"- {config_label(config)}")
        linhas.append("")

        linhas.append("Perfis avaliados:")
        for perfil in PERFIL_ORDEM:
            if perfil in desempenho["perfil"].unique():
                linhas.append(f"- {perfil_label(perfil)}")
        linhas.append("")

        # Destaque automático do perfil longo, se existir.
        longo = desempenho[desempenho["perfil"] == "longo"].copy()
        if not longo.empty:
            melhor_lat = longo.sort_values("latencia_media_media_execucoes").iloc[0]
            melhor_thr = longo.sort_values("throughput_sucesso_media_execucoes", ascending=False).iloc[0]

            linhas.append("Destaque automático — perfil longo:")
            linhas.append(
                f"- Menor latência média: {melhor_lat['config_label']} "
                f"({melhor_lat['latencia_media_media_execucoes']:.4f}s)."
            )
            linhas.append(
                f"- Maior throughput: {melhor_thr['config_label']} "
                f"({melhor_thr['throughput_sucesso_media_execucoes']:.4f} req/s)."
            )
            linhas.append("")

    if not robustez.empty:
        linhas.append("Teste extra de robustez heterogênea:")
        for _, row in robustez.sort_values("config_ordem").iterrows():
            linhas.append(
                f"- {row['config_label']}: "
                f"taxa_sucesso={row.get('taxa_sucesso_media_execucoes', np.nan):.4f}, "
                f"json={row.get('semantic_json_valido_batches_rate_media_execucoes', np.nan):.4f}, "
                f"ids={row.get('semantic_respostas_encontradas_rate_media_execucoes', np.nan):.4f}."
            )
        linhas.append("")

    linhas.append("Arquivos gerados:")
    linhas.append("- grafico_v4_latencia_media.png")
    linhas.append("- grafico_v4_latencia_p95.png")
    linhas.append("- grafico_v4_throughput.png")
    linhas.append("- grafico_v4_taxa_sucesso.png")
    linhas.append("- grafico_v4_semantic_json_valido.png")
    linhas.append("- grafico_v4_semantic_ids_respondidos.png")
    linhas.append("- grafico_v4_semantic_ids_faltantes.png")
    linhas.append("- grafico_v4_robustez_taxa_sucesso.png")
    linhas.append("- tabela_v4_desempenho.tex")
    linhas.append("- tabela_v4_semantic_batch.tex")
    linhas.append("- tabela_v4_robustez.tex")

    linhas.append("")
    linhas.append("Interpretação sugerida:")
    linhas.append(
        "A bateria V4 compara o envio individual de requisições com estratégias de "
        "batching semântico. Os resultados devem ser interpretados considerando duas "
        "dimensões: desempenho, medido por latência e throughput, e confiabilidade "
        "estrutural, medida por JSON válido, preservação de IDs e ausência de respostas "
        "faltantes. Dessa forma, a análise mostra não apenas se o batching semântico é "
        "mais rápido, mas também se ele mantém a separação correta das requisições lógicas."
    )

    caminho.write_text("\n".join(linhas), encoding="utf-8")

    return caminho


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Gera gráficos e tabelas para a bateria semântica V4."
    )

    parser.add_argument(
        "--pasta",
        default=None,
        help=(
            "Pasta analise_semantica_v4. "
            "Se omitido, usa a mais recente em resultados_bateria_semantica_v4_*."
        ),
    )

    parser.add_argument(
        "--saida",
        default="graficos_tabelas_semantica_v4",
        help="Diretório de saída.",
    )

    args = parser.parse_args()

    if args.pasta:
        pasta = Path(args.pasta)
    else:
        pasta = encontrar_pasta_mais_recente()

    if not pasta.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

    saida = Path(args.saida)
    preparar_saida(saida)

    print("====================================================")
    print("GERAÇÃO DE GRÁFICOS — BATERIA SEMÂNTICA V4")
    print("====================================================")
    print(f"Pasta de entrada: {pasta}")
    print(f"Saída: {saida}")

    resumo, desempenho, robustez = carregar_dados(pasta)

    print(f"[INFO] Linhas resumo: {len(resumo)}")
    print(f"[INFO] Linhas desempenho: {len(desempenho)}")
    print(f"[INFO] Linhas robustez: {len(robustez)}")

    print("[INFO] Salvando dados consolidados...")
    resumo.to_csv(saida / "dados_resumo_consolidado_v4.csv", index=False)
    desempenho.to_csv(saida / "dados_desempenho_v4.csv", index=False)

    if not robustez.empty:
        robustez.to_csv(saida / "dados_robustez_v4.csv", index=False)

    print("[INFO] Gerando gráficos de desempenho...")
    gerar_graficos_desempenho(desempenho, saida)

    print("[INFO] Gerando gráficos do semantic batch...")
    gerar_graficos_semantic(desempenho, saida)

    print("[INFO] Gerando gráficos de robustez...")
    gerar_graficos_robustez(robustez, saida)

    print("[INFO] Gerando tabelas...")
    tab_desempenho, tab_semantic, tab_robustez = salvar_tabelas(desempenho, robustez, saida)

    print("[INFO] Gerando Excel...")
    excel = salvar_excel(
        saida=saida,
        resumo=resumo,
        desempenho=desempenho,
        robustez=robustez,
        tab_desempenho=tab_desempenho,
        tab_semantic=tab_semantic,
        tab_robustez=tab_robustez,
    )

    resumo_txt = gerar_resumo_textual(desempenho, robustez, saida)

    print("")
    print("====================================================")
    print("CONCLUÍDO")
    print("====================================================")
    print(f"Saída: {saida}")
    print("")
    print("Gráficos principais:")
    print(f"- {saida / 'grafico_v4_latencia_media.png'}")
    print(f"- {saida / 'grafico_v4_latencia_p95.png'}")
    print(f"- {saida / 'grafico_v4_throughput.png'}")
    print(f"- {saida / 'grafico_v4_taxa_sucesso.png'}")
    print(f"- {saida / 'grafico_v4_semantic_json_valido.png'}")
    print(f"- {saida / 'grafico_v4_semantic_ids_respondidos.png'}")
    print(f"- {saida / 'grafico_v4_semantic_ids_faltantes.png'}")
    print(f"- {saida / 'grafico_v4_robustez_taxa_sucesso.png'}")
    print("")
    print("Tabelas:")
    print(f"- {saida / 'tabela_v4_desempenho.csv'}")
    print(f"- {saida / 'tabela_v4_desempenho.tex'}")
    print(f"- {saida / 'tabela_v4_semantic_batch.csv'}")
    print(f"- {saida / 'tabela_v4_semantic_batch.tex'}")

    if not tab_robustez.empty:
        print(f"- {saida / 'tabela_v4_robustez.csv'}")
        print(f"- {saida / 'tabela_v4_robustez.tex'}")

    if excel:
        print(f"- {excel}")

    print(f"- {resumo_txt}")
    print("====================================================")


if __name__ == "__main__":
    main()