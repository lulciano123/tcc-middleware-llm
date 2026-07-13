from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configurações visuais
# ============================================================

DPI = 200

ORDEM_MODELOS = [
    "google_gemma-3-1b",
    "google_gemma-4-e2b",
    "gemma-4-e4b",
]

NOMES_MODELOS = {
    "google_gemma-3-1b": "Gemma 3 1B",
    "google_gemma-4-e2b": "Gemma 4 E2B",
    "gemma-4-e4b": "Gemma 4 E4B",
}

COLUNAS_TABELA_PUBLICACAO = {
    "Modelo": "modelo",
    "Tamanho do lote": "batch_size",
    "Execuções": "execucoes",
    "Req. lógicas": "requisicoes_logicas",
    "Taxa de sucesso": "taxa_sucesso",
    "Sucesso estrutural": "sucesso_estrutural",
    "JSON válido": "json_valido",
    "IDs respondidos": "ids_respondidos",
    "Máx. IDs faltantes": "max_ids_faltantes",
    "Máx. erros parsing": "max_erros_parsing",
    "Latência média (s)": "latencia_media",
    "p95 (s)": "latencia_p95",
    "Throughput (req/s)": "throughput",
    "Backend médio (s)": "backend_medio",
    "Prompt tokens": "prompt_tokens",
    "Completion tokens": "completion_tokens",
    "Total tokens": "total_tokens",
    "Max tokens chamada": "max_tokens_chamada",
    "Lote sem falha": "lote_sem_falha",
}


# ============================================================
# Utilitários
# ============================================================

def encontrar_analises() -> list[Path]:
    """
    Encontra automaticamente pastas:
    resultados_estresse_semantico_v4_*/analise_estresse_semantico_v4
    """

    pastas = sorted(Path(".").glob("resultados_estresse_semantico_v4_*/analise_estresse_semantico_v4"))

    validas = []
    for pasta in pastas:
        if (pasta / "tabela_publicacao_v4.csv").exists():
            validas.append(pasta)

    if not validas:
        raise FileNotFoundError(
            "Nenhuma pasta de análise encontrada. "
            "Esperado: resultados_estresse_semantico_v4_*/analise_estresse_semantico_v4"
        )

    return validas


def normalizar_bool(valor):
    if pd.isna(valor):
        return False

    texto = str(valor).strip().lower()

    if texto in {"true", "1", "sim", "yes"}:
        return True

    if texto in {"false", "0", "nao", "não", "no"}:
        return False

    return False


def modelo_da_pasta(pasta: Path) -> str:
    """
    Extrai nome do modelo a partir da pasta, se necessário.
    Ex. resultados_estresse_semantico_v4_google_gemma-4-e2b_2026...
    """

    texto = str(pasta.parent.name)

    match = re.search(r"resultados_estresse_semantico_v4_(.+?)_\d{4}-\d{2}-\d{2}_", texto)
    if match:
        return match.group(1)

    return texto


def nome_modelo(modelo: str) -> str:
    return NOMES_MODELOS.get(modelo, modelo)


def ordem_modelo(modelo: str) -> int:
    if modelo in ORDEM_MODELOS:
        return ORDEM_MODELOS.index(modelo)
    return 999


def preparar_saida(caminho: Path):
    caminho.mkdir(parents=True, exist_ok=True)


def salvar_fig(fig, caminho: Path):
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def adicionar_rotulos_barras(ax, valores, sufixo="", casas=0):
    for i, valor in enumerate(valores):
        if pd.isna(valor):
            texto = "—"
            y = 0
        else:
            if casas == 0:
                texto = f"{valor:.0f}{sufixo}"
            else:
                texto = f"{valor:.{casas}f}{sufixo}"
            y = valor

        ax.text(
            i,
            y,
            texto,
            ha="center",
            va="bottom",
            fontsize=9,
        )


def aplicar_grade(ax):
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


# ============================================================
# Carregamento dos dados
# ============================================================

def carregar_tabela_publicacao(pasta: Path) -> pd.DataFrame:
    arquivo = pasta / "tabela_publicacao_v4.csv"
    df = pd.read_csv(arquivo)

    df = df.rename(columns=COLUNAS_TABELA_PUBLICACAO)

    if "modelo" not in df.columns:
        df["modelo"] = modelo_da_pasta(pasta)

    df["modelo"] = df["modelo"].astype(str)

    for coluna in [
        "batch_size",
        "execucoes",
        "requisicoes_logicas",
        "taxa_sucesso",
        "sucesso_estrutural",
        "json_valido",
        "ids_respondidos",
        "max_ids_faltantes",
        "max_erros_parsing",
        "latencia_media",
        "latencia_p95",
        "throughput",
        "backend_medio",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens_chamada",
    ]:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    if "lote_sem_falha" in df.columns:
        df["lote_sem_falha"] = df["lote_sem_falha"].apply(normalizar_bool)
    else:
        df["lote_sem_falha"] = False

    df["modelo_label"] = df["modelo"].apply(nome_modelo)
    df["modelo_ordem"] = df["modelo"].apply(ordem_modelo)

    return df


def carregar_maior_lote(pasta: Path) -> pd.DataFrame:
    arquivo = pasta / "maior_lote_sem_falha_v4.csv"

    if not arquivo.exists():
        modelo = modelo_da_pasta(pasta)
        return pd.DataFrame([{
            "modelo": modelo,
            "maior_lote_sem_falha": np.nan,
            "lotes_testados": "",
            "num_lotes_testados": np.nan,
            "observacao": "",
        }])

    df = pd.read_csv(arquivo)

    if "modelo" not in df.columns:
        df["modelo"] = modelo_da_pasta(pasta)

    df["modelo"] = df["modelo"].astype(str)

    if "maior_lote_sem_falha" in df.columns:
        df["maior_lote_sem_falha"] = pd.to_numeric(df["maior_lote_sem_falha"], errors="coerce")

    df["modelo_label"] = df["modelo"].apply(nome_modelo)
    df["modelo_ordem"] = df["modelo"].apply(ordem_modelo)

    return df


def carregar_todas_as_analises(pastas: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tabelas = []
    maiores = []

    for pasta in pastas:
        tabelas.append(carregar_tabela_publicacao(pasta))
        maiores.append(carregar_maior_lote(pasta))

    df_tabela = pd.concat(tabelas, ignore_index=True)
    df_maior = pd.concat(maiores, ignore_index=True)

    df_tabela = df_tabela.sort_values(["modelo_ordem", "batch_size"]).reset_index(drop=True)
    df_maior = df_maior.sort_values(["modelo_ordem"]).reset_index(drop=True)

    return df_tabela, df_maior


# ============================================================
# Gráficos
# ============================================================

def grafico_maior_lote_sem_falha(df_maior: pd.DataFrame, saida: Path):
    df = df_maior.copy()
    df = df.sort_values("modelo_ordem")

    valores = df["maior_lote_sem_falha"].fillna(0).astype(float).tolist()
    labels = df["modelo_label"].tolist()

    fig, ax = plt.subplots(figsize=(8, 4.8))

    ax.bar(labels, valores)

    ax.set_title("Maior lote sem falha estrutural por modelo")
    ax.set_ylabel("Maior tamanho de lote sem falha")
    ax.set_xlabel("Modelo")
    ax.set_ylim(0, max(36, max(valores) + 4))

    aplicar_grade(ax)

    for i, valor_original in enumerate(df["maior_lote_sem_falha"].tolist()):
        if pd.isna(valor_original):
            texto = "Nenhum"
            y = 0.8
        else:
            texto = f"{int(valor_original)}"
            y = valor_original + 0.8

        ax.text(i, y, texto, ha="center", va="bottom", fontsize=10)

    salvar_fig(fig, saida / "grafico_maior_lote_sem_falha.png")


def grafico_linhas_por_modelo(
    df_tabela: pd.DataFrame,
    saida: Path,
    coluna: str,
    titulo: str,
    ylabel: str,
    nome_arquivo: str,
    ylim: tuple[float, float] | None = None,
):
    fig, ax = plt.subplots(figsize=(9, 5.2))

    for modelo, sub in df_tabela.sort_values(["modelo_ordem", "batch_size"]).groupby("modelo", sort=False):
        ax.plot(
            sub["batch_size"],
            sub[coluna],
            marker="o",
            linewidth=2,
            label=nome_modelo(modelo),
        )

    ax.set_title(titulo)
    ax.set_xlabel("Tamanho do lote semântico")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xticks(sorted(df_tabela["batch_size"].dropna().unique()))
    aplicar_grade(ax)
    ax.legend(title="Modelo")

    salvar_fig(fig, saida / nome_arquivo)


def grafico_barras_sucesso_por_lote(df_tabela: pd.DataFrame, saida: Path):
    """
    Gráfico agrupado: sucesso estrutural por lote e modelo.
    """

    df = df_tabela.copy()
    lotes = sorted(df["batch_size"].dropna().unique())
    modelos = sorted(df["modelo"].dropna().unique(), key=ordem_modelo)

    x = np.arange(len(lotes))
    largura = 0.8 / len(modelos)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for idx, modelo in enumerate(modelos):
        sub = df[df["modelo"] == modelo].set_index("batch_size")
        valores = [sub.loc[lote, "sucesso_estrutural"] if lote in sub.index else np.nan for lote in lotes]

        deslocamento = (idx - (len(modelos) - 1) / 2) * largura
        ax.bar(x + deslocamento, valores, width=largura, label=nome_modelo(modelo))

    ax.set_title("Sucesso estrutural por tamanho de lote")
    ax.set_xlabel("Tamanho do lote semântico")
    ax.set_ylabel("Sucesso estrutural")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(l)) for l in lotes])
    ax.set_ylim(0, 1.08)

    aplicar_grade(ax)
    ax.legend(title="Modelo")

    salvar_fig(fig, saida / "grafico_sucesso_estrutural_barras.png")


def grafico_ids_faltantes(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="max_ids_faltantes",
        titulo="Máximo de IDs faltantes por tamanho de lote",
        ylabel="Máximo de IDs faltantes",
        nome_arquivo="grafico_ids_faltantes.png",
        ylim=None,
    )


def grafico_latencia(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="latencia_media",
        titulo="Latência média por tamanho de lote",
        ylabel="Latência média (s)",
        nome_arquivo="grafico_latencia_media.png",
        ylim=None,
    )


def grafico_throughput(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="throughput",
        titulo="Throughput por tamanho de lote",
        ylabel="Throughput de sucesso (req/s)",
        nome_arquivo="grafico_throughput.png",
        ylim=None,
    )


def grafico_taxa_sucesso(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="taxa_sucesso",
        titulo="Taxa de sucesso por tamanho de lote",
        ylabel="Taxa de sucesso",
        nome_arquivo="grafico_taxa_sucesso.png",
        ylim=(0, 1.08),
    )


def grafico_ids_respondidos(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="ids_respondidos",
        titulo="Taxa de IDs respondidos por tamanho de lote",
        ylabel="IDs respondidos",
        nome_arquivo="grafico_ids_respondidos.png",
        ylim=(0, 1.08),
    )


def grafico_tokens_totais(df_tabela: pd.DataFrame, saida: Path):
    grafico_linhas_por_modelo(
        df_tabela=df_tabela,
        saida=saida,
        coluna="total_tokens",
        titulo="Tokens totais da chamada agregada",
        ylabel="Tokens totais",
        nome_arquivo="grafico_tokens_totais.png",
        ylim=None,
    )


def gerar_todos_graficos(df_tabela: pd.DataFrame, df_maior: pd.DataFrame, saida: Path):
    grafico_maior_lote_sem_falha(df_maior, saida)
    grafico_barras_sucesso_por_lote(df_tabela, saida)
    grafico_taxa_sucesso(df_tabela, saida)
    grafico_ids_respondidos(df_tabela, saida)
    grafico_ids_faltantes(df_tabela, saida)
    grafico_latencia(df_tabela, saida)
    grafico_throughput(df_tabela, saida)
    grafico_tokens_totais(df_tabela, saida)


# ============================================================
# Tabelas
# ============================================================

def tabela_resumo_modelos(df_maior: pd.DataFrame) -> pd.DataFrame:
    df = df_maior.copy()

    def formatar_maior(valor):
        if pd.isna(valor):
            return "Nenhum"
        return str(int(valor))

    tabela = pd.DataFrame({
        "Modelo": df["modelo_label"],
        "Maior lote sem falha estrutural": df["maior_lote_sem_falha"].apply(formatar_maior),
        "Lotes testados": df["lotes_testados"],
        "Observação": df["observacao"],
    })

    return tabela


def tabela_comparativa_por_lote(df_tabela: pd.DataFrame) -> pd.DataFrame:
    df = df_tabela.copy()

    tabela = df[[
        "modelo_label",
        "batch_size",
        "taxa_sucesso",
        "sucesso_estrutural",
        "json_valido",
        "ids_respondidos",
        "max_ids_faltantes",
        "max_erros_parsing",
        "latencia_media",
        "latencia_p95",
        "throughput",
        "lote_sem_falha",
    ]].copy()

    tabela = tabela.rename(columns={
        "modelo_label": "Modelo",
        "batch_size": "Tamanho do lote",
        "taxa_sucesso": "Taxa de sucesso",
        "sucesso_estrutural": "Sucesso estrutural",
        "json_valido": "JSON válido",
        "ids_respondidos": "IDs respondidos",
        "max_ids_faltantes": "Máx. IDs faltantes",
        "max_erros_parsing": "Máx. erros parsing",
        "latencia_media": "Latência média (s)",
        "latencia_p95": "p95 (s)",
        "throughput": "Throughput (req/s)",
        "lote_sem_falha": "Lote sem falha",
    })

    for coluna in tabela.columns:
        if tabela[coluna].dtype.kind in "fc":
            tabela[coluna] = tabela[coluna].round(4)

    return tabela


def salvar_latex(tabela: pd.DataFrame, caminho: Path, caption: str, label: str):
    latex = tabela.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
    )

    caminho.write_text(latex, encoding="utf-8")


def salvar_tabelas(df_tabela: pd.DataFrame, df_maior: pd.DataFrame, saida: Path):
    resumo_modelos = tabela_resumo_modelos(df_maior)
    comparativa = tabela_comparativa_por_lote(df_tabela)

    resumo_modelos.to_csv(saida / "tabela_resumo_modelos.csv", index=False)
    comparativa.to_csv(saida / "tabela_comparativa_por_lote.csv", index=False)

    salvar_latex(
        resumo_modelos,
        saida / "tabela_resumo_modelos.tex",
        caption="Maior lote sem falha estrutural por modelo no estresse de batching semântico.",
        label="tab:maior-lote-sem-falha-modelos",
    )

    salvar_latex(
        comparativa,
        saida / "tabela_comparativa_por_lote.tex",
        caption="Resultados do estresse de batching semântico por modelo e tamanho de lote.",
        label="tab:estresse-semantico-modelos-lotes",
    )

    return resumo_modelos, comparativa


def salvar_excel(saida: Path, tabelas: dict[str, pd.DataFrame]):
    caminho = saida / "graficos_tabelas_estresse_semantico_v4.xlsx"

    try:
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            for nome, tabela in tabelas.items():
                tabela.to_excel(writer, sheet_name=nome[:31], index=False)

        return caminho

    except ModuleNotFoundError:
        print("[AVISO] openpyxl não instalado. Excel não gerado.")
        return None


def gerar_resumo_textual(df_tabela: pd.DataFrame, df_maior: pd.DataFrame, saida: Path):
    caminho = saida / "resumo_graficos_estresse_semantico_v4.txt"

    linhas = []
    linhas.append("Resumo dos gráficos e tabelas — Estresse semântico V4.1")
    linhas.append("=" * 70)
    linhas.append("")

    linhas.append("Maior lote sem falha estrutural por modelo:")
    for _, row in df_maior.sort_values("modelo_ordem").iterrows():
        modelo = row["modelo_label"]
        maior = row["maior_lote_sem_falha"]

        if pd.isna(maior):
            maior_txt = "nenhum lote com 100% de sucesso estrutural"
        else:
            maior_txt = f"lote {int(maior)}"

        linhas.append(f"- {modelo}: {maior_txt}.")

    linhas.append("")
    linhas.append("Arquivos gerados:")
    linhas.append("- grafico_maior_lote_sem_falha.png")
    linhas.append("- grafico_sucesso_estrutural_barras.png")
    linhas.append("- grafico_taxa_sucesso.png")
    linhas.append("- grafico_ids_respondidos.png")
    linhas.append("- grafico_ids_faltantes.png")
    linhas.append("- grafico_latencia_media.png")
    linhas.append("- grafico_throughput.png")
    linhas.append("- grafico_tokens_totais.png")
    linhas.append("- tabela_resumo_modelos.tex")
    linhas.append("- tabela_comparativa_por_lote.tex")

    linhas.append("")
    linhas.append("Interpretação sugerida:")
    linhas.append(
        "Os resultados indicam que a robustez do batching semântico depende da "
        "capacidade do modelo de preservar a correspondência entre as requisições "
        "de entrada e as respostas geradas. Modelos que mantêm JSON válido, "
        "respondem todos os IDs e não produzem IDs faltantes ou extras apresentam "
        "maior capacidade de sustentar lotes semânticos maiores."
    )

    linhas.append("")
    linhas.append("Observação:")
    linhas.append(
        "O critério de lote sem falha estrutural considera sucesso em todas as "
        "execuções avaliadas para aquele tamanho de lote."
    )

    caminho.write_text("\n".join(linhas), encoding="utf-8")

    return caminho


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Gera gráficos e tabelas consolidadas para a V4.1 de estresse semântico."
    )

    parser.add_argument(
        "--pastas",
        nargs="*",
        default=None,
        help=(
            "Pastas analise_estresse_semantico_v4. "
            "Se omitido, busca automaticamente em resultados_estresse_semantico_v4_*."
        ),
    )

    parser.add_argument(
        "--saida",
        default="graficos_tabelas_estresse_semantico_v4",
        help="Diretório de saída para gráficos, tabelas e arquivos LaTeX.",
    )

    args = parser.parse_args()

    if args.pastas:
        pastas = [Path(p) for p in args.pastas]
    else:
        pastas = encontrar_analises()

    print("====================================================")
    print("GERAÇÃO DE GRÁFICOS — ESTRESSE SEMÂNTICO V4.1")
    print("====================================================")

    print("[INFO] Pastas de entrada:")
    for pasta in pastas:
        print(f"- {pasta}")

    saida = Path(args.saida)
    preparar_saida(saida)

    print(f"[INFO] Saída: {saida}")

    df_tabela, df_maior = carregar_todas_as_analises(pastas)

    # Evita duplicatas caso existam múltiplas análises do mesmo modelo.
    # Mantém a última ocorrência encontrada por modelo + batch.
    df_tabela = (
        df_tabela
        .sort_values(["modelo_ordem", "batch_size"])
        .drop_duplicates(subset=["modelo", "batch_size"], keep="last")
        .reset_index(drop=True)
    )

    df_maior = (
        df_maior
        .sort_values(["modelo_ordem"])
        .drop_duplicates(subset=["modelo"], keep="last")
        .reset_index(drop=True)
    )

    print("[INFO] Modelos carregados:")
    for modelo in df_maior["modelo"].tolist():
        print(f"- {nome_modelo(modelo)} ({modelo})")

    print("[INFO] Salvando CSVs consolidados...")
    df_tabela.to_csv(saida / "dados_consolidados_por_lote.csv", index=False)
    df_maior.to_csv(saida / "dados_maior_lote_por_modelo.csv", index=False)

    print("[INFO] Gerando gráficos...")
    gerar_todos_graficos(df_tabela, df_maior, saida)

    print("[INFO] Gerando tabelas...")
    resumo_modelos, comparativa = salvar_tabelas(df_tabela, df_maior, saida)

    print("[INFO] Gerando Excel...")
    excel = salvar_excel(saida, {
        "dados_por_lote": df_tabela,
        "maior_lote": df_maior,
        "tabela_resumo_modelos": resumo_modelos,
        "tabela_comparativa": comparativa,
    })

    resumo_txt = gerar_resumo_textual(df_tabela, df_maior, saida)

    print("")
    print("====================================================")
    print("CONCLUÍDO")
    print("====================================================")
    print(f"Saída: {saida}")
    print("")
    print("Gráficos:")
    print(f"- {saida / 'grafico_maior_lote_sem_falha.png'}")
    print(f"- {saida / 'grafico_sucesso_estrutural_barras.png'}")
    print(f"- {saida / 'grafico_taxa_sucesso.png'}")
    print(f"- {saida / 'grafico_ids_respondidos.png'}")
    print(f"- {saida / 'grafico_ids_faltantes.png'}")
    print(f"- {saida / 'grafico_latencia_media.png'}")
    print(f"- {saida / 'grafico_throughput.png'}")
    print(f"- {saida / 'grafico_tokens_totais.png'}")
    print("")
    print("Tabelas:")
    print(f"- {saida / 'tabela_resumo_modelos.csv'}")
    print(f"- {saida / 'tabela_resumo_modelos.tex'}")
    print(f"- {saida / 'tabela_comparativa_por_lote.csv'}")
    print(f"- {saida / 'tabela_comparativa_por_lote.tex'}")

    if excel:
        print(f"- {excel}")

    print(f"- {resumo_txt}")
    print("====================================================")


if __name__ == "__main__":
    main()