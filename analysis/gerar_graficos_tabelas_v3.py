from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ORDEM_PERFIS = ["curto", "medio", "longo"]

ORDEM_ESTRATEGIAS = [
    "direto",
    "pass_through",
    "semaforo",
    "fifo",
    "batch_estatico",
    "batch_dinamico",
]

LABEL_PERFIL = {
    "curto": "Curto",
    "medio": "Médio",
    "longo": "Longo",
}

LABEL_ESTRATEGIA = {
    "direto": "Direto",
    "pass_through": "Pass-through",
    "semaforo": "Semáforo",
    "fifo": "FIFO",
    "batch_estatico": "Janela fixa",
    "batch_dinamico": "Despacho adaptativo",
}

LABEL_TARGET = {
    "direto": "Direto",
    "middleware": "Middleware",
}


def encontrar_pasta_mais_recente() -> Path:
    pastas = sorted(
        Path(".").glob("resultados_bateria_final_limpa_v3_*"),
        key=lambda p: p.stat().st_mtime,
    )

    if not pastas:
        raise FileNotFoundError("Nenhuma pasta resultados_bateria_final_limpa_v3_* encontrada.")

    return pastas[-1]


def carregar_csv(caminho: Path) -> pd.DataFrame:
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    return pd.read_csv(caminho)


def preparar_ordem(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "perfil" in df.columns:
        df["perfil_ordem"] = df["perfil"].apply(
            lambda x: ORDEM_PERFIS.index(x) if x in ORDEM_PERFIS else 999
        )

    if "estrategia" in df.columns:
        df["estrategia_ordem"] = df["estrategia"].apply(
            lambda x: ORDEM_ESTRATEGIAS.index(x) if x in ORDEM_ESTRATEGIAS else 999
        )

    return df


def label_estrategia(row: pd.Series) -> str:
    estrategia = str(row.get("estrategia", ""))
    return LABEL_ESTRATEGIA.get(estrategia, estrategia)


def salvar_fig(fig, caminho: Path):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def grafico_barras(
    df: pd.DataFrame,
    coluna_valor: str,
    titulo: str,
    eixo_y: str,
    caminho: Path,
):
    df = preparar_ordem(df).sort_values(["estrategia_ordem"]).copy()

    labels = df.apply(label_estrategia, axis=1).tolist()
    valores = pd.to_numeric(df[coluna_valor], errors="coerce").tolist()

    fig, ax = plt.subplots(figsize=(10, 5))

    barras = ax.bar(labels, valores)

    ax.set_title(titulo)
    ax.set_ylabel(eixo_y)
    ax.set_xlabel("Configuração")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)

    for barra, valor in zip(barras, valores):
        if pd.notna(valor):
            ax.text(
                barra.get_x() + barra.get_width() / 2,
                barra.get_height(),
                f"{valor:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    salvar_fig(fig, caminho)


def gerar_graficos_modo(
    df: pd.DataFrame,
    modo: str,
    pasta_saida: Path,
):
    metricas = [
        (
            "latencia_media_media_execucoes",
            "Latência média (s)",
            "latencia_media",
        ),
        (
            "latencia_p95_media_execucoes",
            "Latência p95 (s)",
            "latencia_p95",
        ),
        (
            "throughput_sucesso_media_execucoes",
            "Throughput de sucesso (req/s)",
            "throughput",
        ),
        (
            "tempo_espera_middleware_media_media_execucoes",
            "Tempo médio de espera no middleware (s)",
            "espera_middleware",
        ),
        (
            "tempo_backend_media_media_execucoes",
            "Tempo médio de backend (s)",
            "tempo_backend",
        ),
        (
            "gpu_busy_percent_max_media_execucoes",
            "Uso máximo médio de GPU (%)",
            "gpu_max",
        ),
        (
            "vram_used_percent_max_media_execucoes",
            "Uso máximo médio de VRAM (%)",
            "vram_max",
        ),
    ]

    for perfil in ORDEM_PERFIS:
        df_perfil = df[df["perfil"] == perfil].copy()

        if df_perfil.empty:
            continue

        for coluna, eixo_y, sufixo in metricas:
            if coluna not in df_perfil.columns:
                continue

            titulo = f"{modo.upper()} - perfil {LABEL_PERFIL.get(perfil, perfil)} - {eixo_y}"
            nome_arquivo = f"grafico_{modo}_{perfil}_{sufixo}.png"

            grafico_barras(
                df=df_perfil,
                coluna_valor=coluna,
                titulo=titulo,
                eixo_y=eixo_y,
                caminho=pasta_saida / nome_arquivo,
            )


def formatar_resumo_burst(df: pd.DataFrame) -> pd.DataFrame:
    df = preparar_ordem(df).sort_values(["perfil_ordem", "target", "estrategia_ordem"]).copy()

    saida = pd.DataFrame()

    saida["Perfil"] = df["perfil"].map(LABEL_PERFIL).fillna(df["perfil"])
    saida["Carga"] = "Burst c" + df["burst_c"].fillna(0).astype(int).astype(str)
    saida["Alvo"] = df["target"].map(LABEL_TARGET).fillna(df["target"])
    saida["Estratégia"] = df["estrategia"].map(LABEL_ESTRATEGIA).fillna(df["estrategia"])
    saida["Exec."] = df["execucoes"]
    saida["Req."] = df["total_requisicoes_media_execucoes"]
    saida["Sucessos"] = df["sucessos_media_execucoes"]
    saida["Erros"] = df["erros_media_execucoes"]
    saida["Sucesso (%)"] = df["taxa_sucesso_media_execucoes"] * 100
    saida["Lat. média (s)"] = df["latencia_media_media_execucoes"]
    saida["p95 (s)"] = df["latencia_p95_media_execucoes"]
    saida["Throughput"] = df["throughput_sucesso_media_execucoes"]
    saida["Espera (s)"] = df["tempo_espera_middleware_media_media_execucoes"]
    saida["Backend (s)"] = df["tempo_backend_media_media_execucoes"]
    saida["GPU máx. (%)"] = df["gpu_busy_percent_max_media_execucoes"]
    saida["VRAM máx. (%)"] = df["vram_used_percent_max_media_execucoes"]

    return arredondar_tabela(saida)


def formatar_resumo_open_loop(df: pd.DataFrame) -> pd.DataFrame:
    df = preparar_ordem(df).sort_values(
        ["perfil_ordem", "open_loop_rate", "target", "estrategia_ordem"]
    ).copy()

    saida = pd.DataFrame()

    saida["Perfil"] = df["perfil"].map(LABEL_PERFIL).fillna(df["perfil"])
    saida["Taxa"] = df["open_loop_rate"]
    saida["Duração (s)"] = df["open_loop_duration"]
    saida["Req. teóricas"] = df["open_loop_total_teorico"]
    saida["Alvo"] = df["target"].map(LABEL_TARGET).fillna(df["target"])
    saida["Estratégia"] = df["estrategia"].map(LABEL_ESTRATEGIA).fillna(df["estrategia"])
    saida["Exec."] = df["execucoes"]
    saida["Req."] = df["total_requisicoes_media_execucoes"]
    saida["Sucessos"] = df["sucessos_media_execucoes"]
    saida["Erros"] = df["erros_media_execucoes"]
    saida["Sucesso (%)"] = df["taxa_sucesso_media_execucoes"] * 100
    saida["Lat. média (s)"] = df["latencia_media_media_execucoes"]
    saida["p95 (s)"] = df["latencia_p95_media_execucoes"]
    saida["Throughput"] = df["throughput_sucesso_media_execucoes"]
    saida["Espera (s)"] = df["tempo_espera_middleware_media_media_execucoes"]
    saida["Backend (s)"] = df["tempo_backend_media_media_execucoes"]
    saida["GPU máx. (%)"] = df["gpu_busy_percent_max_media_execucoes"]
    saida["VRAM máx. (%)"] = df["vram_used_percent_max_media_execucoes"]

    return arredondar_tabela(saida)


def formatar_ranking(df: pd.DataFrame, modo: str) -> pd.DataFrame:
    df = preparar_ordem(df).copy()

    if modo == "burst":
        df = df.sort_values(
            ["perfil_ordem", "ranking_latencia_media", "ranking_p95", "ranking_throughput"]
        )
    else:
        df = df.sort_values(
            ["perfil_ordem", "open_loop_rate", "ranking_latencia_media", "ranking_p95", "ranking_throughput"]
        )

    saida = pd.DataFrame()
    saida["Perfil"] = df["perfil"].map(LABEL_PERFIL).fillna(df["perfil"])

    if modo == "burst":
        saida["Carga"] = "Burst c" + df["burst_c"].fillna(0).astype(int).astype(str)
    else:
        saida["Taxa"] = df["open_loop_rate"]
        saida["Duração (s)"] = df["open_loop_duration"]

    saida["Estratégia"] = df["estrategia"].map(LABEL_ESTRATEGIA).fillna(df["estrategia"])
    saida["Sucessos"] = df["sucessos_media_execucoes"]
    saida["Erros"] = df["erros_media_execucoes"]
    saida["Lat. média (s)"] = df["latencia_media_media_execucoes"]
    saida["p95 (s)"] = df["latencia_p95_media_execucoes"]
    saida["Throughput"] = df["throughput_sucesso_media_execucoes"]
    saida["Rank lat."] = df["ranking_latencia_media"]
    saida["Rank p95"] = df["ranking_p95"]
    saida["Rank thr."] = df["ranking_throughput"]

    return arredondar_tabela(saida)


def arredondar_tabela(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if col in ["Exec.", "Req.", "Sucessos", "Erros", "Duração (s)", "Req. teóricas"]:
                df[col] = df[col].round(0)
            elif "Rank" in col:
                df[col] = df[col].round(0)
            elif "Sucesso" in col:
                df[col] = df[col].round(1)
            else:
                df[col] = df[col].round(3)

    return df


def escrever_latex_tabela(
    df: pd.DataFrame,
    caminho: Path,
    caption: str,
    label: str,
):
    caminho.parent.mkdir(parents=True, exist_ok=True)

    latex_corpo = df.to_latex(
        index=False,
        escape=False,
        float_format="%.3f",
    )

    texto = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"{latex_corpo}"
        "}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}\n"
    )

    caminho.write_text(texto, encoding="utf-8")


def escrever_tabela_configuracao(caminho: Path, modelo_label: str):
    dados = pd.DataFrame(
        [
            ["Modelo", modelo_label],
            ["Servidor de inferência", "LM Studio local"],
            ["MCP", "4"],
            ["Modo burst", "50 requisições concorrentes"],
            ["Perfis burst", "curto, médio e longo"],
            ["Modo open-loop curto", "10 req/s por 60s"],
            ["Modo open-loop médio", "1 req/s por 60s"],
            ["Modo open-loop longo", "0,3 req/s por 180s"],
            ["Repetições por cenário", "3"],
            ["Timeout cliente", "300s"],
            ["Timeout backend no middleware", "240s"],
            ["Estratégias", "direto, pass-through, semáforo, FIFO, despacho agrupado com janela fixa e despacho adaptativo baseado na fila"],
        ],
        columns=["Item", "Configuração"],
    )

    escrever_latex_tabela(
        dados,
        caminho,
        "Configuração final da bateria experimental V3.",
        "tab:configuracao_final_v3",
    )


def escrever_resumo_textual(
    caminho: Path,
    burst: pd.DataFrame,
    open_loop: pd.DataFrame,
    alertas: pd.DataFrame,
):
    linhas = []

    linhas.append("RESUMO AUTOMÁTICO - BATERIA FINAL LIMPA V3")
    linhas.append("=" * 60)
    linhas.append("")

    total_execucoes = 0

    if not burst.empty:
        total_execucoes += int(burst["execucoes"].sum())

    if not open_loop.empty:
        total_execucoes += int(open_loop["execucoes"].sum())

    linhas.append(f"Execuções consolidadas somadas: {total_execucoes}")
    linhas.append("")

    if alertas.empty:
        linhas.append("Alertas: nenhum alerta registrado.")
    else:
        linhas.append(f"Alertas: {len(alertas)} linhas em alertas_v3.csv.")
    linhas.append("")

    linhas.append("Principais leituras sugeridas:")
    linhas.append("- A bateria final V3 combina dois regimes: burst e open-loop.")
    linhas.append("- No burst, todas as estratégias foram avaliadas com 50 requisições concorrentes.")
    linhas.append("- No open-loop, as taxas foram ajustadas por perfil para evitar carga artificialmente extrema.")
    linhas.append("- A ausência de erros/timeouts permite usar a V3 como bateria principal do Capítulo 5.")
    linhas.append("- Os testes diagnósticos anteriores podem ser descritos como etapa de calibração do timeout.")
    linhas.append("")

    linhas.append("Melhores estratégias por latência média no burst:")
    for perfil in ORDEM_PERFIS:
        sub = burst[(burst["perfil"] == perfil) & (burst["target"] == "middleware")].copy()
        if sub.empty:
            continue

        sub = sub.sort_values("latencia_media_media_execucoes")
        melhor = sub.iloc[0]
        linhas.append(
            f"- {LABEL_PERFIL[perfil]}: {LABEL_ESTRATEGIA.get(melhor['estrategia'], melhor['estrategia'])} "
            f"({melhor['latencia_media_media_execucoes']:.3f}s)"
        )

    linhas.append("")
    linhas.append("Melhores estratégias por latência média no open-loop:")
    for perfil in ORDEM_PERFIS:
        sub = open_loop[(open_loop["perfil"] == perfil) & (open_loop["target"] == "middleware")].copy()
        if sub.empty:
            continue

        sub = sub.sort_values("latencia_media_media_execucoes")
        melhor = sub.iloc[0]
        linhas.append(
            f"- {LABEL_PERFIL[perfil]}: {LABEL_ESTRATEGIA.get(melhor['estrategia'], melhor['estrategia'])} "
            f"({melhor['latencia_media_media_execucoes']:.3f}s)"
        )

    caminho.write_text("\n".join(linhas), encoding="utf-8")


def copiar_csv_compacto(df: pd.DataFrame, caminho: Path):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pasta",
        default=None,
        help="Pasta resultados_bateria_final_limpa_v3_*. Se omitida, usa a mais recente.",
    )

    parser.add_argument(
        "--modelo-label",
        default="gemma-4-e4b",
        help="Nome do modelo para aparecer na tabela de configuração.",
    )

    args = parser.parse_args()

    pasta = Path(args.pasta) if args.pasta else encontrar_pasta_mais_recente()
    analise = pasta / "analise_v3"

    print(f"[INFO] Usando pasta: {pasta}")
    print(f"[INFO] Usando análise: {analise}")

    burst = carregar_csv(analise / "resumo_burst_v3.csv")
    open_loop = carregar_csv(analise / "resumo_open_loop_v3.csv")
    ranking_burst = carregar_csv(analise / "ranking_burst_middleware_v3.csv")
    ranking_open_loop = carregar_csv(analise / "ranking_open_loop_middleware_v3.csv")
    comparacao_burst = carregar_csv(analise / "comparacao_burst_com_direto_v3.csv")
    comparacao_open_loop = carregar_csv(analise / "comparacao_open_loop_com_direto_v3.csv")
    alertas = carregar_csv(analise / "alertas_v3.csv")

    saida = pasta / "graficos_e_tabelas_v3"
    saida.mkdir(exist_ok=True)

    print("[INFO] Gerando gráficos burst...")
    gerar_graficos_modo(burst, "burst", saida)

    print("[INFO] Gerando gráficos open-loop...")
    gerar_graficos_modo(open_loop, "open_loop", saida)

    print("[INFO] Gerando tabelas compactas...")
    tabela_burst = formatar_resumo_burst(burst)
    tabela_open_loop = formatar_resumo_open_loop(open_loop)
    tabela_ranking_burst = formatar_ranking(ranking_burst, "burst")
    tabela_ranking_open_loop = formatar_ranking(ranking_open_loop, "open_loop")

    copiar_csv_compacto(tabela_burst, saida / "tabela_burst_compacta.csv")
    copiar_csv_compacto(tabela_open_loop, saida / "tabela_open_loop_compacta.csv")
    copiar_csv_compacto(tabela_ranking_burst, saida / "tabela_ranking_burst_compacta.csv")
    copiar_csv_compacto(tabela_ranking_open_loop, saida / "tabela_ranking_open_loop_compacta.csv")

    escrever_latex_tabela(
        tabela_burst,
        saida / "tabela_burst_v3.tex",
        "Resultados consolidados do regime burst na bateria final V3.",
        "tab:resultados_burst_v3",
    )

    escrever_latex_tabela(
        tabela_open_loop,
        saida / "tabela_open_loop_v3.tex",
        "Resultados consolidados do regime open-loop na bateria final V3.",
        "tab:resultados_open_loop_v3",
    )

    escrever_latex_tabela(
        tabela_ranking_burst,
        saida / "tabela_ranking_burst_v3.tex",
        "Ranking das estratégias do middleware no regime burst.",
        "tab:ranking_burst_v3",
    )

    escrever_latex_tabela(
        tabela_ranking_open_loop,
        saida / "tabela_ranking_open_loop_v3.tex",
        "Ranking das estratégias do middleware no regime open-loop.",
        "tab:ranking_open_loop_v3",
    )

    escrever_tabela_configuracao(
        saida / "tabela_configuracao_final_v3.tex",
        args.modelo_label,
    )

    if not alertas.empty:
        alertas_formatado = alertas.copy()
        escrever_latex_tabela(
            alertas_formatado,
            saida / "tabela_alertas_v3.tex",
            "Alertas registrados na bateria final V3.",
            "tab:alertas_v3",
        )
    else:
        (saida / "tabela_alertas_v3.txt").write_text(
            "Nenhum alerta registrado na bateria final V3.\n",
            encoding="utf-8",
        )

    copiar_csv_compacto(comparacao_burst, saida / "comparacao_burst_com_direto_v3.csv")
    copiar_csv_compacto(comparacao_open_loop, saida / "comparacao_open_loop_com_direto_v3.csv")

    escrever_resumo_textual(
        saida / "resumo_interpretacao_v3.txt",
        burst,
        open_loop,
        alertas,
    )

    arquivos = sorted(saida.iterdir())

    print("\n[OK] Gráficos e tabelas gerados em:")
    print(saida)
    print("\nArquivos gerados:")
    for arq in arquivos:
        print(f"- {arq}")

    print("\n[PRÓXIMO PASSO]")
    print("Abra a pasta graficos_e_tabelas_v3 e confira os PNGs principais.")


if __name__ == "__main__":
    main()