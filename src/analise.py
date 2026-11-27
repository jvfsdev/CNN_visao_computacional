"""Tabelas, gráficos e métricas para o relatório. Os gráficos são salvos em PDF (vetorial)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import CLASSES
from .modelos import diferencas_para_base

# Tabelas


def _gap(r):
    if r.get("acc_treino_na_melhor_epoca") is None:
        return np.nan
    return 100 * (r["acc_treino_na_melhor_epoca"] - r["melhor_acc_val"])


def tabela_cnn(resultados):
    """Uma linha por experimento da CNN própria (dados de validação)."""
    linhas = []
    for nome, r in resultados.items():
        linhas.append({
            "experimento": nome,
            "mudança": diferencas_para_base(r["arquitetura"]),
            "parâmetros": r["parametros"]["total"],
            "acc val (%)": 100 * r["melhor_acc_val"],
            "época": r["melhor_epoca"],
            "gap treino-val (pp)": _gap(r),
            "tempo/época (s)": r["tempo_medio_epoca_s"],
            "inferência (ms/img)": r["inferencia_ms_por_imagem"],
        })
    return pd.DataFrame(linhas).set_index("experimento")


def tabela_tl(resultados):
    """Uma linha por combinação arquitetura/estratégia (dados de validação)."""
    linhas = []
    for r in resultados.values():
        linhas.append({
            "arquitetura": r["arquitetura"],
            "estratégia": r["estrategia"],
            "parâmetros": r["parametros"]["total"],
            "treináveis": r["parametros"]["treinaveis"],
            "acc val (%)": 100 * r["melhor_acc_val"],
            "época": r["melhor_epoca"],
            "gap treino-val (pp)": _gap(r),
            "tempo/época (s)": r["tempo_medio_epoca_s"],
            "inferência (ms/img)": r["inferencia_ms_por_imagem"],
        })
    return pd.DataFrame(linhas).set_index(["arquitetura", "estratégia"])


def tabela_comparacao_final(itens):
    """itens: lista de (rótulo, resultado_treino, resultado_teste)."""
    linhas = []
    for rotulo, treino, teste in itens:
        linhas.append({
            "modelo": rotulo,
            "acc teste (%)": 100 * teste["acuracia_teste"],
            "acc val (%)": 100 * treino["melhor_acc_val"],
            "parâmetros": treino["parametros"]["total"],
            "resolução": treino.get("resolucao", 32),
            "épocas": len(treino["historico"]["acc_val"]),
            "tempo/época (s)": treino["tempo_medio_epoca_s"],
            "tempo total treino (min)": treino["tempo_total_treino_s"] / 60,
            "inferência (ms/img)": treino["inferencia_ms_por_imagem"],
        })
    return pd.DataFrame(linhas).set_index("modelo")


FORMATOS = {"parâmetros": "{:,}", "treináveis": "{:,}", "acc val (%)": "{:.2f}", "acc teste (%)": "{:.2f}",
            "gap treino-val (pp)": "{:.2f}", "tempo/época (s)": "{:.1f}",
            "tempo total treino (min)": "{:.1f}", "inferência (ms/img)": "{:.4f}"}


def formatar(tabela):
    """Estilo para exibição no notebook."""
    return tabela.style.format({k: v for k, v in FORMATOS.items() if k in tabela.columns})


def salvar_tabela(tabela, caminho_sem_extensao):
    """Salva em CSV e em LaTeX (booktabs)."""
    caminho_sem_extensao.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(caminho_sem_extensao.with_suffix(".csv"))
    caminho_sem_extensao.with_suffix(".tex").write_text(
        tabela.to_latex(float_format="%.2f", escape=True))


# Gráficos


def _salvar(fig, arquivo):
    if arquivo is not None:
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(arquivo, bbox_inches="tight")
    return fig


def plotar_curvas(r, arquivo=None):
    """Perda e acurácia de treino e validação ao longo das épocas de um experimento."""
    h = r["historico"]
    epocas = range(1, len(h["perda_treino"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1.plot(epocas, h["perda_treino"], label="treino")
    ax1.plot(epocas, h["perda_val"], label="validação")
    ax1.set(xlabel="época", ylabel="perda", title=f"{r['nome']}: perda")
    ax2.plot(epocas, h["acc_treino"], label="treino")
    ax2.plot(epocas, h["acc_val"], label="validação")
    ax2.axvline(r["melhor_epoca"], color="gray", ls="--", lw=0.8, label="melhor época")
    ax2.set(xlabel="época", ylabel="acurácia", title=f"{r['nome']}: acurácia")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return _salvar(fig, arquivo)


def plotar_comparacao_val(resultados, arquivo=None, titulo="Acurácia de validação por época"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nome, r in resultados.items():
        ax.plot(range(1, len(r["historico"]["acc_val"]) + 1), r["historico"]["acc_val"], label=nome)
    ax.set(xlabel="época", ylabel="acurácia de validação", title=titulo)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _salvar(fig, arquivo)


def plotar_parametros_vs_acuracia(tabela, coluna_acc="acc val (%)", arquivo=None,
                                  titulo="Complexidade × desempenho"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for nome, linha in tabela.iterrows():
        rotulo = nome if isinstance(nome, str) else "_".join(nome)
        ax.scatter(linha["parâmetros"], linha[coluna_acc])
        ax.annotate(rotulo, (linha["parâmetros"], linha[coluna_acc]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="número de parâmetros (escala log)", ylabel=coluna_acc.replace("acc", "acurácia"),
           title=titulo)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _salvar(fig, arquivo)


def plotar_curvas_arquitetura(resultados, arquitetura, arquivo=None):
    """Transfer learning: validação (linha cheia) e treino (tracejada) de cada estratégia."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in resultados.values():
        if r["arquitetura"] != arquitetura:
            continue
        h = r["historico"]
        epocas = range(1, len(h["acc_val"]) + 1)
        linha, = ax1.plot(epocas, h["perda_val"], label=r["estrategia"])
        ax1.plot(epocas, h["perda_treino"], ls="--", color=linha.get_color(), alpha=0.6)
        ax2.plot(epocas, h["acc_val"], label=r["estrategia"], color=linha.get_color())
        ax2.plot(epocas, h["acc_treino"], ls="--", color=linha.get_color(), alpha=0.6)
    ax1.set(xlabel="época", ylabel="perda", title=f"{arquitetura}: perda (-- treino)")
    ax2.set(xlabel="época", ylabel="acurácia", title=f"{arquitetura}: acurácia (-- treino)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _salvar(fig, arquivo)


def plotar_matriz_confusao(matriz, titulo, arquivo=None, classes=CLASSES):
    """Linhas = classe real, colunas = classe predita. Cores e % normalizadas por linha."""
    matriz = np.asarray(matriz)
    normalizada = matriz / matriz.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(normalizada, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            cor = "white" if normalizada[i, j] > 0.5 else "black"
            ax.text(j, i, f"{100 * normalizada[i, j]:.1f}%\n{matriz[i, j]}",
                    ha="center", va="center", fontsize=7, color=cor)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="classe predita", ylabel="classe real", title=titulo)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return _salvar(fig, arquivo)


def acuracia_por_classe(matrizes, classes=CLASSES):
    """DataFrame (classes x modelos) com o recall de cada classe, em %."""
    return pd.DataFrame({nome: 100 * np.diag(np.asarray(m)) / np.asarray(m).sum(axis=1)
                         for nome, m in matrizes.items()}, index=classes)


def plotar_acuracia_por_classe(por_classe, arquivo=None):
    fig, ax = plt.subplots(figsize=(11, 4))
    por_classe.plot.bar(ax=ax, width=0.8)
    ax.set(ylabel="acurácia por classe (%)", title="Desempenho por classe no teste",
           ylim=(max(0, por_classe.values.min() - 10), 100))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xticklabels(por_classe.index, rotation=45, ha="right")
    fig.tight_layout()
    return _salvar(fig, arquivo)


def plotar_custo_acuracia(tabela_final, arquivo=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for nome, linha in tabela_final.iterrows():
        for ax, x in ((ax1, linha["parâmetros"]), (ax2, linha["inferência (ms/img)"])):
            ax.scatter(x, linha["acc teste (%)"], s=60)
            ax.annotate(nome, (x, linha["acc teste (%)"]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
    ax1.set(xscale="log", xlabel="parâmetros (escala log)", ylabel="acurácia de teste (%)",
            title="Acurácia × nº de parâmetros")
    ax2.set(xscale="log", xlabel="inferência (ms/imagem, escala log)", ylabel="acurácia de teste (%)",
            title="Acurácia × tempo de inferência")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _salvar(fig, arquivo)


def pares_mais_confundidos(matriz, classes=CLASSES, k=5):
    matriz = np.asarray(matriz)
    erros = [(int(matriz[i, j]), classes[i], classes[j])
             for i in range(len(classes)) for j in range(len(classes)) if i != j]
    return pd.DataFrame(sorted(erros, reverse=True)[:k], columns=["erros", "real", "predita"])
