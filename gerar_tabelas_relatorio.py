"""Gera TemplateRelatorio/tabelas_experimentos.tex a partir dos resultados salvos (resultados/*).

Uso:
    python gerar_tabelas_relatorio.py            # resultados reais
    python gerar_tabelas_relatorio.py --rapido   # resultados do modo rápido (só para testar)
"""
import argparse

import numpy as np

from src.config import CLASSES, RAIZ, descrever_hardware
from src.experimentos import (ARQUITETURAS_TL, RESOLUCAO_TL, carregar_resultados, carregar_teste,
                              pasta_cnn, pasta_tl, selecionar_cnn, selecionar_tl)
from src.modelos import ARQ_BASE, normalizar_arquitetura

SAIDA = RAIZ / "TemplateRelatorio" / "tabelas_experimentos.tex"

ROTULOS_CNN = {"baseline": "Baseline", "E1_sem_bn": "E1", "E2_largura_metade": "E2",
               "E3_largura_dobro": "E3", "E4_profundidade": "E4", "E5_gap": "E5",
               "E6_residual": "E6", "E7_dropout_espacial": "E7", "final": "Final"}
DESCRICOES_CNN = {
    "baseline": "3 blocos (32-64-128), 2 conv/bloco, BN, FC 256",
    "E1_sem_bn": "Sem Batch Normalization",
    "E2_largura_metade": r"Largura $\times0{,}5$ (16-32-64 filtros)",
    "E3_largura_dobro": r"Largura $\times2$ (64-128-256 filtros)",
    "E4_profundidade": "Profundidade: 3 conv/bloco (9 conv no total)",
    "E5_gap": r"\textit{Global Average Pooling} no lugar do Flatten",
    "E6_residual": r"Conexões residuais (3 atalhos conv $1\times1$)",
    "E7_dropout_espacial": "Dropout espacial (0,1) ao fim de cada bloco",
}
ROTULOS_ARQ = {"resnet18": "ResNet18", "resnet50": "ResNet50", "mobilenet_v2": "MobileNetV2",
               "efficientnet_b0": "EfficientNet-B0"}
ROTULOS_EST = {"congelado": "Congelado", "parcial": "Parcial", "completo": "Completo", "do_zero": "Do zero"}
CAMADAS_EST = {
    "resnet18": {"congelado": r"apenas \texttt{fc}", "parcial": r"\texttt{layer4} + \texttt{fc}"},
    "mobilenet_v2": {"congelado": r"apenas \texttt{classifier}",
                     "parcial": r"\texttt{features[14:19]} + \texttt{classifier}"},
}


# formatação 
def inteiro(n):
    return f"{n:,}".replace(",", r"\,")


def decimal(x, casas=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    texto = f"{x:.{casas}f}".replace(".", ",")
    return "$-$" + texto[1:] if texto.startswith("-") else texto


def sinal(x, casas=1):
    return f"${x:+.{casas}f}$".replace(".", "{,}").replace("+0{,}0$", "0{,}0$")


def negrito(texto, condicao):
    return rf"\textbf{{{texto}}}" if condicao else texto


def descrever_final(arq):
    arq = normalizar_arquitetura(arq)
    partes = []
    for chave, valor in arq.items():
        if ARQ_BASE[chave] == valor:
            continue
        if chave == "canais":
            partes.append("filtros " + "-".join(map(str, valor)))
        elif chave == "convs_por_bloco":
            partes.append(f"{valor} conv/bloco")
        elif chave == "batch_norm":
            partes.append("sem BN" if not valor else "com BN")
        elif chave == "residual":
            partes.append("residual" if valor else "sem residual")
        elif chave == "pooling_final":
            partes.append("GAP" if valor == "gap" else "Flatten")
        elif chave == "dropout_espacial":
            partes.append(f"dropout espacial {valor}".replace(".", ","))
        else:
            partes.append(f"{chave}={valor}".replace("_", r"\_"))
    return "Combinação: " + " + ".join(partes)


# tabelas fixas
def tabela_baseline():
    return r"""\begin{table}[H]
\centering
\caption{Arquitetura \textit{baseline} da CNN própria. Entrada $32\times32\times3$; convoluções com \textit{padding} \textit{same}, sem bias (seguidas de BN).}
\label{tab:baseline}
\begin{tabular}{llcr}
\toprule
\textbf{Bloco} & \textbf{Camada} & \textbf{Saída} & \textbf{Parâmetros} \\
\midrule
\multirow{3}{*}{1} & Conv $3\times3$, 32 filtros + BN + ReLU & $32\times32\times32$ & 928 \\
                   & Conv $3\times3$, 32 filtros + BN + ReLU & $32\times32\times32$ & 9\,280 \\
                   & MaxPool $2\times2$                      & $16\times16\times32$ & 0 \\
\midrule
\multirow{3}{*}{2} & Conv $3\times3$, 64 filtros + BN + ReLU & $16\times16\times64$ & 18\,560 \\
                   & Conv $3\times3$, 64 filtros + BN + ReLU & $16\times16\times64$ & 36\,992 \\
                   & MaxPool $2\times2$                      & $8\times8\times64$   & 0 \\
\midrule
\multirow{3}{*}{3} & Conv $3\times3$, 128 filtros + BN + ReLU & $8\times8\times128$ & 73\,984 \\
                   & Conv $3\times3$, 128 filtros + BN + ReLU & $8\times8\times128$ & 147\,712 \\
                   & MaxPool $2\times2$                       & $4\times4\times128$ & 0 \\
\midrule
\multirow{3}{*}{Classif.} & Flatten                        & 2\,048 & 0 \\
                          & FC 256 + ReLU + Dropout (0,5)  & 256    & 524\,544 \\
                          & FC 10 (softmax na perda)       & 10     & 2\,570 \\
\midrule
\multicolumn{3}{l}{\textbf{Total} (extrator: 287\,456; classificador: 527\,114)} & \textbf{814\,570} \\
\bottomrule
\end{tabular}
\end{table}
"""


def tabela_hiperparametros():
    hw = descrever_hardware()
    res = f"${RESOLUCAO_TL}\\times{RESOLUCAO_TL}$"
    return rf"""\begin{{table}}[H]
\centering
\caption{{Hiperparâmetros de treinamento (fixos em todos os experimentos de cada etapa) e ambiente de execução.}}
\label{{tab:hiperparametros}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lll}}
\toprule
\textbf{{Hiperparâmetro}} & \textbf{{CNN própria}} & \textbf{{\textit{{Transfer learning}}}} \\
\midrule
Função de perda          & Entropia cruzada & Entropia cruzada \\
Otimizador               & SGD (Nesterov), momentum 0,9 & SGD (Nesterov), momentum 0,9 \\
\textit{{Weight decay}} (L2) & $5\times10^{{-4}}$ & $5\times10^{{-4}}$ \\
Taxa de aprendizado inicial & 0,05 & 0,01 \\
Redução da taxa          & \textit{{warmup}} linear (2 épocas) + cosseno & \textit{{warmup}} linear (1 época) + cosseno \\
Tamanho do \textit{{batch}} & 128 & 128 \\
Épocas                   & 40 & 10 \\
Resolução de entrada     & $32\times32$ & {res} (redimensionamento bilinear) \\
Normalização             & Z-score (estatísticas do treino) & Média/desvio do ImageNet \\
\textit{{Data augmentation}} & \multicolumn{{2}}{{l}}{{Recorte aleatório (\textit{{padding}} 4) + espelhamento horizontal}} \\
Seleção do modelo        & \multicolumn{{2}}{{l}}{{Época de maior acurácia de validação}} \\
Divisão dos dados        & \multicolumn{{2}}{{l}}{{45\,000 treino / 5\,000 validação (estratificada) / 10\,000 teste}} \\
\midrule
\textit{{Hardware}}       & \multicolumn{{2}}{{l}}{{{hw['processador']} (GPU integrada via PyTorch MPS), 16 GB de memória unificada}} \\
\textit{{Software}}       & \multicolumn{{2}}{{l}}{{Python {hw['python']}, PyTorch {hw['pytorch']}, torchvision {hw['torchvision']}}} \\
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


# tabelas de resultados
def tabela_cnn(resultados):
    base = resultados["baseline"]["parametros"]["total"] if "baseline" in resultados else None
    melhor = max(r["melhor_acc_val"] for r in resultados.values())
    linhas = []
    for nome, r in resultados.items():
        p = r["parametros"]["total"]
        delta = "--" if nome == "baseline" or base is None else sinal(100 * (p / base - 1))
        desc = DESCRICOES_CNN.get(nome) or descrever_final(r["arquitetura"])
        acc = 100 * r["melhor_acc_val"]
        gap = 100 * (r["acc_treino_na_melhor_epoca"] - r["melhor_acc_val"])
        if nome == "final":
            linhas.append(r"\midrule")
        linhas.append(" & ".join([
            ROTULOS_CNN.get(nome, nome), desc, inteiro(p), delta,
            negrito(decimal(acc), r["melhor_acc_val"] == melhor),
            str(r["melhor_epoca"]), decimal(gap), decimal(r["tempo_medio_epoca_s"], 1),
            decimal(r["inferencia_ms_por_imagem"], 3)]) + r" \\")
    corpo = "\n".join(linhas)
    return rf"""\begin{{table}}[H]
\centering
\caption{{Experimentos arquiteturais da CNN própria (conjunto de validação). Cada variante E1--E7 altera uma única característica do \textit{{baseline}}. Gap: acurácia de treino menos acurácia de validação na época selecionada. Em negrito, a maior acurácia de validação.}}
\label{{tab:experimentos}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrccccc}}
\toprule
\textbf{{Exp.}} & \textbf{{Modificação}} & \textbf{{Parâmetros}} & \textbf{{$\Delta$ (\%)}} & \textbf{{Acc. val. (\%)}} & \textbf{{Época}} & \textbf{{Gap (pp)}} & \textbf{{Tempo/época (s)}} & \textbf{{Inferência (ms/img)}} \\
\midrule
{corpo}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def tabela_tl(resultados, selecionados):
    linhas = []
    arquiteturas = [a for a in ARQUITETURAS_TL if any(r["arquitetura"] == a for r in resultados.values())]
    for i, arq in enumerate(arquiteturas):
        rs = [r for r in resultados.values() if r["arquitetura"] == arq]
        rs.sort(key=lambda r: list(ROTULOS_EST).index(r["estrategia"]))
        if i:
            linhas.append(r"\midrule")
        for j, r in enumerate(rs):
            est = r["estrategia"]
            camadas = CAMADAS_EST.get(arq, {}).get(est, "todas" if est == "completo" else "todas (sem pré-treino)")
            escolhido = selecionados.get(arq) == r["nome"]
            linhas.append(" & ".join([
                rf"\multirow{{{len(rs)}}}{{*}}{{{ROTULOS_ARQ[arq]}}}" if j == 0 else "",
                negrito(ROTULOS_EST[est], escolhido), camadas,
                inteiro(r["parametros"]["treinaveis"]),
                negrito(decimal(100 * r["melhor_acc_val"]), escolhido),
                str(r["melhor_epoca"]),
                decimal(100 * (r["acc_treino_na_melhor_epoca"] - r["melhor_acc_val"])),
                decimal(r["tempo_medio_epoca_s"], 1),
                decimal(r["inferencia_ms_por_imagem"], 3)]) + r" \\")
    corpo = "\n".join(linhas)
    res = next(iter(resultados.values())).get("resolucao", RESOLUCAO_TL)
    return rf"""\begin{{table}}[H]
\centering
\caption{{Estratégias de \textit{{transfer learning}} (conjunto de validação; entrada ${res}\times{res}$). Pesos pré-treinados no ImageNet e última camada substituída por FC de 10 saídas. Em negrito, a estratégia selecionada para cada arquitetura (entre as pré-treinadas).}}
\label{{tab:transfer}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllrccccc}}
\toprule
\textbf{{Arquitetura}} & \textbf{{Estratégia}} & \textbf{{Camadas treinadas}} & \textbf{{Treináveis}} & \textbf{{Acc. val. (\%)}} & \textbf{{Época}} & \textbf{{Gap (pp)}} & \textbf{{Tempo/época (s)}} & \textbf{{Inferência (ms/img)}} \\
\midrule
{corpo}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def tabela_comparacao(itens):
    melhor = max(t["acuracia_teste"] for _, _, t in itens)
    linhas = []
    for rotulo, r, t in itens:
        res = r.get("resolucao", 32)
        linhas.append(" & ".join([
            rotulo, inteiro(r["parametros"]["total"]), f"${res}\\times{res}$",
            decimal(100 * r["melhor_acc_val"]),
            negrito(decimal(100 * t["acuracia_teste"]), t["acuracia_teste"] == melhor),
            decimal(r["tempo_total_treino_s"] / 60, 1),
            decimal(r["inferencia_ms_por_imagem"], 3)]) + r" \\")
    corpo = "\n".join(linhas)
    return rf"""\begin{{table}}[H]
\centering
\caption{{Comparação final no conjunto de teste (configurações selecionadas pela validação). Tempos medidos no mesmo \textit{{hardware}}.}}
\label{{tab:comparacao}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrccccc}}
\toprule
\textbf{{Modelo}} & \textbf{{Parâmetros}} & \textbf{{Resolução}} & \textbf{{Acc. val. (\%)}} & \textbf{{Acc. teste (\%)}} & \textbf{{Treino total (min)}} & \textbf{{Inferência (ms/img)}} \\
\midrule
{corpo}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def tabela_por_classe(itens):
    nomes = [rotulo for rotulo, _, _ in itens]
    recalls = {rotulo: np.diag(np.asarray(t["matriz_confusao"])) / np.asarray(t["matriz_confusao"]).sum(axis=1)
               for rotulo, _, t in itens}
    linhas = []
    for i, classe in enumerate(CLASSES):
        valores = [100 * recalls[n][i] for n in nomes]
        linhas.append(" & ".join([classe] + [negrito(decimal(v, 1), v == max(valores)) for v in valores]) + r" \\")
    medias = [100 * recalls[n].mean() for n in nomes]
    linhas.append(r"\midrule")
    linhas.append(" & ".join([r"\textbf{Média}"] + [decimal(v, 1) for v in medias]) + r" \\")
    cabecalho = " & ".join([r"\textbf{Classe}"] + [rf"\textbf{{{n}}}" for n in nomes])
    corpo = "\n".join(linhas)
    return rf"""\begin{{table}}[H]
\centering
\caption{{Acurácia por classe (\textit{{recall}}, \%) no conjunto de teste. Em negrito, o melhor modelo em cada classe.}}
\label{{tab:por_classe}}
\begin{{tabular}}{{l{"c" * len(nomes)}}}
\toprule
{cabecalho} \\
\midrule
{corpo}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapido", action="store_true")
    parser.add_argument("--saida", default=str(SAIDA))
    args = parser.parse_args()

    partes = ["% Gerado automaticamente por gerar_tabelas_relatorio.py a partir de resultados/. Não edite à mão.\n",
              tabela_baseline(), tabela_hiperparametros()]

    res_cnn = carregar_resultados(pasta_cnn(args.rapido))
    if res_cnn:
        partes.append(tabela_cnn(res_cnn))
    res_tl = carregar_resultados(pasta_tl(args.rapido))
    selecionados = selecionar_tl(res_tl, ARQUITETURAS_TL) if res_tl else {}
    if res_tl:
        partes.append(tabela_tl(res_tl, selecionados))

    itens = []
    if res_cnn:
        nome = selecionar_cnn(res_cnn)
        teste = carregar_teste(pasta_cnn(args.rapido), nome)
        if teste:
            itens.append(("CNN própria", res_cnn[nome], teste))
    for arq, nome in selecionados.items():
        teste = carregar_teste(pasta_tl(args.rapido), nome)
        if teste:
            rotulo = f"{ROTULOS_ARQ[arq]} ({ROTULOS_EST[res_tl[nome]['estrategia']].lower()})"
            itens.append((rotulo, res_tl[nome], teste))
    if itens:
        partes.append(tabela_comparacao(itens))
        partes.append(tabela_por_classe(itens))

    saida = RAIZ / args.saida if not args.saida.startswith("/") else args.saida
    open(saida, "w", encoding="utf-8").write("\n".join(partes))
    print(f"Tabelas escritas em {saida}")


if __name__ == "__main__":
    main()
