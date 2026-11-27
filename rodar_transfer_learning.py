"""Etapas 2 e 3: transfer learning (estratégias por arquitetura), teste e comparação final.

Exemplos:
    python rodar_transfer_learning.py --rapido
    python rodar_transfer_learning.py                                 # todas as arquiteturas/estratégias
    python rodar_transfer_learning.py --arquiteturas resnet18 --estrategias congelado completo
    python rodar_transfer_learning.py --teste                         # avalia no teste os selecionados
    python rodar_transfer_learning.py --comparar                      # CNN própria x pré-treinadas
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import analise
from src.config import descrever_hardware
from src.dados import preparar_conjuntos
from src.experimentos import (ARQUITETURAS_TL, RESOLUCAO_TL, TREINO_TL, avaliar_no_teste,
                              carregadores_tl, carregar_resultados, carregar_teste,
                              configuracao_treino, executar_tl, pasta_cnn, pasta_tl,
                              selecionar_cnn, selecionar_tl)
from src.modelos import ESTRATEGIAS


def comparar(rapido, selecionados_tl, resultados_tl):
    """Tabela e gráficos da comparação global no teste: CNN própria x arquiteturas pré-treinadas."""
    itens, matrizes = [], {}
    resultados_cnn = carregar_resultados(pasta_cnn(rapido))
    if resultados_cnn:
        nome_cnn = selecionar_cnn(resultados_cnn)
        teste = carregar_teste(pasta_cnn(rapido), nome_cnn)
        if teste:
            rotulo = f"CNN própria ({nome_cnn})"
            itens.append((rotulo, resultados_cnn[nome_cnn], teste))
            matrizes[rotulo] = teste["matriz_confusao"]
    for nome in selecionados_tl.values():
        teste = carregar_teste(pasta_tl(rapido), nome)
        if teste:
            itens.append((nome, resultados_tl[nome], teste))
            matrizes[nome] = teste["matriz_confusao"]
    if len(itens) < 2:
        print("Comparação: faltam resultados de teste (rode --teste aqui e no rodar_cnn_propria.py).")
        return

    pasta = pasta_tl(rapido)
    tabela = analise.tabela_comparacao_final(itens)
    analise.salvar_tabela(tabela, pasta / "comparacao_final")
    print("\n", tabela.round(4).to_string())
    por_classe = analise.acuracia_por_classe(matrizes)
    analise.salvar_tabela(por_classe, pasta / "acuracia_por_classe")
    print("\n", por_classe.round(2).to_string())
    for nome, m in matrizes.items():
        print(f"\n{nome}: pares mais confundidos\n", analise.pares_mais_confundidos(m).to_string(index=False))
    figuras = pasta / "figuras"
    plt.close(analise.plotar_custo_acuracia(tabela, figuras / "comparacao_custo_acuracia.pdf"))
    plt.close(analise.plotar_acuracia_por_classe(por_classe, figuras / "acuracia_por_classe.pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rapido", action="store_true")
    parser.add_argument("--forcar", action="store_true")
    parser.add_argument("--arquiteturas", nargs="+", default=ARQUITETURAS_TL)
    parser.add_argument("--estrategias", nargs="*", default=list(ESTRATEGIAS),
                        help="estratégias a treinar; use --estrategias sem nomes para nenhuma")
    parser.add_argument("--resolucao", type=int, default=None, help=f"padrão: {RESOLUCAO_TL}")
    parser.add_argument("--teste", action="store_true")
    parser.add_argument("--comparar", action="store_true")
    args = parser.parse_args()

    resolucao = args.resolucao or (64 if args.rapido else RESOLUCAO_TL)
    print(descrever_hardware())
    conjuntos = preparar_conjuntos(args.rapido)
    treino = configuracao_treino(TREINO_TL, args.rapido)
    carregadores = carregadores_tl(conjuntos, treino["batch_size"], resolucao)
    pasta = pasta_tl(args.rapido)

    for arq in args.arquiteturas:
        for est in args.estrategias:
            executar_tl(arq, est, carregadores, treino, resolucao, args.rapido, args.forcar)

    resultados = carregar_resultados(pasta)
    if not resultados:
        return
    tabela = analise.tabela_tl(resultados)
    analise.salvar_tabela(tabela, pasta / "tabela_estrategias")
    print("\n", tabela.round(4).to_string())
    arquiteturas = sorted({r["arquitetura"] for r in resultados.values()})
    for arq in arquiteturas:
        plt.close(analise.plotar_curvas_arquitetura(resultados, arq, pasta / "figuras" / f"curvas_{arq}.pdf"))

    selecionados = selecionar_tl(resultados, arquiteturas)
    for arq, nome in selecionados.items():
        print(f"{arq}: selecionado pela validação = {nome} ({100 * resultados[nome]['melhor_acc_val']:.2f}%)")

    if args.teste:
        for nome in selecionados.values():
            teste = avaliar_no_teste(resultados[nome], pasta, carregadores["teste"], conjuntos.y_teste)
            plt.close(analise.plotar_matriz_confusao(
                teste["matriz_confusao"], f"{nome}: teste (acc = {100 * teste['acuracia_teste']:.2f}%)",
                pasta / "figuras" / f"matriz_confusao_{nome}.pdf"))

    if args.comparar:
        comparar(args.rapido, selecionados, resultados)


if __name__ == "__main__":
    main()
