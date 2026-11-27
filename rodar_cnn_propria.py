"""Etapa 1: treina os experimentos da CNN própria, o modelo final e avalia no teste.

Exemplos:
    python rodar_cnn_propria.py --rapido                 # valida o pipeline (poucos dados, 2 épocas)
    python rodar_cnn_propria.py                          # roda baseline e E1-E7 (os já feitos são pulados)
    python rodar_cnn_propria.py --experimentos baseline E1_sem_bn
    python rodar_cnn_propria.py --final                  # treina ARQ_FINAL (definida em src/experimentos.py)
    python rodar_cnn_propria.py --teste                  # avalia no teste o melhor modelo pela validação
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import analise
from src.config import descrever_hardware
from src.dados import preparar_conjuntos
from src.experimentos import (ARQ_BASE, ARQ_FINAL, EXPERIMENTOS_CNN, TREINO_CNN,
                              carregadores_cnn, carregar_resultados, configuracao_treino,
                              executar_cnn, pasta_cnn, selecionar_cnn, avaliar_no_teste)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rapido", action="store_true", help="modo rápido para validar o pipeline")
    parser.add_argument("--forcar", action="store_true", help="refaz experimentos já concluídos")
    parser.add_argument("--experimentos", nargs="*", default=None,
                        help="experimentos a rodar (padrão: todos); use --experimentos sem nomes para nenhum")
    parser.add_argument("--final", action="store_true", help="treina a configuração ARQ_FINAL")
    parser.add_argument("--teste", action="store_true",
                        help="avalia no teste o modelo de maior acurácia de validação")
    args = parser.parse_args()

    print(descrever_hardware())
    conjuntos = preparar_conjuntos(args.rapido)
    print("Conjuntos:", conjuntos.resumo())
    treino = configuracao_treino(TREINO_CNN, args.rapido)
    carregadores = carregadores_cnn(conjuntos, treino["batch_size"])
    pasta = pasta_cnn(args.rapido)

    nomes = list(EXPERIMENTOS_CNN) if args.experimentos is None else args.experimentos
    for nome in nomes:
        executar_cnn(nome, EXPERIMENTOS_CNN[nome], carregadores, treino, args.rapido, args.forcar)

    if args.final:
        if ARQ_FINAL == ARQ_BASE:
            raise SystemExit("ARQ_FINAL é igual ao baseline: defina-a em src/experimentos.py.")
        executar_cnn("final", ARQ_FINAL, carregadores, treino, args.rapido, args.forcar)

    resultados = carregar_resultados(pasta)
    if not resultados:
        return
    tabela = analise.tabela_cnn(resultados)
    analise.salvar_tabela(tabela, pasta / "tabela_experimentos")
    print("\n", tabela.round(4).to_string())

    figuras = pasta / "figuras"
    for nome, r in resultados.items():
        plt.close(analise.plotar_curvas(r, figuras / f"curvas_{nome}.pdf"))
    plt.close(analise.plotar_comparacao_val(resultados, figuras / "comparacao_acc_val.pdf"))
    plt.close(analise.plotar_parametros_vs_acuracia(tabela, arquivo=figuras / "parametros_vs_acuracia.pdf"))

    selecionado = selecionar_cnn(resultados)
    print(f"\nSelecionado pela validação: {selecionado} "
          f"({100 * resultados[selecionado]['melhor_acc_val']:.2f}%)")

    if args.teste:
        teste = avaliar_no_teste(resultados[selecionado], pasta, carregadores["teste"], conjuntos.y_teste)
        plt.close(analise.plotar_matriz_confusao(
            teste["matriz_confusao"], f"{selecionado}: teste (acc = {100 * teste['acuracia_teste']:.2f}%)",
            figuras / f"matriz_confusao_{selecionado}.pdf"))
        print(analise.pares_mais_confundidos(teste["matriz_confusao"]).to_string(index=False))


if __name__ == "__main__":
    main()
