"""Código do trabalho prático de Visão Computacional (UFJF): classificação do CIFAR-10.

Módulos:
    config       caminhos, semente, dispositivo e informações de hardware
    dados        carregamento do CIFAR-10, divisão treino/validação, normalização e augmentation
    modelos      CNN própria configurável e modelos pré-treinados para transfer learning
    treino       laço de treinamento, avaliação e medição de tempo
    experimentos definição dos experimentos e execução com cache em disco
    analise      tabelas, gráficos e métricas para o relatório
"""
