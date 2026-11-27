# Classificação do CIFAR-10 com CNNs — Trabalho Prático de Visão Computacional (UFJF)

Estudo experimental com:

1. uma **CNN própria** (baseline + 7 modificações arquiteturais, uma por vez);
2. **transfer learning** com ResNet18 e MobileNetV2 pré-treinadas no ImageNet (backbone congelado, descongelamento parcial, fine-tuning completo e treino do zero);
3. **comparação global** no conjunto de teste.

## Estrutura

```
src/
  config.py        caminhos, semente, dispositivo (CUDA / Apple MPS / CPU), hardware
  dados.py         CIFAR-10, divisão estratificada 45k/5k, normalização, augmentation em GPU
  modelos.py       CNNPropria (configurável), modelos da torchvision e congelamento de camadas
  treino.py        laço de treino, avaliação, tempos de treino e inferência
  experimentos.py  definição dos experimentos, hiperparâmetros e execução com cache em disco
  analise.py       tabelas (CSV/LaTeX), gráficos (PDF), matriz de confusão, métricas por classe
rodar_cnn_propria.py        etapa 1 (linha de comando)
rodar_transfer_learning.py  etapas 2 e 3 (linha de comando)
01_cnn_propria.ipynb        análise da etapa 1 (usa src/)
02_transfer_learning.ipynb  análise das etapas 2 e 3 (usa src/)
split_indices.npz           índices fixos de treino/validação (mesmos em todos os experimentos)
resultados/                 resultado.json de cada experimento, tabelas e figuras
logs/                       saída dos treinamentos
TemplateRelatorio/          relatório (LaTeX)
```

## Como reproduzir

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Etapa 1: CNN própria
python rodar_cnn_propria.py --rapido          # opcional: valida o pipeline em ~1 min
python rodar_cnn_propria.py                   # baseline + E1..E7
python rodar_cnn_propria.py --experimentos --final --teste   # modelo final + avaliação no teste

# Etapas 2 e 3: transfer learning e comparação
python rodar_transfer_learning.py
python rodar_transfer_learning.py --estrategias --teste --comparar
```

O CIFAR-10 é baixado automaticamente em `data/` (ou extraia `cifar-10-python.tar` em `data/`).
Experimentos já concluídos não são refeitos (use `--forcar` para refazer). Os notebooks leem os
resultados salvos e geram as tabelas e figuras; se algum experimento ainda não existir, eles o treinam.

## Protocolo

- Divisão estratificada fixa: 45.000 treino / 5.000 validação (`split_indices.npz`, semente 42); teste (10.000) usado só na avaliação final.
- Seleção de todas as configurações pela acurácia de **validação**.
- Hiperparâmetros fixos em cada etapa (ver `src/experimentos.py`).
- Hardware utilizado: Apple M4 (GPU integrada via PyTorch MPS), 16 GB.
