"""Definição dos experimentos e execução com cache em disco (um experimento concluído não é refeito)."""
import json

import torch

from .config import CLASSES, DEVICE, SEED, pasta_resultados
from .dados import DESVIO_IMAGENET, MEDIA_IMAGENET, CarregadorGPU, estatisticas_normalizacao
from .modelos import (ARQ_BASE, ESTRATEGIAS, CNNPropria, criar_modelo_tl, nome_pesos,
                      normalizar_arquitetura, variante)
from .treino import avaliar, treinar_modelo

# CNN própria

TREINO_CNN = dict(
    epocas=40,
    batch_size=128,
    lr=0.05,
    momentum=0.9,
    nesterov=True,
    weight_decay=5e-4,
    epocas_warmup=2,
    amp=False,
)

EXPERIMENTOS_CNN = {
    "baseline": variante(),
    "E1_sem_bn": variante(batch_norm=False),
    "E2_largura_metade": variante(canais=(16, 32, 64)),
    "E3_largura_dobro": variante(canais=(64, 128, 256)),
    "E4_profundidade": variante(convs_por_bloco=3),
    "E5_gap": variante(pooling_final="gap"),
    "E6_residual": variante(residual=True),
    "E7_dropout_espacial": variante(dropout_espacial=0.1),
}

ARQ_FINAL = variante(canais=(64, 128, 256), convs_por_bloco=3, residual=True)

# transfer learning

ARQUITETURAS_TL = ["resnet18", "mobilenet_v2"]
RESOLUCAO_TL = 128

TREINO_TL = dict(
    epocas=10,
    batch_size=128,
    lr=0.01,
    momentum=0.9,
    nesterov=True,
    weight_decay=5e-4,
    epocas_warmup=1,
    amp=False,
)

AJUSTES_RAPIDO = dict(epocas=2, epocas_warmup=1)


def configuracao_treino(base, rapido):
    cfg = dict(base)
    if rapido:
        cfg.update(AJUSTES_RAPIDO)
    return cfg


# Carregadores


def carregadores_cnn(conjuntos, batch_size):
    """Z-score com média e desvio calculados só no treino (sem vazamento de validação/teste)."""
    media, desvio = estatisticas_normalizacao(conjuntos.x_treino)
    return {
        "treino": CarregadorGPU(conjuntos.x_treino, conjuntos.y_treino, media, desvio, batch_size,
                                embaralhar=True, aumentar=True),
        "val": CarregadorGPU(conjuntos.x_val, conjuntos.y_val, media, desvio, 512),
        "teste": CarregadorGPU(conjuntos.x_teste, conjuntos.y_teste, media, desvio, 512),
        "normalizacao": {"media": media.tolist(), "desvio": desvio.tolist()},
    }


def carregadores_tl(conjuntos, batch_size, resolucao):
    """Normalização do ImageNet (exigida pelos pesos pré-treinados) e resize para `resolucao`."""
    m, d = MEDIA_IMAGENET, DESVIO_IMAGENET
    return {
        "treino": CarregadorGPU(conjuntos.x_treino, conjuntos.y_treino, m, d, batch_size, resolucao,
                                embaralhar=True, aumentar=True),
        "val": CarregadorGPU(conjuntos.x_val, conjuntos.y_val, m, d, 256, resolucao),
        "teste": CarregadorGPU(conjuntos.x_teste, conjuntos.y_teste, m, d, 256, resolucao),
    }


# Execução com cache


def pasta_cnn(rapido=False):
    return pasta_resultados(rapido) / "cnn_propria"


def pasta_tl(rapido=False):
    return pasta_resultados(rapido) / "transfer_learning"


def _ler_resultado(pasta):
    arquivo = pasta / "resultado.json"
    return json.loads(arquivo.read_text()) if arquivo.exists() else None


def executar_cnn(nome, arquitetura, carregadores, treino, rapido=False, forcar=False):
    pasta = pasta_cnn(rapido) / nome
    existente = _ler_resultado(pasta)
    if existente and not forcar:
        print(f"[{nome}] resultado já existe, carregado de {pasta}")
        return existente
    torch.manual_seed(SEED)
    modelo = CNNPropria(**arquitetura)
    metadados = {"etapa": "cnn_propria", "arquitetura": arquitetura,
                 "normalizacao": carregadores["normalizacao"]}
    return treinar_modelo(modelo, carregadores["treino"], carregadores["val"], treino, nome, pasta,
                          metadados, seed=SEED)


def executar_tl(arquitetura, estrategia, carregadores, treino, resolucao, rapido=False, forcar=False):
    nome = f"{arquitetura}_{estrategia}"
    pasta = pasta_tl(rapido) / nome
    existente = _ler_resultado(pasta)
    if existente and not forcar:
        print(f"[{nome}] resultado já existe, carregado de {pasta}")
        return existente
    torch.manual_seed(SEED)
    modelo = criar_modelo_tl(arquitetura, estrategia)
    metadados = {"etapa": "transfer_learning", "arquitetura": arquitetura, "estrategia": estrategia,
                 "config_estrategia": ESTRATEGIAS[estrategia],
                 "pesos": nome_pesos(arquitetura, estrategia), "resolucao": resolucao}
    return treinar_modelo(modelo, carregadores["treino"], carregadores["val"], treino, nome, pasta,
                          metadados, seed=SEED)


def carregar_resultados(pasta):
    """Todos os resultado.json de uma pasta: baseline primeiro, final por último, demais pelo nome."""
    def ordem(arquivo):
        nome = arquivo.parent.name
        return ({"baseline": 0, "final": 2}.get(nome, 1), nome)

    resultados = {}
    for arquivo in sorted(pasta.glob("*/resultado.json"), key=ordem):
        r = json.loads(arquivo.read_text())
        resultados[r["nome"]] = r
    return resultados


# Seleção e avaliação no teste


def selecionar_cnn(resultados):
    """Nome do modelo da CNN própria com maior acurácia de validação."""
    return max(resultados, key=lambda n: resultados[n]["melhor_acc_val"])


def selecionar_tl(resultados, arquiteturas):
    """Para cada arquitetura, a estratégia PRÉ-TREINADA de maior acurácia de validação."""
    selecionados = {}
    for arq in arquiteturas:
        candidatos = [r for r in resultados.values()
                      if r["arquitetura"] == arq and r["config_estrategia"]["pretreinado"]]
        if candidatos:
            selecionados[arq] = max(candidatos, key=lambda r: r["melhor_acc_val"])["nome"]
    return selecionados


def carregar_modelo_treinado(resultado, pasta):
    """Reconstrói o modelo de um resultado e carrega o melhor checkpoint salvo."""
    if resultado["etapa"] == "cnn_propria":
        modelo = CNNPropria(**normalizar_arquitetura(resultado["arquitetura"]))
    else:
        modelo = criar_modelo_tl(resultado["arquitetura"], resultado["estrategia"], carregar_pesos=False)
    estado = torch.load(pasta / resultado["nome"] / "melhor_modelo.pt", map_location="cpu")
    modelo.load_state_dict(estado)
    return modelo.to(DEVICE)


def avaliar_no_teste(resultado, pasta, carregador_teste, y_teste):
    """Avalia o modelo selecionado no teste (uma única vez) e salva teste_<nome>.json."""
    from sklearn.metrics import classification_report, confusion_matrix

    modelo = carregar_modelo_treinado(resultado, pasta)
    amp = resultado["treino"].get("amp", False)
    teste = avaliar(modelo, carregador_teste, amp, retornar_predicoes=True)
    y_real, y_pred = y_teste.numpy(), teste["predicoes"]
    saida = {
        "modelo": resultado["nome"],
        "acuracia_teste": teste["acuracia"],
        "perda_teste": teste["perda"],
        "relatorio_por_classe": classification_report(
            y_real, y_pred, labels=range(10), target_names=CLASSES, output_dict=True, zero_division=0),
        "matriz_confusao": confusion_matrix(y_real, y_pred, labels=range(10)).tolist(),
    }
    (pasta / f"teste_{resultado['nome']}.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    print(f"{resultado['nome']}: acurácia de teste = {100 * teste['acuracia']:.2f}%")
    return saida


def carregar_teste(pasta, nome):
    arquivo = pasta / f"teste_{nome}.json"
    return json.loads(arquivo.read_text()) if arquivo.exists() else None

