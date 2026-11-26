"""Modelos: CNN própria configurável e redes pré-treinadas (torchvision) para transfer learning."""
import copy

import torch.nn as nn
import torch.nn.functional as F
import torchvision

# CNN própria


class BlocoConv(nn.Module):
    """n convoluções (+BN +ReLU), atalho residual opcional, dropout espacial opcional e MaxPool 2x2."""

    def __init__(self, c_entrada, c_saida, n_convs, kernel, batch_norm, residual, dropout_espacial):
        super().__init__()
        self.residual = residual
        camadas = []
        c = c_entrada
        for i in range(n_convs):
            camadas.append(nn.Conv2d(c, c_saida, kernel, padding=kernel // 2, bias=not batch_norm))
            if batch_norm:
                camadas.append(nn.BatchNorm2d(c_saida))
            ultima = i == n_convs - 1
            if not (residual and ultima):
                camadas.append(nn.ReLU(inplace=True))
            c = c_saida
        self.corpo = nn.Sequential(*camadas)

        if residual and c_entrada != c_saida:
            atalho = [nn.Conv2d(c_entrada, c_saida, 1, bias=not batch_norm)]
            if batch_norm:
                atalho.append(nn.BatchNorm2d(c_saida))
            self.atalho = nn.Sequential(*atalho)
        else:
            self.atalho = nn.Identity()

        self.saida = nn.Sequential(
            nn.Dropout2d(dropout_espacial) if dropout_espacial > 0 else nn.Identity(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        y = self.corpo(x)
        if self.residual:
            y = F.relu(y + self.atalho(x))
        return self.saida(y)


class CNNPropria(nn.Module):
    """CNN configurável: cada experimento altera um único argumento em relação ao baseline."""

    def __init__(self, canais=(32, 64, 128), convs_por_bloco=2, kernel=3, batch_norm=True,
                 residual=False, dropout_espacial=0.0, pooling_final="flatten",
                 neuronios_fc=256, dropout_fc=0.5, n_classes=10, tamanho_entrada=32):
        super().__init__()
        blocos = []
        c = 3
        for c_saida in canais:
            blocos.append(BlocoConv(c, c_saida, convs_por_bloco, kernel, batch_norm,
                                    residual, dropout_espacial))
            c = c_saida
        self.extrator = nn.Sequential(*blocos)

        if pooling_final == "flatten":
            lado = tamanho_entrada // (2 ** len(canais))
            reducao, n_entrada_fc = nn.Flatten(), c * lado * lado
        elif pooling_final == "gap":
            reducao, n_entrada_fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()), c
        else:
            raise ValueError(f"pooling_final inválido: {pooling_final}")

        self.classificador = nn.Sequential(
            reducao,
            nn.Linear(n_entrada_fc, neuronios_fc),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_fc),
            nn.Linear(neuronios_fc, n_classes),
        )
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        """He/Kaiming nas convoluções (adequado para ReLU); BN começa como identidade."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classificador(self.extrator(x))


ARQ_BASE = dict(
    canais=(32, 64, 128),
    convs_por_bloco=2,
    kernel=3,
    batch_norm=True,
    residual=False,
    dropout_espacial=0.0,
    pooling_final="flatten",
    neuronios_fc=256,
    dropout_fc=0.5,
)


def variante(**mudancas):
    """Cópia do baseline com as mudanças indicadas."""
    arq = copy.deepcopy(ARQ_BASE)
    desconhecidas = set(mudancas) - set(arq)
    if desconhecidas:
        raise KeyError(f"Parâmetros inexistentes: {desconhecidas}")
    arq.update(mudancas)
    return arq


def normalizar_arquitetura(arq):
    """Converte listas (vindas de JSON) em tuplas, para comparar com ARQ_BASE."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in arq.items()}


def diferencas_para_base(arq):
    arq = normalizar_arquitetura(arq)
    mudancas = {k: v for k, v in arq.items() if ARQ_BASE.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in mudancas.items()) or "—"


# Transfer learning

REGISTRO = {
    "resnet18": dict(cabeca="fc", ultimo_estagio=["layer4"]),
    "resnet50": dict(cabeca="fc", ultimo_estagio=["layer4"]),
    "mobilenet_v2": dict(cabeca="classifier",
                         ultimo_estagio=[f"features.{i}" for i in range(14, 19)]),
    "efficientnet_b0": dict(cabeca="classifier",
                            ultimo_estagio=["features.6", "features.7", "features.8"]),
}

ESTRATEGIAS = {
    "congelado": dict(pretreinado=True, treinar="cabeca"),
    "parcial": dict(pretreinado=True, treinar="ultimo_estagio"),
    "completo": dict(pretreinado=True, treinar="tudo"),
    "do_zero": dict(pretreinado=False, treinar="tudo"),
}


def trocar_cabeca(modelo, nome_cabeca, n_classes=10):
    """Troca a última Linear do classificador (1000 classes do ImageNet) por uma de n_classes."""
    cabeca = modelo.get_submodule(nome_cabeca)
    if isinstance(cabeca, nn.Linear):
        setattr(modelo, nome_cabeca, nn.Linear(cabeca.in_features, n_classes))
    else:
        cabeca[-1] = nn.Linear(cabeca[-1].in_features, n_classes)


def configurar_congelamento(modelo, arquitetura, treinar):
    """Define quais parâmetros são treináveis: 'cabeca', 'ultimo_estagio' ou 'tudo'."""
    info = REGISTRO[arquitetura]
    for p in modelo.parameters():
        p.requires_grad = treinar == "tudo"
    if treinar == "tudo":
        return
    modulos = [info["cabeca"]] + (info["ultimo_estagio"] if treinar == "ultimo_estagio" else [])
    for nome in modulos:
        for p in modelo.get_submodule(nome).parameters():
            p.requires_grad = True


def criar_modelo_tl(arquitetura, estrategia, carregar_pesos=True):
    """Cria o modelo da torchvision, troca a cabeça e aplica o congelamento da estratégia.

    carregar_pesos=False cria a mesma estrutura sem baixar pesos (útil para contar parâmetros ou
    quando os pesos treinados serão carregados de um checkpoint).
    """
    cfg = ESTRATEGIAS[estrategia]
    usar_imagenet = cfg["pretreinado"] and carregar_pesos
    modelo = torchvision.models.get_model(arquitetura, weights="DEFAULT" if usar_imagenet else None)
    trocar_cabeca(modelo, REGISTRO[arquitetura]["cabeca"])
    configurar_congelamento(modelo, arquitetura, cfg["treinar"])
    return modelo


def nome_pesos(arquitetura, estrategia):
    if not ESTRATEGIAS[estrategia]["pretreinado"]:
        return None
    return str(torchvision.models.get_model_weights(arquitetura).DEFAULT)


# Utilidades


def modo_treino(modelo):
    """model.train(), mas mantendo em modo de avaliação os BatchNorm cujos parâmetros estão congelados.

    Assim um backbone congelado é de fato fixo (as médias móveis do BN não mudam).
    """
    modelo.train()
    for m in modelo.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    treinaveis = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    info = {"total": total, "treinaveis": treinaveis}
    if isinstance(modelo, CNNPropria):
        info["extrator"] = sum(p.numel() for p in modelo.extrator.parameters())
        info["classificador"] = sum(p.numel() for p in modelo.classificador.parameters())
    return info
