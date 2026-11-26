"""Carregamento do CIFAR-10, divisão estratificada, normalização e data augmentation em lote."""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, DEVICE, SEED, SPLIT_FILE

N_VALIDACAO = 5000

MEDIA_IMAGENET = torch.tensor([0.485, 0.456, 0.406])
DESVIO_IMAGENET = torch.tensor([0.229, 0.224, 0.225])


@dataclass
class ConjuntosCIFAR:
    """Imagens em uint8 no formato (N, 3, 32, 32) e rótulos em int64."""
    x_treino: torch.Tensor
    y_treino: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_teste: torch.Tensor
    y_teste: torch.Tensor

    def resumo(self):
        return {"treino": len(self.y_treino), "validacao": len(self.y_val), "teste": len(self.y_teste)}


@lru_cache(maxsize=1)
def carregar_cifar10(data_dir=DATA_DIR):
    """Retorna (x_treino, y_treino, x_teste, y_teste) do CIFAR-10 original (50.000 / 10.000)."""
    treino = torchvision.datasets.CIFAR10(data_dir, train=True, download=True)
    teste = torchvision.datasets.CIFAR10(data_dir, train=False, download=True)

    def para_tensor(ds):
        x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()
        y = torch.as_tensor(ds.targets, dtype=torch.long)
        return x, y

    return (*para_tensor(treino), *para_tensor(teste))


def obter_divisao(y, arquivo=SPLIT_FILE, n_validacao=N_VALIDACAO, seed=SEED):
    """Divisão estratificada treino/validação, criada uma única vez e salva em disco."""
    if arquivo.exists():
        d = np.load(arquivo)
        return d["treino"], d["validacao"]
    indices = np.arange(len(y))
    idx_tr, idx_val = train_test_split(indices, test_size=n_validacao,
                                       stratify=y.numpy(), random_state=seed)
    idx_tr, idx_val = np.sort(idx_tr), np.sort(idx_val)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    np.savez(arquivo, treino=idx_tr, validacao=idx_val)
    print(f"Divisão criada e salva em {arquivo}")
    return idx_tr, idx_val


def preparar_conjuntos(rapido=False):
    """Treino (45.000), validação (5.000) e teste (10.000). No modo rápido, subconjuntos pequenos."""
    x_total, y_total, x_teste, y_teste = carregar_cifar10()
    idx_tr, idx_val = obter_divisao(y_total)
    if rapido:
        idx_tr, idx_val = idx_tr[:2000], idx_val[:1000]
        x_teste, y_teste = x_teste[:1000], y_teste[:1000]
    return ConjuntosCIFAR(x_total[idx_tr], y_total[idx_tr], x_total[idx_val], y_total[idx_val],
                          x_teste, y_teste)


def estatisticas_normalizacao(x_uint8):
    """Média e desvio padrão por canal (valores em [0, 1]), para a normalização Z-score."""
    x = x_uint8.float() / 255.0
    return x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3))


def aumentar_lote(x, padding=4):
    """Data augmentation em lote: recorte aleatório com padding + espelhamento horizontal."""
    n, c, h, w = x.shape
    dev = x.device
    x_pad = F.pad(x, (padding,) * 4)
    desloc_lin = torch.randint(0, 2 * padding + 1, (n,), device=dev)
    desloc_col = torch.randint(0, 2 * padding + 1, (n,), device=dev)
    linhas = desloc_lin[:, None] + torch.arange(h, device=dev)
    colunas = desloc_col[:, None] + torch.arange(w, device=dev)
    x = x_pad[torch.arange(n, device=dev)[:, None, None, None],
              torch.arange(c, device=dev)[None, :, None, None],
              linhas[:, None, :, None],
              colunas[:, None, None, :]]
    espelhar = torch.rand(n, device=dev) < 0.5
    return torch.where(espelhar[:, None, None, None], x.flip(3), x)


class CarregadorGPU:
    """Mantém o conjunto (normalizado, 32x32) na memória do dispositivo e gera lotes.

    O augmentation e o redimensionamento (para redes pré-treinadas) são feitos por lote,
    direto no dispositivo, o que é bem mais rápido que PIL + DataLoader.
    """

    def __init__(self, x_uint8, y, media, desvio, batch_size, resolucao=32,
                 embaralhar=False, aumentar=False, device=DEVICE):
        x = (x_uint8.float() / 255.0 - media.view(1, 3, 1, 1)) / desvio.view(1, 3, 1, 1)
        self.x = x.to(device)
        self.y = y.to(device)
        self.device = device
        self.batch_size = batch_size
        self.resolucao = resolucao
        self.embaralhar = embaralhar
        self.aumentar = aumentar

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def __iter__(self):
        n = len(self.y)
        ordem = (torch.randperm(n) if self.embaralhar else torch.arange(n)).to(self.device)
        for inicio in range(0, n, self.batch_size):
            idx = ordem[inicio:inicio + self.batch_size]
            xb, yb = self.x[idx], self.y[idx]
            if self.aumentar:
                xb = aumentar_lote(xb)
            if self.resolucao != xb.shape[-1]:
                xb = F.interpolate(xb, size=self.resolucao, mode="bilinear", align_corners=False)
            yield xb, yb
