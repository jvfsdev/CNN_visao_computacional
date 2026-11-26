"""Configurações globais: caminhos, semente, classes e dispositivo de execução."""
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchvision

RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = RAIZ / "data"
SPLIT_FILE = RAIZ / "split_indices.npz"

SEED = 42

CLASSES = ["avião", "automóvel", "pássaro", "gato", "veado",
           "cachorro", "sapo", "cavalo", "navio", "caminhão"]


def pasta_resultados(rapido=False):
    """Pasta raiz dos resultados. O modo rápido grava em outra pasta para não misturar."""
    return RAIZ / ("resultados_teste_rapido" if rapido else "resultados")


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = escolher_dispositivo()
torch.backends.cudnn.benchmark = True


def sincronizar(device=DEVICE):
    """Espera o dispositivo terminar as operações pendentes (necessário para medir tempo)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def fixar_semente(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _nome_processador():
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def descrever_hardware():
    info = {
        "processador": _nome_processador(),
        "sistema": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "dispositivo": str(DEVICE),
    }
    if DEVICE.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
