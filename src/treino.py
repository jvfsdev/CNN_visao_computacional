"""Laço de treinamento, avaliação e medição de tempo (genérico para qualquer modelo)."""
import copy
import json
import math
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn

from .config import DEVICE, descrever_hardware, fixar_semente, sincronizar
from .modelos import contar_parametros, modo_treino


def contexto_amp(ativo, device=DEVICE):
    """Precisão mista (float16) na GPU, quando ativada; caso contrário, float32."""
    if ativo and device.type in ("cuda", "mps"):
        return torch.autocast(device.type, dtype=torch.float16)
    return nullcontext()


def criar_scaler(ativo, device=DEVICE):
    """GradScaler evita underflow dos gradientes em float16."""
    if ativo and device.type in ("cuda", "mps"):
        return torch.amp.GradScaler(device.type)
    return torch.amp.GradScaler(enabled=False)


def criar_agendador(otimizador, passos_por_epoca, epocas, epocas_warmup):
    """Warmup linear seguido de decaimento cosseno até 0 (atualizado a cada iteração)."""
    total = passos_por_epoca * epocas
    warmup = passos_por_epoca * epocas_warmup

    def fator(passo):
        if passo < warmup:
            return (passo + 1) / warmup
        progresso = (passo - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * progresso))

    return torch.optim.lr_scheduler.LambdaLR(otimizador, fator)


def treinar_uma_epoca(modelo, carregador, criterio, otimizador, agendador, scaler, amp):
    modo_treino(modelo)
    soma_perda = torch.zeros((), device=DEVICE)
    acertos = torch.zeros((), device=DEVICE)
    n = 0
    for xb, yb in carregador:
        otimizador.zero_grad(set_to_none=True)
        with contexto_amp(amp):
            saida = modelo(xb)
        perda = criterio(saida.float(), yb)
        scaler.scale(perda).backward()
        scaler.step(otimizador)
        scaler.update()
        agendador.step()
        soma_perda += perda.detach() * len(yb)
        acertos += (saida.argmax(1) == yb).sum()
        n += len(yb)
    return soma_perda.item() / n, acertos.item() / n


@torch.no_grad()
def avaliar(modelo, carregador, amp=False, retornar_predicoes=False):
    """Perda e acurácia (e, opcionalmente, as predições) em um conjunto, sem augmentation."""
    modelo.eval()
    criterio = nn.CrossEntropyLoss()
    soma_perda, acertos, n, predicoes = 0.0, 0, 0, []
    for xb, yb in carregador:
        with contexto_amp(amp):
            saida = modelo(xb)
        soma_perda += criterio(saida.float(), yb).item() * len(yb)
        pred = saida.argmax(1)
        acertos += (pred == yb).sum().item()
        n += len(yb)
        if retornar_predicoes:
            predicoes.append(pred.cpu())
    resultado = {"perda": soma_perda / n, "acuracia": acertos / n}
    if retornar_predicoes:
        resultado["predicoes"] = torch.cat(predicoes).numpy()
    return resultado


@torch.no_grad()
def medir_inferencia(modelo, carregador, amp=False, max_lotes=20):
    """Tempo médio de inferência por imagem (ms), em lotes, após um lote de aquecimento."""
    modelo.eval()
    lotes = iter(carregador)
    xb, _ = next(lotes)
    with contexto_amp(amp):
        modelo(xb)
    sincronizar()
    inicio, n = time.perf_counter(), 0
    for i, (xb, _) in enumerate(carregador):
        if i == max_lotes:
            break
        with contexto_amp(amp):
            modelo(xb)
        n += len(xb)
    sincronizar()
    return 1000 * (time.perf_counter() - inicio) / n


def treinar_modelo(modelo, carregador_treino, carregador_val, treino, nome, pasta, metadados=None,
                   seed=None):
    """Treina `modelo`, guarda o checkpoint com maior acurácia de validação e salva resultado.json.

    treino: dict com epocas, lr, momentum, nesterov, weight_decay, epocas_warmup e amp.
    metadados: informações extras gravadas no resultado (arquitetura, estratégia etc.).
    """
    if seed is not None:
        fixar_semente(seed)
    pasta.mkdir(parents=True, exist_ok=True)
    modelo = modelo.to(DEVICE)
    amp = treino.get("amp", False)
    treinaveis = [p for p in modelo.parameters() if p.requires_grad]
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(treinaveis, lr=treino["lr"], momentum=treino["momentum"],
                                 nesterov=treino["nesterov"], weight_decay=treino["weight_decay"])
    agendador = criar_agendador(otimizador, len(carregador_treino), treino["epocas"],
                                treino["epocas_warmup"])
    scaler = criar_scaler(amp)

    historico = {k: [] for k in ("perda_treino", "acc_treino", "perda_val", "acc_val", "tempo_epoca")}
    melhor = {"acc_val": -1.0, "epoca": 0, "estado": None}
    divergiu = False
    parametros = contar_parametros(modelo)
    print(f"[{nome}] {parametros['total']:,} parâmetros ({parametros['treinaveis']:,} treináveis) "
          f"| dispositivo: {DEVICE} | amp: {amp}", flush=True)

    for epoca in range(1, treino["epocas"] + 1):
        sincronizar()
        inicio = time.perf_counter()
        perda_tr, acc_tr = treinar_uma_epoca(modelo, carregador_treino, criterio,
                                             otimizador, agendador, scaler, amp)
        sincronizar()
        tempo = time.perf_counter() - inicio
        val = avaliar(modelo, carregador_val, amp)

        for chave, valor in zip(historico, (perda_tr, acc_tr, val["perda"], val["acuracia"], tempo)):
            historico[chave].append(valor)
        if val["acuracia"] > melhor["acc_val"]:
            melhor = {"acc_val": val["acuracia"], "epoca": epoca,
                      "estado": copy.deepcopy(modelo.state_dict())}
        print(f"  época {epoca:3d}/{treino['epocas']} | perda {perda_tr:.4f} / {val['perda']:.4f} | "
              f"acc {acc_tr:.4f} / {val['acuracia']:.4f} (treino / val) | {tempo:.1f}s", flush=True)

        if not math.isfinite(perda_tr):
            print("  perda não finita: treinamento divergiu, interrompendo.", flush=True)
            divergiu = True
            break

    if melhor["estado"] is not None:
        modelo.load_state_dict(melhor["estado"])
        torch.save(melhor["estado"], pasta / "melhor_modelo.pt")

    i = melhor["epoca"] - 1
    resultado = {
        "nome": nome,
        **(metadados or {}),
        "treino": treino,
        "parametros": parametros,
        "melhor_acc_val": melhor["acc_val"],
        "melhor_epoca": melhor["epoca"],
        "acc_treino_na_melhor_epoca": historico["acc_treino"][i] if i >= 0 else None,
        "tempo_total_treino_s": sum(historico["tempo_epoca"]),
        "tempo_medio_epoca_s": float(np.mean(historico["tempo_epoca"])),
        "inferencia_ms_por_imagem": medir_inferencia(modelo, carregador_val, amp),
        "divergiu": divergiu,
        "hardware": descrever_hardware(),
        "historico": historico,
    }
    (pasta / "resultado.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"[{nome}] melhor acc val = {melhor['acc_val']:.4f} (época {melhor['epoca']}) | "
          f"tempo total {resultado['tempo_total_treino_s'] / 60:.1f} min\n", flush=True)
    return resultado
