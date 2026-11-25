#!/usr/bin/env python3
"""Conta relampagos em um video, inclusive em camera de carro com obturador rolante.

Uso:
    python contar_raios.py video.mp4 --saida resultado

Gera resultado.csv (pulsos), resultado.json (resumo), resultado.png (grafico) e
resultado_quadros.jpg (montagem com quadros do raio).

Para escolher os quadros e recortar a imagem (linhas:linhas,colunas:colunas):
    python contar_raios.py video.mp4 --quadros 168,172,179,190,195,198 --recorte 60:1000,560:2230

Como funciona:
  1. Calcula, para cada quadro, a mediana de brilho de cada linha da imagem. A
     mediana ignora objetos locais, como palhetas, postes e farois. Quadros repetidos
     (video convertido para mais fps, que copia cada quadro) sao descartados: cada
     copia pareceria um pulso novo.
  2. Compara cada linha com a mesma linha nos quadros vizinhos.
  3. Procura faixas horizontais claras: um pulso de luz muito curto so ilumina as
     linhas lidas naquele instante, e isso permite medir tempo em fracoes de quadro.
  4. Exige que a faixa apareca em quase toda a largura da imagem, o que descarta
     arvores e predios que passam pela camera.
  5. Junta faixas continuas em pulsos; luz que so diminui no quadro seguinte e o
     pulso se apagando, nao um pulso novo. Pulsos ate 0,5 s do anterior e ate 2 s do
     primeiro formam um unico relampago.
  6. Valida a forma: acumula, ao longo da sequencia, as linhas finas e sinuosas que
     aparecem em qualquer direcao, ficam no mesmo ponto e superam o brilho do ceu.
     Partes separadas no mapa contam como canais distintos.
     O mesmo teste percorre o video inteiro, para achar canais que quase nao clareiam
     a imagem; candidatos sem canal confirmado sao descartados.
  7. Classifica cada evento como "raio_com_canal", "clarao_sem_canal" (forte ou com
     varios pulsos, mas sem canal visivel) ou "possivel" (fraco, para conferir).

Uma sequencia reune eventos proximos, porque um canal pode seguir aceso depois do
ultimo pulso. Canais distintos na mesma sequencia podem ser ramos de um so relampago.

Dependencias: opencv-python, numpy, matplotlib
"""
import argparse
import os
import csv
import json
from collections import deque

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


SETORES = 6
MIN_SETORES_LOCAL = 3  # setores vizinhos que bastam para um clarao localizado que surge de repente
ALTURA_FORMA = 648  # altura usada na validacao da forma
MIN_COMPRIMENTO_CANAL = 0.10  # fracao da altura da imagem, em qualquer direcao
MAX_LARGURA_CANAL = 7  # pixels, na altura de analise
MIN_SINUOSIDADE = 1.10  # comprimento do canal / distancia entre os extremos
MAX_PREENCHIMENTO = 0.35  # fracao maxima da caixa ocupada pelo canal
MIN_QUADROS_CANAL = 3  # quadros em que o canal precisa aparecer
BUSCA_JANELAS = 3  # alcance, em janelas, da busca por quadros sem raio antes e depois
MIN_CONTRASTE = 40  # contraste minimo do canal aceso contra o ceu ao redor
MAX_CONTRASTE_APAGADO = 0.4  # apagado, fracao maxima do contraste aceso
FOLGA_LINHAS = 3  # linhas apagadas toleradas dentro de uma faixa
LIMIAR_REPETIDO = 0.05  # diferenca media (0 a 255) abaixo da qual o quadro e copia do anterior
TAMANHO_COMPARACAO = (192, 108)  # miniatura usada para achar quadros repetidos
ELIPSE = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


class BuscadorDeLinhas:
    """Marca quadros com uma linha fina nova, comprida, sinuosa e mais clara que o ceu."""

    def __init__(self, janela, limiar):
        self.anteriores = deque(maxlen=janela)
        self.limiar = limiar
        self.quadros = []

    def analisar(self, numero, cinza):
        finas = estruturas_finas(cinza, self.limiar)
        recentes = list(self.anteriores)[:-2]
        if recentes:
            cenario = cv2.dilate(np.bitwise_or.reduce(recentes), ELIPSE(7))
            for pedaco in componentes_finos(finas & (1 - cenario), MIN_COMPRIMENTO_CANAL * cinza.shape[0]):
                forma = medir_forma(pedaco)
                if (forma["sinuosidade"] >= MIN_SINUOSIDADE
                        and forma["preenchimento"] <= MAX_PREENCHIMENTO
                        and contraste_da_linha(cinza, pedaco) >= MIN_CONTRASTE):
                    self.quadros.append(numero)
                    break
        self.anteriores.append(finas)


def ler_perfis(caminho, altura, corte_inferior, limiar_canal):
    video = cv2.VideoCapture(caminho)
    if not video.isOpened():
        raise SystemExit(f"Nao foi possivel abrir o video: {caminho}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    janela = max(8, round(fps / 2))
    buscador = BuscadorDeLinhas(janela, limiar_canal)
    perfis, setores, numeros = [], [], []
    anterior, total = None, 0
    while True:
        ok, quadro = video.read()
        if not ok:
            break
        numero, total = total, total + 1
        h, w = quadro.shape[:2]
        medio = cv2.resize(quadro, (round(w * ALTURA_FORMA / h), ALTURA_FORMA), interpolation=cv2.INTER_AREA)
        cinza_medio = cv2.cvtColor(medio, cv2.COLOR_BGR2GRAY)
        mini = cv2.resize(cinza_medio, TAMANHO_COMPARACAO, interpolation=cv2.INTER_AREA).astype(np.float32)
        repetido = anterior is not None and float(np.abs(mini - anterior).mean()) < LIMIAR_REPETIDO
        anterior = mini
        if repetido:
            continue
        numeros.append(numero)
        buscador.analisar(numero, cinza_medio)
        pequeno = cv2.resize(medio, (int(w * altura / h), altura), interpolation=cv2.INTER_AREA)
        cinza = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
        cinza = cinza[: int(altura * corte_inferior)]  # remove painel e carimbo de data
        perfis.append(np.median(cinza, axis=1))
        partes = np.array_split(cinza, SETORES, axis=1)
        setores.append([np.median(p, axis=1) for p in partes])
    video.release()
    if not perfis:
        raise SystemExit("O video nao tem quadros legiveis.")
    return (np.array(perfis, dtype=np.float32), np.array(setores, dtype=np.float32), fps,
            buscador.quadros, np.array(numeros), total)


def tempos_dos_quadros(numeros, fps):
    """Inicio (s) e periodo de leitura (s) de cada quadro mantido.

    Num video com quadros repetidos, o obturador levou o intervalo da fonte original
    para ler o quadro, e nao 1/fps. Usa a separacao tipica entre quadros mantidos,
    para que uma pausa (video congelado) nao estique a leitura de um quadro.
    """
    passos = np.diff(numeros, append=numeros[-1] + 1) if len(numeros) else np.array([])
    tipico = float(np.median(passos)) if len(passos) else 1.0
    return numeros / fps, np.minimum(passos, tipico) / fps


def residuo_temporal(perfis, raio):
    """Diferenca entre cada linha e a mediana da mesma linha nos quadros vizinhos."""
    n = len(perfis)
    base = np.empty_like(perfis)
    for i in range(n):
        ini, fim = max(0, i - raio), min(n, i + raio + 1)
        base[i] = np.median(perfis[ini:fim], axis=0)
    return perfis - base


def maior_sequencia(marcados):
    """Tamanho e inicio da maior sequencia de setores vizinhos marcados."""
    melhor, inicio, atual = 0, 0, 0
    for i, m in enumerate(marcados):
        atual = atual + 1 if m else 0
        if atual > melhor:
            melhor, inicio = atual, i - atual + 1
    return melhor, inicio


def cobre_a_largura(res_setores, q, r0, r1, limiar, anterior_aceso):
    """A luz de um relampago sobe em quase toda a largura; um objeto passando, nao.

    Um relampago distante, porem, clareia so a parte do ceu perto dele. Aceita tambem
    meia largura em setores vizinhos, se a luz surgiu de repente: esses setores estavam
    apagados no quadro anterior, ou o quadro anterior ja fazia parte de um pulso.
    Objetos que entram na imagem costumam crescer ao longo de varios quadros.
    """
    media = res_setores[q, :, r0 : r1 + 1].mean(axis=1)
    acesos = media > limiar / 2
    if acesos.sum() >= SETORES - 1:
        return True
    tamanho, inicio = maior_sequencia(acesos)
    if tamanho < MIN_SETORES_LOCAL:
        return False
    if anterior_aceso or q == 0:
        return True
    antes = res_setores[q - 1, inicio : inicio + tamanho, r0 : r1 + 1].mean(axis=1)
    return bool((antes <= limiar / 2).all())


def faixas(residuo, res_setores, limiar, min_linhas):
    """Retorna (quadro, linha inicial, linha final, intensidade) de cada faixa clara."""
    saida = []
    com_faixa = set()
    for q, linha in enumerate(residuo):
        acima = linha > limiar
        r, total = 0, len(linha)
        while r < total:
            if not acima[r]:
                r += 1
                continue
            fim = r
            while fim + 1 < total and acima[fim + 1:fim + 1 + FOLGA_LINHAS].any():
                fim += 1
            if fim - r + 1 >= min_linhas and cobre_a_largura(res_setores, q, r, fim, limiar,
                                                             q - 1 in com_faixa):
                saida.append((q, r, fim, float(linha[r : fim + 1].max())))
                com_faixa.add(q)
            r = fim + 1
    return saida


LOCAL_FATOR = float(os.environ.get("LOCAL_FATOR", 1.5))   # limiar local = fator * limiar
LOCAL_LINHAS = float(os.environ.get("LOCAL_LINHAS", 0.04))  # altura minima, fracao da imagem
LOCAL_APAGA = int(os.environ.get("LOCAL_APAGA", 8))        # quadros ate apagar


def faixas_locais(res_setores, limiar, min_linhas, ja):
    """Clarao pequeno: faixa clara em um ou dois setores, que surge de repente e logo se apaga."""
    saida = []
    n, setores, total = res_setores.shape
    lim = LOCAL_FATOR * limiar
    for q in range(1, n):
        for s in range(setores):
            linha = res_setores[q, s]
            acima = linha > lim
            r = 0
            while r < total:
                if not acima[r]:
                    r += 1
                    continue
                fim = r
                while fim + 1 < total and acima[fim + 1:fim + 1 + FOLGA_LINHAS].any():
                    fim += 1
                if fim - r + 1 >= min_linhas and not any(qq == q and rr0 <= fim and r <= rr1 for qq, rr0, rr1, _ in ja):
                    antes = res_setores[q - 1, s, r:fim + 1].mean()
                    depois = [res_setores[k, s, r:fim + 1].mean() for k in range(q + 1, min(n, q + 1 + LOCAL_APAGA))]
                    if (antes <= limiar / 2 or (q - 1, s) in feitos) and any(d <= limiar / 2 for d in depois):
                        saida.append((q, r, fim, float(linha[r:fim + 1].max())))
                        feitos.add((q, s))
                r = fim + 1
    return saida


feitos = set()


def continua_no_proximo(anterior, q, r0, linhas_recorte, linhas_quadro, periodos, gap_pulso):
    """Faixa perto do fim do recorte que segue no topo do quadro seguinte e o mesmo pulso.

    As linhas cortadas (painel) e o intervalo entre quadros nao sao analisados, entao
    so as linhas visiveis apagadas entre as duas faixas medem uma pausa da luz.
    """
    if anterior is None:
        return False
    q_ant, r1_ant, _ = anterior
    if q != q_ant + 1:
        return False
    apagadas = (linhas_recorte - 1 - r1_ant) / linhas_quadro * periodos[q_ant] + r0 / linhas_quadro * periodos[q]
    return apagadas <= gap_pulso


def apagando(anterior, q, r0, valor):
    """Luz que comeca no topo do quadro seguinte e esta mais fraca e o mesmo pulso se apagando.

    Um pulso novo acende de repente: o obturador rolante o mostra comecando no meio do
    quadro, ou ele fica mais claro que o quadro anterior.
    """
    if anterior is None:
        return False
    q_ant, _, valor_ant = anterior
    return q == q_ant + 1 and r0 <= FOLGA_LINHAS and valor <= valor_ant


def agrupar(bandas, inicios, periodos, numeros, linhas_quadro, linhas_recorte, gap_pulso, gap_raio,
            max_duracao, intensidade_confirmada):
    """Junta faixas em pulsos e pulsos em relampagos.

    A linha r de um quadro e lida em r / linhas_quadro do periodo do quadro. linhas_quadro
    e a altura inteira, antes do corte inferior; linhas_recorte e a altura analisada.
    As faixas usam o indice dos quadros mantidos; inicios, periodos e numeros (numero
    original no video) sao listas por quadro mantido.
    Um pulso entra no relampago se vier ate gap_raio depois do pulso anterior e ate
    max_duracao depois do primeiro, como nas redes de deteccao de raios.
    """
    pulsos = []
    ultima = None  # (quadro, linha final, intensidade) da ultima faixa do pulso atual
    for q, r0, r1, valor in sorted(bandas):
        ini = float(inicios[q] + r0 / linhas_quadro * periodos[q])
        fim = float(inicios[q] + (r1 + 1) / linhas_quadro * periodos[q])
        numero = int(numeros[q])
        if pulsos and (ini - pulsos[-1]["fim_s"] <= gap_pulso
                       or continua_no_proximo(ultima, q, r0, linhas_recorte, linhas_quadro,
                                              periodos, gap_pulso)
                       or apagando(ultima, q, r0, valor)):
            pulsos[-1]["fim_s"] = max(pulsos[-1]["fim_s"], fim)
            pulsos[-1]["intensidade"] = max(pulsos[-1]["intensidade"], valor)
            pulsos[-1]["quadro_final"] = numero
        else:
            pulsos.append({"inicio_s": ini, "fim_s": fim, "intensidade": valor,
                           "quadro_inicial": numero, "quadro_final": numero})
        ultima = (q, r1, valor)
    raios = []
    for p in pulsos:
        if (raios and p["inicio_s"] - raios[-1]["fim_s"] <= gap_raio
                and p["inicio_s"] - raios[-1]["inicio_s"] <= max_duracao):
            raios[-1]["fim_s"] = p["fim_s"]
            raios[-1]["pulsos"] += 1
            raios[-1]["intensidade"] = max(raios[-1]["intensidade"], p["intensidade"])
            raios[-1]["quadro_final"] = p["quadro_final"]
        else:
            raios.append({"inicio_s": p["inicio_s"], "fim_s": p["fim_s"], "pulsos": 1,
                          "intensidade": p["intensidade"], "quadro_inicial": p["quadro_inicial"],
                          "quadro_final": p["quadro_final"]})
        p["raio"] = len(raios)
    for r in raios:
        r["forte"] = r["intensidade"] >= intensidade_confirmada or r["pulsos"] >= 3
        r["classe"] = "clarao_sem_canal" if r["forte"] else "possivel"
        r["canais"] = []
    return pulsos, raios


def ler_cinzas(caminho, numeros):
    """Le apenas os quadros pedidos, em tons de cinza e na altura de analise."""
    pedidos = set(numeros)
    video = cv2.VideoCapture(caminho)
    cinzas, escala = {}, 1.0
    if pedidos:
        for numero in range(max(pedidos) + 1):
            ok, quadro = video.read()
            if not ok:
                break
            if numero in pedidos:
                h, w = quadro.shape[:2]
                escala = h / ALTURA_FORMA
                pequeno = cv2.resize(quadro, (round(w / escala), ALTURA_FORMA), interpolation=cv2.INTER_AREA)
                cinzas[numero] = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
    video.release()
    return cinzas, escala


def estruturas_finas(cinza, limiar):
    """Marca linhas finas e claras; o quinto inferior da imagem (pista) fica de fora."""
    mascara = (cv2.morphologyEx(cinza, cv2.MORPH_TOPHAT, ELIPSE(9)) > limiar).astype(np.uint8)
    mascara[int(cinza.shape[0] * 0.82):] = 0
    return mascara


def medir_forma(mascara):
    """Mede comprimento, largura e sinuosidade em qualquer direcao, somando os ramos."""
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # O contorno passa pelos dois lados de cada ramo; por isso divide por 2.
    comprimento = max(sum(cv2.arcLength(c, True) for c in contornos) / 2, 1.0)
    _, _, w, h = cv2.boundingRect(mascara)
    extensao = max(float(np.hypot(w, h)), 1.0)
    area = float(mascara.sum())
    return {"comprimento": comprimento, "largura": area / comprimento, "extensao": extensao,
            "sinuosidade": comprimento / extensao, "preenchimento": area / max(w * h, 1)}


def componentes_finos(mascara, minimo):
    """Separa pedacos finos e compridos de um quadro."""
    fechada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, ELIPSE(3))
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(fechada, connectivity=8)
    pedacos = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if np.hypot(w, h) < minimo:
            continue
        pedaco = (rotulos == i).astype(np.uint8)
        if medir_forma(pedaco)["largura"] <= MAX_LARGURA_CANAL:
            pedacos.append(pedaco)
    return pedacos


def contraste_da_linha(cinza, linha):
    """Brilho da linha acima do ceu ao redor; o percentil alto ignora frestas entre folhas."""
    pontos = linha > 0
    anel = (cv2.dilate(linha, ELIPSE(11)) - cv2.dilate(linha, ELIPSE(3))) > 0
    return float(cinza[pontos].mean() - np.percentile(cinza[anel], 90))


def validar_forma(cinzas, ini, fim, janela, limiar, outros_raios=frozenset()):
    """Procura canais na sequencia e devolve posicao, medidas e quadros em que aparecem.

    outros_raios: quadros de outros eventos. Ficam fora das janelas de antes e depois,
    porque um raio no mesmo lugar acenderia o canal ali e o faria passar por cenario.
    """
    # O canal pode seguir aceso depois do ultimo pulso: acompanha mais um segundo.
    ultimo = fim + 2 * janela
    # Ate `janela` quadros livres de cada lado, buscados num raio de BUSCA_JANELAS janelas.
    livres = lambda faixa: [q for q in faixa if q in cinzas and q not in outros_raios]
    antes = livres(range(ini - 3, ini - 3 - BUSCA_JANELAS * janela, -1))[:janela][::-1]
    depois = livres(range(ultimo + 1, ultimo + 1 + BUSCA_JANELAS * janela))[:janela]
    evento = [q for q in range(ini, ultimo + 1) if q in cinzas]
    if not evento:
        return []
    H, W = cinzas[evento[0]].shape

    # O cenario vem so de antes do evento, porque logo depois o canal ainda pode brilhar.
    # Se o video comeca no evento, usa o que fica fino em boa parte dos quadros.
    if len(antes) >= 4:
        cenario = np.zeros((H, W), np.uint8)
        for q in antes:
            cenario |= estruturas_finas(cinzas[q], limiar)
    else:
        soma = sum(estruturas_finas(cinzas[q], limiar).astype(np.int16) for q in evento)
        cenario = (soma >= 0.6 * len(evento)).astype(np.uint8)
    cenario = cv2.dilate(cenario, ELIPSE(7))

    # Um segundo apos o ultimo pulso o canal ja apagou; o que continua ali e cenario.
    # Exige a maioria dos quadros: o resto de um canal que demora a apagar aparece so
    # nos primeiros, o cenario aparece em todos.
    vezes = np.zeros((H, W), np.int16)
    for q in depois:
        vezes += cv2.dilate(estruturas_finas(cinzas[q], limiar), ELIPSE(7))
    permanece = (vezes > len(depois) / 2).astype(np.uint8) if depois else np.zeros((H, W), np.uint8)

    # Soma as linhas finas de todos os quadros. Objetos em movimento mudam de lugar e
    # nao se acumulam; o canal fica parado e forma um mapa nitido.
    minimo = MIN_COMPRIMENTO_CANAL * H
    linhas = {}
    contagem = np.zeros((H, W), np.int16)
    for q in evento:
        pedacos = componentes_finos(estruturas_finas(cinzas[q], limiar) & (1 - cenario), minimo)
        if pedacos:
            linhas[q] = np.bitwise_or.reduce(pedacos)
            contagem += cv2.dilate(linhas[q], ELIPSE(3)).astype(np.int16)
    mapa = (contagem >= MIN_QUADROS_CANAL).astype(np.uint8)

    # Partes proximas no mapa formam um unico conjunto, com seus ramos.
    n, rotulos, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(mapa, ELIPSE(15)), connectivity=8)
    canais = []
    for i in range(1, n):
        canal = ((rotulos == i) & (mapa > 0)).astype(np.uint8)
        if not canal.any():
            continue
        forma = medir_forma(canal)
        # A largura ja foi testada quadro a quadro; aqui um tremor da camera a aumentaria.
        if not (forma["extensao"] >= minimo and forma["sinuosidade"] >= MIN_SINUOSIDADE
                and forma["preenchimento"] <= MAX_PREENCHIMENTO):
            continue

        # O canal precisa acender mais que o ceu ao redor e apagar depois.
        pontos = canal > 0
        if (permanece[pontos] > 0).mean() >= 0.5:
            continue
        vistos = {}
        for q, linha in linhas.items():
            acesa = (linha > 0) & pontos
            if acesa.sum() >= 0.05 * pontos.sum():
                vistos[q] = contraste_da_linha(cinzas[q], acesa.astype(np.uint8))
        if len(vistos) < MIN_QUADROS_CANAL:
            continue
        apagados = [contraste_da_linha(cinzas[q], canal) for q in antes + evento + depois
                    if q not in vistos]
        if not apagados:
            continue
        aceso = float(np.median(list(vistos.values())))
        apagado = float(np.median(apagados))
        if aceso >= MIN_CONTRASTE and apagado <= MAX_CONTRASTE_APAGADO * aceso:
            x, y, w, h = cv2.boundingRect(canal)
            canais.append({"x": int(x), "y": int(y), "largura": int(w), "altura": int(h),
                           "largura_media": round(forma["largura"], 1),
                           "sinuosidade": round(forma["sinuosidade"], 2),
                           "contraste": round(aceso, 1), "quadros": sorted(vistos)})
    return canais


def eventos_de_linha(quadros, raios, fps):
    """Transforma quadros com linha nova em eventos, se nao houver clarao por perto."""
    novos = []
    for q in quadros:
        if any(r["quadro_inicial"] - fps <= q <= r["quadro_final"] + fps for r in raios):
            continue
        if novos and q - novos[-1]["quadro_final"] <= fps:
            novos[-1]["quadro_final"] = q
            novos[-1]["fim_s"] = (q + 1) / fps
        else:
            novos.append({"inicio_s": q / fps, "fim_s": (q + 1) / fps, "pulsos": 0, "intensidade": 0.0,
                          "quadro_inicial": q, "quadro_final": q, "forte": False,
                          "classe": "possivel", "canais": [], "so_linha": True})
    return novos


def classificar_por_forma(caminho, raios, fps, limiar, quadros_com_linha):
    """Valida sequencias inteiras: um canal pode continuar aceso depois do ultimo pulso."""
    janela = max(8, round(fps / 2))
    raios[:] = sorted(raios + eventos_de_linha(quadros_com_linha, raios, fps),
                      key=lambda r: r["quadro_inicial"])
    sequencias = []
    for r in raios:
        if sequencias and r["quadro_inicial"] - sequencias[-1][-1]["quadro_final"] <= 2 * fps:
            sequencias[-1].append(r)
        else:
            sequencias.append([r])
    numeros = set()
    for grupo in sequencias:  # o mesmo alcance de validar_forma
        numeros.update(range(grupo[0]["quadro_inicial"] - 3 - BUSCA_JANELAS * janela,
                             grupo[-1]["quadro_final"] + (2 + BUSCA_JANELAS) * janela + 1))
    cinzas, escala = ler_cinzas(caminho, {n for n in numeros if n >= 0})
    # Quadros de cada evento. O canal pode acender um pouco antes de o clarao ser
    # detectado e seguir aceso depois do ultimo pulso.
    # A propria sequencia fica de fora: com a camera andando, o cenario precisa vir dos
    # quadros logo antes dela.
    acesos = [set(range(r["quadro_inicial"] - janela // 2, r["quadro_final"] + 2 * janela + 1))
              for r in raios]

    for grupo in sequencias:
        proprios = {id(r) for r in grupo}
        outros = set().union(*(a for r, a in zip(raios, acesos) if id(r) not in proprios))
        canais = validar_forma(cinzas, grupo[0]["quadro_inicial"], grupo[-1]["quadro_final"],
                               janela, limiar, outros)
        # O clarao pode estourar o ceu e esconder o canal, que so aparece quando a luz
        # baixa; e o canal pode surgir um pouco antes de o clarao ser detectado.
        perto = lambda r, q: r["quadro_inicial"] - janela // 2 <= q <= r["quadro_final"] + janela // 2
        for c in canais:
            for chave in ("x", "y", "largura", "altura"):  # volta para a resolucao original
                c[chave] = round(c[chave] * escala)
            # Cada canal fica no evento em que mais aparece.
            dono = max(grupo, key=lambda r: sum(perto(r, q) for q in c["quadros"]))
            dono["canais"].append(c)
        for r in grupo:
            acende = any(perto(r, q) for c in canais for q in c["quadros"])
            if r["canais"] or acende:
                r["classe"] = "raio_com_canal"
    com_canal = sum(any(r["canais"] for r in grupo) for grupo in sequencias)
    raios[:] = [r for r in raios if r["canais"] or r["classe"] == "raio_com_canal"
                or not r.get("so_linha")]  # linha sem canal confirmado nao e evento
    return com_canal


ROTULOS = {"raio_com_canal": "Raio com canal", "clarao_sem_canal": "Clarão sem canal",
           "possivel": "Possível clarão"}


def grafico(residuo, t, pulsos, raios, caminho, titulo):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    tinta, secundaria, grade, fundo = "#0b0b0b", "#52514e", "#E4E3DF", "#fcfcfb"
    cor = "#2a78d6"
    decimal = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    pico = np.maximum(np.percentile(residuo, 92, axis=1), 0)
    fig, eixos = plt.subplots(2, 1, figsize=(11, 6.6), dpi=160, constrained_layout=True, facecolor=fundo)
    eixos[0].plot(t, pico, color=cor, lw=1.5)
    eixos[0].set(title=titulo, xlabel="Tempo no vídeo (s)", ylabel="Aumento de brilho")
    eixos[0].set_ylim(0, max(pico.max() * 1.18, 30))
    for r in raios:
        rotulo = ROTULOS[r["classe"]]
        ini = r["inicio_s"]
        m = (t >= ini - 0.2) & (t <= r["fim_s"] + 0.2)
        eixos[0].annotate(f"{rotulo}: {ini:.1f} s".replace(".", ","), (ini, pico[m].max()),
                          xytext=(8, 4), textcoords="offset points", color=tinta, fontsize=10)
    fortes = [r for r in raios if r["classe"] != "possivel"]
    if fortes:
        foco = max(fortes, key=lambda r: r["pulsos"])
        a, b = foco["inicio_s"] - 0.3, foco["fim_s"] + 0.3
        m = (t >= a) & (t <= b)
        eixos[1].plot(t[m], pico[m], color=cor, lw=2, marker="o", ms=4.5,
                      markeredgecolor=fundo, markeredgewidth=1)
        marcados = [p for p in pulsos if a <= p["inicio_s"] <= b]
        for p in marcados:
            eixos[1].axvline(p["inicio_s"], color="#A9A8A2", lw=1, ls=(0, (2, 3)), zorder=0)
        eixos[1].set(title=f"Detalhe do evento: {len(marcados)} pulsos, marcados pelas linhas tracejadas",
                     xlabel="Tempo no vídeo (s)", ylabel="Aumento de brilho")
        eixos[1].set_ylim(bottom=0)
    else:
        eixos[1].set_visible(False)
    for e in eixos:
        e.set_facecolor(fundo)
        e.xaxis.set_major_formatter(decimal)
        e.spines[["top", "right", "left"]].set_visible(False)
        e.spines["bottom"].set_color(grade)
        e.grid(axis="y", color=grade, lw=0.8)
        e.set_axisbelow(True)
        e.tick_params(colors=secundaria, length=0)
        e.xaxis.label.set_color(secundaria)
        e.yaxis.label.set_color(secundaria)
        e.set_title(e.get_title(), loc="left", color=tinta, fontsize=12, fontweight="bold")
        e.set_title("", loc="center")
    fig.savefig(caminho, facecolor=fundo)
    plt.close(fig)


def escolher_quadros(pulsos, raios, quantidade=6):
    """Sem escolha manual, prefere quadros com canal; sem canal, usa os pulsos."""
    canais = [c for r in raios for c in r["canais"]]
    if canais:
        acesos = sorted({q for c in canais for q in c["quadros"]})
        posicoes = np.linspace(0, len(acesos) - 1, min(quantidade, len(acesos))).round().astype(int)
        return sorted({acesos[i] for i in posicoes})
    candidatos = [r for r in raios if r["classe"] != "possivel"] or raios
    if not candidatos:
        return []
    foco = max(candidatos, key=lambda r: r["pulsos"])
    do_raio = [p for p in pulsos if foco["inicio_s"] <= p["inicio_s"] <= foco["fim_s"]]
    posicoes = np.linspace(0, len(do_raio) - 1, min(quantidade, len(do_raio))).round().astype(int)
    return sorted({do_raio[i]["quadro_inicial"] for i in posicoes})


def ler_recorte(texto):
    """Converte '60:1000,560:2230' em fatias de linhas e colunas."""
    if not texto:
        return slice(None), slice(None)
    try:
        linhas, colunas = texto.split(",")
        return tuple(slice(*(int(v) if v else None for v in parte.split(":")))
                     for parte in (linhas, colunas))
    except ValueError:
        raise SystemExit("Use --recorte no formato 60:1000,560:2230")


def montagem(caminho_video, quadros, fps, recorte, caminho, canais=(), colunas=3):
    if not quadros:
        return False
    video = cv2.VideoCapture(caminho_video)
    imagens = {}
    for numero in range(max(quadros) + 1):
        ok, quadro = video.read()
        if not ok:
            break
        if numero in quadros:
            espessura = max(2, round(quadro.shape[0] / 300))
            folga = 3 * espessura
            for c in canais:  # destaca o canal nos quadros em que ele aparece
                if numero in c["quadros"]:
                    cv2.rectangle(quadro, (c["x"] - folga, c["y"] - folga),
                                  (c["x"] + c["largura"] + folga, c["y"] + c["altura"] + folga),
                                  (0, 255, 255), espessura)
            parte = quadro[recorte[0], recorte[1]]
            if parte.size == 0:
                video.release()
                raise SystemExit("O recorte ficou fora da imagem.")
            imagens[numero] = cv2.cvtColor(parte, cv2.COLOR_BGR2RGB)
    video.release()
    faltando = sorted(set(quadros) - set(imagens))
    if faltando:
        raise SystemExit(f"Quadros nao encontrados: {faltando}")

    linhas = -(-len(quadros) // colunas)
    altura, largura = next(iter(imagens.values())).shape[:2]
    alto = 5 * altura / largura * linhas
    fig, eixos = plt.subplots(linhas, colunas, figsize=(15, alto), squeeze=False,
                              facecolor="white", constrained_layout=True)
    for eixo in eixos.flat:
        eixo.axis("off")
    for eixo, numero in zip(eixos.flat, quadros):
        legenda = f"{numero / fps:.2f} s: quadro {numero}".replace(".", ",")
        eixo.imshow(imagens[numero])
        eixo.text(0.015, 0.97, legenda, transform=eixo.transAxes, va="top", color="white",
                  fontsize=12, fontweight="bold",
                  bbox=dict(facecolor="black", edgecolor="none", alpha=0.85, pad=4))
    fig.savefig(caminho, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--saida", default="resultado", help="prefixo dos arquivos gerados")
    ap.add_argument("--altura", type=int, default=432, help="altura de analise em pixels")
    ap.add_argument("--corte-inferior", type=float, default=0.86, help="fracao superior da imagem usada")
    ap.add_argument("--raio-temporal", type=int, default=10, help="quadros vizinhos de cada lado")
    ap.add_argument("--limiar", type=float, default=12, help="aumento minimo de brilho (0 a 255)")
    ap.add_argument("--min-faixa", type=float, default=0.08, help="altura minima da faixa, como fracao da imagem")
    ap.add_argument("--gap-pulso-ms", type=float, default=2, help="separacao maxima dentro de um pulso")
    ap.add_argument("--gap-raio-s", type=float, default=0.5,
                    help="separacao maxima entre pulsos de um relampago")
    ap.add_argument("--max-duracao-s", type=float, default=2.0,
                    help="pulso que comeca depois disso, contado do primeiro, abre outro relampago")
    ap.add_argument("--confirmar-em", type=float, default=40, help="intensidade que confirma um evento")
    ap.add_argument("--limiar-canal", type=float, default=45, help="contraste minimo das linhas finas")
    ap.add_argument("--quadros", help="quadros da montagem, separados por virgula (ex.: 168,172,179)")
    ap.add_argument("--recorte", help="recorte da montagem em pixels (ex.: 60:1000,560:2230)")
    a = ap.parse_args()
    recorte = ler_recorte(a.recorte)
    try:
        escolhidos = sorted({int(v) for v in a.quadros.split(",")}) if a.quadros else None
    except ValueError:
        raise SystemExit("Use --quadros com numeros separados por virgula, como 168,172,179")

    perfis, setores, fps, quadros_com_linha, numeros, total = ler_perfis(
        a.video, a.altura, a.corte_inferior, a.limiar_canal)
    inicios, periodos = tempos_dos_quadros(numeros, fps)
    linhas_recorte = perfis.shape[1]  # altura analisada, sem o corte inferior
    residuo = residuo_temporal(perfis, a.raio_temporal)
    res_setores = residuo_temporal(setores, a.raio_temporal)
    bandas = faixas(residuo, res_setores, a.limiar, int(linhas_recorte * a.min_faixa))
    pulsos, raios = agrupar(bandas, inicios, periodos, numeros, a.altura, linhas_recorte, a.gap_pulso_ms / 1000,
                            a.gap_raio_s, a.max_duracao_s, a.confirmar_em)
    sequencias = classificar_por_forma(a.video, raios, fps, a.limiar_canal, quadros_com_linha)
    canais_distintos = sum(len(r["canais"]) for r in raios)
    sem_canal = sum(r["classe"] == "clarao_sem_canal" for r in raios)
    possiveis = sum(r["classe"] == "possivel" for r in raios)

    with open(f"{a.saida}.csv", "w", newline="", encoding="utf-8") as f:
        campos = ["raio", "inicio_s", "fim_s", "intensidade", "quadro_inicial", "quadro_final"]
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for p in pulsos:
            w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in p.items()})
    resumo = {"video": a.video, "duracao_s": round(total / fps, 2), "fps": fps,
              "quadros_repetidos": int(total - len(numeros)),
              "sequencias_com_canal": sequencias, "canais_distintos": canais_distintos,
              "claroes_sem_canal": sem_canal, "possiveis": possiveis,
              "pulsos": len(pulsos),
              "quadros_com_linha": len(quadros_com_linha),
              "detalhe": [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()
                           if k not in ("forte", "so_linha")}
                          for r in raios]}
    with open(f"{a.saida}.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    grafico(residuo, inicios, pulsos, raios, f"{a.saida}.png",
            f"Sequências com canal: {sequencias} | canais distintos: {canais_distintos} | "
            f"clarões sem canal: {sem_canal} | possíveis: {possiveis}")
    quadros = escolhidos or escolher_quadros(pulsos, raios)
    canais = [c for r in raios for c in r["canais"]]
    if montagem(a.video, quadros, fps, recorte, f"{a.saida}_quadros.jpg", canais):
        print(f"Montagem salva em {a.saida}_quadros.jpg")
    else:
        print("Nenhum pulso detectado: montagem nao gerada.")
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    for p in pulsos:
        print(f"pulso {p['inicio_s']:7.3f}s  dur {1000*(p['fim_s']-p['inicio_s']):5.1f} ms  "
              f"int {p['intensidade']:6.1f}  quadros {p['quadro_inicial']}-{p['quadro_final']}")


if __name__ == "__main__":
    main()
