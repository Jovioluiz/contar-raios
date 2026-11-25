#!/usr/bin/env python3
"""Marca a mao cada piscada de raio e grava em anotacoes.csv (usado por avaliar.py).

Uso:
    py marcar.py                              # abre, em ordem, os videos ainda nao anotados
    py marcar.py videos/video_exemplo.mp4     # um ou mais videos (da pasta videos/)

Teclas:
    espaco          tocar / pausar
    d  ou  ->       proximo quadro           a  ou  <-    quadro anterior
    w  ou  cima     avanca 1 s               s  ou  baixo volta 1 s
    1               marca o quadro atual: canal visivel
    2               marca o quadro atual: so o clarao
    3               marca o quadro atual: duvida (nao sei se e raio)
    m               marca o quadro atual com o ultimo tipo usado
    t               troca o tipo da marca mais proxima (ate 1 s de distancia)
    x               apaga a marca mais proxima (ate 1 s de distancia)
    n               video conferido, sem raio (so quando nao ha marcas)
    q               vai para o proximo video
    Esc             sai

Marque o primeiro quadro de cada piscada (cada vez que o clarao ou o canal acende);
um relampago com varias piscadas leva uma marca para cada uma. Cada mudanca e gravada
na hora. A barra no pe da janela mostra as marcas (amarelo: canal, azul: clarao, rosa: duvida) e a posicao
(branco); clique nela para pular. Videos abertos e fechados sem marca e sem "n" ficam
fora do arquivo (nao conferidos). No avaliar.py, as marcas de duvida sao neutras.
"""
import argparse
import csv
import io
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from avaliar import DUVIDA, EXTENSOES, ler_anotacoes

PASTA = Path(__file__).resolve().parent
JANELA = "marcar.py"
LARGURA_MAX, ALTURA_MAX = 1280, 720  # tamanho maximo da imagem na tela
LARGURA_MIN = 980  # espaco para o texto, mesmo em videos verticais
TOPO, RODAPE, BARRA = 38, 56, 22
CACHE = 120  # quadros guardados para voltar sem reabrir o video
AMARELO, BRANCO, CINZA = (0, 220, 255), (255, 255, 255), (150, 150, 150)
TIPOS = ("canal", "clarao", DUVIDA)  # teclas 1, 2 e 3
CORES = {"canal": AMARELO, "clarao": (255, 200, 60), DUVIDA: (200, 110, 255), "": AMARELO}

# Codigos de waitKeyEx para as setas (Windows e Linux).
ESQUERDA, DIREITA = {2424832, 65361}, {2555904, 65363}
CIMA, BAIXO = {2490368, 65362}, {2621440, 65364}

CABECALHO = (
    "# Inicio de cada piscada de raio, em segundos (quadro / fps). Gerado por marcar.py.\n"
    "# Tempo vazio: video conferido, sem raio. Videos fora do arquivo nao foram conferidos.\n"
    "# Tipo: canal (canal visivel), clarao (so o clarao) ou duvida.\n"
    "video,tempo_s,tipo\n")


class Leitor:
    """Le quadros por numero, com cache para ir e voltar quadro a quadro."""

    def __init__(self, caminho):
        self.video = cv2.VideoCapture(str(caminho))
        if not self.video.isOpened():
            raise SystemExit(f"Nao foi possivel abrir o video: {caminho}")
        self.fps = self.video.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = max(1, int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)))
        w = self.video.get(cv2.CAP_PROP_FRAME_WIDTH) or LARGURA_MAX
        h = self.video.get(cv2.CAP_PROP_FRAME_HEIGHT) or ALTURA_MAX
        self.escala = min(1.0, LARGURA_MAX / w, ALTURA_MAX / h)
        self.proximo = 0  # numero do quadro que o proximo read() devolve
        self.cache = OrderedDict()

    def _guardar(self, n, img):
        if self.escala < 1:
            img = cv2.resize(img, None, fx=self.escala, fy=self.escala, interpolation=cv2.INTER_AREA)
        self.cache[n] = img
        self.cache.move_to_end(n)
        while len(self.cache) > CACHE:
            self.cache.popitem(last=False)
        return img

    def _ler_ate(self, n):
        """Le em sequencia ate o quadro n, guardando os ultimos no cache."""
        while self.proximo <= n:
            if n - self.proximo >= CACHE:
                ok = self.video.grab()
            else:
                ok, img = self.video.read()
                if ok:
                    self._guardar(self.proximo, img)
            if not ok:  # o video acabou antes do que o cabecalho dizia
                self.total = max(1, self.proximo)
                return False
            self.proximo += 1
        return True

    def quadro(self, n):
        n = max(0, min(n, self.total - 1))
        if n in self.cache:
            self.cache.move_to_end(n)
            return n, self.cache[n]
        if not (self.proximo <= n <= self.proximo + 2 * self.fps):
            # Para tras ou longe: reposiciona um pouco antes, para que voltar quadro a
            # quadro depois venha do cache.
            inicio = max(0, n - CACHE // 2) if n < self.proximo else n
            self.video.set(cv2.CAP_PROP_POS_FRAMES, inicio)
            self.proximo = inicio
        if not self._ler_ate(n):
            return self.quadro(self.total - 1)
        return n, self.cache[n]

    def fechar(self):
        self.video.release()


def relogio(segundos):
    m, s = divmod(segundos, 60)
    return f"{int(m):02d}:{s:06.3f}"


def texto(tela, frase, x, y, cor=BRANCO, tamanho=0.55):
    cv2.putText(tela, frase, (x, y), cv2.FONT_HERSHEY_SIMPLEX, tamanho, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tela, frase, (x, y), cv2.FONT_HERSHEY_SIMPLEX, tamanho, cor, 1, cv2.LINE_AA)


def desenhar(img, nome, n, leitor, marcas, sem_raio, tocando, aviso, tipo_atual):
    """Monta a tela: informacoes em cima, imagem no meio, ajuda e linha do tempo embaixo.

    marcas: lista de (tempo, tipo).
    """
    h, w = img.shape[:2]
    largura = max(w, LARGURA_MIN)
    tela = np.zeros((TOPO + h + RODAPE, largura, 3), np.uint8)
    x0 = (largura - w) // 2
    tela[TOPO:TOPO + h, x0:x0 + w] = img
    fps, t = leitor.fps, n / leitor.fps
    aqui = [tipo for m, tipo in marcas if round(m * fps) == n]
    if aqui:  # moldura no quadro marcado, na cor do tipo
        cv2.rectangle(tela, (x0, TOPO), (x0 + w - 1, TOPO + h - 1), CORES[aqui[0]], 3)
        texto(tela, aqui[0] or "sem tipo", x0 + 10, TOPO + 28, CORES[aqui[0]], 0.8)

    estado = "TOCANDO" if tocando else "PAUSADO"
    texto(tela, f"{nome}   quadro {n}/{leitor.total - 1}   {relogio(t)}  ({t:.3f} s)   {estado}", 10, 25)
    if sem_raio and not marcas:
        resumo = "SEM RAIO"
    else:
        contagem = [f"{sum(tp == tipo for _, tp in marcas)} {tipo}" for tipo in TIPOS]
        resumo = f"marcas: {len(marcas)} ({', '.join(contagem)})   m = {tipo_atual}"
    (lt, _), _ = cv2.getTextSize(resumo, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x_resumo = max(largura - lt - 12, 10)
    cv2.rectangle(tela, (x_resumo - 6, 4), (largura, TOPO - 4), (0, 0, 0), -1)  # nao sobrepor o titulo
    texto(tela, resumo, x_resumo, 25, AMARELO if (marcas or sem_raio) else CINZA)

    base = TOPO + h
    ajuda = ("espaco tocar | a/d quadro | s/w 1 s | 1 canal 2 clarao 3 duvida | m repete | "
             "t tipo | x apaga | n sem raio | q prox | Esc")
    texto(tela, aviso or ajuda, 10, base + 20, AMARELO if aviso else CINZA, 0.45)

    # Linha do tempo: marcas na cor do tipo, posicao em branco.
    y0, y1 = base + RODAPE - BARRA - 4, base + RODAPE - 4
    cv2.rectangle(tela, (10, y0), (largura - 10, y1), (60, 60, 60), -1)
    ultimo = max(leitor.total - 1, 1)
    posicao = lambda q: int(10 + (largura - 20) * q / ultimo)
    for m, tipo in marcas:
        x = posicao(m * fps)
        cv2.line(tela, (x, y0), (x, y1), CORES[tipo], 2)
    x = posicao(n)
    cv2.line(tela, (x, y0 - 4), (x, y1 + 2), BRANCO, 2)
    return tela, (y0, y1, largura)


def linha_csv(*campos):
    saida = io.StringIO()
    csv.writer(saida, lineterminator="").writerow(campos)
    return saida.getvalue()


def do_video(linha, nome):
    if not linha.strip() or linha.lstrip().startswith("#"):
        return False
    campos = next(csv.reader([linha]), [])
    return bool(campos) and campos[0].strip() == nome


def salvar(caminho, nome, marcas, sem_raio):
    """Troca as linhas deste video no arquivo, mantendo as demais e os comentarios."""
    if caminho.exists():
        linhas = caminho.read_text(encoding="utf-8-sig").splitlines()
    else:
        linhas = CABECALHO.splitlines()
    # Cabecalho antigo, sem a coluna tipo, e atualizado.
    linhas = ["video,tempo_s,tipo" if l.strip() == "video,tempo_s" else l for l in linhas]
    if not any(l.strip().startswith("video,") for l in linhas):
        linhas.insert(0, "video,tempo_s,tipo")
    novas = [linha_csv(nome, f"{t:.3f}", tipo) for t, tipo in sorted(marcas)]
    if not novas and sem_raio:
        novas = [linha_csv(nome, "", "")]
    saida, colocado = [], False
    for linha in linhas:
        if do_video(linha, nome):
            if not colocado:
                saida += novas
                colocado = True
            continue
        saida.append(linha)
    if not colocado:
        saida += novas
    temporario = caminho.with_suffix(".tmp")
    temporario.write_text("\n".join(saida) + "\n", encoding="utf-8")
    os.replace(temporario, caminho)


def marcar_video(caminho, arquivo, marcas, sem_raio):
    """Abre um video para marcar. Devolve False se o usuario pediu para sair."""
    nome = caminho.name
    leitor = Leitor(caminho)
    marcas = sorted(marcas)  # (tempo, tipo)
    n, tocando, aviso, avisos = 0, False, "", 0
    tipo_atual = TIPOS[0]
    clique = {}

    def proxima(t):
        """Indice da marca mais proxima de t, ate 1 s; None se nao houver."""
        perto = [(abs(m - t), i) for i, (m, _) in enumerate(marcas) if abs(m - t) <= 1.0]
        return min(perto)[1] if perto else None

    def ao_clicar(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            clique["x"], clique["y"] = x, y

    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(JANELA, ao_clicar)
    try:
        while True:
            n, img = leitor.quadro(n)
            tela, (y0, y1, largura) = desenhar(img, nome, n, leitor, marcas, sem_raio, tocando,
                                               aviso if avisos > 0 else "", tipo_atual)
            avisos -= 1
            cv2.imshow(JANELA, tela)
            tecla = cv2.waitKeyEx(max(1, int(1000 / leitor.fps)) if tocando else 30)
            if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                return False  # janela fechada no X
            if clique:
                x, y = clique.pop("x"), clique.pop("y")
                if y0 - 8 <= y <= y1 + 8:
                    n = round((x - 10) / (largura - 20) * (leitor.total - 1))
                    tocando = False
            if tecla == -1:
                if tocando:
                    n += 1
                    tocando = n < leitor.total - 1
                continue

            mudou = False
            if tecla == 27:
                return False
            if tecla in (ord("q"), ord("Q")):
                return True
            if tecla == ord(" "):
                tocando = not tocando
            elif tecla in DIREITA or tecla in (ord("d"), ord("D")):
                n, tocando = n + 1, False
            elif tecla in ESQUERDA or tecla in (ord("a"), ord("A")):
                n, tocando = n - 1, False
            elif tecla in CIMA or tecla in (ord("w"), ord("W")):
                n += round(leitor.fps)
            elif tecla in BAIXO or tecla in (ord("s"), ord("S")):
                n -= round(leitor.fps)
            elif tecla in (ord("1"), ord("2"), ord("3"), ord("m"), ord("M")):
                if tecla in (ord("1"), ord("2"), ord("3")):
                    tipo_atual = TIPOS[tecla - ord("1")]
                t = round(n / leitor.fps, 3)
                if any(round(m * leitor.fps) == n for m, _ in marcas):
                    aviso = f"Este quadro ja esta marcado ({t:.3f} s); use t para trocar o tipo"
                else:
                    marcas = sorted(marcas + [(t, tipo_atual)])
                    sem_raio, mudou = False, True
                    aviso = f"Marcado {relogio(t)} ({t:.3f} s) como {tipo_atual}"
                tocando = False
            elif tecla in (ord("t"), ord("T")):
                i = proxima(n / leitor.fps)
                if i is None:
                    aviso = "Nenhuma marca a menos de 1 s daqui"
                else:
                    m, tipo = marcas[i]
                    novo = TIPOS[(TIPOS.index(tipo) + 1) % len(TIPOS)] if tipo in TIPOS else TIPOS[0]
                    marcas[i] = (m, novo)
                    mudou = True
                    aviso = f"Marca de {m:.3f} s agora e {novo}"
            elif tecla in (ord("x"), ord("X")):
                i = proxima(n / leitor.fps)
                if i is None:
                    aviso = "Nenhuma marca a menos de 1 s daqui"
                else:
                    m, _ = marcas.pop(i)
                    mudou = True
                    aviso = f"Apagada a marca de {m:.3f} s"
            elif tecla in (ord("n"), ord("N")):
                if marcas:
                    aviso = "Ha marcas neste video: apague-as (x) antes de marcar sem raio"
                else:
                    sem_raio, mudou = not sem_raio, True
                    aviso = "Video marcado como sem raio" if sem_raio else "Video volta a nao conferido"
            else:
                continue
            avisos = round(2.5 * 1000 / 30)  # cerca de 2,5 s de mensagem
            if mudou:
                salvar(arquivo, nome, marcas, sem_raio)
    finally:
        leitor.fechar()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path, help="videos a marcar (padrao: os nao anotados)")
    ap.add_argument("--anotacoes", type=Path, default=PASTA / "anotacoes.csv")
    ap.add_argument("--pasta", type=Path, default=PASTA / "videos", help="pasta dos videos")
    a = ap.parse_args()

    anotacoes = ler_anotacoes(a.anotacoes) if a.anotacoes.exists() else {}
    if a.videos:
        videos = a.videos
    else:
        videos = sorted(v for v in a.pasta.iterdir()
                        if v.is_file() and v.suffix.lower() in EXTENSOES and v.name not in anotacoes)
        if not videos:
            raise SystemExit("Todos os videos da pasta ja estao anotados.")
        print(f"{len(videos)} video(s) sem anotacao.")
    for video in videos:
        if not video.is_file():
            print(f"Nao encontrado: {video}")
            continue
        if video.resolve().parent != a.pasta.resolve():
            print(f"Aviso: {video.name} nao esta em {a.pasta}; avaliar.py procura os videos la.")
        anotado = anotacoes.get(video.name)
        print(f"Abrindo {video.name}" + (f" ({len(anotado)} marca(s) ja gravadas)" if anotado else ""))
        continuar = marcar_video(video, a.anotacoes, anotado or [], anotado == [])
        if not continuar:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
