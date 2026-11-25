#!/usr/bin/env python3
"""Compara o detector com as piscadas de raio marcadas a mao.

Uso:
    py avaliar.py                       # roda o detector nos videos anotados e compara
    py avaliar.py --reaproveitar        # usa os .json/.csv ja gerados na pasta de saida
    py avaliar.py -- --limiar 10        # repassa opcoes ao contar_raios.py

Anotacoes (anotacoes.csv, separado por virgula, linhas com # sao ignoradas):
    video,tempo_s,tipo
    video_exemplo.mp4,0.15,canal
    video_exemplo.mp4,0.23,canal
    video_exemplo.mp4,3.10,clarao
    video_exemplo.mp4,4.80,duvida
    10824285-hd_1920_1080_30fps.mp4,,

Uma linha por piscada (cada vez que a luz acende), com o instante em segundos e o
tipo: canal (canal visivel), clarao (so o clarao) ou duvida. O tipo pode ficar vazio.
Uma linha com tempo vazio diz que o video foi conferido e nao tem raio. Videos fora
do arquivo nao entram na avaliacao. O jeito mais facil de preencher e o marcar.py.

A comparacao e feita em dois niveis:

  Piscadas: cada marca e casada com no maximo um pulso do detector (o .csv dele), e
  cada pulso com no maximo uma marca, sempre o par mais proximo, ate
  --tolerancia-pulso segundos entre a marca e o inicio do quadro do pulso. Marca sem pulso e piscada perdida; pulso sem marca
  e pulso extra (falso positivo).

  Relampagos: as marcas sao agrupadas em relampagos pela mesma regra do detector
  (proxima marca ate --gap-raio-s depois da anterior e ate --max-duracao-s depois
  da primeira). Um evento acerta um relampago marcado se os intervalos se cruzam,
  com --tolerancia segundos de folga. Dois relampagos marcados num so evento contam
  como "fundidos"; um relampago marcado que cai em varios eventos, como "dividido".

Em ambos os niveis:
  - Marcas de duvida sao neutras: nao contam como perdidas, e um pulso ou evento que
    so coincide com duvidas nao conta como acerto nem como falso positivo.
  - So contam as classes de --classes. Pulsos e eventos "possivel" aparecem a parte,
    para mostrar quanto se ganharia ao aceita-los.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent
EXTENSOES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
DUVIDA = "duvida"
TIPOS = {"": "", "canal": "canal", "clarao": "clarao", "clarão": "clarao",
         "duvida": DUVIDA, "dúvida": DUVIDA}
ORDEM_TIPOS = ["canal", "clarao", "sem tipo", DUVIDA]


def ler_anotacoes(caminho):
    """Devolve {video: [(tempo, tipo)]}; lista vazia quer dizer conferido e sem raio."""
    anotacoes = {}
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        linhas = (l for l in f if l.strip() and not l.lstrip().startswith("#"))
        for linha in csv.DictReader(linhas):
            video = (linha.get("video") or "").strip()
            if not video:
                continue
            marcas = anotacoes.setdefault(video, [])
            texto = (linha.get("tempo_s") or "").strip().replace(",", ".")
            if not texto:
                continue
            try:
                tempo = float(texto)
            except ValueError:
                raise SystemExit(f"{caminho}: tempo invalido '{texto}' para {video}")
            tipo = (linha.get("tipo") or "").strip().lower()
            if tipo not in TIPOS:
                raise SystemExit(f"{caminho}: tipo '{tipo}' invalido para {video} "
                                 f"(use canal, clarao, duvida ou deixe vazio)")
            marcas.append((tempo, TIPOS[tipo]))
    return {v: sorted(m) for v, m in anotacoes.items()}


def detectar(video, prefixo, extras, reaproveitar):
    """Devolve (resumo do .json, pulsos do .csv) do detector. Cada pulso e
    (inicio em segundos, quadro inicial)."""
    resumo, tabela = Path(f"{prefixo}.json"), Path(f"{prefixo}.csv")
    if not (reaproveitar and resumo.exists() and tabela.exists()):
        ambiente = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        processo = subprocess.run(
            [sys.executable, str(PASTA / "contar_raios.py"), str(video), "--saida", str(prefixo), *extras],
            capture_output=True, env=ambiente)
        if processo.returncode != 0:
            erro = (processo.stderr or processo.stdout).decode("utf-8", errors="replace").strip()
            raise RuntimeError(erro.splitlines()[-1] if erro else "erro desconhecido")
    with open(tabela, newline="", encoding="utf-8") as f:
        pulsos = [(float(l["inicio_s"]), int(l["quadro_inicial"])) for l in csv.DictReader(f)]
    return json.loads(resumo.read_text(encoding="utf-8")), sorted(pulsos)


def evento_do_pulso(t, eventos):
    """Evento (do .json) que contem o pulso que comeca em t, ou None."""
    for e in eventos:
        if e["inicio_s"] - 1e-3 <= t <= e["fim_s"] + 1e-3:
            return e
    return None


def casar(marcas, pulsos, tolerancia, ocupados=()):
    """Casa marcas e pulsos um a um, sempre o par mais proximo primeiro.
    Devolve {indice da marca: indice do pulso}."""
    pares = sorted((abs(p - m), i, j) for i, m in enumerate(marcas) for j, p in enumerate(pulsos)
                   if abs(p - m) <= tolerancia and j not in ocupados)
    casadas, usados = {}, set()
    for _, i, j in pares:
        if i not in casadas and j not in usados:
            casadas[i] = j
            usados.add(j)
    return casadas


def agrupar_marcas(marcas, gap_raio, max_duracao):
    """Junta as marcas em relampagos pela mesma regra do detector."""
    grupos = []
    for t, tipo in marcas:
        g = grupos[-1] if grupos else None
        if g and t - g["fim"] <= gap_raio and t - g["inicio"] <= max_duracao:
            g["fim"] = t
            g["tipos"].append(tipo)
        else:
            grupos.append({"inicio": t, "fim": t, "tipos": [tipo]})
    for g in grupos:
        certos = [x for x in g["tipos"] if x != DUVIDA]
        g["duvida"] = not certos
        g["tipo"] = (DUVIDA if not certos else "canal" if "canal" in certos
                     else "clarao" if "clarao" in certos else "")
    return grupos


def cruza(grupo, evento, tolerancia):
    return evento["inicio_s"] - tolerancia <= grupo["fim"] and grupo["inicio"] <= evento["fim_s"] + tolerancia


def proporcao(a, b):
    return f"{a / b:.0%}" if b else "-"


def nome_tipo(tipo):
    return tipo or "sem tipo"


def ordenar_tipos(chaves):
    return sorted(chaves, key=lambda k: ORDEM_TIPOS.index(k) if k in ORDEM_TIPOS else len(ORDEM_TIPOS))


def avaliar_piscadas(nome, marcas, pulsos, fps, eventos, classes, tolerancia, por_tipo, detalhes):
    """Nivel de piscadas. Devolve os totais do video.

    A marca e o inicio do quadro (quadro / fps); o pulso comeca dentro do quadro, na
    linha em que o obturador rolante o pegou. Por isso o casamento usa o inicio do
    quadro do pulso, e nao o inicio_s dele.
    """
    quadros = [q / fps for _, q in pulsos]
    pulsos = [t for t, _ in pulsos]
    certas = [(t, tipo) for t, tipo in marcas if tipo != DUVIDA]
    duvidas = [t for t, tipo in marcas if tipo == DUVIDA]
    evento_de = [evento_do_pulso(p, eventos) for p in pulsos]
    contado = [e is not None and e["classe"] in classes for e in evento_de]

    casadas = casar([t for t, _ in certas], quadros, tolerancia)
    casadas_duvida = casar(duvidas, quadros, tolerancia, ocupados=set(casadas.values()))
    usados = set(casadas.values()) | set(casadas_duvida.values())

    def linha(resultado, marca, t, j):
        e = evento_de[j] if j is not None else None
        return {"video": nome, "resultado": resultado, "marca": marca, "tempo_marcado_s": t,
                "pulso_s": pulsos[j] if j is not None else "",
                "diferenca_quadros": round((quadros[j] - t) * fps) if j is not None and t != "" else "",
                "evento_inicio_s": e["inicio_s"] if e else "", "evento_fim_s": e["fim_s"] if e else "",
                "classe": e["classe"] if e else ""}

    v = dict(marcadas=len(certas), pulsos=sum(contado), acertos=0, perdidas=0, possiveis=0, extras=0,
             duvidas=len(duvidas))
    for i, (t, tipo) in enumerate(certas):
        conta = por_tipo.setdefault(nome_tipo(tipo), [0, 0, 0, 0])
        conta[0] += 1
        j = casadas.get(i)
        if j is not None and contado[j]:
            v["acertos"] += 1
            conta[1] += 1
            resultado = "acerto"
        else:
            v["perdidas"] += 1
            conta[2] += 1
            if j is not None:
                v["possiveis"] += 1
                conta[3] += 1
            resultado = "perdida_mas_possivel" if j is not None else "perdida"
        detalhes.append(linha(resultado, nome_tipo(tipo), t, j))
    for i, t in enumerate(duvidas):
        conta = por_tipo.setdefault(DUVIDA, [0, 0, 0, 0])
        conta[0] += 1
        j = casadas_duvida.get(i)
        achou = j is not None and contado[j]
        conta[1] += achou
        detalhes.append(linha("duvida_detectada" if achou else "duvida_nao_detectada", DUVIDA, t, j))
    for j in range(len(pulsos)):
        if contado[j] and j not in usados:
            v["extras"] += 1
            detalhes.append(linha("pulso_extra", "", "", j))
    v["pulsos"] -= sum(contado[j] for j in casadas_duvida.values())  # pulsos so de duvida: neutros
    return v


def avaliar_relampagos(nome, marcas, eventos, classes, tolerancia, gap_raio, max_duracao, detalhes):
    """Nivel de relampagos. Devolve os totais do video."""
    grupos = agrupar_marcas(marcas, gap_raio, max_duracao)
    contados = [e for e in eventos if e["classe"] in classes]
    possiveis = [e for e in eventos if e["classe"] not in classes]
    v = dict(marcados=sum(not g["duvida"] for g in grupos), eventos=0, acertos=0, falsos=0,
             perdidos=0, possiveis=0, fundidos=0, divididos=0)

    def linha(resultado, g, e, n_eventos=""):
        return {"video": nome, "resultado": resultado,
                "marca": nome_tipo(g["tipo"]) if g else "", "marcas": len(g["tipos"]) if g else "",
                "marca_inicio_s": g["inicio"] if g else "", "marca_fim_s": g["fim"] if g else "",
                "eventos": n_eventos, "evento_inicio_s": e["inicio_s"] if e else "",
                "evento_fim_s": e["fim_s"] if e else "", "classe": e["classe"] if e else "",
                "pulsos": e["pulsos"] if e else ""}

    for g in grupos:
        achados = [e for e in contados if cruza(g, e, tolerancia)]
        if g["duvida"]:
            detalhes.append(linha("duvida_detectada" if achados else "duvida_nao_detectada", g,
                                  achados[0] if achados else None, len(achados)))
        elif achados:
            v["acertos"] += 1
            v["divididos"] += len(achados) > 1
            detalhes.append(linha("dividido" if len(achados) > 1 else "acerto", g, achados[0], len(achados)))
        else:
            v["perdidos"] += 1
            quase = [e for e in possiveis if cruza(g, e, tolerancia)]
            v["possiveis"] += bool(quase)
            detalhes.append(linha("perdido_mas_possivel" if quase else "perdido", g,
                                  quase[0] if quase else None, len(quase)))
    for e in contados:
        dentro = [g for g in grupos if cruza(g, e, tolerancia)]
        certos = [g for g in dentro if not g["duvida"]]
        if certos:
            v["eventos"] += 1
            if len(certos) > 1:
                v["fundidos"] += len(certos) - 1
                detalhes.append(linha("fundido", None, e, len(certos)))
        elif not dentro:
            v["eventos"] += 1
            v["falsos"] += 1
            detalhes.append(linha("falso_positivo", None, e))
        else:
            detalhes.append(linha("evento_so_duvida", None, e))
    return v


def gravar(caminho, campos, linhas, chave):
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(sorted(linhas, key=chave))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anotacoes", type=Path, default=PASTA / "anotacoes.csv")
    ap.add_argument("--videos", type=Path, default=PASTA / "videos")
    ap.add_argument("--saida", type=Path, default=PASTA / "videos" / "avaliacao",
                    help="pasta dos resultados do detector e do relatorio")
    ap.add_argument("--tolerancia-pulso", type=float, default=0.1,
                    help="distancia maxima, em segundos, entre uma marca e o pulso casado com ela")
    ap.add_argument("--tolerancia", type=float, default=0.5,
                    help="segundos de folga em cada lado do evento, no nivel de relampagos")
    ap.add_argument("--gap-raio-s", type=float, default=0.5,
                    help="regra para agrupar as marcas em relampagos (use o mesmo valor do detector)")
    ap.add_argument("--max-duracao-s", type=float, default=2.0,
                    help="regra para agrupar as marcas em relampagos (use o mesmo valor do detector)")
    ap.add_argument("--classes", default="raio_com_canal,clarao_sem_canal",
                    help="classes que contam como deteccao, separadas por virgula")
    ap.add_argument("--reaproveitar", action="store_true", help="nao roda o detector se o .json ja existir")
    ap.add_argument("extras", nargs="*", help="opcoes repassadas ao contar_raios.py (depois de --)")
    a = ap.parse_args()
    classes = {c.strip() for c in a.classes.split(",") if c.strip()}

    if not a.anotacoes.exists():
        raise SystemExit(f"Nao achei {a.anotacoes}. Marque os raios com: py marcar.py")
    anotacoes = ler_anotacoes(a.anotacoes)
    if not anotacoes:
        raise SystemExit(f"Nenhuma anotacao em {a.anotacoes}.")
    a.saida.mkdir(parents=True, exist_ok=True)

    det_piscadas, det_relampagos, por_tipo = [], [], {}
    tp = dict(marcadas=0, pulsos=0, acertos=0, perdidas=0, possiveis=0, extras=0, duvidas=0)
    tr = dict(marcados=0, eventos=0, acertos=0, falsos=0, perdidos=0, possiveis=0, fundidos=0, divididos=0)
    print(f"{'':<34} {'---------- piscadas ----------':^31}  {'------------ relampagos ------------':^37}")
    print(f"{'Video':<34} {'Marc.':>5} {'Puls.':>5} {'Acert.':>6} {'Perd.':>5} {'Extra':>5}"
          f"   {'Marc.':>5} {'Event.':>6} {'Acert.':>6} {'Perd.':>5} {'Falso':>5} {'Fund.':>5} {'Div.':>4}")
    for nome, marcas in anotacoes.items():
        video = a.videos / nome
        if not video.is_file():
            print(f"{nome:<34} video nao encontrado")
            continue
        try:
            dados, pulsos = detectar(video, a.saida / nome, a.extras, a.reaproveitar)
        except RuntimeError as erro:
            print(f"{nome:<34} FALHOU: {erro}")
            continue
        p = avaliar_piscadas(nome, marcas, pulsos, dados["fps"], dados["detalhe"], classes, a.tolerancia_pulso,
                             por_tipo, det_piscadas)
        r = avaliar_relampagos(nome, marcas, dados["detalhe"], classes, a.tolerancia, a.gap_raio_s,
                               a.max_duracao_s, det_relampagos)
        for k in tp:
            tp[k] += p[k]
        for k in tr:
            tr[k] += r[k]
        print(f"{nome[:34]:<34} {p['marcadas']:>5} {p['pulsos']:>5} {p['acertos']:>6} {p['perdidas']:>5} "
              f"{p['extras']:>5}   {r['marcados']:>5} {r['eventos']:>6} {r['acertos']:>6} {r['perdidos']:>5} "
              f"{r['falsos']:>5} {r['fundidos']:>5} {r['divididos']:>4}")

    print("-" * 110)
    print(f"{'TOTAL':<34} {tp['marcadas']:>5} {tp['pulsos']:>5} {tp['acertos']:>6} {tp['perdidas']:>5} "
          f"{tp['extras']:>5}   {tr['marcados']:>5} {tr['eventos']:>6} {tr['acertos']:>6} {tr['perdidos']:>5} "
          f"{tr['falsos']:>5} {tr['fundidos']:>5} {tr['divididos']:>4}")

    print("\nPiscadas")
    print(f"  Precisao (pulsos que sao piscadas marcadas): {proporcao(tp['acertos'], tp['pulsos'])}")
    print(f"  Revocacao (piscadas encontradas):            {proporcao(tp['acertos'], tp['marcadas'])}")
    print(f"  Perdidas que viraram 'possivel':             {tp['possiveis']} de {tp['perdidas']}")
    print("Relampagos (marcas agrupadas com a regra do detector)")
    print(f"  Precisao (eventos com relampago marcado):    {proporcao(tr['eventos'] - tr['falsos'], tr['eventos'])}")
    print(f"  Revocacao (relampagos encontrados):          {proporcao(tr['acertos'], tr['marcados'])}")
    print(f"  Perdidos que viraram 'possivel':             {tr['possiveis']} de {tr['perdidos']}")
    print(f"  Fundidos / divididos:                        {tr['fundidos']} / {tr['divididos']}")

    if por_tipo:
        print(f"\n{'Piscadas por tipo':<20} {'Marc.':>5} {'Encontr.':>8} {'Perd.':>5} {'Possiv.':>7} {'Taxa':>5}")
        for tipo in ordenar_tipos(por_tipo):
            m, enc, perd, poss = por_tipo[tipo]
            if tipo == DUVIDA:
                print(f"{tipo:<20} {m:>5} {enc:>8} {'-':>5} {'-':>7} {proporcao(enc, m):>5}   (neutras)")
            else:
                print(f"{tipo:<20} {m:>5} {enc:>8} {perd:>5} {poss:>7} {proporcao(enc, m):>5}")

    rel_p = a.saida / "avaliacao.csv"
    rel_r = a.saida / "avaliacao_relampagos.csv"
    gravar(rel_p, ["video", "resultado", "marca", "tempo_marcado_s", "pulso_s", "diferenca_quadros",
                   "evento_inicio_s", "evento_fim_s", "classe"], det_piscadas,
           lambda d: (d["video"], d["pulso_s"] if d["tempo_marcado_s"] == "" else d["tempo_marcado_s"]))
    gravar(rel_r, ["video", "resultado", "marca", "marcas", "marca_inicio_s", "marca_fim_s", "eventos",
                   "evento_inicio_s", "evento_fim_s", "classe", "pulsos"], det_relampagos,
           lambda d: (d["video"], d["evento_inicio_s"] if d["marca_inicio_s"] == "" else d["marca_inicio_s"]))
    print(f"\nDetalhe por piscada:   {rel_p}\nDetalhe por relampago: {rel_r}")


if __name__ == "__main__":
    main()
