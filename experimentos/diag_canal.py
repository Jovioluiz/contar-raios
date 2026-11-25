"""diag_canal.py video resultado.json t1 [t2 ...]
Refaz validar_forma para a sequencia de cada evento que comeca em t e diz por que
cada candidato a canal foi recusado."""
import sys, json, os
import numpy as np, cv2
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import contar_raios as c
VERBOSO = False

video, arq = sys.argv[1], sys.argv[2]
d = json.load(open(arq, encoding="utf-8"))
fps = d["fps"]; janela = max(8, round(fps / 2)); limiar = 45
acesos = set()
for e in d["detalhe"]: acesos.update(range(e["quadro_inicial"] - janela // 2, e["quadro_final"] + 2 * janela + 1))
for arg in sys.argv[3:]:
    if arg.startswith("q"):  # sequencia explicita: q<ini>-<fim>
        ini, fim = map(int, arg[1:].split("-")); ev = {"inicio_s": ini / fps, "classe": "sequencia"}
    else:
        t = float(arg); ev = min(d["detalhe"], key=lambda e: abs(e["inicio_s"] - t))
        ini, fim = ev["quadro_inicial"], ev["quadro_final"]
    ultimo = fim + 2 * janela
    cinzas, _ = c.ler_cinzas(video, set(range(max(0, ini - 3 - 3 * janela), ultimo + 3 * janela + 1)))
    livres = lambda f: [q for q in f if q in cinzas and q not in acesos]
    antes = livres(range(ini - 3, ini - 3 - 3 * janela, -1))[:janela][::-1]
    depois = livres(range(ultimo + 1, ultimo + 1 + 3 * janela))[:janela]
    evento = [q for q in range(ini, ultimo + 1) if q in cinzas]
    H, W = cinzas[evento[0]].shape
    if len(antes) >= 4:
        cen = np.zeros((H, W), np.uint8)
        for q in antes: cen |= c.estruturas_finas(cinzas[q], limiar)
    else:
        soma = sum(c.estruturas_finas(cinzas[q], limiar).astype(np.int16) for q in evento)
        cen = (soma >= 0.6 * len(evento)).astype(np.uint8)
    cen = cv2.dilate(cen, c.ELIPSE(7))
    vz = np.zeros((H, W), np.int16)
    for q in depois: vz += cv2.dilate(c.estruturas_finas(cinzas[q], limiar), c.ELIPSE(7))
    perm = (vz > len(depois) / 2).astype(np.uint8)
    print("   antes", len(antes), "depois", len(depois))
    minimo = c.MIN_COMPRIMENTO_CANAL * H
    print(f"\n== evento {ev['inicio_s']}s quadros {ini}-{fim} classe {ev['classe']}  (min extensao {minimo:.0f}px)")
    # quadro a quadro: o que sobra antes e depois do filtro de pedacos
    linhas = {}; cont = np.zeros((H, W), np.int16)
    for q in evento:
        f = c.estruturas_finas(cinzas[q], limiar) & (1 - cen)
        fech = cv2.morphologyEx(f, cv2.MORPH_CLOSE, c.ELIPSE(3))
        n, rot, st, _ = cv2.connectedComponentsWithStats(fech, connectivity=8)
        maiores = sorted(((np.hypot(st[i, 2], st[i, 3]), i) for i in range(1, n)), reverse=True)[:2]
        desc = []
        for ext, i in maiores:
            p = (rot == i).astype(np.uint8); fm = c.medir_forma(p)
            desc.append(f"ext{ext:.0f} larg{fm['largura']:.1f}")
        ps = c.componentes_finos(f, minimo)
        if ps:
            linhas[q] = np.bitwise_or.reduce(ps); cont += cv2.dilate(linhas[q], c.ELIPSE(3)).astype(np.int16)
        if VERBOSO and f.sum() > 0 and q <= fim + 3:
            print(f"   q{q}: finos {int(f.sum())} | maiores: {', '.join(desc)} | aceitos {len(ps)}")
    mapa = (cont >= c.MIN_QUADROS_CANAL).astype(np.uint8)
    print(f"   quadros com linha: {sorted(linhas)}  pixels no mapa: {int(mapa.sum())}")
    n, rot, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(mapa, c.ELIPSE(15)), connectivity=8)
    for i in range(1, n):
        canal = ((rot == i) & (mapa > 0)).astype(np.uint8)
        if not canal.any(): continue
        fm = c.medir_forma(canal); x, y, w, h = cv2.boundingRect(canal)
        r = f"   candidato x{x} y{y} {w}x{h} ext{fm['extensao']:.0f} sin{fm['sinuosidade']:.2f} preench{fm['preenchimento']:.2f}"
        if not (fm["extensao"] >= minimo and fm["sinuosidade"] >= c.MIN_SINUOSIDADE and fm["preenchimento"] <= c.MAX_PREENCHIMENTO):
            print(r, "-> RECUSA forma"); continue
        pts = canal > 0
        pf = (perm[pts] > 0).mean()
        if pf >= 0.5: print(r, f"-> RECUSA permanece ({pf:.2f})"); continue
        vistos = {}
        for q, ln in linhas.items():
            acesa = (ln > 0) & pts
            if acesa.sum() >= 0.05 * pts.sum():
                vistos[q] = c.contraste_da_linha(cinzas[q], acesa.astype(np.uint8))
        if len(vistos) < c.MIN_QUADROS_CANAL: print(r, f"-> RECUSA vistos {sorted(vistos)}"); continue
        apag = [c.contraste_da_linha(cinzas[q], canal) for q in antes + evento + depois if q not in vistos]
        aceso = float(np.median(list(vistos.values()))); apagado = float(np.median(apag)) if apag else None
        ok = aceso >= c.MIN_CONTRASTE and apagado is not None and apagado <= c.MAX_CONTRASTE_APAGADO * aceso
        print(r, f"vistos {len(vistos)} aceso {aceso:.0f} apagado {apagado} ->", "ACEITO" if ok else "RECUSA contraste")
