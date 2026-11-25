"""Compara resultados antigos (videos/resultados) com os novos (scratchpad/final)."""
import json, os, sys, glob
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ANTIGO = os.path.join(PROJ, "videos", "resultados")
NOVO = sys.argv[1]
CL = {"raio_com_canal": "canal", "clarao_sem_canal": "clarao", "possivel": "possivel"}


def resumo(d):
    det = d["detalhe"]
    n = lambda c: sum(e["classe"] == c for e in det)
    longos = sum(e["fim_s"] - e["inicio_s"] > 1.5 for e in det)
    maior = max((e["fim_s"] - e["inicio_s"] for e in det), default=0)
    return (len(det), n("raio_com_canal"), n("clarao_sem_canal"), n("possivel"),
            d["canais_distintos"], d["pulsos"], longos, maior)


print(f"{'video':<32} {'eventos':>9} {'c/canal':>8} {'clarao':>8} {'possiv':>8} {'canais':>7} {'pulsos':>9} {'>1,5s':>6} {'maior(s)':>10}")
tot_a, tot_b = [0] * 8, [0] * 8
for f in sorted(glob.glob(os.path.join(NOVO, "*.json"))):
    nome = os.path.basename(f)[:-5]
    b = json.load(open(f, encoding="utf-8"))
    a = json.load(open(os.path.join(ANTIGO, nome + ".json"), encoding="utf-8"))
    ra, rb = resumo(a), resumo(b)
    cel = lambda i, w: f"{ra[i]:>{w//2}}>{rb[i]:<{w//2}}" if ra[i] != rb[i] else f"{ra[i]:^{w}}"
    print(f"{nome[:32]:<32} {cel(0,9)} {cel(1,8)} {cel(2,8)} {cel(3,8)} {cel(4,7)} {cel(5,9)} {cel(6,6)} "
          f"{ra[7]:4.1f}>{rb[7]:<4.1f}")
    for i in range(7):
        tot_a[i] += ra[i]; tot_b[i] += rb[i]
print("TOTAL", " | ".join(f"{k} {x}>{y}" for k, x, y in zip(
    ["eventos", "c/canal", "clarao", "possivel", "canais", "pulsos", ">1,5s"], tot_a, tot_b)))

if len(sys.argv) > 2:
    for nome in sys.argv[2:]:
        print(f"\n== {nome}")
        for rotulo, pasta in (("antes", ANTIGO), ("depois", NOVO)):
            d = json.load(open(os.path.join(pasta, nome + ".json"), encoding="utf-8"))
            print(f"  {rotulo}: " + "  ".join(
                f"{e['inicio_s']:.1f}-{e['fim_s']:.1f}{CL[e['classe']][0]}{e['pulsos']}" for e in d["detalhe"]))
