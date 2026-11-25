"""banco.py [modulo]: refaz so faixas+agrupar com perfis guardados e mede piscadas.
Usa o contar_raios do projeto ou o modulo indicado (caminho .py)."""
import sys, os, pickle, importlib.util
import numpy as np
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import avaliar
AQUI = os.path.dirname(os.path.abspath(__file__))
caminho = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".py") else os.path.join(PROJ, "contar_raios.py")
spec = importlib.util.spec_from_file_location("cr", caminho); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
CACHE = os.path.join(AQUI, "cache_perfis"); os.makedirs(CACHE, exist_ok=True)
anot = avaliar.ler_anotacoes(os.path.join(PROJ, "anotacoes.csv"))
tot = dict(m=0, p=0, a=0, ev=0, evok=0, g=0, gok=0)
detalhe = "-v" in sys.argv
for nome, marcas in anot.items():
    arq = os.path.join(CACHE, nome + ".pkl")
    if not os.path.exists(arq):
        pickle.dump(c.ler_perfis(os.path.join(PROJ, "videos", nome), 432, 0.86, 45), open(arq, "wb"))
    perfis, setores, fps, linhas, numeros, total = pickle.load(open(arq, "rb"))
    L = perfis.shape[1]
    res = c.residuo_temporal(perfis, 10); rs = c.residuo_temporal(setores, 10)
    bandas = c.faixas(res, rs, 12, int(L * 0.08))
    if hasattr(c, "faixas_locais"):
        c.feitos.clear()
        bandas = bandas + c.faixas_locais(rs, 12, int(L * c.LOCAL_LINHAS), bandas)
    ini, per = c.tempos_dos_quadros(numeros, fps)
    pulsos, raios = c.agrupar(bandas, ini, per, numeros, 432, L, 0.002, 0.5, 2.0, 40)
    # aproximacao: conta pulsos de eventos fortes (sem a validacao de canal)
    fortes = [r for r in raios if r["forte"]]
    pf = [p for p in pulsos if raios[p["raio"] - 1]["forte"]]
    certas = [t for t, tp in marcas if tp != avaliar.DUVIDA]
    duv = [t for t, tp in marcas if tp == avaliar.DUVIDA]
    qs = [p["quadro_inicial"] / fps for p in pf]
    cas = avaliar.casar(certas, qs, 0.1); cd = avaliar.casar(duv, qs, 0.1, set(cas.values()))
    np_ = len(pf) - len(cd)
    grupos = avaliar.agrupar_marcas(marcas, 0.5, 2.0)
    gc = [g for g in grupos if not g["duvida"]]
    gok = sum(any(avaliar.cruza(g, {"inicio_s": r["inicio_s"], "fim_s": r["fim_s"]}, 0.5) for r in fortes) for g in gc)
    evok = sum(any(avaliar.cruza(g, {"inicio_s": r["inicio_s"], "fim_s": r["fim_s"]}, 0.5) for g in grupos) for r in fortes)
    for k, v in dict(m=len(certas), p=np_, a=len(cas), ev=len(fortes), evok=evok, g=len(gc), gok=gok).items(): tot[k] += v
    if detalhe:
        print(f"{nome[:32]:<32} marc {len(certas):4} puls {np_:4} acert {len(cas):4} | relamp {gok}/{len(gc)} eventos {evok}/{len(fortes)}")
pr = lambda a, b: f"{a/b:.0%}" if b else "-"
print(f"PISCADAS precisao {pr(tot['a'], tot['p'])} revocacao {pr(tot['a'], tot['m'])} ({tot['a']}/{tot['m']}, pulsos {tot['p']}) | "
      f"RELAMPAGOS precisao {pr(tot['evok'], tot['ev'])} revocacao {pr(tot['gok'], tot['g'])}")
