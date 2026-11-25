"""diag_setores.py video q0 q1: maior residuo por setor (e em que linhas) por quadro.
q0 e q1 sao indices dos quadros mantidos (sem repetidos)."""
import sys, pickle, os
import numpy as np
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import contar_raios as c, avaliar
video, q0, q1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_perfis", os.path.basename(video) + ".pkl")
os.makedirs(os.path.dirname(cache), exist_ok=True)
if not os.path.exists(cache):
    pickle.dump(c.ler_perfis(video, 432, 0.86, 45), open(cache, "wb"))
perfis, setores, fps, _, numeros, _ = pickle.load(open(cache, "rb"))
res = c.residuo_temporal(perfis, 10); rs = c.residuo_temporal(setores, 10)
marcas = avaliar.ler_anotacoes(os.path.join(PROJ, "anotacoes.csv")).get(os.path.basename(video), [])
print("linhas", perfis.shape[1])
for q in range(q0, q1 + 1):
    m = ",".join(t[:2] for tt, t in marcas if round(tt * fps) == numeros[q])
    cel = []
    for s in range(c.SETORES):
        r = rs[q, s]; i = int(r.argmax())
        n = int((r > 12).sum())
        cel.append(f"{r.max():4.0f}@{i:3d}/{n:3d}")
    print(f"q{q:3d} {m:5} geral {res[q].max():4.0f} | " + " ".join(cel))
