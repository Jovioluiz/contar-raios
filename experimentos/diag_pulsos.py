"""diag_pulsos.py video t0 t1 : quadro a quadro, brilho, faixas e marcas.
Os indices q sao dos quadros mantidos (sem repetidos); a coluna orig e o numero no video."""
import sys, pickle, os
import numpy as np
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import contar_raios as c, avaliar
video, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_perfis", os.path.basename(video) + ".pkl")
os.makedirs(os.path.dirname(cache), exist_ok=True)
if not os.path.exists(cache):
    pickle.dump(c.ler_perfis(video, 432, 0.86, 45), open(cache, "wb"))
perfis, setores, fps, _, numeros, _ = pickle.load(open(cache, "rb"))
res = c.residuo_temporal(perfis, 10); rs = c.residuo_temporal(setores, 10)
L = perfis.shape[1]
bandas = c.faixas(res, rs, 12, int(L * 0.08))
marcas = avaliar.ler_anotacoes(os.path.join(PROJ, "anotacoes.csv")).get(os.path.basename(video), [])
ini, per = c.tempos_dos_quadros(numeros, fps)
pulsos, _ = c.agrupar(bandas, ini, per, numeros, 432, L, 0.002, 0.5, 2.0, 40)
inicios = {p["quadro_inicial"] for p in pulsos}
por_q = {}
for b in bandas: por_q.setdefault(b[0], []).append(b)
print(f"fps {fps:.2f} linhas {L}")
for q in range(len(numeros)):
    if not t0 <= numeros[q] / fps <= t1: continue
    m = [tipo[:2] for t, tipo in marcas if round(t * fps) == numeros[q]]
    linha = res[q]
    # perfil compacto: residuo medio em 12 blocos de linhas
    blocos = " ".join(f"{v:4.0f}" for v in linha.reshape(12, -1).mean(axis=1)) if L % 12 == 0 else ""
    bb = " ".join(f"[{r0}-{r1} {v:.0f}]" for _, r0, r1, v in por_q.get(q, []))
    print(f"q{q:4d} {numeros[q]/fps:6.3f} brilho{perfis[q].mean():5.0f} {'P' if numeros[q] in inicios else ' '} orig{numeros[q]:5d} {','.join(m):6} | {bb}")
