import cv2, numpy as np, sys, glob, os, collections
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for v in sorted(glob.glob(os.path.join(PROJ, "videos", "*.mp4"))):
    cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS); ant = None; difs = []
    n = 0
    while n < 600:
        ok, f = cap.read()
        if not ok: break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (192, 108)).astype(np.float32)
        if ant is not None: difs.append(np.abs(g - ant).mean())
        ant = g; n += 1
    d = np.array(difs); dup = d < float(sys.argv[1])
    runs = collections.Counter(); r = 1
    for x in dup:
        if x: r += 1
        else: runs[r] += 1; r = 1
    print(f"{os.path.basename(v)[:34]:<34} fps {fps:5.1f} dup {dup.mean():4.0%} corridas {dict(sorted(runs.items())[:5])} difmed {np.median(d):.2f}")
