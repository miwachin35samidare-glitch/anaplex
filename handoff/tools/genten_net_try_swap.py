"""genten_net_try_swap — どの線の束の変わりが 中身を消したか：良かった時の網と 崩れた後の網で、線の束を1組ずつ入れ替えて測る（37 の 12-30。写しだけ・学びは止めて測る）
  使い方：（姿を残したときと同じ環境変数で）python3 genten_net_try_swap.py 乱数 元の姿.pt もらう姿.pt 束の番号（2 や 0,1。all ＝ 線を全部・none ＝ 入れ替えない） 書き先.npz
  元の姿の その束の線（太さと 行き先）だけを もらう姿の物に替え、genten_net_try_same.py で測る。同じ乱数の網どうしだけ（送り手の並びが同じ）。率・抑えは 合わせ直さない ⇒ 率も見る
"""
import os, sys, subprocess, tempfile, numpy as np, torch
sd, a, d, q, out = sys.argv[1:6]; H = os.path.dirname(os.path.abspath(__file__)); A, D = (torch.load(p, map_location="cpu") for p in (a, d)); b = A["net"]["bun"].numpy(); assert (b == D["net"]["bun"].numpy()).all() and (A["net"]["start"] == D["net"]["start"]).all()
if q != "none":
    m = torch.as_tensor(np.ones(len(b), bool) if q == "all" else np.isin(b, [int(x) for x in q.split(",")]))
    for k in ("w", "recv"): A["net"][k] = torch.where(m, D["net"][k], A["net"][k])
with tempfile.TemporaryDirectory() as t:
    p = os.path.join(t, "x.pt"); torch.save(A, p); sys.exit(subprocess.run([sys.executable, os.path.join(H, "genten_net_try_same.py"), sd, p, out]).returncode)
