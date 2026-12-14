"""版118d の確かめ（容器）：刈り込みに休みを入れても 網の値が同じか（ANAPLEX_RW_FORCE=1 で CPU でも休みの区切りを通す）
  2つのプロセスで 同じ種から 温め K 歩 → 刈り込み 2回 → 辺の中身（送り元・受け手・重さ・跡・短期可塑性の行）を比べる
  python3 check_v118d.py [温め=3]"""
import os, sys, subprocess, json, hashlib
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
if os.environ.get("_CHK118D_CHILD") == "1":
    import numpy as np, torch
    import babble as B, brainstem as BS, torch_area as T, torch_group2 as G2
    from torch_brain import Brain
    B.DEV = "cpu"
    torch.manual_seed(0)
    b = Brain(T.Prior.load("prior_v1.npz", dev="cpu"), n_partner=200, hippo_scale=20.0, n_ear=B.N_EAR, dev="cpu")
    b.bs.set_state(BS.WAKE)
    life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
    for i in range(K):
        life.step()
    g = b.g
    for r in range(2):
        g.rewire()
    h = {}
    for nm in ("e_src", "e_recv", "w", "elig", "k_start", "start"):
        h[nm] = hashlib.sha256(getattr(g, nm).cpu().numpy().tobytes()).hexdigest()[:16]
    for nm in ("row", "state", "fac", "last"):
        h["stp_" + nm] = hashlib.sha256(getattr(g.stp, nm).cpu().numpy().tobytes()).hexdigest()[:16]
    occ = getattr(g, "_occ", None)
    if occ is not None:
        for nm in ("q", "m", "idx"):
            h["occ_" + nm] = hashlib.sha256(getattr(occ.grp, nm).cpu().numpy().tobytes()).hexdigest()[:16]
    h["n_cut"] = int(getattr(g, "n_cut", 0)); h["segs"] = G2._RW["n"]
    for i in range(2):
        life.step()
    h["w_after"] = hashlib.sha256(g.w.cpu().numpy().tobytes()).hexdigest()[:16]
    print("JSON" + json.dumps(h))
    sys.exit(0)
res = {}
for f in ("0", "1"):
    env = dict(os.environ, ANAPLEX_RW_FORCE=f, _CHK118D_CHILD="1")
    if f == "0":
        env["ANAPLEX_RW_REST"] = "0"
    out = subprocess.run([sys.executable, __file__, str(K)], env=env, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("JSON")]
    if not line:
        print(out.stdout[-2000:], out.stderr[-3000:]); sys.exit(f"休み {f} で落ちた")
    res[f] = json.loads(line[0][4:])
    print(f"休み {'あり' if f == '1' else 'なし'}：切った辺 {res[f]['n_cut']}・休みの区切り {res[f]['segs']}")
ok = True
for k in res["0"]:
    if k == "segs":
        continue
    same = res["0"][k] == res["1"][k]
    ok &= same
    print(f"{'✓' if same else '✗'} {k}")
print("✅ 全部 ✓（休みを入れても網の値は同じ）" if ok and res["1"]["segs"] > 5 else "⚠️ ✗ あり")
