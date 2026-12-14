"""版118e・118f の確かめ（容器・CPU・相手 200）：型3 の行を 2周目からグラフの形の式（_gp_body）で回しても 周ごと（_pass）と同じか
  3つのプロセスで 同じ種から K 歩：① 周ごと（ANAPLEX_GRAPH=1：CPU ではグラフに乗らない）
  ② ANAPLEX_GRAPH=eager（版118f：1周目からの _fast_body）③ ＋ ANAPLEX_V90=0（_gp_body1・_pass_edges の CPU の形）
  ④ ANAPLEX_GRAPH=eager ANAPLEX_ONEGRAPH=0（_gp_body の箱の形）
  比べる：歩ごとの この歩のどこかで撃ったか（表現・誤差・抑制の体）・型3 の膜・重さ
  python3 check_v118e.py [歩=6]   ／ ANAPLEX_CX3=0 を付けると 型3 なし（前からの差を見る用）"""
import os, sys, subprocess, json, hashlib
K = int(sys.argv[1]) if len(sys.argv) > 1 else 6
if os.environ.get("_CHK118E_CHILD") == "1":
    import numpy as np, torch
    import babble as B, brainstem as BS, torch_area as T, torch_group2 as G2
    from torch_brain import Brain
    B.DEV = "cpu"
    torch.manual_seed(0)
    b = Brain(T.Prior.load("prior_v1.npz", dev="cpu"), n_partner=200, hippo_scale=20.0, n_ear=B.N_EAR, dev="cpu")
    b.bs.set_state(BS.WAKE)
    life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
    g = b.g
    H = lambda t: hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:12]
    steps, gp = [], 0
    _gpp = g._gp_passes
    def _cnt(*a, **k):
        global gp
        gp += 1
        return _gpp(*a, **k)
    g._gp_passes = _cnt
    for i in range(K):
        life.step()
        a = [x.clone() for x in g._any]
        d = dict(any=[H(x) for x in a], n=[float(x.sum()) for x in a])
        if g.cx3 is not None:
            d["v"] = [H(g.cx3[k + "_v"]) for k in ("rep", "err", "inh")]
            d["vv"] = [g.cx3[k + "_v"].double().tolist() for k in ("rep",)]
        steps.append(d)
    print("JSON" + json.dumps(dict(steps=steps, w=H(g.w), gp=gp + getattr(g, "fast_steps", 0), fast=getattr(g, "fast_steps", 0))))
    sys.exit(0)
modes = [("周ごと", {}), ("1周目からのグラフの形", {"ANAPLEX_GRAPH": "eager"}),
         ("2周目からのグラフの形（1つ）", {"ANAPLEX_GRAPH": "eager", "ANAPLEX_V90": "0"}),
         ("2周目からのグラフの形（箱）", {"ANAPLEX_GRAPH": "eager", "ANAPLEX_ONEGRAPH": "0"})]
res = []
for nm, ev in modes:
    env = dict(os.environ, _CHK118E_CHILD="1", **ev)
    out = subprocess.run([sys.executable, __file__, str(K)], env=env, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("JSON")]
    if not line:
        print(out.stdout[-2000:], out.stderr[-4000:]); sys.exit(f"{nm} で落ちた")
    r = json.loads(line[0][4:]); res.append(r)
    print(f"{nm}：グラフの形で回した歩 {r['gp']}/{K}（うち1周目から {r['fast']}）・ 撃った体の数（歩ごと・表現）{[int(s['n'][0]) for s in r['steps']]}")
import numpy as np
ok = True
for j in range(1, len(modes)):
    nm = modes[j][0]
    if res[j]["gp"] == 0:
        print(f"✗ {nm}：グラフの形を通っていない"); ok = False; continue
    same = [res[0]["steps"][i]["any"] == res[j]["steps"][i]["any"] for i in range(K)]
    vs = [res[0]["steps"][i].get("v") == res[j]["steps"][i].get("v") for i in range(K)]
    dv = max((float(np.max(np.abs(np.array(res[0]["steps"][i]["vv"][0]) - np.array(res[j]["steps"][i]["vv"][0]))))
              for i in range(K)), default=0.0) if "vv" in res[0]["steps"][0] else 0.0
    nd = [[int(abs(a - b_)) for a, b_ in zip(res[0]["steps"][i]["n"], res[j]["steps"][i]["n"])] for i in range(K)]
    print(f"{'✓' if all(same) else '△'} {nm}：撃ったか 同じ歩 {sum(same)}/{K} ・ 膜 同じ歩 {sum(vs)}/{K} ・ 表現の膜の差の最大 {dv:.2e} mV ・ 撃った数の差（表現・誤差・抑制）{nd}")
    ok &= all(same)
print("✅ 全部 同じ" if ok else "⚠️ 違いあり（上の差を見る）")
