"""genten_net_jobs — 脳の仕事の道が 本番の網のコードにあるかを当てる（小さい大きさ・CPU。組み表_本番の網_案 §4-5、12-26）
  1 線の名簿：どの集まりから どの集まりへ 線があるか（道が無い仕事は 大きさを変えても出ない）
  2 1つを選ぶ：声の体の一部だけ 入力を 3倍に押したとき、押していない声の体が引くか（同じ乱数で 押さない枝と比べる）
  3 黙っていられるか：声に入る興奮を 1/4 に落とし（黙ることを覚えた代わり）、学びを動かしたまま 率が戻るか ／ ① をずっと悪い側（0.2）に固めたとき 声が減るか
  4 ①の元：信号①へ入る線が 一枚のどこから来るか
  ⚠️ 小さい大きさ。見るのは 道の有る無しと 式の向きだけ
  使い方：python3 genten_net_jobs.py [--warm 60] [--sec 60] [--seed 0]
"""
import argparse, copy, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net as G
ap = argparse.ArgumentParser(); ap.add_argument("--warm", type=float, default=60); ap.add_argument("--sec", type=float, default=60); ap.add_argument("--seed", type=int, default=0); A = ap.parse_args(); torch.set_num_threads(1)
N = G.Net(G.small(seed=A.seed)); st = lambda sec: max(1, int(sec * 1000 / G.STEP))


class World:
    """genten_net_check と同じ作りものの音と絵"""
    def __init__(s, seed): s.g = np.random.default_rng(seed); s.sym = s.g.random((8, 40)) < .25; s.b = np.zeros(40); s.im = np.zeros(N.c["eyes"]); s.ne = 0; s.t = 0
    def __call__(s):
        if s.t % 9 == 0: s.b = s.sym[s.g.integers(8)] * (s.g.random() > .3)
        if s.t >= s.ne: s.im = s.g.random(N.c["eyes"]) < .2; s.ne = s.t + s.g.integers(30, 140)
        s.t += 1; return torch.tensor(np.r_[2 + 58 * np.repeat(s.b, N.c["ears"] // 40), 1 + 25 * s.im] * G.DT / 1000, dtype=torch.float32)


# ---- 1 線の名簿 ----
snd = np.repeat(np.arange(N.N), N.deg.numpy()); rcv = N.recv.numpy() >> 2; T = np.zeros((16, 16), int); np.add.at(T, (N.clsN[snd], N.clsN[rcv]), 1)
print("線の名簿（送り手 → 受け手の本数、0 は書かない）")
for a in range(16): print(f"  {G.CLASS[a]} → " + ("・".join(f"{G.CLASS[b]} {T[a, b]:,}" for b in range(16) if T[a, b]) or "なし"))
# ---- 4 ①の元 ----
x = snd[(N.clsN[rcv] == G.S1E) & (N.clsN[snd] == G.EP)]; W = N.c["W"]; nr = lambda a, b: float(((N.X[x] / (W - 1) >= a) & (N.X[x] / (W - 1) <= b)).mean() * 100)
print(f"信号①へ入る「来た」の線の出どころ（横の位置）：耳を差した所 {nr(0, .1):.0f}%・目を差した所 {nr(.65, 1):.0f}%・そのほか {100 - nr(0, .1) - nr(.65, 1):.0f}%")
wd = World(A.seed + 10); vo = np.arange(*N.outs["声"]); g = np.random.default_rng(1); push = np.sort(g.permutation(vo)[:len(vo) // 6]); rest = np.setdiff1d(vo, push); t0 = time.time()
def run(M, w, sec, f=None, s1=None, every=None):
    c = np.zeros(M.N); out = []; k = st(sec); dl = M.deliver
    if f is not None:
        def d(): I = dl(); I[f] *= 3; return I
        M.deliver = d
    ke = st(every) if every else k; b = np.zeros(M.N)
    for i in range(k):
        if s1 is not None: M.S1 = torch.tensor(float(s1)); M.sf[0] = M.ss[0] * s1
        q = M.step(w()).numpy(); c += q; b += q
        if every and (i + 1) % ke == 0: out.append(b[vo].mean() / (ke * G.STEP / 1000)); b[:] = 0
    M.__dict__.pop("deliver", None); return c / (k * G.STEP / 1000), out
run(N, wd, A.warm); hz, _ = run(N, wd, min(10, A.sec)); print(f"ならし {A.warm:.0f}秒のあと：表現 {hz[:N.n][N.cls == G.REP].mean():.2f}・声 {hz[vo].mean():.2f} Hz（{time.time() - t0:.0f}秒）", flush=True)
fork = lambda: (copy.deepcopy(N), copy.deepcopy(wd))
# ---- 2 1つを選ぶ ----
for nm, lr in (("学びを止めて", 0), ("学びを動かして", 1)):
    r = []
    for f in (None, torch.as_tensor(push * 4)): M, w = fork(); M.c = {**M.c, "learn": lr}; h, _ = run(M, w, min(10, A.sec), f); r.append(h)
    print(f"声の体 {len(push)}個だけ入力を3倍に押す（{nm}・{min(10, A.sec):.0f}秒）：押した体 {r[0][push].mean():.2f} ⇒ {r[1][push].mean():.2f} Hz ／ 押していない声の体 {r[0][rest].mean():.2f} ⇒ {r[1][rest].mean():.2f} Hz", flush=True)
# ---- 3 黙っていられるか ----
ev = A.sec / 6
M, w = fork(); _, o0 = run(M, w, A.sec, every=ev)
M, w = fork(); oi = torch.as_tensor(np.isin(rcv, vo)); r = (M.recv >> 2).long(); e = torch.as_tensor(np.isin(r.numpy(), vo)) & (M.bco[M.bun.long()] < 2); M.w[e] *= .25; M.Sum[torch.as_tensor(vo), :2] *= .25; _, o1 = run(M, w, A.sec, every=ev); up = float((M.Sum[torch.as_tensor(vo), 0] / N.Sum[torch.as_tensor(vo), 0]).mean())
M, w = fork(); _, o2 = run(M, w, A.sec, s1=.2, every=ev); up2 = float((M.Sum[torch.as_tensor(vo), 0] / N.Sum[torch.as_tensor(vo), 0]).mean())
s_ = lambda o: " → ".join(f"{v:.2f}" for v in o)
print(f"声の率（{ev:.0f}秒ごと、Hz。目標 {N.target}）\n  何もしない：{s_(o0)}\n  興奮を 1/4 に落とす：{s_(o1)}（総量は 落とす前の {up:.2f}倍まで戻った）\n  ①を悪い側 0.2 に固める：{s_(o2)}（総量 {up2:.2f}倍）\n{time.time() - t0:.0f}秒")
