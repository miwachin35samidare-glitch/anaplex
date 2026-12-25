"""genten_hip_rate — 海馬の目標の率を下げたとき 率を保つ仕組みがふらつかないか（組み表_本番の網 §9 の 6 の ④、12-25）。本物の網（genten_net）を 小さい大きさで回す。網のコードは変えない（目標の数だけ 外から替える）
  使い方：python3 genten_hip_rate.py 目標Hz 乱数 秒 ／ 出すもの：後ろ半分の 海馬の興奮の体の率・30秒 1発も撃たない体・体ごとの率の散らばり・総量の揺れ・1歩の最大"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, genten_net as G
torch.set_num_threads(1); tg, seed, sec = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
G.Net.targetH = tg; N = G.Net(G.small(seed=seed)); g = np.random.default_rng(seed + 10); sym = g.random((8, 40)) < .25; b = np.zeros(40); im = np.zeros(400); ne = 0
h = torch.as_tensor(np.flatnonzero(N.cls == G.HE)); rep = torch.as_tensor(np.flatnonzero(N.cls == G.REP)); T = int(sec * 93.72); K = []; c = torch.zeros(len(h)); m = []; S = []; rr = []
for t in range(T):
    if t % 9 == 0: b = sym[g.integers(8)] * (g.random() > .3)
    if t >= ne: im = g.random(400) < .2; ne = t + g.integers(30, 140)
    q = N.step(torch.tensor(np.r_[2 + 58 * np.repeat(b, 5), 1 + 25 * im] * 1.067 / 1000, dtype=torch.float32)); c += q[h]; m.append(float((q[h] > 0).float().mean())); rr.append(float(q[rep].mean()) * 93.72)
    if t % 94 == 93: K.append(c.numpy().copy()); c.zero_(); S.append(N.Sum[h, :2].sum(1).numpy().copy())
K = np.array(K); S = np.array(S); n = len(K); L = K[n // 2:]; k = len(L) // 30; w = L[:k * 30].reshape(k, 30, len(h)).sum(1) if k else L.sum(0)[None]; r = L.mean(0); s = S[n // 2:]
o = dict(目標=tg, 乱数=seed, 体=len(h), 率=round(float(L.mean()), 3), 十秒ごとの率=[round(float(x.mean()), 2) for x in np.array_split(K, max(1, n // 10))], 三十秒黙る体=round(float((w == 0).mean()), 3), 撃ち通しで黙る体=round(float((r == 0).mean()), 3), 体ごとの率_5_50_95=[round(float(x), 2) for x in np.percentile(r, (5, 50, 95))],
         総量の揺れ=round(float(np.median(s.std(0) / s.mean(0))), 3), 総量_後ろと半ばの比=round(float(np.median(S[-1] / S[n // 2])), 2), 上限に張り付く体=round(float((S[-1] > 9.5 * N.S0[h, :2].sum(1).numpy()).mean()), 3), 一歩に撃つ体の最大=round(max(m[len(m) // 2:]), 3), 十分の一秒に撃つ体=round(float(np.mean([1 - np.exp(-x * .1) for x in r])), 4), 表現の率=round(float(np.mean(rr[-T // 4:])), 2), 表現の最大=round(max(rr), 1))
print(json.dumps(o, ensure_ascii=False))
