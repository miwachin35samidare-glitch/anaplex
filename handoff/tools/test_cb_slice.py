# cb_slice の確かめ：試し台と同じ送り手（橋核 30/8Hz の塊・赤核 16.2Hz、周ごとのくじ）で 率の桁を見る
import sys, math, time, torch
sys.path.insert(0, ".")
import cb_slice as C
K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
dev = torch.device("cpu")
N = {"プルキンエ": K, "顆粒": int(round(K * 2991.0)), "ゴルジ": max(1, int(round(K * 1.5))), "分子層": int(round(K * 50.1)),
     "下オリーブ": max(1, int(round(K / 22.3)))}
nd = max(2, int(round(K / 17.4))); N["小脳核の抑制"] = max(1, int(round(nd * 0.5))); N["小脳核"] = nd - N["小脳核の抑制"]
N["橋核"] = max(1, int(round(N["顆粒"] * 23.085e6 / 101.0e9))); N["赤核"] = 64
t0 = time.time()
cb = C.CBSlice(N, dev, seed=1, stp_path="synapse_model_human.json")
print("組んだ", round(time.time() - t0, 1), "秒", {k: v for k, v in N.items()})
g = torch.Generator().manual_seed(5)
R = C.P["cyc"]; DTC = C.DT / R
age = torch.full((N["橋核"],), 10 ** 6)
def mf_mult(a):
    lag = a.float() * DTC
    tab = torch.tensor(C._MF_LAG); i = (lag - 1).clamp(min=0); lo = i.floor().long().clamp(max=9); hi = (lo + 1).clamp(max=9); fr = (i - lo.float()).clamp(0, 1)
    m = tab[lo] * (1 - fr) + tab[hi] * fr
    return torch.where(lag < 1.0, C._MF_LAG[0] * lag.clamp(min=0), m).where(lag < 10.0, torch.ones_like(m))
cnt = {nm: 0.0 for nm in C.CELLS}; spk = {nm: 0.0 for nm in C.CELLS}
pn = torch.zeros(N["橋核"], dtype=torch.int32); rn = torch.zeros(N["赤核"], dtype=torch.int32)
skip = 100
for st in range(steps):
    out = cb.step(pn, rn, learn=True)
    blk = (st // 47) % 2; h = N["橋核"] // 2
    rate = torch.full((N["橋核"],), 8.0); (rate.__setitem__(slice(0, h), 30.0) if blk == 0 else rate.__setitem__(slice(h, None), 30.0))
    ras = torch.zeros(N["橋核"], dtype=torch.int32)
    for c in range(R):
        age += 1
        f = (torch.rand(N["橋核"], generator=g) < rate * DTC / 1000.0 * 1.15 * mf_mult(age)).float()
        age = torch.where(f > 0, torch.zeros_like(age), age); ras |= (f > 0).to(torch.int32) << c
    pn = ras
    ib = st % 47; rr = 22.0 if (blk == 0 and 25 <= ib < 35) else 16.2
    rn = torch.zeros(N["赤核"], dtype=torch.int32)
    for c in range(R):
        rn |= (torch.rand(N["赤核"], generator=g) < rr * DTC / 1000.0).to(torch.int32) << c
    if st >= skip:
        for nm in C.CELLS:
            cnt[nm] += float((out[nm] > 0).float().mean()); spk[nm] += float(out[nm].mean())
n = steps - skip
print("1歩に撃ったか Hz：" + "・".join(f"{nm} {cnt[nm] / n * 1000 / C.DT:.2f}" for nm in C.CELLS))
print("発火の数 Hz：" + "・".join(f"{nm} {spk[nm] / n * 1000 / C.DT:.2f}" for nm in C.CELLS))
print("時間", round(time.time() - t0, 1), "秒")
