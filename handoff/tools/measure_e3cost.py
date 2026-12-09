#!/usr/bin/env python3
"""measure_e3cost.py — 小脳の皮質を型3 の素子（周ごとに膜を解く、bench_cb --elem3 と同じ式）で回したときの 素子だけの時間・VRAM を測る。

網に入れたときの「素子の +6〜7ms」（焼いた素子の 1体の値段 × 体数の見込み、組み表_素子_焼く_案 §5-3）を 測った値にするため。
  - 体数は 網の小脳の皮質（K_CB 切片ごと：顆粒 2991・ゴルジ 1.5・分子層 50.1・プルキンエ 1 × K）。--rows 2 で 表現と誤差の 2行ぶん（網の受け手の行：顆粒 19.1万 ＝ 2 × 95,712）
  - 1歩 ＝ 周 10。周ごとに：線ごとの減り（成分ごと）・届いた分を足す・膜を閉じた式で解く・閾値・戻し・不応・ゴルジのゆらぎと遅い過分極・顆粒の NMDA の Mg の外れ
  - 届く分（線の足し算）は 作り物（前もって作った疎の分）を足すだけ。線の足し算の値段は measure_pfin116 で網そのもので測ってある（ばらつきの中）
  - 形 eager（Python で命令を並べる）／ graph（CUDA グラフに撮る、網の _fast_step と同じ考え）の両方
休み：ANAPLEX_DUTY（既定 0.5）で 1歩ごとに GPU の終わりを待ち (1/DUTY − 1) 倍休む。止め：1歩が 2秒を越えたら止める・歩数は --steps まで。
使い方：python3 measure_e3cost.py --device cuda --k 16,32,64 --rows 1,2 --steps 300
"""
import argparse, math, os, time, statistics
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--k", default="32")
ap.add_argument("--rows", default="1")
ap.add_argument("--cyc", type=int, default=10)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--warm", type=int, default=50)
ap.add_argument("--modes", default="eager,graph")
A = ap.parse_args()
DEV = torch.device(A.device)
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.5"))
DTC = 10.67 / A.cyc
RATIO = {"顆粒": 2991.0, "ゴルジ": 1.5, "分子層": 50.1, "プルキンエ": 1.0}
# 型ごとの部品（bench_cb の PARTS と同じ値）：膜 ms・閾値・戻し・不応 周
PARTS = {"顆粒": (2.0, 42.1, 18.7, 2), "ゴルジ": (12.2, 25.0, 0.0, 3), "分子層": (8.7, 10.9, -5.8, 3), "プルキンエ": (60.0, 25.1, 12.9, 3)}
# 受け手ごとの線の成分（減り ms、抑制か）
SYN = {"顆粒": [(0.43, 0), (4.38, 0), (12.1, 0), (15.6, 1)],
       "ゴルジ": [(0.6, 0), (4.4, 0), (1.3, 0)],
       "分子層": [(0.7, 0)],
       "プルキンエ": [(11.1, 0), (4.5, 0), (1.9, 1)]}
NMDA = [8.1, 37.0]
RATE = {"顆粒": 1.4, "ゴルジ": 10.0, "分子層": 38.0, "プルキンエ": 90.0}   # 届く分の作り物を作るための 送り手の発火のおよそ（cb26）


def build(K, rows):
    N = {nm: max(1, int(round(K * r))) * rows for nm, r in RATIO.items()}
    st = {}
    for nm in N:
        n = N[nm]
        st[nm] = dict(v=torch.zeros(n, device=DEV), refr=torch.full((n,), 9, device=DEV, dtype=torch.int32),
                      G=[torch.zeros(n, device=DEV) for _ in SYN[nm]],
                      dec=[math.exp(-DTC / t) for t, _ in SYN[nm]],
                      # 届く分の作り物：周ごとに 疎（およそ 5% の体に）足す分。周の数だけ前もって作る
                      kick=[[(torch.rand(n, device=DEV) < 0.05).float() * torch.rand(n, device=DEV) for _ in range(A.cyc)] for _ in SYN[nm]],
                      spk=torch.zeros(n, device=DEV))
    st["顆粒"]["N"] = [torch.zeros(N["顆粒"], device=DEV) for _ in NMDA]
    st["顆粒"]["Ndec"] = [math.exp(-DTC / t) for t in NMDA]
    st["ゴルジ"]["ahp"] = torch.zeros(N["ゴルジ"], device=DEV)
    return N, st


def mg(v_abs):
    z = 1.0 / 25.0
    a = 3.70 * torch.exp(0.34 * 2 * z * v_abs) + 0.033 * torch.exp(-0.47 * 2 * z * v_abs)
    return a / (a + 1.5 * torch.exp(-0.34 * 2 * z * v_abs))


def one_step(st):
    for nm in st:
        st[nm]["spk"].zero_()
    for c in range(A.cyc):
        for nm, s in st.items():
            tm, th, rs, rf = PARTS[nm]
            ge = torch.zeros_like(s["v"]); gi = torch.zeros_like(s["v"])
            for j, (tau, inh) in enumerate(SYN[nm]):
                s["G"][j].mul_(s["dec"][j]).add_(s["kick"][j][c])
                if inh:
                    gi = gi + s["G"][j] * 0.1
                else:
                    ge = ge + s["G"][j] * 0.1
            if nm == "顆粒":
                for j in range(len(NMDA)):
                    s["N"][j].mul_(s["Ndec"][j]).add_(s["kick"][0][c] * 0.05)
                ge = ge + (s["N"][0] * 0.64 + s["N"][1] * 0.36) * mg(s["v"] - 80.0)
            if nm == "ゴルジ":
                gi = gi + s["ahp"]
            gt = 1.0 + ge + gi
            vinf = (70.0 * ge + th * 1.02) / gt
            e = torch.exp(-DTC * gt / tm)
            v = vinf + (s["v"] - vinf) * e
            if nm == "ゴルジ":
                v = v + 3.25 * torch.sqrt(1 - e * e) * torch.randn_like(v)
            f = (v > th) & (s["refr"] >= rf)
            s["v"].copy_(torch.where(f, torch.full_like(v, rs), v))
            s["refr"].copy_(torch.where(f, torch.zeros_like(s["refr"]), s["refr"] + 1))
            ff = f.float()
            if nm == "ゴルジ":
                s["ahp"].mul_(math.exp(-DTC / 75.0)).add_(ff * 13.68)
            s["spk"].add_(ff)


def run(K, rows, mode):
    N, st = build(K, rows)
    cuda = DEV.type == "cuda"
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    fn = lambda: one_step(st)
    if mode == "graph":
        if not cuda:
            return None
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                one_step(st)
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            one_step(st)
        fn = gr.replay
    ts = []
    for i in range(A.warm + A.steps):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if dt > 2.0:
            print(f"  止め：1歩 {dt:.2f}秒 ＞ 2秒（K {K}・行 {rows}・{mode}）")
            break
        if i >= A.warm:
            ts.append(dt * 1000.0)
        if DUTY < 1.0:
            time.sleep(dt * (1.0 / DUTY - 1.0))
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else float("nan")
    fake = sum(len(SYN[nm]) * A.cyc * N[nm] * 4 for nm in N) / 2 ** 20      # 届く分の作り物（網には無い。base に入っているので引かない）
    # ⟲ 12-10 版は peak から fake を引いていた（fake は base の前に作るので二重に引いて負になった）。peak は 1歩の中の一時の分だけ
    nb = sum(N.values())
    med = statistics.median(ts) if ts else float("nan")
    print(f"  K {K:3d}・行 {rows}・{mode:5s}：体 {nb:,}（顆粒 {N['顆粒']:,}・ゴルジ {N['ゴルジ']}・分子層 {N['分子層']:,}・プルキンエ {N['プルキンエ']}）"
          f"　1歩（周 {A.cyc}）中央 {med:.3f}ms・平均 {statistics.mean(ts) if ts else float('nan'):.3f}ms・{len(ts)}歩　1歩の中の一時の山 +{peak:.1f}MiB（素子の状態 約{nb * 40 / 2 ** 20:.0f}MiB・届く分の作り物 {fake:.0f}MiB は含まない）")
    del st
    if cuda:
        torch.cuda.empty_cache()
    return med


print(f"measure_e3cost：周 {A.cyc}・休み DUTY {DUTY}・{DEV}" + (f"（{torch.cuda.get_device_name(0)}）" if DEV.type == "cuda" else ""))
for mode in A.modes.split(","):
    for rows in [int(x) for x in A.rows.split(",")]:
        for K in [int(x) for x in A.k.split(",")]:
            run(K, rows, mode)
