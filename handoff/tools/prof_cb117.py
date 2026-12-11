"""prof_cb117 — 小脳の組（cb_slice）だけを GPU で回して 1歩の時間を分ける（arkhe の ~/anaplex で。網は組まない）
  python3 prof_cb117.py [歩=200]   ANAPLEX_CB_COMPILE=1（束ねる、既定）／ 0（束ねない）
  入力：橋核・赤核は 周ごとのくじ（試し台と同じ率 30・16Hz）。率は読まない（時間だけ）
  休み：ANAPLEX_DUTY（既定 0.5）。止め：1歩が 2秒を越えたら止める
"""
import os, sys, time, statistics, torch
import cb_slice as C
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.5"))
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PN_HZ = float(os.environ.get("ANAPLEX_PROF_PN_HZ", "30"))     # 版117g：網に近い入力で（容器の網の橋核 34〜68Hz）
HOLD_GB = float(os.environ.get("ANAPLEX_PROF_HOLD_GB", "0"))   # 版117g：網と同じくらい VRAM を埋めておく（置き場の割り振りの詰まりを見る）
K = 32
N = {"プルキンエ": K, "顆粒": int(round(K * 2991.0)), "ゴルジ": max(1, int(round(K * 1.5))), "分子層": int(round(K * 50.1)), "下オリーブ": max(1, int(round(K / 22.3)))}
nd = max(2, int(round(K / 17.4))); N["小脳核の抑制"] = max(1, int(round(nd * 0.5))); N["小脳核"] = nd - N["小脳核の抑制"]
N["橋核"] = max(1, int(round(N["顆粒"] * 23.085e6 / 101.0e9))); N["赤核"] = 64
hold = torch.empty(int(HOLD_GB * 2 ** 30 / 4), dtype=torch.float32, device=dev) if (HOLD_GB > 0 and dev.type == "cuda") else None
cb = C.CBSlice(N, dev, seed=1, stp_path="synapse_model_human.json")
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
g = torch.Generator(device=dev).manual_seed(5)
R = C.P["cyc"]; DTC = C.DT / R
def bits(n, hz):
    b = torch.zeros(n, dtype=torch.int32, device=dev)
    for c in range(R):
        b |= (torch.rand(n, generator=g, device=dev) < hz * DTC / 1000.0).to(torch.int32) << c
    return b
# 部分ごとの時間（周の中の 線・膜）を取る：_call を包む
tm = {"線（短期の増減あり）": 0.0, "線（なし）": 0.0, "膜": 0.0}
_orig = C._call
def _timed(fn, *a):
    sync(); t1 = time.perf_counter()
    r = _orig(fn, *a)
    sync(); dt = time.perf_counter() - t1
    key = "膜" if fn is C._elem_core else ("線（短期の増減あり）" if fn is C._line_stp_core else "線（なし）")
    tm[key] += dt * 1000
    return r
rec = []
for i in range(steps):
    pn, rn = bits(N["橋核"], PN_HZ), bits(N["赤核"], 16.2)
    timed = i >= steps // 2
    C._call = _timed if (timed and i % 2 == 1) else _orig      # 部分の時間は1歩おきに（待ちが入るので別に）
    sync(); t0 = time.perf_counter()
    cb.step(pn, rn, learn=True)
    sync(); dt = time.perf_counter() - t0
    if dt > 2.0 and i >= 5:                                     # 始めの数歩は compile の組み立て
        sys.exit(f"止め：1歩 {dt:.2f}秒")
    if timed and i % 2 == 0:
        rec.append(dt * 1000)
    if DUTY < 1.0:
        time.sleep(dt * (1.0 / DUTY - 1.0))
n_part = len([i for i in range(steps // 2, steps) if i % 2 == 1])
fr_ = {nm: float(v.mean()) * 1000 / C.DT for nm, v in cb.fired.items() if nm in ("顆粒", "分子層", "プルキンエ")}
print(f"組だけ（K {K}・{dev}・ANAPLEX_CB_COMPILE={'1' if C.COMPILE else '0'}・橋核 {PN_HZ:.0f}Hz・VRAM 埋め {HOLD_GB:.1f}GB・最後の歩 " + "・".join(f"{k} {v:.1f}" for k, v in fr_.items()) + f"Hz）：1歩 中央 {statistics.median(rec):.2f}ms・平均 {statistics.mean(rec):.2f}ms（{len(rec)}歩）")
print("  部分（1歩あたり、呼ぶごとに待つので 足すと上より大きい）：" + "・".join(f"{k} {v / max(1, n_part):.2f}ms" for k, v in tm.items()))
try:
    import torch._dynamo.utils as du
    c = du.counters
    print("  compile：" + str({k: dict(v) for k, v in c.items() if k in ("stats", "recompiles", "frames")}))
except Exception as e:
    print("  compile の数え：読めない", e)
