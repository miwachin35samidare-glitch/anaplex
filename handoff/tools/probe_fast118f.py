"""probe_fast118f — 版118f・118f3（型3 を1周目からのグラフで）の 1歩目が 進まない所を探す（arkhe の ~/anaplex で。網のファイルは変えない・保存しない）
  【測】12-15 00:51：ANAPLEX_CX3F=1 で 1歩目が 41秒 進まず、GPU が働き出したところで見張りが落とした（0歩 済み）
  中の関数ごとに 始め・終わりの時刻と VRAM を出し、区切りごとに life.beat()（見張りの 2秒 はそのまま効く）
  GPU を待つのは グラフを撮っていないときだけ（撮っている間に待つと誤りになる）
  python3 probe_fast118f.py [歩=3]   ⚠️ 比べる計算（箱の形の和 1回 0.27秒）が撮り直す歩に乗る ⇒ 2歩目からは守りで止まりうる。核の和を見るだけなら 1   （ANAPLEX_CX3F=1 をこの道具が自分で付ける。コンテナ：--test ⇒ CPU・相手 200・ANAPLEX_GRAPH=eager で）
"""
import os, sys, time
os.environ["ANAPLEX_CX3F"] = "1"
os.environ.setdefault("ANAPLEX_CX3_CHK", "1")    # 版118f3：核の 樹状突起の和 と 箱の形の和 を比べる（撮っていない所だけ）
import numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, life as L, torch_group2 as G2
from torch_brain import Brain

if B.VERSION != 118 or not hasattr(G2, "CX3F"):
    sys.exit("⚠️ 版118f（CX3F のある torch_group2）で回す")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
NST = int(args[0]) if args else 3
if TEST:
    B.DEV = "cpu"
dev = B.DEV
cuda = str(dev).startswith("cuda")
T0 = time.perf_counter()


def cap():
    return cuda and torch.cuda.is_current_stream_capturing()


def mark(s):
    if cuda and not cap():
        torch.cuda.synchronize()
    r = torch.cuda.memory_reserved() / 1024 ** 3 if cuda else 0.0
    print(f"  {time.perf_counter() - T0:8.2f}s {'［撮り中］' if cap() else ''}{s}（取り置き {r:.2f}GiB）", flush=True)
    if not cap():
        L.beat()


torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
print(f"組んだ：{time.perf_counter() - T0:.1f}s ／ CX3F={G2.CX3F}・_fast_ok はこのあと見る", flush=True)
depth = [0]
for nm in ("_fast_step", "_fast_run", "_fast_body", "_cx3_pass", "_cx3_dsum_v", "_gp_body1", "_gp_body", "_pass_edges",
           "_pass", "_gp_passes", "_advance_tail", "_cx3_split"):
    f = getattr(g, nm, None)
    if f is None:
        continue
    def w(*a, _f=f, _n=nm, **k):
        ind = "  " * depth[0]
        mark(f"{ind}→ {_n}")
        depth[0] += 1
        try:
            return _f(*a, **k)
        finally:
            depth[0] -= 1
            mark(f"{ind}← {_n}")
    setattr(g, nm, w)
for i in range(NST):
    print(f"\n{i + 1} 歩目（_fast_ok={g._fast_ok(True)}・fast_steps={getattr(g, 'fast_steps', 0)}・撮った数={getattr(g, 'n_capture', 0)}）", flush=True)
    t1 = time.perf_counter()
    life.step()
    print(f"{i + 1} 歩目 おわり：{(time.perf_counter() - t1) * 1000:.0f}ms・fast_steps={getattr(g, 'fast_steps', 0)}・撮った数={getattr(g, 'n_capture', 0)}", flush=True)
    ck = getattr(g, "_cx3_chk", [])        # 版118f3：歩ごとに出す（12-15 07:19 は 2歩目で守りが止めて 最後の表が出なかった）
    print(f"  樹状突起の和：核 と 箱の形 の差（ここまで {len(ck)} 回）" + ("" if ck else "：比べた所なし"), flush=True)
    for nm, d, m in ck[-4:]:
        print(f"    {nm}：差の最大 {d:.3e} ／ 和の最大 {m:.3e}（比 {d / max(m, 1e-30):.1e}）", flush=True)

