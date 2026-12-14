"""measure_rewire118 — 刈り込み（1000歩ごと）1回の時間とその内訳・VRAM の山（arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  きっかけ【み】12-14 02:06「先に刈り込みが1歩に集中するのをなんとかしないとマズくない？」
  過去【測】版112（11-17）：刈り込みの歩で 1歩 0.66秒 ⇒ 守り（1歩 0.5秒）が止めた。版118c はふだんの歩が 267ms
  python3 measure_rewire118.py [温め=300] [回数=2] [--real]   （コンテナ：--test ⇒ CPU・相手 200）
  温めのあと 刈り込み（Group2.rewire）を直に呼ぶ（暮らしの歩の外 ⇒ 1歩 0.5秒の止めは効かない・2秒の見張りは効く）
  呼ぶごとに GPU を待って 中の部品ごとに時間を取る・あいだは 3秒休む。網は1回ごとに変わる（本当の刈り込みと同じ）
  版118d：1回目は休みなし（内訳）・2回目からは 刈り込みの中の休みあり（GPU を続けて使った一番長い区切り・使った時間の和）
  --real：そのあと 暮らしの歩で 本当の刈り込みの歩（1000歩目）まで回し、その歩の時間を出す（守りが効いたまま）
"""
import sys, time, os, numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain

if B.VERSION != 118:
    sys.exit(f"⚠️ 版 {B.VERSION}：この道具は版118 のため")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 300
NREP = int(args[1]) if len(args) > 1 else 2
if TEST:
    B.DEV = "cpu"
dev = B.DEV
cuda = str(dev).startswith("cuda")
sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
print(f"版 {B.VERSION} ／ 辺 {len(g.w):,} 本・受け手 {g.n_recv_all:,} ／ 温め {WARM} 歩・刈り込み {NREP} 回", flush=True)
t0 = time.time()
for i in range(WARM):
    life.step()
    if (i + 1) % 100 == 0:
        L.beat()
        print(f"  温め {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)

tm = {}
def wrap(obj, name, label):
    f = getattr(obj, name, None)
    if f is None:
        return
    def w(*a, **k):
        sync(); t1 = time.perf_counter()
        r = f(*a, **k)
        sync(); tm[label] = tm.get(label, 0.0) + (time.perf_counter() - t1) * 1000
        L.beat()
        return r
    setattr(obj, name, w)
wrap(g, "flush_all", "学びを全部の辺へ足す（flush_all）")
wrap(g, "_first_per_recv", "受け手ごとに一番弱い辺を選ぶ（2回）")
wrap(g, "_order_after_cut", "差し込む並びを作る（_order_after_cut）")
occ = getattr(g, "_occ", None)
if occ is not None:
    wrap(occ, "rewire_pre", "ふさがり 前（CPU）")
    wrap(occ, "rewire_map", "ふさがり 並びの写し（CPU）")
    wrap(occ, "rewire_done", "ふさがり 選び直し")
if g.stp is not None:
    wrap(g.stp, "reorder", "短期可塑性の並べ直し")
    wrap(g.stp, "redraw", "短期可塑性の引き直し")
if cuda:
    _ec = torch.cuda.empty_cache
    def _ec2():
        sync(); t1 = time.perf_counter(); _ec(); sync()
        tm["取り置きを返す（empty_cache）"] = tm.get("取り置きを返す（empty_cache）", 0.0) + (time.perf_counter() - t1) * 1000
    torch.cuda.empty_cache = _ec2

E = len(g.w)
per_byte = sum(getattr(g, nm).element_size() for nm in ("e_src", "e_recv", "w", "elig", "k_start"))
import torch_group2 as G2
REST0 = G2.RW_REST
for rep in range(NREP):
    G2.RW_REST = 0.0 if rep == 0 else REST0
    tm.clear()
    n_cut0 = getattr(g, "n_cut", 0)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        r0 = torch.cuda.memory_reserved() / 1024 ** 3
    L.beat()
    sync(); t1 = time.perf_counter()
    g.rewire()
    sync(); tot = (time.perf_counter() - t1) * 1000
    L.beat()
    nc = getattr(g, "n_cut", 0) - n_cut0
    print(f"\n刈り込み {rep + 1} 回目（休み {'なし' if rep == 0 else f'あり ×{REST0:g}'}）：ぜんぶ {tot:.1f}ms ・ 切って生やした辺 {nc:,} 本（辺の {100 * nc / E:.3f}%）", flush=True)
    if rep > 0 and G2._RW["n"]:
        print(f"  GPU を使った時間の和 {G2._RW['busy'] * 1000:.1f}ms ・ 区切り {G2._RW['n']} ・ 続けて使った一番長い区切り {G2._RW['max'] * 1000:.1f}ms（下の内訳は休み込み）", flush=True)
    known = 0.0
    for k_, v_ in sorted(tm.items(), key=lambda x: -x[1]):
        print(f"    {k_:34s} {v_:8.1f}ms", flush=True)
        known += v_
    print(f"    {'残り（数え上げ・辺の写し 5本・始まりの表ほか）':34s} {tot - known:8.1f}ms", flush=True)
    if cuda:
        print(f"  VRAM：前の取り置き {r0:.2f}GiB ／ 刈り込みの中の取り置きの山 {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f}GiB・使用の山 {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}GiB", flush=True)
    time.sleep(3.0)
print(f"\n辺の写し 5本（e_src・e_recv・w・elig・k_start）だけで 1回 {E * per_byte / 1e9:.2f}GB を読んで書く", flush=True)
# 刈り込みのあとの歩がふだんどおりか（数歩）
rec = []
for i in range(5):
    sync(); t1 = time.perf_counter(); life.step(); sync(); rec.append((time.perf_counter() - t1) * 1000)
print(f"刈り込みのあとの 5歩（暮らし込み）：中央 {np.median(rec):.1f}ms", flush=True)
G2.RW_REST = REST0
if "--real" in sys.argv:
    print(f"\n本当の刈り込みの歩まで暮らしで回す（今 {g.t} 歩目・{REWIRE} 歩ごと）", flush=True) if (REWIRE := g.rewire_every) else None
    n0 = getattr(g, "n_rewire", 0); t0 = time.time(); k = 0
    _bstep = b.step
    last = [0.0]
    def _timed(*a, **kw):
        sync(); t1 = time.perf_counter(); r = _bstep(*a, **kw); sync(); last[0] = (time.perf_counter() - t1) * 1000
        return r
    b.step = _timed
    while getattr(g, "n_rewire", 0) == n0:
        life.step(); k += 1
        if k % 200 == 0:
            L.beat()
            print(f"  {k} 歩（{g.t} 歩目・暮らし込み {(time.time() - t0) / k * 1000:.1f}ms/歩）", flush=True)
    print(f"刈り込みの歩（{g.t} 歩目）：1歩 {last[0]:.1f}ms（休み込み）・GPU を使った時間の和 {G2._RW['busy'] * 1000:.1f}ms・一番長い区切り {G2._RW['max'] * 1000:.1f}ms ⇒ 守りで止まらなかった", flush=True)
