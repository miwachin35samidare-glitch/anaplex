"""measure_step117 — 版117（小脳の切片を組で回す）の 1歩の時間と VRAM（arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  ANAPLEX_V117=1（既定）／ 0（版116c と同じ）で 別々に回して比べる。率は読まない（組む途中は 当たる・回る・1歩の時間・VRAM だけ、10 §1）
  python3 measure_step117.py [温め=1000] [記録=300]   （コンテナ：python3 measure_step117.py 5 5 --test ⇒ CPU・相手 200）
  休み：暮らし（life.step）の休み ANAPLEX_DUTY と止め ANAPLEX_BRAKE がそのまま効く。軽く回すなら ANAPLEX_DUTY=0.5
  時間は 1歩ぜんぶ（Brain.step）の前後で GPU を待って取る（休みは入らない）・組の分（CBSlice.step）も別に取る
"""
import sys, time, numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain

if B.VERSION != 117:
    sys.exit(f"⚠️ 版 {B.VERSION}：この道具は版117 のため")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 1000
NS = int(args[1]) if len(args) > 1 else 300
if TEST:
    B.DEV = "cpu"
dev = B.DEV
cuda = str(dev).startswith("cuda")
sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
has_cb = getattr(b, "cbs", None) is not None
print(f"版 {B.VERSION} ／ ANAPLEX_V117={'1' if TB.V117 else '0'}（組 {'あり' if has_cb else 'なし'}）／ 温め {WARM}・記録 {NS} 歩", flush=True)
rec, rec_cb = [], []
_bstep = b.step
def _timed(*a, **k):
    sync(); t1 = time.perf_counter()
    r = _bstep(*a, **k)
    sync(); rec.append((time.perf_counter() - t1) * 1000)
    return r
b.step = _timed
if has_cb:
    _cstep = b.cbs.step
    def _ctimed(*a, **k):
        sync(); t1 = time.perf_counter()
        r = _cstep(*a, **k)
        sync(); rec_cb.append((time.perf_counter() - t1) * 1000)
        return r
    b.cbs.step = _ctimed
def run(n, label):
    rec.clear(); rec_cb.clear(); t0 = time.time()
    for i in range(n):
        life.step()
        if (i + 1) % 200 == 0:
            L.beat()
            print(f"  {label} {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)
    return np.array(rec), np.array(rec_cb)
run(WARM, "温め")
if cuda:
    torch.cuda.reset_peak_memory_stats()
a, c = run(NS, "記録")
print(f"1歩ぜんぶ 中央 {np.median(a):.2f}ms・平均 {a.mean():.2f}ms（{NS} 歩）" + (f" ／ うち組 中央 {np.median(c):.2f}ms・平均 {c.mean():.2f}ms" if len(c) else ""), flush=True)
if cuda:
    fr, tot = torch.cuda.mem_get_info()
    print(f"VRAM：取り置きの山 {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GiB・使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB ／ GPU 全体 {(tot - fr) / 2 ** 30:.2f}GiB 使用中", flush=True)
