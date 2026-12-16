"""measure_mem118 — 網の VRAM の内訳（辺1本あたり 何の配列が何バイトか・1歩の置き場所・取り置き）（arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  何のため（【み】12-16 22:21「じゃあそれと…」）：「辺を詰める」の見積もりを 実際の数字に。振る舞いを変えずに減らせる所（置き場所・取り置き・引き直せる配列）と
    精度を落とす所（重さ・跡を 16bit など）を分ける
  見るもの：網の物（Brain の下の torch の配列を たどれる所まで）を 同じ記憶の場所は1回だけ数える ／ 辺の数と同じ長さの配列（辺ごと）・送り手ごと・受け手ごと・ほか
    温め K 歩（ふだんの道）のあと：PyTorch の 使っている分・取り置き・その差（取り置きの膨らみ）
  python3 measure_mem118.py [温め=60]   （コンテナ：--test ⇒ CPU・相手 200）
"""
import sys, time, collections
import numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain

TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 60
if TEST:
    B.DEV = "cpu"
dev = B.DEV
cuda = str(dev).startswith("cuda")
torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
E = len(g.w)
NS, NR = int(g.n_send_all), int(g.n_recv_all)
GB = 1024 ** 3


def walk(root, name, depth, out, seen_obj):
    if depth < 0 or id(root) in seen_obj:
        return
    seen_obj.add(id(root))
    if torch.is_tensor(root):
        out.append((name, root)); return
    if isinstance(root, dict):
        for k, v in list(root.items()):
            walk(v, f"{name}[{k!r}]", depth - 1, out, seen_obj)
        return
    if isinstance(root, (list, tuple)):
        for i, v in enumerate(root[:4096]):
            walk(v, f"{name}[{i}]", depth - 1, out, seen_obj)
        return
    if hasattr(root, "__dict__") and type(root).__module__ not in ("builtins",) and not isinstance(root, (np.ndarray, torch.nn.Module)):
        m_ = type(root).__module__
        if m_ in ("torch", "numpy", "triton") or m_.startswith(("torch.", "numpy.", "triton.", "_")):
            return
        for k, v in list(vars(root).items()):
            walk(v, f"{name}.{k}", depth - 1, out, seen_obj)


def report(tag):
    out = []
    walk(b, "b", 5, out, set())
    seen = {}
    for nm, t in out:
        if t.device.type != ("cuda" if cuda else "cpu"):
            continue
        try:
            key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        except Exception:
            continue
        if key[1] == 0 or key in seen:
            continue
        seen[key] = (nm, t)
    cat = collections.defaultdict(float)
    rows = []
    for (ptr, nb), (nm, t) in seen.items():
        n = t.numel()
        c = ("辺ごと" if n in (E, 2 * E) else "送り手ごと" if n in (NS,) or (n % NS == 0 and n // NS <= 64 and n >= NS) else
             "受け手ごと" if n in (NR, 2 * NR) else "ほか")
        cat[c] += nb
        rows.append((nb, nm, str(tuple(t.shape)), str(t.dtype).replace("torch.", ""), c))
    rows.sort(reverse=True)
    tot = sum(cat.values())
    print(f"\n［{tag}］網の配列（たどれた分・重なりは1回）合計 {tot / GB:.2f}GiB ／ 辺 {E:,}・送り手 {NS:,}・受け手 {NR:,}", flush=True)
    for c in ("辺ごと", "送り手ごと", "受け手ごと", "ほか"):
        extra = f"・辺1本あたり {cat[c] / E:.1f}B" if c == "辺ごと" else ""
        print(f"  {c}：{cat[c] / GB:.2f}GiB{extra}", flush=True)
    print("  大きい順 30：", flush=True)
    for nb, nm, sh, dt, c in rows[:30]:
        per = f"（辺1本 {nb / E:.1f}B）" if c == "辺ごと" else ""
        print(f"    {nb / GB:7.3f}GiB  {dt:8s} {sh:22s} {c:6s} {nm}{per}", flush=True)
    if cuda:
        a, r = torch.cuda.memory_allocated() / GB, torch.cuda.memory_reserved() / GB
        print(f"  PyTorch：使っている {a:.2f}GiB・取り置き {r:.2f}GiB（差 {r - a:.2f}・たどれない使用 {a - tot / GB:.2f}：グラフの置き場所・1歩の中の一時の物ほか）", flush=True)
        print(f"  山：使っている {torch.cuda.max_memory_allocated() / GB:.2f}GiB・取り置き {torch.cuda.max_memory_reserved() / GB:.2f}GiB", flush=True)


report("組んだ直後")
t0 = time.time()
for i in range(WARM):
    life.step()
    if (i + 1) % 20 == 0:
        L.beat()
        print(f"  温め {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)
report(f"温め {WARM} 歩のあと")
F = getattr(g, "_fS", None)
if F is not None:
    print(f"  1歩まるごとのグラフの辺の箱：{tuple(F['E'].shape)} {F['E'].dtype}・{F['E'].numel() * F['E'].element_size() / GB:.2f}GiB・いま入っている辺 {int(F['ne']):,}（辺の {100 * int(F['ne']) / E:.1f}%）", flush=True)
