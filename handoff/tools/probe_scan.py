"""probe_scan — torch.compile の中の累積和（cumsum）が GPU で正しいかを、大きさごとに照らす（12-23。網は使わない・書き換えない・1〜2分）
  きっかけ：原点の形の骨組みで、コンパイルした形だけ 撃った辺の番号が狂い、回すたびに違った。素の形は全部合った
  前の網（版79〜118f4）も _new_core（周回の中で新しく撃った線）と、版117d〜 の小脳の線で 累積和をコンパイルの中に置いている ⇒ 同じ形を写して照らす
  使い方：python3 probe_scan.py      （コンテナ：python3 probe_scan.py --test）
"""
import os, sys, time
import numpy as np, torch
import torch._inductor.config as ic
import torch._dynamo.config as dc
for k_ in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):   # 上限に当たると黙って素に落ち、偽の ○ になる
    if hasattr(dc, k_):
        setattr(dc, k_, 1000)
if hasattr(dc, "fail_on_recompile_limit_hit"):
    dc.fail_on_recompile_limit_hit = True
ic.assert_indirect_indexing = False                     # 前の網・骨組みと同じ
dev = "cuda" if torch.cuda.is_available() and "--test" not in sys.argv else "cpu"
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.5"))
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
print(f"torch {torch.__version__} ／ {dev}", flush=True)
try:
    import triton
    print(f"triton {triton.__version__}", flush=True)
except Exception:
    pass
g = np.random.default_rng(0)
REP = 20


def f_cumsum(x):
    return x.cumsum(0)


def f_new_core(within, base_on, W, start):               # torch_group2._new_core（版79）の写し
    newW = (within[W] > 0) & ~base_on[W]
    lens = torch.where(newW, start[W + 1] - start[W], torch.zeros_like(W))
    return lens.cumsum(0)


def f_seg(w, v, ends):                                   # cb_slice._line_core（版117d）の写し
    a = w * v
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=a.device), a.double().cumsum(0)])
    starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=ends.device), ends[:-1]])
    return (cs[ends] - cs[starts]).to(a.dtype)


def f_search(c, j):
    return torch.searchsorted(c, j, right=True)


def run(fn, args, want, dyn, tol):
    """REP 回まわして、答えと違った回の数と、違った所の最大の割合"""
    try:
        torch._dynamo.reset()
        cf = torch.compile(fn, dynamic=dyn)
        bad, frac = 0, 0.0
        for _ in range(REP):
            t = time.perf_counter()
            o = cf(*args); sync()
            d = np.abs(o.double().cpu().numpy() - want) > tol
            bad += bool(d.any()); frac = max(frac, float(d.mean()))
            if DUTY < 1:
                time.sleep(min(0.2, (time.perf_counter() - t) * (1 / DUTY - 1)))
        return f"{'○' if bad == 0 else '✗'} {bad:2d}/{REP}回・最大 {frac * 100:3.0f}%"
    except Exception as ex:
        return f"動かない {type(ex).__name__}"


T = lambda a: torch.tensor(a, device=dev)
print(f"違った回／{REP}回・違った所の割合（素 ＝ コンパイルなし）", flush=True)
for n in (1000, 4000, 16000, 32000, 64000, 104000, 200000, 1000000):
    xi = g.integers(0, 3000, n) * (g.random(n) < 0.05)
    xf = g.random(n)
    start = np.concatenate([[0], np.cumsum(g.integers(1, 3000, n))])
    W = np.arange(n); wi = (g.random(n) < 0.05).astype(np.int64); bo = g.random(n) < 0.3
    lw = np.where((wi > 0) & ~bo, start[1:] - start[:-1], 0)
    m = max(1, n // 100); ends = np.sort(g.integers(0, n + 1, m)); ends[-1] = n
    w_, v_ = g.random(n).astype(np.float32), (g.random(n) < 0.05).astype(np.float32)
    cs = np.concatenate([[0], np.cumsum(w_.astype(np.float64) * v_)]); seg = cs[ends] - cs[np.concatenate([[0], ends[:-1]])]
    ci = np.cumsum(xi); jj = np.arange(min(870462, max(1, int(ci[-1]))))
    eager = "○" if np.array_equal(T(xi).cumsum(0).cpu().numpy(), ci) and np.abs(T(xf).cumsum(0).cpu().numpy() - np.cumsum(xf)).max() < 1e-6 else "✗"
    print(f"  {n:>9,}個  素 {eager}", flush=True)
    for dyn in (False, True):
        print(f"      {'dynamic（前の網の形）' if dyn else '大きさ固定（骨組みの形）'}："
              f"整数 {run(f_cumsum, (T(xi),), ci, dyn, 0)} ／ float64 {run(f_cumsum, (T(xf),), np.cumsum(xf), dyn, 1e-6)}"
              f" ／ _new_core {run(f_new_core, (T(wi), T(bo), T(W), T(start)), np.cumsum(lw), dyn, 0)}"
              f" ／ 小脳の線 {run(f_seg, (T(w_), T(v_), T(ends)), seg, dyn, 1e-3)}"
              f" ／ 番号を探す {run(f_search, (T(ci), T(jj)), np.searchsorted(ci, jj, side='right'), dyn, 0)}", flush=True)
print("おわり", flush=True)
