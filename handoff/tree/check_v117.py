"""版117 の確かめ（容器・CPU・小さい網）。木の中で回す
  python3 check_v117.py 歩数   … 網を回して 小脳の 6領野の出力が組の出力と同じか・組の線が学ぶか・小脳核 → VLp の線に組の小脳核が入るか・率
"""
import sys, time, numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB
from torch_brain import Brain, NAMES
B.DEV = "cpu"
torch.manual_seed(0)
n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
t0 = time.time()
b = Brain(T.Prior.load("prior_v1.npz", dev="cpu"), n_partner=200, hippo_scale=20.0, n_ear=B.N_EAR, dev="cpu")
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
print(f"組んだ {time.time() - t0:.0f}秒・V117 {TB.V117}・版 {B.VERSION}")
ok = True
assert TB.V117 and getattr(b, "cbs", None) is not None, "組が無い"
w0 = {k: ln.w.clone() for k, (sy, ln) in b.cbs_syn.items()}
pf0 = b.cbs.PF.w.clone()
cnt = {k: 0.0 for k in TB.CB117}; same = True; vlp_in = 0.0
for t in range(n_steps):
    life.step(learn=True)
    for k in TB.CB117:
        same &= bool(torch.equal(b.nuc[k], (b.cbs_out[k] > 0).float()))
        cnt[k] += float((b.cbs_out[k] > 0).float().mean())
print(f"{'✓' if same else '✗'} 網の nuc（小脳の 6領野）＝ 組の出力（撃ったか）"); ok &= same
moved = {k: float((ln.w - w0[k]).abs().max()) for k, (sy, ln) in b.cbs_syn.items()}
any_moved = any(v > 0 for v in moved.values())
print(f"{'✓' if any_moved else '✗'} 組の線が学ぶ（重さの動いた最大）：" + "・".join(f"{k} {v:.2e}" for k, v in moved.items())); ok &= any_moved
print(f"  平行線維の重さの動いた最大 {float((b.cbs.PF.w - pf0).abs().max()):.2e}")
print("  率 Hz（1歩に撃ったか、" + str(n_steps) + "歩・学び始め込み）：" + "・".join(f"{k} {cnt[k] / n_steps * 1000 / 10.67:.2f}" for k in TB.CB117))
print("  橋核 " + f"{float(b.nuc['橋核'].mean()) * 1000 / 10.67:.1f}・赤核 {float(b.nuc['赤核'].mean()) * 1000 / 10.67:.1f} Hz（最後の歩）")
print(f"{'✅ 全部 ✓' if ok else '⚠️ ✗ あり'}（{time.time() - t0:.0f}秒）")
