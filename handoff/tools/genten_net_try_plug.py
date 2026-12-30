"""genten_net_try_plug — 一枚どうしの線（近く・遠く）の学びの式の「行き先」を 回す前に網へ差して測る（37 の 12-30。写しだけ・学びは止める）
  使い方：（姿を残したときと同じ環境変数で）python3 genten_net_try_plug.py 乱数 元の姿.pt 書き先の頭
  元の網に 聞いた言葉を 1.5〜4.5秒ごとに 300秒 聞かせ、式ごとに 近く・遠くの線の印（②込み）を足し合わせ、0 より上だけを 受け手ごと・束ごとの 元の総量に合わせて 太さにする ⇒ それぞれ genten_net_try_same.py で測る
  1回の数えで出した行き先（回しながら変わっていく分は入っていない）。式：
    TO=ind（環境変数）：一枚どうしの線の代わりに 抑えの体へ入る線（入口・表現 → 抑え、束 6・7）に差す。now いまの式（自分の撃ち）／p1 自分の撃ち − 入り全部からの見込み／neg いまの式の向きを逆に（一緒に撃つと細る）／flat・none・base は同じ
    base 元のまま／none 無し／flat 全部同じ太さ／now いまの式／p1 案1（自分の撃ち − 一枚からの見込み）／p1c 案1 で 送り手の 43ms あとを見る／lo 先生を 自分の撃ちでなく 下からの入りに／loc それを 43ms あとで／lpc 下からの入り − 一枚からの見込み を 43ms あとで
"""
import os, sys, subprocess; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_)
import numpy as np, torch, genten_net_try as G, genten_net_try_heard as H, genten_net_fast as F
from scipy.signal import lfilter; from scipy.sparse import csr_matrix
sd, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; only = sys.argv[4].split(",") if len(sys.argv) > 4 else "base none flat now p1 p1c lo loc lpc".split(); torch.set_num_threads(1); G.Net.kap *= 1 / 30; st = 1000 / G.STEP; T0 = int(5 * st); TO = os.environ.get("TO", "rep")
D = torch.load(src); N = H.make(sd); F.load(N, D); N.c["learn"] = 0; E, V = N.c["ears"], N.c["eyes"]; W = H.words(sd); g = np.random.default_rng(3); rep = np.flatnonzero(N.cls == G.REP); nR = len(rep); R, S2, nxt = [], [], 0
pin = lambda q: torch.tensor(np.r_[2 + 58 * np.repeat(q, E // 40), np.ones(V)] * G.DT / 1000, dtype=torch.float32)
for k in range(int(305 * st)):
    if k >= nxt: cur = (k, W[int(g.integers(3))]); nxt = k + int((1.5 + 3 * g.random()) * st)
    R.append(N.step(pin(cur[1][k - cur[0]] if k - cur[0] < 54 else np.zeros(40))).numpy().astype(np.uint8).copy()); S2.append(float(N.S2))
S = np.array(R).T.astype(np.float32); S2 = np.array(S2, np.float32); b, w = N.bun.numpy(), N.w.numpy().copy(); sn = np.repeat(np.arange(len(N.deg)), N.deg.numpy()); rc = N.recv.numpy() >> 2; ix = np.full(S.shape[0], -1); ix[rep] = np.arange(nR)
lp = lambda X, tau: lfilter([1 - np.exp(-G.STEP / tau)], [1, -np.exp(-G.STEP / tau)], X, axis=1).astype(np.float32)


if TO == "ind":
    b_ = b; rcv_ = np.unique(rc[np.isin(b, [6, 7])]); rep = rcv_; nR = len(rep); ix = np.full(S.shape[0], -1); ix[rep] = np.arange(nR)


def nrm(bs): m = np.isin(b, bs) & (ix[rc] >= 0); x = csr_matrix((w[m], (ix[rc[m]], sn[m])), (nR, S.shape[0])) @ S; return np.minimum(lp(x, 30) / np.maximum(lp(x, 2000), 1e-6), 6)


BS = [6, 7] if TO == "ind" else [2, 3]; rt = lp(S[rep], 2000) * st; a = np.minimum(lp(S[rep], 30) * st / np.maximum(rt, .3), 6); p, lo = (nrm([6, 7]),) * 2 if TO == "ind" else (nrm([2, 3, 4, 5]), nrm([0, 1])); gt = np.minimum(rt / N.tg.numpy()[rep][:, None], 1) * S2[None]; L = 4; m = np.isin(b, BS) & (ix[rc] >= 0); us, j_ = np.unique(sn[m], return_inverse=True); X = S[us] * (3.3 / np.maximum(lp(S[us], 2000) * st, .5))
i_, bb = ix[rc[m]], b[m]; key = i_ * 2 + (bb == BS[1]); tot = np.bincount(key, w[m], nR * 2)
C = lambda Z, lag: ((Z * gt)[:, T0 + lag:] @ X[:, T0:X.shape[1] - lag].T)[i_, j_]
RULE = dict(base=None, none=lambda: np.zeros(len(i_)), flat=lambda: np.ones(len(i_)), now=lambda: C(a - 1, 0), p1=lambda: C(a - p, 0), p1c=lambda: C(a - p, L), lo=lambda: C(lo - 1, 0), loc=lambda: C(lo - 1, L), lpc=lambda: C(lo - p, L), neg=lambda: C(1 - a, 0) + C(np.ones_like(a), 0))
for nm in only:
    v = w.copy()
    if RULE[nm]: c = np.maximum(RULE[nm](), 0); q = np.bincount(key, c, nR * 2); v[m] = c * (tot / np.maximum(q, 1e-9))[key]; z_ = 1 if TO == "ind" else 0; q2 = np.bincount(key, v[m] ** 2, nR * 2)[z_::2]; print(sd, nm, "効く本数 %.1f" % np.median(tot[z_::2][q2 > 0] ** 2 / q2[q2 > 0]) if (q2 > 0).any() else "", flush=True)
    D["net"]["w"] = torch.as_tensor(v.astype(np.float32)); t = f"{out}_{nm}.pt"; torch.save(D, t); r = subprocess.run([sys.executable, os.path.join(H_, "genten_net_try_same.py"), str(sd), t, f"{out}_{nm}.npz"], capture_output=True, text=True); os.remove(t); print(r.stdout if r.returncode == 0 else r.stderr[-900:], flush=True)
