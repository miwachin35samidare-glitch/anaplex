"""焼いた素子を周ごとに回したときの重さ（arkhe の GPU で測る。網は使わない・網のファイルは変えない）12-01
組み表_素子_焼く_案 §5 の3（重さは見込みで言わず測る、50 §2）

体 N 体ぶんの作り物の入力で、1歩（10周）の中の素子の仕事だけを回す：
  周ごと：届いた興奮の跡 6本・抑制の跡 6本・自分の跡 8本を減らして足す → 20 → 32 → 1（tanh）→ くじで撃つ
  比べ：いまの素子（自分の跡 8本 → 32 → 1 を1歩に1回）
形ごとに ①そのまま ②10周を HIP グラフに撮って再生（意味は同じ）。どれも fp32（精度は落とさない、10 §15）
守り：1回の計り 50歩 ・計りのあいだに休み（計った時間と同じだけ）・全部で 1分ほど。GPU 全体の空きも出す
使い方：ANAPLEX_DEV=cuda python3 measure_baked_cost.py [体の数 3300000]（容器では ANAPLEX_DEV=cpu・小さい数で）
"""
import os, sys, time
import torch

DEV = torch.device(os.environ.get("ANAPLEX_DEV", "cuda"))
R = 10
N_IN, N_OWN, H = 6, 8, 32


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


class Proposed:
    """周ごとに 20 → 32 → 1"""

    def __init__(self, n, g):
        k = 2 * N_IN + N_OWN
        self.W1 = torch.randn(k, H, device=DEV, generator=g) / k ** 0.5
        self.b1 = torch.zeros(H, device=DEV)
        self.W2 = torch.randn(H, 1, device=DEV, generator=g) / H ** 0.5
        self.b2 = torch.full((1,), -6.0, device=DEV)
        self.mu = torch.zeros(k, device=DEV); self.sd = torch.ones(k, device=DEV)
        self.din = torch.exp(-1.067 / torch.tensor([1.1, 2.2, 4.4, 8.8, 17.6, 35.2], device=DEV))
        self.down = torch.exp(-1.067 / torch.tensor([1.1, 2.2, 4.4, 8.8, 17.6, 35.2, 70.4, 140.8], device=DEV))
        self.te = torch.zeros(n, N_IN, device=DEV); self.ti = torch.zeros(n, N_IN, device=DEV)
        self.to = torch.zeros(n, N_OWN, device=DEV)
        self.dex = torch.rand(R, n, device=DEV, generator=g); self.ih = torch.rand(R, n, device=DEV, generator=g)
        self.u = torch.rand(R, n, device=DEV, generator=g)
        self.f = torch.zeros(n, dtype=torch.bool, device=DEV)

    def step(self):
        for c in range(R):
            self.te.mul_(self.din).add_(self.dex[c].unsqueeze(1))
            self.ti.mul_(self.din).add_(self.ih[c].unsqueeze(1))
            x = (torch.cat([self.te, self.ti, self.to], 1) - self.mu) / self.sd
            p = torch.sigmoid(torch.tanh(x @ self.W1 + self.b1) @ self.W2 + self.b2).squeeze(1)
            self.f = self.u[c] < p
            self.to.mul_(self.down).add_(self.f.float().unsqueeze(1))


class Now:
    """いまの素子：自分の跡 8本 → 32 → 1 を1歩に1回"""

    def __init__(self, n, g):
        self.W1 = torch.randn(N_OWN, H, device=DEV, generator=g) / N_OWN ** 0.5
        self.b1 = torch.zeros(H, device=DEV)
        self.W2 = torch.randn(H, 1, device=DEV, generator=g) / H ** 0.5
        self.b2 = torch.zeros(1, device=DEV)
        self.tb = torch.rand(n, N_OWN, device=DEV, generator=g)
        self.p = torch.zeros(n, device=DEV)

    def step(self):
        self.p = (torch.tanh(self.tb @ self.W1 + self.b1) @ self.W2 + self.b2).squeeze(1)


def timed(fn, n_step=50, rep=3):
    best = None
    for _ in range(rep):
        sync(); t0 = time.perf_counter()
        for _ in range(n_step):
            fn()
        sync(); dt = (time.perf_counter() - t0) / n_step * 1000.0
        best = dt if best is None else min(best, dt)
        time.sleep(max(0.2, dt * n_step / 1000.0))          # 休み（計った時間と同じだけ）。画面の側を空ける
    return best


def graphed(obj):
    if DEV.type != "cuda":
        return None
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            obj.step()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        obj.step()
    return gr.replay


def main(n):
    print(f"体 {n:,}・1歩 {R}周・fp32", flush=True)
    if DEV.type == "cuda":
        fr, tot = torch.cuda.mem_get_info()
        print(f"始めの GPU 全体の空き {fr / 2**30:.2f} / {tot / 2**30:.2f}GB", flush=True)
    g = torch.Generator(device=DEV); g.manual_seed(0)
    out = {}
    for name, cls in (("いまの素子（1歩に1回・8 → 32 → 1）", Now), ("焼いた素子（周ごと・20 → 32 → 1）", Proposed)):
        o = cls(n, g)
        o.step(); sync()
        out[name + " そのまま"] = timed(o.step)
        rp = graphed(o)
        if rp is not None:
            out[name + " グラフ"] = timed(rp)
        del o
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    for k, v in out.items():
        print(f"  {k}：1歩 {v:.3f}ms", flush=True)
    if DEV.type == "cuda":
        print(f"PyTorch の取り置きの山 {torch.cuda.max_memory_reserved() / 2**30:.2f}GB", flush=True)
    return out


def selftest():
    global DEV
    DEV = torch.device("cpu")
    g = torch.Generator(); g.manual_seed(0)
    o = Proposed(100, g)
    for _ in range(5):
        o.step()
    assert o.to.shape == (100, N_OWN) and torch.isfinite(o.to).all()
    # 跡は減って足す：入力 0 なら減るだけ
    o.dex.zero_(); o.ih.zero_(); t0 = o.te.clone(); o.step()
    assert torch.allclose(o.te, t0 * o.din ** R, atol=1e-5)
    print("selftest ✓")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest(); sys.exit()
    ns = [int(a) for a in sys.argv[1:]] or [3300000]
    for n in ns:
        main(n)
    print("（終わり）")
