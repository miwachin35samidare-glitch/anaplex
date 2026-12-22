"""check_genten_elem — genten_elem（網に入れる素子の部品）の確かめ（12-22）
  ① 同じか：genten_bake の回し方（Cells.step_inputs → 焼いた網 → くじ → after）と genten_elem.step に 同じ入力・同じくじを入れて、撃ちが 1つずつ一致するか
  ② 網の入り方：焼きの録りは 1発 ＝ 1 の まばらな入力。網では 小さい重みの線が たくさん届く（平均 0.01〜0.05）ので、同じ平均の量を 1本 w の細かい入力にして、
     手本 と 焼いた素子 の率・間隔のばらつきを並べる（焼いていない入り方で崩れないか）
  使い方：python3 check_genten_elem.py genten_elem_v7b.npz [--cells 64] [--T 20000] [--seed 1]
"""
import sys, os
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
npz = sys.argv[1]
_ARGV = list(sys.argv)
opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
CELLS, TT, SEED = opt("--cells", 64), opt("--T", 20000), opt("--seed", 1)
import numpy as np, torch
import genten_elem as GE
# genten_bake の中の関数だけ借りる（焼く・確かめる本体は回さない）
src = open(os.path.join(here, "genten_bake.py"), encoding="utf-8").read().split("t0 = time.time()\nprint(")[0]
sys.argv = ["genten_bake.py", "--cells", str(CELLS)]
B = {"__name__": "bake_parts"}
exec(compile(src, "genten_bake.py", "exec"), B)
d = np.load(npz)
nets = []
for k in range(B["NT"]):
    e = B["Elem"]()
    e.l1.weight.data = torch.tensor(d["W1"][k]).T.contiguous(); e.l1.bias.data = torch.tensor(d["B1"][k])
    e.l2.weight.data = torch.tensor(d["W2"][k]).T.contiguous(); e.l2.bias.data = torch.tensor(d["B2"][k])
    nets.append(e)
MU, SD = torch.tensor(d["mu"]), torch.tensor(d["sd"])
print(f"標準化の幅の最小 {float(SD.min()):.2e}（小さすぎると 畳み込みで桁が落ちる）")
c = B["Cells"](CELLS, 0, 0.1)
DT = B["DT"]


def elem_run(inp, seed, form="groups", layout="block"):
    el = GE.Elements(npz, c.typ.numpy(), "cpu", offset=c.offset.numpy(), compile=False, form=form, layout=layout, seg=50)
    g = torch.Generator().manual_seed(seed)
    S = torch.zeros(inp.shape[0], c.N, dtype=torch.bool)
    f = torch.zeros(c.N, dtype=torch.bool)
    for t in range(inp.shape[0]):
        el.step((inp[t] if layout == "inter" else inp[t].t()).reshape(-1), torch.rand(c.N, generator=g), f)
        S[t] = f
    return S


with torch.no_grad():
    inp, _ = B["make_inputs"](c.N, TT // 4, 11 + 100 * SEED, 0.03 * 0.6, 1.5 * 1.5)
    a = B["run"](c, inp, nets, MU, SD, seed=5)
    b = elem_run(inp, 5)
    print(f"① 同じ入力・同じくじ：撃ち {int(a.sum()):,} ／ {int(b.sum()):,}・違う所 {int((a ^ b).sum())}（{a.numel():,} のうち）")
    for form in ("groups", "block", "fused"):
        for lay in ("block", "inter"):
            b2 = elem_run(inp, 5, form, lay)
            print(f"   形 {form}・並び {lay}：違う所 {int((a ^ b2).sum())}", flush=True)
    if "--same" in sys.argv or "--same" in _ARGV:
        sys.exit(0)
    # ② 1本 w の細かい入力（平均の量は同じ）。強さは genten_bake の確かめと同じ幅
    lam_g = B["make_inputs"]
    real_poisson = torch.poisson
    for w in (1.0, 0.1, 0.03):
        torch.poisson = (lambda lam, generator=None, w=w: real_poisson(lam / w, generator=generator) * w)
        inp, _ = lam_g(c.N, TT, 11 + 100 * SEED, 0.03 * 0.6, 1.5 * 1.5)
        torch.poisson = real_poisson
        St = B["run"](c, inp, seed=21 + 100 * SEED)
        Sb = elem_run(inp, 21 + 100 * SEED)
        print(f"② 1本 {w:g}（1本 1 が焼いた入り方）：型ごと 平均の率Hz・間隔のばらつき（手本 ／ 焼いた）")
        for k in range(B["NT"]):
            m = c.typ == k
            r = lambda S: float(S[:, m].float().mean()) / (DT / 1000)
            p = B["P"][k]
            nm = f"{B['KIND'][p['kind']]} {'一人で撃つ' if p['self'] else str(int(p['tq'])) + 'ms'}"
            print(f"   {nm:<18s} {r(St):6.2f} ／ {r(Sb):6.2f}    {B['stats'](St, m)[1]:.2f} ／ {B['stats'](Sb, m)[1]:.2f}", flush=True)
