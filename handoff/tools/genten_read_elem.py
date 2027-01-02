"""genten_read_elem — 育った網の中で、焼いた素子が 焼く前の手本どおりに撃っているか（01-02 21:46【み】「素子は問題ない？」。組み表_部屋_案 §32）。どの網も読むだけ
  python3 genten_read_elem.py [乱数 1]     要る物：room_big_案8_乱数_目人_核/net.pt・same_big_乱数/（写し.pt・後.pt）。SEC=24 で 流す秒数
  同じ1分の はじめの SEC 秒を 2回ずつ流し（学びは止めない）、2歩に1度、体ごとの跡から「焼いた素子の撃つ見込み」と「手本の撃つ見込み」を並べる（genten_elem_teacher。手本とのずれは 合っているか 作り物で確かめた）
  ① 型ごと：率・瞬間ごとの相関・もれ（手本なら 0.3Hz も撃たない時に出た 撃ちの割合） ② 場所ごと：場面への応えの強さ（くじ抜きの見込みで。焼いた素子 と 手本）
  判じ方：奥の体で もれ が 2割を越えるか 相関が .8 に届かない ⇒ 素子は 手本どおりでない ⇒ 素子を焼き直す（外から直さない【み】12-25 17:13）。どちらも内なら 素子は 替わる元から外す。誤差の体・抑えの体は もれ が 半分を越える型を 焼き直す"""
import os, sys
os.environ["SPREAD"] = "0"; SD_ = int(sys.argv[1]) if len(sys.argv) > 1 else 1; SEC = float(os.environ.get("SEC", 24)); sys.argv = ["x", "20", str(SD_)]
import time, numpy as np, torch, genten_same_room as SR, genten_measure as MS, genten_elem_teacher as ET
import genten_net_try as G
O = SR.O
[os.path.exists(f"{O}/{q}") or sys.exit(f"⚠️ {O}/{q} がありません") for q in ("写し.pt", "後.pt")]
LOG = open(f"{O}/素子.txt", "w"); SR.YOUNG = True; KD, TQ = ["興奮", "細胞体側の抑え", "樹状突起側の抑え"], ["10ms", "50ms", "300ms", "2秒"]
def P(*a): x = " ".join(map(str, a)); print("\r" + x + " " * 12, flush=True); LOG.write(x + "\n"); LOG.flush()
def name(t): return f"{KD[t // 4]}・{TQ[t % 4]}" if t < 12 else {12: "一人で撃つ 興奮", 13: "一人で撃つ 抑え（細）", 14: "一人で撃つ 抑え（樹）", 15: "誤差・来た", 16: "誤差・来ない", 17: "海馬"}[t]


def run(l, pair, tape, nm, grp):
    """⇒ 組ごとの和（焼いた b・手本 h・bb・hh・bh・もれ・数）・窓ごとの見込み（表現の体）"""
    s = l.s; n = grp.numel(); G_ = int(grp.max()) + 1; A = torch.zeros(G_, 7, device=s.dev, dtype=torch.float64); Bw, Hw = [], []; b_ = torch.zeros(len(l.allr), device=s.dev); h_ = b_.clone(); t0 = time.time(); E = torch.zeros(G_, 3, device=s.dev, dtype=torch.float64)
    for k, x in enumerate(tape):
        l.step(*x)
        if k % 2 == 0:
            b, h, m = pair(s.el.trk); b_ += b[l.allr]; h_ += h[l.allr]
            if k > len(tape) // 8: A.index_add_(0, grp, torch.stack([b, h, b * b, h * h, b * h, b * (h < .3 * ET.DT / 1000), torch.ones_like(b)], 1).double()); E.index_add_(0, grp, s.el.trk[:, [0, 1, 2]].double())
            if s.guard: s.guard.sync()
        if k % SR.W == SR.W - 1: Bw.append((b_ * 20).cpu().numpy()); Hw.append((h_ * 20).cpu().numpy()); b_.zero_(); h_.zero_()
        if k % 94 == 93: SR.bar(nm, k, len(tape), t0)
    return A.cpu().numpy(), E.cpu().numpy(), np.stack(Bw), np.stack(Hw)


def line(a):
    b, h, bb, hh, bh, lk, n = a; c = (bh / n - b * h / n / n) / np.sqrt(max((bb / n - (b / n) ** 2) * (hh / n - (h / n) ** 2), 1e-30)); return f"焼いた {b / n * 1000 / ET.DT:5.2f}Hz・手本 {h / n * 1000 / ET.DT:5.2f}Hz・瞬間の相関 {c:.2f}・もれ {lk / max(b, 1e-30):.0%}"


def main():
    t0 = time.time(); P(f"== {time.strftime('%m-%d %H:%M')} 素子は 手本どおりか・乱数 {SD_}・{SEC:g}秒 × 2回"); l = SR.Lab(); s = l.s; c = l.cut; z = torch.load(f"{O}/写し.pt", weights_only=False); tape = z["tape"][: int(SEC * SR.st)]; del z; late = torch.load(f"{O}/後.pt", weights_only=True)["net"]; pair = ET.Pair(s.c["npz"], l.typ, s.el.offset, s.dev); MS.SKIP = 4
    place = np.full(len(l.typ), 3); [place.__setitem__(g.cpu().numpy(), j) for j, g in enumerate(l.gp)]; grp = torch.as_tensor(l.typ + 18 * place, device=s.dev); nets = [("育つ前", l.young), (f"{l.sec / 60:.0f}分", l.old), (f"{l.sec / 60 + 20:.0f}分", late)]
    for nm, st in nets:
        R = [(s.restore(st), run(l, pair, tape, f"{nm}の網 {i + 1}／2", grp))[1] for i in (0, 1)]; A = R[0][0] + R[1][0]; E = R[0][1] + R[1][1]; P(f"■ {nm}の網"); cnt = np.bincount(grp.cpu().numpy(), minlength=len(A))
        for j, g in enumerate(l.NM):
            k = slice(c[j], c[j + 1]); sb, sh = (MS.strength([r[q][:, k] for r in R]) for q in (2, 3)); a = A[18 * j: 18 * j + 18]; P(f"  {g}の表現の体（{c[j + 1] - c[j]:,}体）：{line(a.sum(0))} ｜ 場面への応えの強さ（くじ抜き） 焼いた {sb:.2f}・手本 {sh:.2f}")
            for t in np.argsort(-cnt[18 * j: 18 * j + 18])[:5]:
                if cnt[18 * j + t] > 20 and a[t, 6]: P(f"      {name(t)}（{cnt[18 * j + t]:,}体）：{line(a[t])} ／ 入力の跡 興奮 {E[18 * j + t, 0] / a[t, 6]:.2f}・細 {E[18 * j + t, 1] / a[t, 6]:.2f}・樹 {E[18 * j + t, 2] / a[t, 6]:.2f}")
        a = A[54:]; P("  ほかの体："); [P(f"      {name(t)}（{cnt[54 + t]:,}体）：{line(a[t])} ／ 入力の跡 興奮 {E[54 + t, 0] / a[t, 6]:.2f}・細 {E[54 + t, 1] / a[t, 6]:.2f}・樹 {E[54 + t, 2] / a[t, 6]:.2f}") for t in range(18) if cnt[54 + t] > 20 and a[t, 6]]
    P(f"おわり {(time.time() - t0) / 60:.0f}分。書き先 {O}/素子.txt")


if __name__ == "__main__":
    try: main()
    except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
