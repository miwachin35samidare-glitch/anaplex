#!/usr/bin/env python3
"""ゴルジの素子（bench_cb --elem3 の型3）の 膜のゆらぎと遅い過分極の大きさを 細胞の性質の測りから出す【計算】（12-08）

測り（ラット・ゴルジ）：
  自分で撃つ：35〜37℃ で 9.3 ± 1.3Hz・CV 9.7%（細胞の外から、24体）・シナプスを止めても CV は変わらない（11.9 → 10.9%、室温 20体）
              （Forti 2006 J Physiol、doi 10.1113/jphysiol.2006.110858、P16〜21）
  苔状線維 4本をそろえて 自分で撃っている途中の でたらめな時刻に入れると 50% 撃つ・1本の EPSP 8.5 ± 2.2mV（35℃、P25、
              Kanichay & Silver 2008、doi 10.1523/JNEUROSCI.5469-07.2008）

素子（bench_cb と同じ式）：v は谷（−80mV）からの mV・閾値 25・戻り先 0・不応 3周・膜 12.2ms・周 1.067ms
  遅い過分極 a：撃つたびに A（漏れの倍）を足し、戻り τa で減る。逆転は谷（v ＝ 0）
  膜のゆらぎ：膜の式の解に 定常の SD σ（mV）の白い雑音を足す（Ornstein-Uhlenbeck の厳密な1周）
出すもの：σ（CV 9.7% になる）・A（4本で 50% になる）・入力なしで 9.3Hz にする定常の電位 I0
  τa は測りが無い ⇒ 引数で振る（既定 75ms ＝ 52/ln2【粗い】）

使い方：python3 calib_golgi_e3.py [τa ms ...]   （CPU で τa 1つ 約5〜10分）
"""
import math, sys
import torch

DT = 10.67; R = 10; DTC = DT / R
P = dict(tm=12.2, th=25.0, reset=0.0, r=3, erev=80.0)
MF = [(0.6, 0.79), (4.4, 0.21)]
HZ, CV = 9.3, 0.097
M = 4000
g = torch.Generator().manual_seed(0)


def peak_mv(comps):
    G = [1e-4 * fr for _, fr in comps]; v = pk = 0.0
    for _ in range(int(200 / DTC)):
        ge = sum(Gk * ts / DTC * (1 - math.exp(-DTC / ts)) for Gk, (ts, _) in zip(G, comps))
        gt = 1 + ge; vi = P["erev"] * ge / gt; v = vi + (v - vi) * math.exp(-DTC * gt / P["tm"]); pk = max(pk, v)
        G = [Gk * math.exp(-DTC / ts) for Gk, (ts, _) in zip(G, comps)]
    return pk / 1e-4


G1 = 8.5 / peak_mv(MF)


def run(i0, A, tau, sig, ms=3000.0, inject=None, n=M):
    """n 体を並べて回す。inject ＝ (周の番号の列, 苔状線維の本数)。返す：撃った周の列（体ごと）または 注入のあと 5ms のうちに撃ったか"""
    D = math.exp(-DTC / tau) if tau > 0 else 0.0
    v = torch.zeros(n); a = torch.zeros(n); age = torch.full((n,), 99, dtype=torch.long)
    G = [torch.zeros(n) for _ in MF]
    nst = int(ms / DTC); spikes = []; hit = torch.zeros(n, dtype=torch.bool)
    win = int(round(5.0 / DTC))
    for k in range(nst):
        if inject is not None:
            at, nmf = inject
            on = (at == k).float()
            G = [Gk + on * nmf * G1 * fr for Gk, (_, fr) in zip(G, MF)]
        ge = sum(Gk * ts / DTC * (1 - math.exp(-DTC / ts)) for Gk, (ts, _) in zip(G, MF))
        gt = 1.0 + ge + a
        vi = (P["erev"] * ge + i0) / gt
        e = torch.exp(-DTC * gt / P["tm"])
        v = vi + (v - vi) * e + sig * torch.sqrt(1 - e * e) * torch.randn(n, generator=g)
        a = a * D
        G = [Gk * math.exp(-DTC / ts) for Gk, (ts, _) in zip(G, MF)]
        age += 1
        f = (v > P["th"]) & (age >= P["r"])
        v = torch.where(f, torch.full_like(v, P["reset"]), v); a = a + A * f.float()
        age = torch.where(f, torch.zeros_like(age), age)
        if inject is not None:
            hit |= f & (k >= inject[0]) & (k < inject[0] + win)
        else:
            spikes.append(f)
    return hit if inject is not None else torch.stack(spikes)


def rate_cv(i0, A, tau, sig, n=120, ms=3000.0):
    S = run(i0, A, tau, sig, ms=ms, n=n)
    S = S[int(500 / DTC):]
    hz = float(S.float().sum(0).mean()) * 1000.0 / (S.shape[0] * DTC)
    cvs = []
    for j in range(S.shape[1]):
        t = torch.nonzero(S[:, j]).squeeze(1).float()
        if len(t) > 5:
            d = t[1:] - t[:-1]; cvs.append(float(d.std() / d.mean()))
    return hz, (sum(cvs) / len(cvs) if cvs else float("nan"))


def i0_for(A, tau, sig):
    lo, hi = 0.0, 400.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        hz, _ = rate_cv(mid, A, tau, sig)
        lo, hi = (mid, hi) if hz < HZ else (lo, mid)
    return 0.5 * (lo + hi)


def p_volley(i0, A, tau, sig, nmf=4):
    warm = int(1000 / DTC); at = warm + torch.randint(0, int(300 / DTC), (M,), generator=g)
    hit = run(i0, A, tau, sig, ms=(warm * DTC + 320.0), inject=(at, nmf))
    return float(hit.float().mean())


def recover(i0, A, tau, sig, nmf=4):
    """撃ってから Δ ms に 4本を入れたとき 5ms のうちに撃つ割合（Kanichay & Silver の対の刺激の形）。
    同じ回の中で：1,000ms のあと 体ごとに最初に撃った周を覚え、その Δ 後に入れる"""
    out = []
    D = math.exp(-DTC / tau)
    win = int(round(5.0 / DTC)); warm = int(1000 / DTC)
    for dms in (5, 10, 20, 30, 40, 50, 60, 80, 100):
        dc = int(round(dms / DTC)); n = M
        v = torch.zeros(n); a = torch.zeros(n); age = torch.full((n,), 99, dtype=torch.long)
        G = [torch.zeros(n) for _ in MF]
        k0 = torch.full((n,), -1, dtype=torch.long); hit = torch.zeros(n, dtype=torch.bool)
        for k in range(warm + int(300 / DTC)):
            on = ((k0 >= 0) & (k == k0 + dc)).float()
            G = [Gk + on * nmf * G1 * fr for Gk, (_, fr) in zip(G, MF)]
            ge = sum(Gk * ts / DTC * (1 - math.exp(-DTC / ts)) for Gk, (ts, _) in zip(G, MF))
            gt = 1.0 + ge + a; vi = (P["erev"] * ge + i0) / gt; e = torch.exp(-DTC * gt / P["tm"])
            v = vi + (v - vi) * e + sig * torch.sqrt(1 - e * e) * torch.randn(n, generator=g)
            a = a * D; G = [Gk * math.exp(-DTC / ts) for Gk, (ts, _) in zip(G, MF)]
            age += 1
            f = (v > P["th"]) & (age >= P["r"])
            v = torch.where(f, torch.full_like(v, P["reset"]), v); a = a + A * f.float(); age = torch.where(f, torch.zeros_like(age), age)
            hit |= f & (k0 >= 0) & (k >= k0 + dc) & (k < k0 + dc + win)
            k0 = torch.where((k0 < 0) & f & (k >= warm), torch.full_like(k0, k), k0)
        out.append((dms, float(hit[k0 >= 0].float().mean())))
    return out


def solve(tau):
    sig, A = 2.0, 5.0
    for it in range(3):
        lo, hi = 0.0, 12.0                                  # σ：CV 9.7%
        for _ in range(10):
            mid = 0.5 * (lo + hi); i0 = i0_for(A, tau, mid); _, cv = rate_cv(i0, A, tau, mid)
            lo, hi = (mid, hi) if cv < CV else (lo, mid)
        sig = 0.5 * (lo + hi)
        lo, hi = 0.0, 60.0                                  # A：4本で 50%
        for _ in range(10):
            mid = 0.5 * (lo + hi); i0 = i0_for(mid, tau, sig); p = p_volley(i0, mid, tau, sig)
            lo, hi = (mid, hi) if p > 0.5 else (lo, mid)
        A = 0.5 * (lo + hi)
        i0 = i0_for(A, tau, sig); hz, cv = rate_cv(i0, A, tau, sig, n=400, ms=4000.0); p = p_volley(i0, A, tau, sig)
        print(f"  τa {tau:g}ms 回 {it + 1}：σ {sig:.2f}mV・A {A:.3f}・I0 {i0:.2f} ⇒ {hz:.2f}Hz・CV {cv:.3f}・4本で {p:.1%}", flush=True)
    return sig, A, i0


if __name__ == "__main__":
    if sys.argv[1:2] == ["recover"]:                      # 確かめだけ：recover τa σ A I0
        tau, sig, A, i0 = (float(x) for x in sys.argv[2:6])
        rc = recover(i0, A, tau, sig)
        print(f"τa {tau:g}ms・σ {sig}・A {A}・I0 {i0}：撃ってからの 4本で撃つ割合 " + "・".join(f"{d}ms {p:.0%}" for d, p in rc), flush=True)
        sys.exit()
    taus = [float(x) for x in sys.argv[1:]] or [75.0]
    print(f"1本の苔状線維の山 8.5mV ⇒ 換算 {G1:.4f}（漏れの倍）")
    p0 = None
    for tau in taus:
        sig, A, i0 = solve(tau)
        rc = recover(i0, A, tau, sig)
        half = next((d for d, p in rc if p >= 0.5 * max(p for _, p in rc)), None)
        print(f"τa {tau:g}ms ⇒ σ {sig:.2f}mV・A {A:.3f}・I0 {i0:.2f}。撃ってからの 4本で撃つ割合：" + "・".join(f"{d}ms {p:.0%}" for d, p in rc)
              + f" ⇒ 一番高い所の半分に届く {half}ms（【ラット】撃つ見込みが半分に戻る 52 ± 29ms・20〜120、Kanichay & Silver。⚠️ 割合の物差しが違う）", flush=True)
