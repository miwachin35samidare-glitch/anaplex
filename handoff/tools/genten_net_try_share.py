"""genten_net_try_share — 奥で 音が弱い元を分ける（みわ 12-30「間の調整は一枚が掘れたらいけるかな？」⇒ 2時間でも上がらなかった、の続き）。写しだけ
  使い方：FORM=r0,tg,lf,s1 ENTI=0 NOGPU=1 NEARP=3 TOI=1 python3 genten_net_try_share.py そのまま|揃える 乱数 秒
    揃える：学ばせる前に、中と奥の体へ入る「下から」「遠く」の線の太さの合計を 耳の側と目の側で同じにする（本数は そのまま）
  出す数：中・奥へ入る線の太さの合計のうち 耳の側から来る割合（始め・途中・終わり）／ 当て（genten_net_try_life と同じ測り）／ 終わりの網で 測る時だけ 太さを揃えた時の当て
"""
import sys, os
MODE = sys.argv[1]; sys.argv = [sys.argv[0], "pair", sys.argv[2], sys.argv[3]]; H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "genten_net_try_life.py")).read(); exec(compile(src[:src.index('print(f"== 暮らし')], os.path.join(H, "genten_net_try_life.py"), "exec"))
SV = None; ns = N.ns; sn = np.repeat(np.arange(len(N.deg)), N.deg.numpy()); B1 = [N.names.index(b) for b in N.names if b == "表現 → 表現（遠く）" or b.startswith("誤差（下）")]; assert len(B1) == 2, N.names
low = N.depth[:ns] <= 11.5; sd_ = N.side[:ns]; isr = N.cls[:ns] == G.REP; ZR = dict(中=isr & (sd_ == 0) & low & (N.depth[:ns] > 6), 奥=isr & ~low)


def parts():
    rc = N.recv.numpy() >> 2; k = np.isin(N.bun.numpy(), B1) & (rc < ns) & (sn < ns); f = np.where(k, sn, 0); return rc, k & low[f] & (sd_[f] == 0), k & low[f] & (sd_[f] == 1)


def share():
    rc, a, b = parts(); w = N.w.numpy(); out = []
    for nm, z in ZR.items(): q = z[np.where(rc < ns, rc, 0)] & (rc < ns); x, y = w[a & q].sum(), w[b & q].sum(); out.append(f"{nm} 太さ {x / (x + y):.0%}（本数 {(a & q).sum() / ((a & q).sum() + (b & q).sum()):.0%}）")
    return "耳の側の割合：" + "・".join(out)


def even():
    rc, a, b = parts(); w = N.w.numpy(); q = np.r_[ZR["中"] | (isr & (N.depth[:ns] > 6)), np.zeros(N.N + 1 - ns, bool)][rc]; a, b = a & q, b & q; A, B = (np.bincount(rc[m], w[m], minlength=N.N) for m in (a, b)); t = (A + B) / 2; ok = (A > 0) & (B > 0); fa, fb = (np.where(ok, t / np.maximum(v, 1e-12), 1) for v in (A, B)); w[a] *= fa[rc[a]]; w[b] *= fb[rc[b]]


print(f"== {MODE}・乱数 {sd}・形 {it}", flush=True); g = np.random.default_rng(sd + 7)
if MODE == "揃える": even()
print("    始め", share(), flush=True); test(0); last = 0
for t in [120, T]:
    run(t - last, g, None); last = t; print(f"    {t:.0f}秒", share(), flush=True)
test(T); w0 = N.w.clone(); even(); print("    測る時だけ揃える", share()); test(T + 1); N.w.copy_(w0)
print(f"  （{time.time() - t0:.0f}秒で計算）")
