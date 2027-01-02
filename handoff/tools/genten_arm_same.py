"""genten_arm_same — 奥の形が書き換わる元を 1つずつ変えて確かめる（01-02。組み表_部屋_案 §23）。genten_same_room の後（同じ乱数の 似かた.npz・写し.pt が要る）
  python3 genten_arm_same.py [乱数 1] [付け替え,散らし]     もとの網は読むだけ。書き先は genten_same_room と同じ所の 変えた形_….npz・結果.txt
  付け替え：もとの網から 線の付け替えだけ止めて 20分（重さは学ぶ）⇒ 前との似かた。いまの形は 奥 .38
  散らし：表現の体の撃ちの目標を 体ごとに散らす（平均 3.3Hz のまま・対数正規 σ＝1。人の皮質 939体の帯に合わせた）。切り替えで形が変わるので 10分 慣らしてから、その後 20分の前と後を比べる
  黙った線：付け替えた興奮の線を 平均の半分でなく 太さ 0 から始める（付け替えは止めない。組み表_部屋_案 §31）
  どれも 同じ1分を 2回ずつ流す。MINS＝20・SETTLE＝10 で 分を変えられる"""
import os, sys
os.environ["SPREAD"] = "0"      # もとの網は いつも そろえて育てた方。端末に SPREAD=1 が残っていると 別の網を読んで止まった（01-02 21:44）
A = sys.argv[1:] + [None] * 2; SD_, ARM = int(A[0] or 1), (A[1] or "付け替え,散らし").split(","); sys.argv = ["x", "20", str(SD_)]
import time, numpy as np, torch, genten_same_room as SR, genten_measure as MS
from genten_keep_like import like
from genten_net_try import spread
P, O, MINS, SET, STEPM = SR.P, SR.O, float(os.environ.get("MINS", 20)), float(os.environ.get("SETTLE", 10)), float(os.environ.get("STEPM", 5))


def kept(Y, a, b):
    """a・b は 同じ網を流した物の組 ⇒ 残った割合［5〜95%］・a どうし・b どうし"""
    AA, BB = (like(*q) if len(q) > 1 else None for q in (a, b)); AB = np.mean([like(p, q) for p in a for q in b], 0); AA = BB if AA is None else AA; BB = AA if BB is None else BB; n = len(AB); I = np.random.default_rng(0).integers(0, n, (2000, n)); z = AB[I].mean(1) / np.sqrt(np.maximum(AA[I].mean(1) * BB[I].mean(1), 1e-9)); return f"{AB.mean() / np.sqrt(max(AA.mean() * BB.mean(), 1e-9)):.2f}［{np.percentile(z, 5):.2f}〜{np.percentile(z, 95):.2f}］（前どうし {AA.mean():.2f}・後どうし {BB.mean():.2f}）"


def go(l, minutes, nm, f, st0=None):
    """5分ごとに網を残しながら暮らす。前の続きがあれば そこから（部屋は 始めからになる）"""
    s = l.s; done = 0.
    if os.path.exists(f): d = torch.load(f, weights_only=True); s.restore(d["net"]); done = d["min"]; P(f"  「{nm}」は 前に {done:g}分 済んでいる。続きから"); del d
    while done < minutes - 1e-6: m = min(STEPM, minutes - done); l.live(m, nm=f"{nm}（{done:g}〜{done + m:g}分）"); done += m; torch.save(dict(net=s.state(), min=done), f + "_"); os.replace(f + "_", f)
    return s.state()


def ruler(X, c, NM):
    """新しい物差し（genten_measure）：応えの強さ・形・関係。前 → 後"""
    for j, g in enumerate(NM):
        a, b = ([x[:, c[j]:c[j + 1]] for x in q] for q in (X[:2], X[2:])); f, r = MS.form(a, b), MS.relation(MS.table(a), MS.table(b)); P(f"  物差し {g}：強さ {MS.strength(a):.2f} → {MS.strength(b):.2f}・形 {f[0]:+.2f}±{f[1]:.2f}・関係 {r[0]:+.2f}±{r[1]:.2f}（表のそろい {r[2]:.2f}・{r[3]:.2f}）")


def rates(x): r = x.mean(0) / .768; return f"平均 {r.mean():.2f}・まん中 {np.median(r):.2f}Hz・1Hz未満 {(r < 1).mean():.0%}・5Hz以上 {(r >= 5).mean():.0%}"


def main():
    t0 = time.time(); [os.path.exists(f"{O}/{q}") or sys.exit(f"⚠️ {O}/{q} が無いので 始められません（網はまだ触っていません）") for q in ("写し.pt", "似かた.npz")]; P(f"== {time.strftime('%m-%d %H:%M')} 1つずつ変えて比べる（{'・'.join(ARM)}）・乱数 {SD_}"); l = SR.Lab(); s = l.s; c = l.cut; z = torch.load(f"{O}/写し.pt", weights_only=False); assert z["sec"] == l.sec, "もとの網が 流し直しの時と 違う長さ"; tape = z["tape"]; del z["half"]; f = np.load(f"{O}/似かた.npz"); B0 = {str(k): x for k, x in zip(f["names"], f["X"])}; pre = [B0["前"], B0["前（もう一度）"]]
    def show(nm, a, b): P(f"  {nm}：" + " ｜ ".join(f"{g} {kept(None, [x[:, c[j]:c[j + 1]] for x in a], [x[:, c[j]:c[j + 1]] for x in b])}" for j, g in enumerate(l.NM)))
    P("■ いまの形（前に測った物）"); show("20分", pre, [B0["後"], B0["後（もう一度）"]]); show("そのうち 初めの10分", pre, [B0["半ば"]]); show("あとの10分", [B0["半ば"]], [B0["後"], B0["後（もう一度）"]])
    two = lambda nm, st_: [(s.restore(st_), l.replay(tape, f"{nm} {i + 1}回目"))[1] for i in (0, 1)]
    for a in ARM:
        t1 = time.time(); s.restore(l.old); l.world(); tg = s.tg.clone(); s.still()
        if a == "付け替え": P(f"■ 付け替えだけ止める（{MINS:g}分）"); s.still(noswap=l.names); F = [f"{O}/途中_付け替え.pt"]; e = go(l, MINS, "付け替えを止めて暮らす", F[0]); X = [*pre, *two("止めた網へ流す", e)]
        elif a == "黙った線": P(f"■ 付け替えた線を 太さ 0 から始める（{MINS:g}分）：" + "・".join(s.silent())); F = [f"{O}/途中_黙った線.pt"]; e = go(l, MINS, "黙った線で暮らす", F[0]); X = [*pre, *two("黙った線の網へ流す", e)]
        else:
            P(f"■ 撃ちの目標を 体ごとに散らす（慣らし {SET:g}分 → {MINS:g}分）"); r = torch.nonzero(s.is_rep)[:, 0]; q = spread(len(r), float(s.tg[r].mean()), SD_); s.tg[r] = torch.as_tensor(q, device=s.dev); P(f"  目標：平均 {q.mean():.2f}・まん中 {np.median(q):.2f}Hz・1Hz未満 {(q < 1).mean():.0%}・1〜5 {((q >= 1) & (q < 5)).mean():.0%}・5〜10 {((q >= 5) & (q < 10)).mean():.0%}・10以上 {(q >= 10).mean():.0%}（人 29・54・14・3%）"); F = [f"{O}/途中_慣らし.pt", f"{O}/途中_散らし.pt"]; e0 = go(l, SET, "慣らし", F[0]); e = go(l, MINS, "散らして暮らす", F[1]); X = [*two("慣らした網へ流す", e0), *two("後の網へ流す", e)]
        show(f"{MINS:g}分", X[:2], X[2:]); ruler(X, c, l.NM); P("  撃ち：" + " ｜ ".join(f"{g} 前 {rates(X[0][:, c[j]:c[j + 1]])} → 後 {rates(X[2][:, c[j]:c[j + 1]])}" for j, g in enumerate(l.NM))); np.savez_compressed(f"{O}/変えた形_{a}.npz", X=np.stack(X), cut=c[1:]); [os.remove(x) for x in F if os.path.exists(x)]; s.still(); s.silent(False); s.tg.copy_(tg); P(f"  （ここまでで {(time.time() - t1) / 60:.0f}分）")
    P(f"おわり {(time.time() - t0) / 60:.0f}分。書き先 {O}")


if __name__ == "__main__":
    try: main()
    except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
