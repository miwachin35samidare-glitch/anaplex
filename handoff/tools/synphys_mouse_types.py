"""【マウス】Allen synphys の sqlite（synphys_r2.1_small.sqlite、11-18 synphys_ei.py・11-30 synphys_amp.py と同じもの）から、
抑制の型ごとの つなぎの見込み と 1本の大きさ・形 を出す（arkhe で。CPU だけ・数秒。ダウンロードはしない・GPU は使わない）
  python3 synphys_mouse_types.py [sqlite の場所]       （書かなければ ~ の下を探す）
何のため（組み表_網の型3 §6-3、10 §5【み】12-13 01:23「まぁいいよ」）
  人・霊長類に無かった3つだけ：SST → 錐体の1本・VIP → SST・SST／VIP のつなぎの見込み。値には【マウス】の印
  Campagnola 2022 のマウスは成体の V1（人の synphys の行と同じ研究・同じ測り方）
出すもの（マウスだけ）
  ① 表の列と cre_type の数
  ② 送り手の型 × 受け手の型：繋がった組/試した組（生の割合。横の距離 100µm 未満・全部）。全層 と L2/3
  ③ 繋がった組の PSP：大きさ（mV、絶対値）・上がり・減り・遅れ（列があれば）・記録液ごと
  ④ 短期の変化（dynamics の表があれば、50Hz の 2発目 ÷ 1発目 など）
型の分け方：抑制は cre_type（pvalb・sst・vip・ndnf ほか）、興奮は cell_class == 'ex' をまとめて「ex」
⚠️ 割合は 繋がった組/試した組 の生の値（切片で切れた分・見落としの補正なし。Campagnola の補正値ではない）
"""
import sys, os, sqlite3, glob
from collections import defaultdict
import numpy as np

p = sys.argv[1] if len(sys.argv) > 1 else None
if p is None:
    c = glob.glob(os.path.expanduser("~/**/synphys*.sqlite"), recursive=True)
    if not c:
        sys.exit("synphys の sqlite が ~ の下に見つからない（ダウンロードはしない。場所を引数で渡す）")
    p = sorted(c, key=os.path.getsize)[0]
print(f"読む：{os.path.basename(p)}（{os.path.getsize(p) / 1e9:.2f}GB）")
db = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
cur = db.cursor()
tabs = [r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
cols = {t: [r[1] for r in cur.execute(f"pragma table_info('{t}')")] for t in tabs}
print("\n① 列")
for t in ("pair", "cell", "synapse", "dynamics", "slice", "experiment"):
    print(f"  {t}: {', '.join(cols.get(t, ['（表が無い）']))}")

cls = "cell_class" if "cell_class" in cols["cell"] else "cell_class_nonsynaptic"
SP = "su.species" if "species" in cols.get("subject", []) else "sl.species"
SUBJ = "join subject su on sl.subject_id = su.id" if SP.startswith("su.") else ""
AGE = ("su.age" if "age" in cols.get("subject", []) else "sl.age" if "age" in cols.get("slice", []) else "NULL")
lay_t = next((t for t in ("cortical_location", "cortical_cell_location") if t in cols and "cortical_layer" in cols[t]), None)
LAY = "lpre.cortical_layer, lpost.cortical_layer" if lay_t else "NULL, NULL"
LAYJ = f"left join {lay_t} lpre on lpre.cell_id = pre.id left join {lay_t} lpost on lpost.cell_id = post.id" if lay_t else ""
pc = cols["pair"]
NEX = "pr.n_ex_test_spikes" if "n_ex_test_spikes" in pc else "0"
NIN = "pr.n_in_test_spikes" if "n_in_test_spikes" in pc else "0"
XT = "coalesce(pr.crosstalk_artifact, 0)" if "crosstalk_artifact" in pc else "0"
LD = "pr.lateral_distance" if "lateral_distance" in pc else ("pr.distance" if "distance" in pc else "NULL")
q = f"""select pr.id, pre.{cls}, pre.cre_type, post.{cls}, post.cre_type, pr.has_synapse, {NEX}, {NIN}, {XT}, {LD},
         ex.acsf, {AGE}, {LAY}
  from pair pr join cell pre on pr.pre_cell_id = pre.id join cell post on pr.post_cell_id = post.id
  join experiment ex on pr.experiment_id = ex.id join slice sl on ex.slice_id = sl.id {SUBJ} {LAYJ}
  where (lower({SP}) like '%mouse%' or lower({SP}) like '%mus%') and pr.pre_cell_id != pr.post_cell_id"""
rows = cur.execute(q).fetchall()
print(f"\nマウスの組：{len(rows):,}")
ages = [r[11] for r in rows if r[11] is not None]
if ages:
    try:
        a = np.array([float(x) for x in ages])
        print(f"  年齢（日）：中央 {np.median(a):.0f}（{np.percentile(a, 5):.0f}〜{np.percentile(a, 95):.0f}）")
    except (TypeError, ValueError):
        print("  年齢：", sorted({str(x) for x in ages})[:10])
print("  記録液：", sorted({str(r[10]) for r in rows}))


def grp(c, cre):
    if c == "ex":
        return "ex"
    if c == "in":
        return str(cre or "in?").lower()
    return None


cnt = defaultdict(int)
for r in rows:
    g = grp(r[1], r[2])
    if g:
        cnt[g] += 1
print("  送り手の型（組の数）：", dict(sorted(cnt.items(), key=lambda x: -x[1])))
TYPES = ["ex"] + [t for t in ("pvalb", "sst", "vip", "ndnf") if cnt.get(t)]


def l23(x):
    return str(x) in ("2/3", "2", "3", "L2/3", "L23")


def tested(r):
    if r[8]:
        return False
    return (r[6] or 0) + (r[7] or 0) > 0


print("\n② 送り → 受け：繋がった/試した（生の割合）")
for name, keep in (("全層", lambda r: True), ("L2/3 → L2/3", lambda r: l23(r[12]) and l23(r[13]))):
    print(f"  {name}            横 100µm 未満             全部")
    for a_ in TYPES:
        for b_ in TYPES:
            sel = [r for r in rows if keep(r) and grp(r[1], r[2]) == a_ and grp(r[3], r[4]) == b_ and tested(r)]
            if not sel:
                continue
            near = [r for r in sel if r[9] is not None and r[9] < 100e-6]
            cn, cs = sum(bool(r[5]) for r in near), sum(bool(r[5]) for r in sel)
            pn = f"{cn}/{len(near)} {100 * cn / len(near):5.1f}%" if near else "—"
            print(f"    {a_:6s} → {b_:6s}  {pn:>18s}   {cs}/{len(sel)} {100 * cs / len(sel):5.1f}%")

sc = cols.get("synapse", [])
want = [c for c in ("psp_amplitude", "psp_rise_time", "psp_decay_tau", "latency") if c in sc]
print("\n③ 繋がった組の PSP（中央（四分位）・平均・組の数。大きさ mV・時間 ms）")
if want and "pair_id" in sc:
    syn = {r[0]: r[1:] for r in cur.execute(f"select pair_id, {', '.join(want)} from synapse")}
    for name, keep in (("全層", lambda r: True), ("L2/3 → L2/3", lambda r: l23(r[12]) and l23(r[13]))):
        print(f"  {name}")
        for a_ in TYPES:
            for b_ in TYPES:
                for acsf in sorted({str(r[10]) for r in rows}):
                    sel = [syn[r[0]] for r in rows if keep(r) and r[5] and r[0] in syn and grp(r[1], r[2]) == a_
                           and grp(r[3], r[4]) == b_ and str(r[10]) == acsf]
                    if len(sel) < 3:
                        continue
                    out = []
                    for i, c in enumerate(want):
                        v = np.array([s[i] for s in sel if s[i] is not None], dtype=float)
                        if len(v) == 0:
                            continue
                        v = np.abs(v) * 1000.0
                        q1, md, q3 = np.percentile(v, [25, 50, 75])
                        out.append(f"{c.replace('psp_', '')} {md:.3g}（{q1:.3g}〜{q3:.3g}）平均 {v.mean():.3g}")
                    print(f"    {a_:6s} → {b_:6s} {acsf:22s} {len(sel):3d}組  " + " ／ ".join(out))
else:
    print("  synapse に psp_amplitude ほかが無い（① を Claude に渡す）")

dc = cols.get("dynamics", [])
dwant = [c for c in dc if ("50hz" in c.lower() or "paired_pulse" in c.lower()) and "ratio" in c.lower() or c.lower().startswith("stp_induction")]
print("\n④ 短期の変化（dynamics）")
if dwant and "pair_id" in dc:
    dyn = {r[0]: r[1:] for r in cur.execute(f"select pair_id, {', '.join(dwant)} from dynamics")}
    for a_ in TYPES:
        for b_ in TYPES:
            sel = [dyn[r[0]] for r in rows if r[5] and r[0] in dyn and grp(r[1], r[2]) == a_ and grp(r[3], r[4]) == b_]
            if len(sel) < 3:
                continue
            out = []
            for i, c in enumerate(dwant):
                v = np.array([s[i] for s in sel if s[i] is not None], dtype=float)
                if len(v):
                    out.append(f"{c} 中央 {np.median(v):.3g}（{len(v)}）")
            if out:
                print(f"    {a_:6s} → {b_:6s} " + " ／ ".join(out))
else:
    print("  dynamics の表・列が無い")
print("\n比べる値：人 in → ex 15組 中央 0.227mV（1.3mM・型の印なし、data/arkhe_synphys_amp_1130.txt）・マカク 速い細胞 → 錐体 0.40（González-Burgos 2005）")
