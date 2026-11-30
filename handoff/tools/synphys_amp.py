"""人の皮質の 1組の PSP の大きさを、Allen の synphys の sqlite（synphys_r2.1_small.sqlite、11-18 の synphys_ei.py と同じもの）から、記録液の Ca ごとに出す
（arkhe で。CPU だけ・数秒。ダウンロードはしない）
  python3 synphys_amp.py [sqlite の場所]       （書かなければ ~ の下を探す）
何のため（36_仕組みの棚卸し の終わり、11-30【み】10:12「もっと前に当たってないかな？」「まぁなければ調べてみてよ」）
  網の1組の重さ 1 ＝ 1.12mV は Hunt 2023 の 錐体 → 錐体の中央（平均 1.36）。Hunt の記録液は Ca 2mM・34°C
  人の脳脊髄液の Ca は 総 1.2mM（Forsberg 2019【ヒト】）。Allen の人の記録はほぼ 1.3mM・32°C（前の作り 08-29）
  ⇒ 人の Ca に近い液での 錐体 → 錐体 の大きさ（平均・中央）を出し、Hunt の値と並べる
出すもの（人だけ）
  ① synapse 表の列（名前が違えば、ここを Claude に渡す）
  ② 送り手 × 受け手（ex/in）× 記録液ごと：組の数・PSP の平均・中央・四分位・90%・最大（mV、絶対値）
  ③ ex → ex だけ、層が分かれば層ごと
"""
import sys, os, sqlite3, glob
import numpy as np

p = sys.argv[1] if len(sys.argv) > 1 else None
if p is None:
    c = [f for f in glob.glob(os.path.expanduser("~/**/synphys*.sqlite"), recursive=True)]
    if not c:
        sys.exit("synphys の sqlite が ~ の下に見つからない（ダウンロードはしない。場所を引数で渡す）")
    p = sorted(c, key=os.path.getsize)[0]
print(f"読む：{os.path.basename(p)}（{os.path.getsize(p) / 1e9:.2f}GB）")
db = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
cur = db.cursor()
tabs = [r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
cols = {t: [r[1] for r in cur.execute(f"pragma table_info('{t}')")] for t in tabs}
print("\n① 列")
for t in ("synapse", "experiment"):
    print(f"  {t}: {', '.join(cols.get(t, ['（表が無い）']))}")
if "synapse" not in cols or "psp_amplitude" not in cols["synapse"]:
    sys.exit("synapse.psp_amplitude が無い（上の一覧を Claude に渡す）")
cls = "cell_class" if "cell_class" in cols["cell"] else "cell_class_nonsynaptic"
SP = "su.species" if "subject" in cols and "species" in cols.get("subject", []) else "sl.species"
lay_t = next((t for t in ("cortical_location", "cortical_cell_location") if t in cols and "cortical_layer" in cols[t]), None)
temp = "ex.target_temperature" if "target_temperature" in cols["experiment"] else "NULL"
q = f"""select pre.{cls}, post.{cls}, ex.acsf, {temp}, sy.psp_amplitude,
         {'lpre.cortical_layer, lpost.cortical_layer' if lay_t else 'NULL, NULL'}
  from synapse sy join pair pr on sy.pair_id = pr.id
  join cell pre on pr.pre_cell_id = pre.id join cell post on pr.post_cell_id = post.id
  join experiment ex on pr.experiment_id = ex.id join slice sl on ex.slice_id = sl.id {'join subject su on sl.subject_id = su.id' if SP.startswith('su.') else ''}
  {f'left join {lay_t} lpre on lpre.cell_id = pre.id left join {lay_t} lpost on lpost.cell_id = post.id' if lay_t else ''}
  where (lower({SP}) like '%human%' or lower({SP}) like '%homo%') and sy.psp_amplitude is not null and pr.pre_cell_id != pr.post_cell_id"""
rows = cur.execute(q).fetchall()
print(f"\n人の組（PSP あり）：{len(rows):,}")
print("  記録液：", sorted({str(r[2]) for r in rows}))
print("  温度：", sorted({str(r[3]) for r in rows}))


def line(v):
    v = np.abs(np.array(v, dtype=float)) * 1000.0
    q1, md, q3, p90 = np.percentile(v, [25, 50, 75, 90])
    return f"{len(v):4d}組  平均 {v.mean():.3f}  中央 {md:.3f}（{q1:.3f}〜{q3:.3f}）  90% {p90:.2f}  最大 {v.max():.2f}"


print("\n② 送り → 受け × 記録液（mV）")
for a_ in ("ex", "in"):
    for b_ in ("ex", "in"):
        for acsf in sorted({str(r[2]) for r in rows}):
            v = [r[4] for r in rows if r[0] == a_ and r[1] == b_ and str(r[2]) == acsf]
            if v:
                print(f"  {a_} → {b_}  {acsf:22s} {line(v)}")
print("\n③ ex → ex を層ごと（送り手の層 → 受け手の層、5組以上）")
if lay_t:
    for acsf in sorted({str(r[2]) for r in rows}):
        keys = sorted({(str(r[5]), str(r[6])) for r in rows if r[0] == "ex" and r[1] == "ex" and str(r[2]) == acsf})
        for k in keys:
            v = [r[4] for r in rows if r[0] == "ex" and r[1] == "ex" and str(r[2]) == acsf and (str(r[5]), str(r[6])) == k]
            if len(v) >= 5:
                print(f"  {acsf:22s} 層 {k[0]} → {k[1]}  {line(v)}")
else:
    print("  層の表が無い")
print("\n比べる値：Hunt 2023【ヒト】L2/3 錐体 → 錐体 平均 1.36・中央 1.12（0.54〜1.72）mV・32組・Ca 2mM・34°C ／ 網の重さ 1 ＝ 1.12mV（平均として）・中央 0.46mV")
