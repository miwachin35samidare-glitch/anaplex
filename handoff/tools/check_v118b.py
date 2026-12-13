"""版118b の確かめ（抑制の体の型。ANAPLEX_CX3T=0 と 1 で比べる）
  もとは版118 の確かめ（容器・CPU・小さい網）。木の中で回す
  python3 check_v118.py 歩数
  ① ANAPLEX_CX3=0 と 1 で 同じ種から組み、1歩目の 皮質の外の行（表現・誤差・抑制の体）の撃ったかが同じか（皮質の外の式を変えていないか）
  ② 皮質の行が型3 の膜で撃つか・不応 2周を守るか・膜が逆転 74mV を越えないか
  ③ 1歩の時間（CPU）
"""
import os, sys, time, subprocess, json
n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
if os.environ.get("_CHK118B_CHILD"):
    import numpy as np, torch
    import babble as B, brainstem as BS, torch_area as T, torch_brain as TB
    from torch_brain import Brain, NAMES
    B.DEV = "cpu"
    torch.manual_seed(0)
    b = Brain(T.Prior.load("prior_v1.npz", dev="cpu"), n_partner=200, hippo_scale=20.0, n_ear=B.N_EAR, dev="cpu")
    b.bs.set_state(BS.WAKE)
    life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
    g = b.g
    cx_area = torch.tensor([TB.PRIOR_TYPE.get(nm) == "皮質" for nm in NAMES])
    out = dict(first=None, rates={}, gaps_bad=0, vmax=0.0, ms=[])
    tot = {k: 0.0 for k in ("cx_rep", "cx_err", "cx_inh", "nc_rep", "nc_inh")}
    # 周ごとの撃ちを見るため _cx3_pass の出口を覗く
    seen = {"rep": [], "inh": []}
    if getattr(g, "cx3", None) is not None:
        orig = g._cx3_run
        def wrap(k, ae, ai, thg):
            f = orig(k, ae, ai, thg)
            if k in seen:
                seen[k].append(f.clone())
            out["vmax"] = max(out["vmax"], float(g.cx3[k + "_v"].max()))
            return f
        g._cx3_run = wrap
    for t in range(n_steps):
        t0 = time.time()
        life.step(learn=True)
        out["ms"].append((time.time() - t0) * 1000)
        rep, err, inh = g._any
        ar_rep, ar_inh = g.area_of[g.rep_i], g.area_of[g.inh_i]
        if t == 0:
            out["first"] = dict(nc_rep=rep[~cx_area[ar_rep]].tolist(), nc_inh=inh[~cx_area[ar_inh]].tolist(),
                                nc_err=err[~cx_area[g.area_of[g.err_i]]].tolist())
        tot["cx_rep"] += float(rep[cx_area[ar_rep]].mean()); tot["nc_rep"] += float(rep[~cx_area[ar_rep]].mean())
        tot["cx_err"] += float(err[cx_area[g.area_of[g.err_i]]].mean())
        tot["cx_inh"] += float(inh[cx_area[ar_inh]].mean()); tot["nc_inh"] += float(inh[~cx_area[ar_inh]].mean())
    out["rates"] = {k: v / n_steps * 1000 / 10.67 for k, v in tot.items()}
    # 不応：同じ体が 2周未満の間で2発撃っていないか（周の並びで）
    for k in seen:
        if seen[k]:
            S = torch.stack(seen[k])                      # [周, 体]
            last = torch.full((S.shape[1],), -99)
            for c in range(S.shape[0]):
                f = S[c] > 0
                out["gaps_bad"] += int((f & ((c - last) < 2)).sum())
                last = torch.where(f, torch.full_like(last, c), last)
            out[k + "_pass_spikes"] = int(S.sum())
    if getattr(g, "_cx3_dend", None):
        C = g.cx3
        tc = C["inh_type"]
        out["type_frac"] = [round(float((tc == k).float().mean()), 3) for k in range(4)]
        out["types_ok"] = all(abs(a - b) < 0.03 for a, b in zip(out["type_frac"], (0.26, 0.30, 0.31, 0.13)))
        # 錐体の行の抑制の相手の型
        import torch_brain as TB_
        st = g.cx3_send_type[g.e_src.long()]
        rr = g.cx3_re_row[g.e_recv.long()] & g.is_rep[g.e_recv.long()]
        cnt = torch.bincount(st[rr & (st >= 0)].long(), minlength=4).float()
        comp = (cnt / cnt.sum()).tolist()
        fr = torch.tensor((0.26, 0.30, 0.31, 0.13)); w = torch.tensor((0.40, 0.274, 0.015, 0.46))
        ex = (fr * w / (fr * w).sum()).tolist()
        out["comp"] = [round(x, 3) for x in comp]; out["comp_exp"] = [round(x, 3) for x in ex]
        out["comp_ok"] = comp[2] < 0.05 and all(abs(a - b) < 0.08 for a, b in zip(comp, ex))
        ihs = getattr(g, "_cx3_ihn_soma", None)
        out["soma_max"] = float(ihs.max()) if ihs is not None else 0.0
        out["dend_max"] = float(g._cx3_dbase.max()) if g._cx3_dbase is not None else 0.0
        out["dend_ok"] = out["dend_max"] > 0
    print("JSON" + json.dumps(out))
    sys.exit(0)

res = {}
for cx in ("0", "1"):
    env = dict(os.environ, ANAPLEX_CX3T=cx, _CHK118B_CHILD="1")
    t0 = time.time()
    r = subprocess.run([sys.executable, __file__, str(n_steps)], env=env, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
    if not line:
        print(r.stdout[-2000:], r.stderr[-4000:]); sys.exit(f"ANAPLEX_CX3={cx} で落ちた")
    res[cx] = json.loads(line[0][4:])
    print(f"ANAPLEX_CX3T={cx}：組んで回して {time.time() - t0:.0f}秒・1歩 中央 {sorted(res[cx]['ms'])[len(res[cx]['ms']) // 2]:.0f}ms（CPU）")
ok = True
same = all(res["0"]["first"][k] == res["1"]["first"][k] for k in ("nc_rep", "nc_inh", "nc_err"))
print(f"{'✓' if same else '✗'} ① 1歩目の 皮質の外の行の撃ったか が 型なし（CX3T=0 ＝ 版118）と同じ"); ok &= same
r1_ = res["1"]
print(f"{'✓' if r1_.get('types_ok') else '✗'} ③ 型の割合 {r1_.get('type_frac')}（人 0.26・0.30・0.31・0.13）"); ok &= bool(r1_.get('types_ok'))
print(f"{'✓' if r1_.get('comp_ok') else '✗'} ③ 錐体の行の抑制の相手の型の割合 {r1_.get('comp')}（重みの見込み {r1_.get('comp_exp')}）"); ok &= bool(r1_.get('comp_ok'))
print(f"{'✓' if r1_.get('dend_ok') else '✗'} ③ 樹状突起へ着く抑制（SST・LAMP5）が 予測の側に入る（樹状突起の和の最大 {r1_.get('dend_max', 0):.3g}・細胞体の和の最大 {r1_.get('soma_max', 0):.3g}）"); ok &= bool(r1_.get('dend_ok'))
r1 = res["1"]
fired = r1.get("rep_pass_spikes", 0) > 0 and r1.get("inh_pass_spikes", 0) > 0
print(f"{'✓' if fired else '✗'} ② 皮質の表現・抑制の体が型3 で撃つ（周の撃ち 表現 {r1.get('rep_pass_spikes', 0)}・抑制 {r1.get('inh_pass_spikes', 0)}）"); ok &= fired
print(f"{'✓' if r1['gaps_bad'] == 0 else '✗'} ② 不応 2周（2周未満で2発：{r1['gaps_bad']}）"); ok &= r1["gaps_bad"] == 0
print(f"{'✓' if r1['vmax'] < 74.0 else '✗'} ② 膜の最大 {r1['vmax']:.1f}mV ＜ 逆転 74mV"); ok &= r1["vmax"] < 74.0
for cx in ("0", "1"):
    print(f"  率 Hz（{n_steps}歩・学び始め込み、切り替え={cx}）：" + "・".join(f"{k} {v:.2f}" for k, v in res[cx]["rates"].items()))
print("✅ 全部 ✓" if ok else "⚠️ ✗ あり")
