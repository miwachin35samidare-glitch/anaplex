"""genten_body — 網と 部屋の体（genten_avatar）の間（ハーネスの側。AnaPlex の外）。みわ 01-01 13:06「網はアバターを通して見て聞いて移動するだけ」
  B = Body(部屋, 出口の並び outs, 体の数 n, 目の u, v, 耳の数)
  B.sense() ⇒ 目と耳の撃ちの強さ（0〜1）   B.push ⇒ 出口の体への押し [n]（反射から）   B.act(撃ち) ：出口の撃ちを 筋でならして読み、体を動かす
  反射（補助輪。大人になっても残る【み】12-31 13:34）は 体を じかに動かさない。**反射 → 出口の体を撃たせる → 筋 → 体**【C】（泣き・笑い → 声の体 と同じ形、組み表_泣き笑い §13）。だから 反射で動いた時も「いま動かした」の写しが 網へ返り、網の線から来た撃ちは そのまま足し合わさる
    見る点：動いた所（動き続ける物には 慣れる）＞ 濃淡の強い所（くじ）へ 約1秒に1回 ／ 首：見る点が横へ寄ったら ついて行く・急な音は 大きく聞こえた耳の側へ ／ 歩く：ときどき 見ている方へ ／ 手：けんばんの前で ときどき伸ばす
    使うのは 目と耳に届いた物だけ（部屋の中の答え ＝ 物の場所や名前 は見ない）。例外：歩く先が ふさがっているか・手の届く所に けんばんがあるか は 体の感じの代わりに 部屋に聞く
  首が動いた分だけ 目を逆へ回す（前庭の反射）は 体の中。まばたきは 部屋の体が する
  出口の割り当て【C】：見る点 64 ＝ 右・左・上・下 16ずつ ／ 首 64 ＝ 同じ ／ まぶた 16 ＝ 閉じる ／ キー 136 ＝ 前・後・右・左へ歩く 16ずつ・左手・右手 16ずつ・残り 40 は 空き
"""
import os, sys, threading
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TREE = os.path.join(HERE, "../tree")
import genten_room as M, genten_avatar as AV
DT = M.DT; CH = [("見る点", 0, "目右"), ("見る点", 16, "目左"), ("見る点", 32, "目上"), ("見る点", 48, "目下"), ("首", 0, "首右"), ("首", 16, "首左"), ("首", 32, "首上"), ("首", 48, "首下"), ("まぶた", 0, "閉"), ("キーとマウス", 0, "前"), ("キーとマウス", 16, "後"), ("キーとマウス", 32, "右へ"), ("キーとマウス", 48, "左へ"), ("キーとマウス", 64, "左手"), ("キーとマウス", 80, "右手")]
SP = dict(目=130., 首=110., 歩=.9)                                       # いちばん速い時（度／秒・m／秒）【C】


def muscle():
    """筋：発火 → 力（2次の系、唇・舌 6.1Hz【ヒト】Ito 2004、版49）1歩ぶん"""
    w = 2 * np.pi * 6.1; h = DT / 20; A = np.eye(3)
    for _ in range(20): S = np.array([[1, 0, 0], [-w * w * h, 1 - 2 * .69 * w * h, w * w * h], [0, 0, 1.]]); S[0] = S[0] + h * S[1]; A = S @ A
    return A


class Throat:
    """声の体 840 → 前の枝の口（tree/mouth.py）→ 声。arkhe では VOICEVOX（前の枝と同じ 話者 102）、無ければ 仮の声。作るのは別の糸。指令から 14歩（149ms）後に鳴る（間に合わなければ でき次第）"""
    def __init__(s, fake=False):
        sys.path.insert(0, TREE)
        try: import mouth as MO, voicevox as VV, config as C
        finally: sys.path.remove(TREE)
        s.MO, s.mo = MO, MO.Mouth(); s.vv = None; s.text = [k for k in VV._KANA][:MO.N_INVENTORY]; s.why = "頼まれた" if fake else ""
        if not fake:
            try: v = VV.Voicevox(); v.connect(); v.build_inventory(); assert len(v.inventory) == MO.N_INVENTORY, f"モーラが {len(v.inventory)}種"; s.vv, s.text = v, v.mora_text
            except Exception as e: s.why = str(e)[:120]
        s.end, s.wait, s.late = 0, None, 0
    def make(s, morae, vol, box):
        try:
            if s.vv: q = s.vv.build_query(morae); q["volumeScale"] = vol; box.append(np.asarray(s.vv.synthesize(q), np.float32)); return
        except Exception: pass
        x = [AV.beep(AV_hira(s.text[m]), f0=float(np.exp(p))) for m, c, l, p in morae]; x = [np.interp(np.linspace(0, len(a) - 1, max(600, int(M.SR * (c + l)))), np.arange(len(a)), a) for a, (m, c, l, p) in zip(x, morae)]; box.append((np.concatenate(x) * min(1., vol * .6)).astype(np.float32))
    def step(s, k, force):
        """⇒ 鳴らす時だけ（波形, 言った音）"""
        if s.wait:
            k0, box, t = s.wait
            if k >= k0 and box: s.wait = None; s.late += k > k0; s.end = k + int(len(box[0]) / M.HOP) + 1; return box[0], t
            return None
        if k < s.end: return None
        on = force >= s.MO.READ_TH
        if not on[:512].any(): return None
        sa, vol = s.mo.decode(on.astype(np.float32)[None])
        if not sa: return None
        box = []; s.wait = (k + 14, box, "".join(AV_hira(s.text[m]) for m, *_ in sa)); threading.Thread(target=s.make, args=(sa, vol, box), daemon=True).start(); return None


def AV_hira(t): return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ン" else c for c in t)


class Core:
    """視線の核（上丘の役。みわ 01-01 22:39「それでいいよ」。組み表_部屋_案 §16・17）：網の出口の体 256 ＝ 見る点から見た 16方向 × 8つの遠さ × 2体。ふつうの出口と同じなので、一枚から学ぶ線（表現 → 出口・抑え → 出口）を受け、撃ちの写しは一枚へ返る
      ① 決まった線：その場所の 動き・明暗・音の側 ⇒ 核の体を押す ② 同じ線が続けて使われると弱る：1コマで使う割合 U・戻り 309ms【ヒト】（台帳、Allen 側頭葉の 短期の弱まり）。U .82 は サルの上丘の 2発目 −36%（255ms おき、Boehnke 2011）に合わせた
      ③ 引き金（脳幹の 目を跳ばす所）：核の撃ち（50ms）の山が θ を越えたら、そこへ目を跳ばす。どれを見るかを決めるのは 核の撃ち ＝ 反射の押し ＋ 一枚からの線"""
    ND, NR, K, U, TAU = 16, 8, 2, .82, .309
    def __init__(s, E, sl, th=None, gain=1.6, kc=.25):
        r = np.hypot(E.U, E.V); L = np.log(1 + 587 / 40.); e = np.log(1 + r / 40) / L; e0 = np.log(1 + 25 / 40) / L; q = np.clip(((e - e0) / (1 - e0) * s.NR).astype(int), 0, s.NR - 1); d = np.round(np.arctan2(E.V, E.U) / (2 * np.pi) * s.ND).astype(int) % s.ND; s.np = s.ND * s.NR; s.pl = np.where(r >= 25, d * s.NR + q, s.np).ravel(); s.cn = np.maximum(np.bincount(s.pl, minlength=s.np + 1)[:-1], 1)
        s.ord = np.argsort(s.pl, kind="stable"); s.cut = np.searchsorted(s.pl[s.ord], np.arange(s.np)); s.sl = sl; s.gain, s.kc = gain, kc; s.th = float(os.environ.get("CORETH", 55.)) if th is None else th
        rc = 40 * (np.exp((e0 + (np.arange(s.NR) + .5) / s.NR * (1 - e0)) * L) - 1); a = np.arange(s.ND) / s.ND * 2 * np.pi; s.cu, s.cv = np.outer(np.cos(a), rc).ravel(), np.outer(np.sin(a), rc).ravel(); s.x = np.ones((3, s.np)); s.p = np.zeros((3, s.np)); s.rate = np.zeros(s.np); s.snd = np.zeros(s.np); s.last = 0.
    def near(s, z): z = z.reshape(s.ND, s.NR); o = z + .5 * (np.roll(z, 1, 0) + np.roll(z, -1, 0)); o[:, 1:] += .5 * z[:, :-1]; o[:, :-1] += .5 * z[:, 1:]; return o.ravel()      # となりの場所（方向は輪）
    def see(s, mot, con):
        """目の1コマ（43ms）ごと：場所ごとの 動きの山・明暗の強さ ⇒ 線の弱り を掛けて 押しに"""
        m = np.maximum.reduceat(mot.ravel()[s.ord], s.cut) if mot is not None else np.zeros(s.np); m[-1] = 0 if mot is None else mot.ravel()[s.pl == s.np - 1].max(); c = np.sqrt(np.bincount(s.pl, (con ** 2).ravel(), s.np + 1)[:-1] / s.cn)
        a = np.stack([np.clip((m - .1) / .5, 0, 1), np.clip(c / .5, 0, 1) * s.kc, np.clip(s.snd, 0, 1)]); s.snd = s.snd * .5; k = np.exp(-4 * DT / s.TAU); s.p = a * s.x; s.x = 1 - (1 - s.x * (1 - s.U * a)) * k
    def hear(s, side, far):
        """急な音：大きく聞こえた耳の側（side ＋1 右・−1 左）の、ずれの大きさ far（度）に近い所"""
        az = np.degrees(np.arctan(s.cu / 300)); s.snd = np.maximum(s.snd, 1.5 * np.exp(-((az - side * far) / 14) ** 2 - (np.degrees(np.arctan(s.cv / 300)) / 12) ** 2))
    def push(s): return np.repeat(np.minimum(s.gain * s.near(s.p.sum(0)) / 1.5, 1.2), s.K).astype(np.float32)
    def step(s, spk, t, busy):
        """核の撃ち ⇒ 跳ばす先（視野の px）と 元、か None"""
        q = spk.reshape(s.np, s.K).sum(1) / (s.K * DT); s.rate += (q - s.rate) * (DT / .05)
        if busy or t < s.last + .2: return None
        z = s.near(s.rate) / 3; i = int(z.argmax())
        if z[i] < s.th: return None
        w = np.zeros(s.np); w[i] = 1; w = s.near(w) * s.rate; w = w / w.sum(); why = ("動いた所へ", "明暗の所へ", "音の方へ")[int(s.p[:, i].argmax())] if s.near(s.p.sum(0))[i] > .15 else "網が自分で"; s.last = t; s.rate *= 0; return float(w @ s.cu), float(w @ s.cv), why


class Body:
    def __init__(s, room, outs, n, u, v, ears, seed=0, fake=False, gain=1.):
        s.r, s.n = room, n; s.eye, s.ear = M.Eye(u, v), M.Ear(ears); s.g = np.random.default_rng([seed, 303]); s.A = muscle(); s.a0 = min(a for a, _ in outs.values()); s.m = max(b for _, b in outs.values()) - s.a0; s.y, s.v, s.u = (np.zeros(s.m) for _ in range(3)); s.ix = {nm: slice(outs[o][0] - s.a0 + a, outs[o][0] - s.a0 + a + 16) for o, a, nm in CH if o in outs}; s.vo = slice(outs["声"][0] - s.a0, outs["声"][1] - s.a0)
        s.throat = Throat(fake); s.push = np.zeros(s.m, np.float32); s.dir = np.zeros(s.m); s.gain = gain; s.k = 0; s.tgt = None; s.nx = .5; s.old = None; s.fast = s.slow = np.zeros(2); s.turned = -9.; s.walk, s.nw = None, s.g.uniform(4, 12); s.hand, s.nh = None, 0.; s.cmd = {}; s.f = np.zeros(s.eye.kind.size, np.float32); s.still = 0.; s.used = 0.; s.log = []
        K = np.hypot(s.eye.U, s.eye.V) < 260; s.near = K; s.raw = None; s.was = None
        s.core = Core(s.eye, slice(outs["視線の核"][0] - s.a0, outs["視線の核"][1] - s.a0)) if "視線の核" in outs else None

    # ---- 感じる ----
    def sense(s):
        R = s.r; x = R.tick(); s.sound = x; s.ear.hear(x)
        if s.k % 4 == 0: s.raw = s.eye.see(R); s.f = s.eye.fire(s.raw); s.seek()
        s.listen(x); return s.f, s.ear.fire()

    # ---- 反射 ----
    def aim(s): b = s.r.body; return np.array([b.yaw - np.radians(s.r.gx), b.pitch + np.radians(s.r.gy)])
    def seek(s):
        """見る点の行き先：動いた所。無ければ 1秒ほどに1回 濃淡の強い所から くじ"""
        E, t = s.eye, s.r.t; g = s.raw.mean(2); g = E.blur(g / (g.mean() + .02), 2); d = np.abs(g - s.old) if s.old is not None and s.still > .12 else None; s.old = g
        if s.core:      # 自分の目・首・足で 絵がずれた分と まばたきは 動きに数えない（前のコマから 視線 .05度・体 2mm より動いていたら）
            q = np.r_[np.degrees(s.aim()) / .05, s.r.body.x / .002, s.r.body.y / .002, 9 * (s.r.body.lid > 0)]; d = d if d is not None and s.was is not None and np.abs(q - s.was).max() < 1 else None; s.was = q; s.core.see(d, g - E.blur(g, 9)); return
        if d is not None:
            d = np.where(s.near, d, 0); i = int(d.argmax()); m = float(d.flat[i]); q = s.used; s.used += (m - s.used) * (M.DT * 4 / 4.)      # 慣れ：ここ 4秒の いつもの動きの 2倍を越えた時だけ 向く（雨の筋に 目を取られ続けない）
            if m > max(.22, 2 * q) and np.hypot(E.U.flat[i], E.V.flat[i]) > 25 and t > s.nx - .6: s.goal(i); s.nx = t + s.g.gamma(4, .3); s.log.append((t, "動いた物へ")); return
        if t > s.nx:
            c = np.abs(g - E.blur(g, 9)) * np.where(s.near, 1., .15) * (np.hypot(E.U, E.V) > 20); c = c ** 2 * np.maximum(np.hypot(E.U, E.V), 20) ** .6; p = c.ravel() / (c.sum() + 1e-12); s.goal(int(s.g.choice(p.size, p=p / p.sum()))); s.nx = t + s.g.gamma(4, .3)
    def goal(s, i): D = s.r.rays(s.eye.U.flat[i:i + 1], s.eye.V.flat[i:i + 1])[0]; s.tgt = np.array([np.arctan2(D[1], D[0]), np.arcsin(np.clip(D[2], -1, 1))]); s.tgt[1] = np.clip(s.tgt[1], -1.25, .75)
    def listen(s, x):
        """急に大きくなった音（自分の声の間は除く）⇒ 大きく聞こえた耳の側へ"""
        e = np.sqrt((x ** 2).mean(0)) + 1e-5; s.fast = s.fast + (e - s.fast) * .5; s.slow = s.slow + (e - s.slow) * (DT / 1.5); t = s.r.t
        if s.r.body.mouth > .05 or t < .5: s.turned = max(s.turned, t - .9); return
        if s.fast.sum() > 4 * s.slow.sum() and s.fast.sum() > .004 and t > s.turned + 1.2:
            q = np.log(s.fast[1] / s.fast[0]); s.turned = t
            if s.core:
                if abs(q) > .06: s.core.hear(np.sign(q), np.degrees(np.clip(abs(q) * 3.5, .35, 1.)))
            elif abs(q) > .06: a = s.aim(); s.tgt = np.array([a[0] - np.sign(q) * np.clip(abs(q) * 3.5, .35, 1.2), .0]); s.nx = t + 1.; s.log.append((t, "音の方へ"))
    def drive(s):
        """反射の求める動き（0〜1）"""
        R, b, t, o = s.r, s.r.body, s.r.t, {}
        if s.tgt is not None: a = s.aim(); e = np.degrees([(s.tgt[0] - a[0] + np.pi) % (2 * np.pi) - np.pi, s.tgt[1] - a[1]]) / 14; o.update(目右=-e[0], 目左=e[0], 目上=e[1], 目下=-e[1])
        h = (R.gx / 13, R.gy / 13); o.update(首右=h[0] if abs(h[0]) > .35 else 0, 首左=-h[0] if abs(h[0]) > .35 else 0, 首上=h[1] if abs(h[1]) > .35 else 0, 首下=-h[1] if abs(h[1]) > .35 else 0)
        if t > s.nw: s.walk = t + s.g.uniform(1.5, 4); s.nw = t + s.g.exponential(9) + 5
        if s.walk and t < s.walk:
            p = (b.x + .35 * np.cos(b.yaw), b.y + .35 * np.sin(b.yaw)); ok = R.free(b, *p) or np.hypot(*(R.S[2]["p"][:2] - p)) < .5
            if ok: o["前"] = .7
            else: s.walk = None; s.tgt = np.array([b.yaw + s.g.choice((-1, 1)) * s.g.uniform(.8, 1.8), -.15]); s.nx = t + .9      # ふさがっていたら 向きを変える
        c = R.toy.center(3); near = np.hypot(c[0] - b.x, c[1] - b.y) < .75
        if near and t > s.nh: s.hand = (int(s.g.integers(2)), t + s.g.uniform(.15, .5)); s.nh = t + s.g.exponential(.9) + .5; k = int(s.g.integers(8)); q = R.toy.center(k) - b.eye(); s.tgt = np.array([np.arctan2(q[1], q[0]), np.arctan2(q[2], np.hypot(q[0], q[1]))]) if s.g.random() < .5 else s.tgt
        if s.hand and t < s.hand[1]: o[("左手", "右手")[s.hand[0]]] = 1.
        s.push[:] = 0; s.dir[:] = 0
        for k, x in o.items():
            if k in s.ix and x > .04:
                if s.core and k[0] in "目首": s.dir[s.ix[k]] = min(1.17 * min(x, 1.) ** .8, 1.)      # 核がある時：目を跳ばす所・目と首の連れ は 脳幹から 筋へ じかに（人も 目の筋への道は 脳幹だけ）。「いま跳ぶ」の写しは 核の撃ちが 一枚へ返す
                else: s.push[s.ix[k]] = min(x, 1.) * s.gain
        if s.core: s.push[s.core.sl] = s.core.push()
        return s.push

    # ---- 動く ----
    def act(s, spk):
        """出口の体の撃ち（この1歩の数）⇒ 筋 ⇒ 体。返事 ＝ 声を出したら その音"""
        A = s.A; u = np.minimum(spk + s.dir, 1.); s.y, s.v = A[0, 0] * s.y + A[0, 1] * s.v + A[0, 2] * s.u, A[1, 0] * s.y + A[1, 1] * s.v + A[1, 2] * s.u; s.u = u; R, b = s.r, s.r.body; f = {k: float(s.y[i].mean()) for k, i in s.ix.items()}; s.cmd = f
        z = lambda p, q: (lambda d: np.sign(d) * max(0., abs(d) - .09) / .75)(f.get(p, 0) - f.get(q, 0)); cl = lambda x: float(np.clip(x, -1, 1))
        gx, gy = cl(z("目右", "目左")) * SP["目"] * DT, cl(z("目上", "目下")) * SP["目"] * DT; hx, hy = cl(z("首右", "首左")) * SP["首"] * DT, cl(z("首上", "首下")) * SP["首"] * DT; w0, p0 = b.yaw, b.pitch; R.turn(-np.radians(hx), np.radians(hy)); dy, dp = np.degrees(b.yaw - w0), np.degrees(b.pitch - p0)
        R.gx, R.gy = float(np.clip(R.gx + gx + dy, -38, 38)), float(np.clip(R.gy + gy - dp, -30, 30)); R.shut = float(np.clip((f.get("閉", 0) - .3) / .3, 0, 1)); w, sd = cl(z("前", "後")) * SP["歩"] * DT, cl(z("左へ", "右へ")) * SP["歩"] * DT; s.still = s.still + DT if abs(gx) + abs(gy) + abs(hx) + abs(hy) < .12 and abs(w) < .001 else 0.
        if s.core:
            j = s.core.step(spk[s.core.sl], R.t, R.t < s.nx)
            if j: D = R.rays(np.array([j[0]]), np.array([j[1]]))[0]; s.tgt = np.array([np.arctan2(D[1], D[0]), np.clip(np.arcsin(np.clip(D[2], -1, 1)), -1.25, .75)]); s.nx = R.t + .2; s.log.append((R.t, j[2]))
        if w or sd: R.walk(w, sd)
        for h, k in enumerate(("左手", "右手")):
            if f.get(k, 0) > .35:
                d = R.rays(np.zeros(1), np.zeros(1))[0]; e = b.eye(); c = np.array([R.toy.center(j) for j in range(8)]); v = c - e; q = (v @ d) / np.linalg.norm(v, axis=1); j = int(q.argmax()); R.want[h] = c[j] if np.hypot(c[j][0] - b.x, c[j][1] - b.y) < .75 and q[j] > .8 else e + .45 * d      # 手は 見ている所へ
            else: R.want[h] = None
        o = s.throat.step(s.k, s.y[s.vo])
        if o: R.voice(*o)
        s.k += 1; return o[1] if o else None
