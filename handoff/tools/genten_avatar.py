"""genten_avatar — 部屋の中の体（アバター）と 返し手（ハーネスの側。AnaPlex の外）。マイクラのスキン（64×64 png）を そのまま着せられる
  A = Avatar(絵, 1px の長さ m, 足した部品)   A.parts(顔の向き) ⇒ genten_room.c の Part の並び
  体の向き byaw と 首 yaw・pitch は別。腕は 目標の点へ伸ばせる（A.reach）。顔は lid（まぶた 0〜1）・mouth（口 0〜1）・smile で 描き替える
  P = Partner(部屋, アバター)  返し手。Ana の声を聞くと 36% で返す（遅れは 家庭の一日録音、10 §13）。声の中身は見ない。返すのは まね か 3つの言葉【み】09-27、見ている物があれば その名前【C】
  ⚠️ 芽依のスキンは 公開しない ⇒ repo に入れない。場所は 環境変数 ANAPLEX_SKIN か ~/genten_try/skin/partner.png。無ければ 仮の見た目（plain）。足す部品は 同じ名前の .json
"""
import os, threading
import numpy as np
TW, TH = 128, 160
PT = np.dtype([("c", "f4", 3), ("R", "f4", 9), ("h", "f4", 3), ("uv", "i4", (6, 4)), ("skin", "i4"), ("flag", "i4")]); GR = np.dtype([("c", "f4", 3), ("r", "f4"), ("i0", "i4"), ("i1", "i4")])
MOUTH = 13       # 口の高さ（顔 16段の何段目。大きいほど下）
CUM = (.24, .30, .33, .35, .36); WORDS = ("そうだね", "うんうん", "なあに")


def box_uv(U, V, w, h, d): return np.array([(U + d, V + d, w, h), (U + 2 * d + w, V + d, w, h), (U + d + w, V + d, d, h), (U, V + d, d, h), (U + d, V, w, d), (U + d + w, V, w, d)]) * 2   # 前・後・左・右・上・下
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]])        # 行 ＝ 前・左・上
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])         # 上を向く ＋
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def sheet(im):
    """スキンの png（64×64）⇒ 2倍の絵。下の 32段は 足した部品の色"""
    a = np.asarray(im.convert("RGBA").resize((128, 128), 0)) if hasattr(im, "convert") else np.kron(im, np.ones((2, 2, 1), np.uint8)); return np.concatenate([a, np.zeros((32, 128, 4), np.uint8)]).astype(np.uint8)


class Avatar:
    def __init__(s, im, px, extra=(), eyes=((10, 12, 1, 2), (13, 12, 1, 2)), lash=(70, 45, 40), lip=(196, 110, 104)):
        s.K = sheet(im); s.px, s.eyes, s.lash, s.lip = px, eyes, lash, lip; s.extra = []; k = 0
        for where, at, size, col, mv, *q in extra:             # 足す部品：頭か胴・場所・大きさ（px）・色（1色か 縦の並び）・動き・｛yaw 向き, tilt 傾き, glow 光る順番｝
            x = 8 * (k % 16); y = 128 + 8 * (k // 16); c = np.array(col if isinstance(col[0], (tuple, list)) else [col] * 8); c = np.array([c[i * len(c) // 8] for i in range(8)]); s.K[y:y + 8, x:x + 8, :3] = c[:, None] * (1 - .07 * ((np.add.outer(np.arange(8), np.arange(8)) // 2) % 2))[..., None]; s.K[y:y + 8, x:x + 8, 3] = 255; s.extra.append((where, np.array(at, float), np.array(size, float) / 2, np.array([(x, y, 8, 8)] * 4 + [(x, y, 8, 2), (x, y + 6, 8, 2)]), mv, k, q[0] if q else {})); k += 1
        s.f0 = s.K[16:32, 16:32].copy(); s.x = s.y = s.byaw = s.yaw = s.pitch = 0.; s.step = s.amp = 0.; s.reach = [None, None]; s.arm = np.zeros(2); s.lid = s.mouth = s.smile = s.nod = s.t = s.glow = 0.; s.tip = [np.zeros(3), np.zeros(3)]; s.face()
    def face(s):
        f = s.f0.copy(); sk = s.f0[10, 2].copy()
        for x, y, w, h in s.eyes:
            x, y, w, h = 2 * (x - 8), 2 * (y - 8), 2 * w, 2 * h; n = int(round(h * s.lid))
            if n: f[y:y + n, x:x + w] = sk
            if n >= h - 1: f[y:y + h, x:x + w] = sk; f[y + h - 1, max(x - 1, 0):x + w + 1, :3] = s.lash
        c = np.array([*s.lip, 255], np.uint8); m = s.mouth; y = MOUTH
        if m < .15:
            f[y, 7:9] = c
            if s.smile > .4: f[y - 1, 6] = f[y - 1, 9] = c
        else:
            q, g = (110, 30, 35, 255), (200, 95, 95, 255)      # 開いた口：端も下へ開く 半月の形（T の形にしない【み】01-01 17:24）
            if m < .4: f[y - 1:y + 1, 7:9] = q                 # 小さく
            elif m < .7: f[y - 1:y + 1, 6:10] = q; f[y, 7:9] = g
            else: f[y - 1:y + 2, 6:10] = q; f[y + 1, 7:9] = g
        s.K[16:32, 16:32] = f
    def neck(s): return np.array([s.x, s.y, 24 * s.px])
    def headR(s): return ry(s.pitch - s.nod) @ rz(s.yaw)
    def eye(s): return s.neck() + np.array([1.6, 0, 2.6]) * s.px @ s.headR()
    def parts(s, skin=0, me=False):
        o, px = [], s.px; B = rz(s.byaw); org = np.array([s.x, s.y, 0.]); w = s.amp * np.sin(s.step); lay = lambda c, R, h, u, v, sz, fl, g: o.append((c, R.ravel(), (np.array(h) + g) * px, box_uv(u, v, *sz), skin, fl))
        H = s.headR(); n = s.neck(); c = n + np.array([0, 0, 4]) * px @ H; lay(c, H, (4, 4, 4), 0, 0, (8, 8, 8), me, 0); lay(c, H, (4, 4, 4), 32, 0, (8, 8, 8), me, .5)
        c = org + np.array([0, 0, 18]) * px @ B; lay(c, B, (2, 4, 6), 16, 16, (8, 12, 4), 0, 0); lay(c, B, (2, 4, 6), 16, 32, (8, 12, 4), 0, .25)
        for i, sg in enumerate((1, -1)):                       # 左・右
            R = ry(sg * w * .9) @ B; p = org + np.array([0, sg * 2, 12]) * px @ B; c = p + np.array([0, 0, -6]) * px @ R; u = ((16, 48), (0, 48)) if sg > 0 else ((0, 16), (0, 32)); lay(c, R, (2, 2, 6), *u[0], (4, 12, 4), 0, -.02); lay(c, R, (2, 2, 6), *u[1], (4, 12, 4), 0, .2)
            p = org + np.array([0, sg * 6, 22]) * px @ B; R = rx(-sg * .06) @ ry(-sg * w * .8 + .03 * np.sin(s.t * 1.7)) @ B
            short = 0.
            if s.arm[i] > .01 and s.reach[i] is not None:
                d = np.array(s.reach[i]) - p; short = max(-3., 10 - np.linalg.norm(d) / px) * s.arm[i]; d = d / (np.linalg.norm(d) + 1e-6) * s.arm[i] + -R[2] * (1 - s.arm[i]); U = -d / np.linalg.norm(d); L = np.cross(U, B[0] + .3 * B[2]); L /= np.linalg.norm(L) + 1e-9; R = np.array([np.cross(L, U), L, U])
            c = p + np.array([0, 0, -4 + short]) * px @ R; s.tip[i] = p + np.array([0, 0, -10 + short]) * px @ R; u = ((32, 48), (48, 48)) if sg > 0 else ((40, 16), (40, 32)); lay(c, R, (2, 2, 6), *u[0], (4, 12, 4), 0, 0); lay(c, R, (2, 2, 6), *u[1], (4, 12, 4), 0, .25)
        for where, at, h, uv, mv, k, q_ in s.extra:
            R, q = (H, n) if where == "頭" else (B, org); a = at.copy()
            if mv: g = mv * (.12 * np.sin(s.t * 1.3 - .5 * mv) + (.3 * np.sin(s.t * 9 - .6 * mv) * s.smile)); a[1] += 2.2 * g; R0 = R; c = q + a * px @ R0; R = rz(.5 * g) @ R0
            else: c = q + a * px @ R
            if q_: R = rx(q_.get("roll", 0)) @ ry(q_.get("tilt", 0)) @ rz(q_.get("yaw", 0)) @ R
            g = int(255 * np.clip(s.glow * (.82 + .18 * np.sin(s.t * 5 - q_["glow"])), 0, 1)) if "glow" in q_ else 0       # 光は 順に流れる
            o.append((c, R.ravel(), h * px, uv, skin, int(me and where == "頭") + 256 * g))
        return np.array(o, PT)
    def ball(s): return (np.array([s.x, s.y, 17 * s.px]), 21 * s.px)


def dressed(f, px=.05):
    """もらったスキン（png）。同じ名前の .json があれば 足す部品（耳・しっぽなど）の並び [場所, 位置, 大きさ, 色, 動き] も付ける"""
    import json
    from PIL import Image
    j = os.path.splitext(f)[0] + ".json"; return Avatar(Image.open(f), px, json.load(open(j)) if os.path.exists(j) else ())


def _paint(skin, hair, tip, iris, shirt, trim, pants, sock, shoe, mark=None, sleeve=None):
    a = np.zeros((64, 64, 4), np.uint8); g = np.random.default_rng(4)
    def f(x, y, w, h, c, j=.035): n = 1 + g.uniform(-j, j, (h, w, 1)); a[y:y + h, x:x + w, :3] = np.clip(np.array(c) * n, 0, 255); a[y:y + h, x:x + w, 3] = 255
    f(0, 8, 32, 8, hair); f(8, 0, 8, 8, hair); f(16, 0, 8, 8, skin); f(0, 14, 8, 2, tip); f(16, 14, 16, 2, tip); f(9, 10, 6, 6, skin, .01); f(8, 12, 1, 3, skin, .01); f(15, 12, 1, 3, skin, .01)
    for x in (10, 13): a[12, x, :3] = np.array(iris) * .55; a[13, x, :3] = iris
    for x in (9, 14): a[14, x, :3] = (246, 190, 178)
    f(40, 8, 8, 2, hair); f(40, 10, 1, 4, hair); f(47, 10, 1, 4, hair); f(40, 14, 1, 1, tip); f(47, 14, 1, 1, tip); f(42, 10, 1, 1, hair); f(44, 10, 2, 1, hair); f(32, 8, 8, 6, hair); f(48, 8, 16, 7, hair); f(32, 14, 8, 1, tip); f(48, 15, 16, 1, tip); f(40, 0, 8, 8, hair)
    f(16, 20, 24, 12, shirt, .015); f(20, 16, 8, 4, shirt, .015); f(28, 16, 8, 4, pants); f(16, 29, 24, 3, pants); f(20, 20, 8, 1, trim); f(32, 20, 8, 1, trim); f(23, 20, 2, 1, skin, .01)
    if mark: 
        for y, x in mark: a[22 + y, 20 + x, :3] = trim
    for u, v in ((40, 16), (32, 48)): f(u, v + 4, 16, 12, sleeve or shirt, .015); f(u + 4, v, 4, 4, sleeve or shirt, .015); f(u + 8, v, 4, 4, skin, .01); f(u, v + 10, 16, 1, trim); f(u, v + 11, 16, 5, skin, .01)
    for u, v in ((0, 16), (16, 48)): f(u, v + 4, 16, 3, pants); f(u, v + 7, 16, 2, skin, .01); f(u, v + 9, 16, 4, sock); f(u, v + 13, 16, 3, shoe); f(u + 4, v, 4, 4, pants); f(u + 8, v, 4, 4, shoe)
    return a


def ana_skin(): return _paint((250, 226, 208), (52, 62, 104), (110, 190, 214), (70, 190, 205), (244, 242, 236), (240, 150, 70), (70, 96, 140), (150, 212, 196), (236, 196, 92), mark=((1, 1), (1, 4), (2, 2), (2, 5), (3, 3), (3, 6), (4, 1), (4, 4)), sleeve=(112, 168, 206))


def ana(px=.0418, light="毛先"):
    """Ana の案【C】：小さい子。紺の髪の先が 水色・白い上着に 青い袖（体と腕の境目が 自分にも見える【み】01-01 17:19）・胸に 撃ちの点々。光る所は 撃ちの多さで明るくなる（A.glow 0〜1）
    light：髪 ＝ 前髪の先 ／ 輪 ＝ 頭の上の輪 ／ 毛先 ＝ 髪の先ぜんぶ"""
    h, t, w = (52, 62, 104), (110, 190, 214), (190, 240, 250); G = lambda k, **q: dict(glow=k * .9, **q); e = []
    side = lambda c, **q: [("頭", (-.6, 4.7 * sg, .6), (3., 1., 3.2), c, 0, *([G(1.)] if q else [])) for sg in (1, -1)]
    if light == "髪":              # 顔の両わきへ 前から垂れる2本。先へ向けて 光が流れる
        e += side((h, h, t, t))
        for sg, y0, n, dy in ((1, 3.1, 6, .17), (-1, 3.5, 4, .2), (-1, .1, 2, 0)):   # 長い房・短い房・真ん中の小さい房
            z0 = 5.6 + .9 * (n == 2)
            for k in range(n): q = k - (n - 3) if n > 2 else k + 1; c = (h, h, t, w)[max(0, min(3, q + 1))] if q >= 0 else h; e.append(("頭", (4.75 + .07 * k, sg * (y0 + dy * k), z0 - 1.05 * k), (.7, max(1.35 - .17 * max(0, q), .8), 1.3), c, 0, *([G(k)] if q >= 1 else [])))
    elif light == "輪":            # 少し後ろへ傾いた 切れ目のある輪
        e += side((h, h, t, t)); T = .22
        for k in range(14):
            if k in (6, 7): continue
            a = (k + .5) / 14 * 2 * np.pi; e.append(("頭", (4.6 * np.cos(a) * np.cos(T) - 1.2, 4.6 * np.sin(a), 10.6 - 4.6 * np.cos(a) * np.sin(T) * -1), (.8, 2.1, .7), w if k % 2 else t, 0, G(k * .5, yaw=a)))
    else:                          # 毛先 ぜんぶ
        P = [(-4.62, y) for y in (3.6, 2.16, .72, -.72, -2.16, -3.6)] + [(x, sg * 4.62) for sg in (1, -1) for x in (-3.3, -1.8, -.3, 1.2, 2.7)] + [(4.7, 3.9), (4.7, -3.9)]
        for k, (x, y) in enumerate(P):
            l = (2.6, 3.4, 2.2)[k % 3]; a, b = (.5, 1.35) if abs(x) > 4.5 else (1.4, .5); e += [("頭", (x, y, 1.9 - l * .25), (a, b, l / 2), t, 0, G(k * .6)), ("頭", (x, y, 1.9 - l * .75), (a * .9, b * .9, l / 2), w, 0, G(k * .6 + .8))]
    return Avatar(ana_skin(), px, e)


def plain(px=.05):
    """スキンが無い時の 仮の見た目"""
    return Avatar(_paint((248, 220, 196), (120, 80, 56), (150, 104, 70), (90, 120, 70), (236, 232, 222), (90, 130, 90), (80, 100, 130), (190, 130, 80), (230, 230, 230)), px)


def partner_look(px=.05):
    for f in (os.environ.get("ANAPLEX_SKIN", ""), os.path.expanduser("~/genten_try/skin/partner.png")):
        if f and os.path.exists(f): return dressed(f, px)
    return plain(px)


# ---- 声 ----
FORM = dict(あ=(850, 1400), い=(330, 2600), う=(360, 1500), え=(560, 2200), お=(540, 950), ん=(280, 1300)); ROW = ("あいうえお", "かきくけこ", "がぎぐげご", "さしすせそ", "ざじずぜぞ", "たちつてと", "だぢづでど", "なにぬねの", "はひふへほ", "ばびぶべぼ", "ぱぴぷぺぽ", "まみむめも", "や ゆ よ", "らりるれろ", "わ   を"); SM = dict(zip("ゃゅょぁぃぅぇぉ", "やゆよあいうえお"))
def moras(t):
    o = []; t = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ン" else c for c in t)
    for c in t:
        if c == "ー": o.append(("", o[-1][1] if o else "あ")); continue
        if c == "っ": o.append(("っ", "")); continue
        if c == "ん": o.append(("", "ん")); continue
        q = SM.get(c, c); r = next((r for r in ROW if q in r and q != " "), None)
        if r: v = "あいうえお"[r.index(q)]; (o.__setitem__(-1, (o[-1][0], v)) if c in SM and o else o.append((r[0] if r[0] != "あ" else "", v)))
    return o
def beep(text, sr=24000, f0=330., seed=0):
    """仮の声（VOICEVOX が無い時）：声帯の音に 母音の響きを掛けるだけ"""
    g = np.random.default_rng(seed); M = moras(text) or [("", "あ")]; out = []; ph = 0.
    for k, (c, v) in enumerate(M):
        n = int(sr * (.17 if k == len(M) - 1 else .125)); x = np.arange(n) / n
        if not v: out.append(np.zeros(n)); continue
        f = f0 * (1.12 - .22 * (k + x) / len(M)) * (1 + .012 * np.sin(2 * np.pi * 5.5 * np.arange(n) / sr)); p = ph + np.cumsum(f) / sr; ph = p[-1]; y = 2 * (p % 1) - 1 + g.normal(0, .05, n)
        y = np.diff(y, prepend=y[0]) * .3 + y * .5; z = 0
        for F, bw, a in ((FORM[v][0], 90, 1.), (FORM[v][1], 130, .6), (3300, 200, .25)): r = np.exp(-np.pi * bw / sr); e_ = np.exp(-2j * np.pi * np.fft.rfftfreq(2 * n, 1 / sr) / sr); z = z + a * (1 - r) * np.fft.irfft(np.fft.rfft(y, 2 * n) / (1 - 2 * r * np.cos(2 * np.pi * F / sr) * e_ + r * r * e_ ** 2), 2 * n)[:n]
        e = np.minimum(1, np.minimum(x / .12, (1 - x) / (.35 if k == len(M) - 1 else .08) + .25)); m = int(sr * (.03 if c and c in "かたぱだばがら" else .055 if c and c in "さざは" else 0)); z = z * np.clip(e, 0, 1)
        if m: q = g.normal(0, 1, m) * np.hanning(m); z[:m] *= .15; z[:m] += .05 * np.diff(q, prepend=0) * (1.6 if c in "さざた" else .9)
        if c and c in "なま": z[:int(sr * .05)] *= .4
        out.append(z)
    y = np.concatenate(out); return (y / (abs(y).max() + 1e-9) * .8).astype(np.float32)


class Voice:
    """VOICEVOX（既定 春日部つむぎ ＝ 話者 8、http://127.0.0.1:50021）。つながらなければ 仮の声。作るのは 別の糸で（1歩を止めない）"""
    def __init__(s, speaker=8, f0=330., url=None):
        s.sp, s.f0, s.url, s.c = speaker, f0, url or os.environ.get("VOICEVOX_URL", "http://127.0.0.1:50021"), {}
        try: import urllib.request as U; U.build_opener(U.ProxyHandler({})).open(s.url + "/version", timeout=.5).read(); s.ok = True
        except Exception: s.ok = False
    def make(s, t):
        if t in s.c: return s.c[t]
        if s.ok:
            try:
                import io, wave, urllib.parse as P, urllib.request as U; op = U.build_opener(U.ProxyHandler({})).open; q = op(U.Request(f"{s.url}/audio_query?speaker={s.sp}&text={P.quote(t)}", method="POST"), timeout=20).read(); b = op(U.Request(f"{s.url}/synthesis?speaker={s.sp}", data=q, headers={"Content-Type": "application/json"}), timeout=30).read(); w = wave.open(io.BytesIO(b)); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0].astype(np.float32) / 32768
                if w.getframerate() != 24000: a = np.interp(np.arange(0, len(a), w.getframerate() / 24000), np.arange(len(a)), a).astype(np.float32)
                s.c[t] = a; return a
            except Exception: pass
        s.c[t] = beep(t, f0=s.f0, seed=len(s.c)); return s.c[t]
    def ahead(s, ts): threading.Thread(target=lambda: [s.make(t) for t in ts], daemon=True).start()


class Partner:
    """返し手。Ana の声が終わってから 36% で返す。返さない時も こちらを見る。中身は聞き分けない（まねる時は 出された音をそのまま）"""
    def __init__(s, room, av=None, voice=None, seed=0, xy=(3.4, 2.9)):
        s.r, s.a, s.v = room, av or partner_look(), voice or Voice(); s.g = np.random.default_rng([seed, 77]); s.a.x, s.a.y = xy; s.todo, s.look, s.next, s.goal, s.sm = None, None, 3., None, 0.; s.blink = 2.; s.nodt = -9.; s.stat = []; s.v.ahead([*WORDS, *room.NAMES.values()])
    def heard(s, text, end):
        u = s.g.random(); k = next((i for i, c in enumerate(CUM) if u < c), None); s.stat.append(k is not None); s.sm = end + .2 if s.g.random() < .6 or k is not None else s.sm
        if k is None or s.todo: return
        d = s.g.uniform(k, k + 1); n = s.r.seeing(); w = n if n and s.g.random() < .5 else text if s.g.random() < .5 else str(s.g.choice(WORDS)); s.todo = (end + max(d, .15), w, d); s.v.ahead([w])
    def tick(s, dt):
        r, a, g, t = s.r, s.a, s.g, s.r.t; a.t = t; me = r.body
        if s.todo and t >= s.todo[0]:
            w = s.todo[1]; x = s.v.make(w); r.say(a, x, w); r.log.append((round(t, 2), "返し手", (w, round(s.todo[2], 2)))); s.todo = None; s.sm = t + len(x) / 24000 + 1.5; s.nodt = t
        d = np.hypot(me.x - a.x, me.y - a.y)
        if s.goal is None and d > 1.5 and (s.todo or g.random() < dt / 6): q = np.arctan2(a.y - me.y, a.x - me.x); s.goal = np.array([me.x + .95 * np.cos(q), me.y + .95 * np.sin(q)]); s.gt = t
        elif s.goal is None and d < .7:                        # 近すぎたら 空いている方へ 下がる
            q = np.arctan2(a.y - me.y, a.x - me.x)
            for w in (0, .6, -.6, 1.2, -1.2, 1.8, -1.8):
                e = np.array([me.x + 1.0 * np.cos(q + w), me.y + 1.0 * np.sin(q + w)])
                if r.free(a, *e) and r.free(a, *((e + (a.x, a.y)) / 2)): s.goal = e; s.gt = t; break
        v = 0.
        if s.goal is not None:
            e = s.goal - (a.x, a.y); n = np.hypot(*e)
            if n < .05 or t - s.gt > 6: s.goal = None
            else: v = min(.7 * dt, n); m = r.move(a, *(e / n * v)); v = .7 if m else 0.; s.goal = s.goal if m else None
        if t > s.next: s.look = r.gaze() if s.look is None and g.random() < .4 else None; s.next = t + g.uniform(1.5, 5)
        p = me.eye() if s.look is None or s.todo or a.mouth > .1 else s.look; h = a.eye(); w = np.arctan2(p[1] - h[1], p[0] - h[0]); w = (w - a.yaw + np.pi) % (2 * np.pi) - np.pi; a.yaw += np.clip(w * 4, -2.5, 2.5) * dt; z = np.arctan2(p[2] - h[2], np.hypot(p[0] - h[0], p[1] - h[1])); a.pitch += np.clip((z - a.pitch) * 4, -2, 2) * dt
        r.follow(a, dt, v > 0); r.stride(a, v, dt); a.smile += (float(t < s.sm) - a.smile) * min(1, dt / .15); q = t - s.nodt; a.nod = .22 * np.sin(q / .35 * np.pi) ** 2 if 0 < q < .7 else 0.
        s.blink = blink(a, t, s.blink, g); a.face()


def blink(a, t, nxt, g):
    """まばたき：およそ 4秒に1回・0.2秒"""
    q = t - nxt; a.lid = float(np.clip(1.6 * np.sin(np.pi * q / .2), 0, 1)) if 0 < q < .2 else 0.; return t + g.exponential(3) + 1 if q > .2 else nxt
