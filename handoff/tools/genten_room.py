"""genten_room — AnaPlex が暮らす 3Dの部屋（ハーネスの側。みわ 01-01 01:10・08:53）。CPU だけで描いて鳴らす。GPU は使わない
  決まり：見える物と聞こえる物は 必ず同じ出来事から出す（雨脚と雨音・木の揺れと風の音・小鳥の動きと さえずり・モニターの絵と左右のスピーカー）。時間は 実際の速さ。時刻は 既定で この PC の時計
  R = Room(seed)  R.tick() で 1歩（10.67ms）すすむ ⇒ 左右の耳の音 [256, 2]（24kHz）。4歩ごとに R.look(向きの並び) で その点の色
  体：R.x R.y 場所・R.yaw R.pitch 首・R.gx R.gy 見る点（首からのずれ、度）。R.walk(前, 横)・R.turn(左, 上)
  窓の外：天気（晴れ・雲・雨・風）は ゆっくり でたらめに移る。鳥は 昼で 雨でない時だけ。虫は 夕方から夜・雨でない時。小鳥は ときどき 窓の縁へ来て さえずる
  モニター：R.monitor ＝ 絵と音を出す物（Pictures.frame(t) ⇒ [h,w,3]・sound(n) ⇒ [n,2]）。File(動画) か、無ければ 真っ黒
  音の大きさ：耳ごとに 音の元までの距離で決まる（近いほど大きい）＋ 頭の陰（反対の耳は 高い音が弱い）。⚠️ 左右の時間差は 入れていない【C】（網の1周 1.067ms より短い）
  体（アバター、genten_avatar）：首（R.yaw・R.pitch）と体（R.body.byaw）は別。下を見ると 自分の体が見える。鏡（y＝0 の壁）に 自分の顔が映る。自分の頭は じかには見えない
  触る：R.point(点) で 近い方の腕を伸ばす。R.toy（けんばん。交換式 ＝ 形・触った時・音 を ひと組）は 触れた時に 1度鳴って沈む。緑の玉は 体で押すと転がる。小鳥は 速く近づくと 逃げる
  話す：R.voice(波形, 出した音) ＝ 自分の口から（すぐ近くなので 大きい）。口が開く。返し手が居れば（R.partner）返事が来る
  ⚠️ 風・雨・鳥・虫は 計算で作った音【C】。本物の録音に替えられる（Src に波形を渡す）
"""
import ctypes, hashlib, os, subprocess, tempfile, time
import numpy as np
import genten_avatar as AV
SR, HOP, DT = 24000, 256, 256 / 24000; HERE = os.path.dirname(os.path.abspath(__file__))
BX = np.dtype([("lo", "f4", 3), ("hi", "f4", 3), ("c", "f4", 3), ("tex", "i4")]); SP = np.dtype([("p", "f4", 3), ("r", "f4"), ("c", "f4", 3)])
SIZE = np.array([5, 4, 2.6], "f4"); WIN = np.array([1.2, 3.2, .9, 2.1], "f4"); SPK = np.array([(4.6, 2.92, .95), (4.6, .47, .95)])       # 左・右のスピーカー（モニターに向いて）


def lib():
    src = os.path.join(HERE, "genten_room.c"); so = os.path.join(tempfile.gettempdir(), f"genten_room_{hashlib.sha1(open(src, 'rb').read()).hexdigest()[:12]}_{os.getuid()}.so")
    if not os.path.exists(so): subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so + "_", src, "-lm"], check=True); os.replace(so + "_", so)
    return ctypes.CDLL(so)


def furniture():
    a, k = (.5, .35, .2), (.12, .12, .13); return np.array([((4.86, .9, .95), (4.93, 2.5, 1.85), (.05, .05, .06), 1), ((4.6, .6, 0), (4.98, 2.8, .5), (.45, .32, .2), 0), ((4.62, .35, .5), (4.9, .6, 1.1), k, 0), ((4.62, 2.8, .5), (4.9, 3.05, 1.1), k, 0),
        ((1.9, 1.7, .38), (2.9, 2.4, .43), (.7, .5, .3), 0), ((1.95, 1.75, 0), (2., 1.8, .38), a, 0), ((2.8, 1.75, 0), (2.85, 1.8, .38), a, 0), ((1.95, 2.3, 0), (2., 2.35, .38), a, 0), ((2.8, 2.3, 0), (2.85, 2.35, .38), a, 0),
        ((3.75, 3.5, 0), (4.4, 3.95, 1.7), (.55, .4, .28), 0), ((3.8, 3.47, 1.2), (4., 3.5, 1.55), (.75, .2, .2), 0), ((4.05, 3.47, 1.2), (4.15, 3.5, 1.6), (.2, .35, .7), 0), ((3.3, .15, 0), (3.75, .6, .45), (.85, .55, .2), 0), ((2.2, .02, 0), (3.1, .36, .6), (.5, .36, .24), 0), ((1.15, 3.88, .84), (3.25, 4., .9), (.9, .88, .84), 0)], BX)


MIR = np.array([.85, 1.95, .25, 1.95], "f4")     # 鏡：y＝0 の壁の x0 x1 z0 z1


class Keys:
    """けんばん（交換式の楽器の 1つめ）：8つの色つきの板。触れると 沈んで鳴る。ほかの楽器は boxes・hit・tick を 同じ形で作って R.toy に入れる"""
    name = "ピアノ"; HZ = 261.63 * 2. ** (np.array([0, 2, 4, 5, 7, 9, 11, 12]) / 12)
    def __init__(s): s.dn = np.zeros(8); s.src = Src((2.65, .2, .66)); s.held = [None, None]
    def center(s, k): return np.array([3.05 - .1 * (k + .5), .2, .665])       # 前に立つと ドが左
    def boxes(s):
        c = ((.9, .25, .2), (.95, .55, .15), (.95, .85, .2), (.35, .75, .3), (.25, .7, .8), (.25, .4, .85), (.55, .35, .8), (.95, .5, .7)); return [((2.955 - .1 * k, .06, .6), (3.045 - .1 * k, .34, .665 - .035 * s.dn[k]), c[k], 0) for k in range(8)]
    def hit(s, tip, hand, log):
        k = int((3.05 - tip[0]) // .1) if .04 < tip[1] < .4 and .5 < tip[2] < .7 and 2.25 < tip[0] <= 3.05 else None
        if k is not None and k != s.held[hand]: n = int(SR * 1.1); x = np.arange(n) / SR; f = s.HZ[k]; s.src.add((sum(a * np.sin(2 * np.pi * f * h * x) * np.exp(-x * (3 + 2.5 * h)) for h, a in ((1, .3), (2, .12), (3, .06), (4, .03))) * np.minimum(1, x / .004)).astype(np.float32)); log("けんばん", ("ド", "レ", "ミ", "ファ", "ソ", "ラ", "シ", "高いド")[k])
        s.held[hand] = k
    def tick(s, dt): d = np.zeros(8); [d.__setitem__(k, 1.) for k in s.held if k is not None]; s.dn += np.clip(d - s.dn, -dt / .12, dt / .03)


class Src:
    """音の元1つ：場所と、鳴る波形の列（add で 今から足す）"""
    def __init__(s, pos): s.pos = np.array(pos, float); s.q = np.zeros(0, np.float32); s.lp = np.zeros(2); s.g = None
    def add(s, w, at=0):
        n = at + len(w)
        if n > len(s.q): s.q = np.concatenate([s.q, np.zeros(n - len(s.q), np.float32)])
        s.q[at:n] += w
    def take(s, n): o = np.zeros(n, np.float32); m = min(n, len(s.q)); o[:m] = s.q[:m]; s.q = s.q[m:]; return o


class Noise:
    """帯を切った雑音を 切れ目なく出す（くり返しが聞こえないよう 長さの違う 2本を混ぜる）"""
    def __init__(s, g, lo, hi, slope=0.):
        s.b, s.i = [], [0, 0]
        for n in (SR * 7 + 311, SR * 11 + 97): f = np.fft.rfftfreq(n, 1 / SR); a = np.where((f > lo) & (f < hi), np.maximum(f, 20.) ** slope, 0); x = np.fft.irfft(a * np.exp(2j * np.pi * g.random(len(f))), n); s.b.append((x / x.std()).astype(np.float32))
    def take(s, n):
        o = 0
        for k in (0, 1): o = o + np.take(s.b[k], np.arange(s.i[k], s.i[k] + n), mode="wrap"); s.i[k] = (s.i[k] + n) % len(s.b[k])
        return o * .707


def chirp(f, a, d): n = len(f); return (np.sin(2 * np.pi * np.cumsum(f) / SR) * a).astype(np.float32)


def song(g, kind):
    """さえずり1回 ⇒ 波形と、声を出している時刻の並び（くちばしの動きに使う）"""
    o, t = np.zeros(int(SR * 2.6), np.float32), 0.; on = []; f0 = (3900, 3000, 5200)[kind] * g.uniform(.94, 1.06)
    for k in range((int(g.integers(4, 8)), int(g.integers(2, 4)), int(g.integers(5, 10)))[kind]):
        d = (.09, .32, .06)[kind] * g.uniform(.85, 1.15); n = int(SR * d); x = np.linspace(0, 1, n); e = np.sin(np.pi * x) ** .6
        f = (f0 * (1 + .28 * np.sin(np.pi * x * 1.5) * (1 if k % 2 else -.6)), f0 * (np.where(x < .55, 1., .78) + .02 * np.sin(40 * x)), f0 * (1.25 - .5 * x))[kind]; i = int(t * SR); o[i:i + n] += chirp(f, e, d) * .5; on.append((t, t + d)); t += d + (.07, .11, .05)[kind] * g.uniform(.8, 1.3)
    return o[:int(t * SR)], on


def bell(g):
    """虫（鈴のように 震えて鳴く）1回"""
    d = g.uniform(1.6, 3.2); n = int(SR * d); x = np.arange(n) / SR; e = np.minimum(1, np.minimum(x / .15, (d - x) / .5)); return (np.sin(2 * np.pi * g.uniform(3900, 4400) * x) * (.5 + .5 * np.sin(2 * np.pi * g.uniform(26, 32) * x)) * e * .5).astype(np.float32)


class Black:
    on = 0.
    def frame(s, t): return np.zeros((90, 160, 3), np.uint8)
    def sound(s, n): return np.zeros((n, 2), np.float32)


class File:
    """動画の束を 順に流す（この PC の中のファイル。1度だけ見せる）"""
    on = 1.
    def __init__(s, files, w=320, h=180): s.f, s.w, s.h, s.k = list(files), w, h, -1; s.next()
    def next(s):
        s.k += 1; s.V = s.A = None; s.i = -1; s.im = np.zeros((s.h, s.w, 3), np.uint8)
        if s.k >= len(s.f): s.on = 0.; return
        r = lambda a, o: subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", s.f[s.k], *a, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=o); s.t0 = None
        s.V = r(["-map", "0:v:0", "-vf", f"fps=24,scale={s.w}:{s.h}:force_original_aspect_ratio=decrease,pad={s.w}:{s.h}:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "rgb24"], s.w * s.h * 3); s.A = r(["-map", "0:a:0", "-ac", "2", "-ar", str(SR), "-f", "s16le"], 1 << 16)
    def frame(s, t):
        if s.V is None: return s.im
        s.t0 = t if s.t0 is None else s.t0
        while s.i < int((t - s.t0) * 24):
            b = s.V.stdout.read(s.w * s.h * 3)
            if len(b) < s.w * s.h * 3: s.next(); return s.im
            s.im = np.frombuffer(b, np.uint8).reshape(s.h, s.w, 3); s.i += 1
        return s.im
    def sound(s, n):
        b = s.A.stdout.read(n * 4) if s.A else b""; b = b + b"\0" * (n * 4 - len(b)); return np.frombuffer(b, np.int16).reshape(n, 2).astype(np.float32) / 32768


class Room:
    def __init__(s, seed=0, hour=None, monitor=None, L=None, body=None):
        s.g = g = np.random.default_rng([seed, 101]); s.L = L or lib(); s.t, s.k = 0., 0; s.hour0 = hour; s.t_wall = time.time(); s.monitor = monitor or Black(); s.B = furniture(); s.S = np.array([((2.3, 2., .53), .1, (.85, .15, .12)), ((2.65, 2.15, .5), .07, (.95, .8, .2)), ((1.2, 3.1, .18), .18, (.2, .6, .35))], SP)
        s.body = body or AV.ana(); s.partner = None; s.g2 = np.random.default_rng([seed, 102]); s.toy = Keys(); s.gx = s.gy = 0.; s.body.x, s.body.y, s.body.yaw, s.body.byaw, s.body.pitch = .8, 2.2, -.1, -.1, -.08; s.ball = np.zeros(2); s.bsrc = Src((1.2, 3.1, .18)); s.mouths = {}; s.next_bl = 2.; s.want = [None, None]; s.hv = np.zeros(2); s.v = 0.; s.moved = 0.; s.shut = 0.; s.lock = __import__('threading').Lock(); s.cloud, s.rain, s.wind = g.uniform(0, .5), 0., g.uniform(.1, .4); s.goal = (s.cloud, 0., s.wind); s.next_w = g.uniform(120, 400); s.gust = 0.; s.sway = 0.
        s.out = Src((2.2, 4.3, 1.5)); s.sill = Src((2.2, 4.05, 1.)); s.ins = [Src((x, 4.3, .8)) for x in (.6, 3.8)]; s.spk = [Src(p) for p in SPK]; s.nw, s.nr = Noise(g, 60, 900, -.9), Noise(g, 900, 9000, -.25); s.bird, s.next_b, s.next_v, s.next_i = None, g.uniform(3, 12), g.uniform(30, 90), [g.uniform(0, 4), g.uniform(0, 4)]; s.log = []
        q = np.random.default_rng(5); s.tree = [(np.array([x + q.normal(0, .55), 9 + q.normal(0, .5), z + q.normal(0, .55)]), q.uniform(.35, .7), np.array([.16, .42, .14]) * q.uniform(.8, 1.35)) for x, z in ((-.6, 2.6), (.2, 3.2), (6.2, 2.4)) for _ in range(9)] + [(np.array([x, 9.2, z]), .16, np.array([.35, .25, .17])) for x in (-.2, 6.2) for z in np.arange(-.6, 2.3, .22)]

    # ---- 時刻と天気 ----
    def hour(s): return (s.hour0 + s.t / 3600) % 24 if s.hour0 is not None else (lambda q: q.tm_hour + q.tm_min / 60 + q.tm_sec / 3600)(time.localtime(s.t_wall + s.t))
    def weather(s, cloud=None, rain=None, wind=None, sec=120.): s.goal = tuple(a if b is None else b for a, b in zip(s.goal, (cloud, rain, wind))); s.tau = sec / 3; s.log.append((round(s.t, 1), "天気", s.goal))
    def sky(s):
        a = (s.hour() - 6) / 12 * np.pi; up = max(0., np.sin(a)); d = float(np.clip(up * 2.2, 0, 1)); c = np.array([.45 * d + .02, .65 * d + .03, .95 * d + .07]); w = np.exp(-((up - .12) / .1) ** 2) * (1 - s.cloud); c = c * (1 - .5 * w) + np.array([.95, .5, .3]) * .5 * w; g = c.mean(); c = c * (1 - .8 * s.cloud) + g * .8 * s.cloud
        v = np.array([np.cos(a) * .7, .75, .35 + .75 * up]); v /= np.linalg.norm(v); L = float(np.clip(d * (1 - .45 * s.cloud) + .03, 0, 1)); return c * (1 - .25 * s.rain), np.r_[v, 1.3 * d * max(0, 1 - 1.4 * s.cloud)], L

    # ---- 体 ----
    NAMES = dict(鳥="とり", 雨="あめ", 窓="まど", モニター="テレビ", 玉="ボール", 楽器="ピアノ", 鏡="かがみ")
    x = property(lambda s: s.body.x, lambda s, v: setattr(s.body, "x", v)); y = property(lambda s: s.body.y, lambda s, v: setattr(s.body, "y", v)); yaw = property(lambda s: s.body.yaw, lambda s, v: (setattr(s.body, "yaw", v), setattr(s.body, "byaw", v))); pitch = property(lambda s: s.body.pitch, lambda s, v: setattr(s.body, "pitch", v)); z = property(lambda s: float(s.body.eye()[2]))
    def turn(s, left=0., up=0.): s.body.yaw += left; s.body.pitch = float(np.clip(s.body.pitch + up, -1.4, .7))
    def free(s, a, x, y):
        q = .22; o = [b for b in (s.body, s.partner.a if s.partner else None) if b is not None and b is not a]
        return q < x < SIZE[0] - q and q < y < SIZE[1] - q and not any(b["lo"][0] - q < x < b["hi"][0] + q and b["lo"][1] - q < y < b["hi"][1] + q and b["lo"][2] < 1. for b in s.B) and not any(np.hypot(x - b.x, y - b.y) < min(.42, np.hypot(a.x - b.x, a.y - b.y) + 1e-9) for b in o)
    def move(s, a, dx, dy):
        x, y = a.x + dx, a.y + dy
        if s.free(a, x, y): a.x, a.y = x, y
        elif s.free(a, x, a.y): a.x = x
        elif s.free(a, a.x, y): a.y = y
        else: return False
        e = s.S[2]["p"][:2] - (a.x, a.y); n = np.hypot(*e)          # 玉を押す
        if n < .36: v = np.hypot(dx, dy) / DT; s.ball += e / (n + 1e-6) * max(0, v * 1.5 - s.ball @ e / (n + 1e-6)); q = s.S[2]["p"][:2] + e / (n + 1e-6) * (.36 - n); s.S[2]["p"][:2] = q if s.room_for(q) else s.S[2]["p"][:2]; s.kick(v)
        return True
    def room_for(s, q): return all(.18 < q[k] < SIZE[k] - .18 for k in (0, 1)) and not any(all(c["lo"][j] - .17 < q[j] < c["hi"][j] + .17 for j in (0, 1)) and c["lo"][2] < .34 for c in s.B)
    def kick(s, v):
        if s.t - getattr(s, "tk", -9) > .25 and v > .1: n = int(SR * .3); x = np.arange(n) / SR; s.bsrc.add((np.sin(2 * np.pi * (150 * x + 4 * (1 - np.exp(-x * 30)))) * np.exp(-x * 16) * min(.5, .2 + .25 * v)).astype(np.float32)); s.log.append((round(s.t, 2), "玉が鳴った", None))
        s.tk = s.t
    def walk(s, fwd=0., left=0.):
        c, q = np.cos(s.yaw), np.sin(s.yaw); x, y = s.x, s.y; s.move(s.body, fwd * c - left * q, fwd * q + left * c); s.moved += np.hypot(s.x - x, s.y - y)
    def follow(s, a, dt, go):
        """体は 首についてくる：首が 体から 1.1 より回れば 引っぱられ、歩く時は そろう"""
        e = (a.yaw - a.byaw + np.pi) % (2 * np.pi) - np.pi; a.yaw = a.byaw + np.clip(e, -1.1, 1.1) if abs(e) < 1.4 else a.byaw + e; a.byaw += np.clip(e * 5, -4, 4) * dt if go else np.sign(e) * max(0, abs(e) - .75) * 6 * dt
    def stride(s, a, v, dt): a.amp += (min(.55, v * .8) - a.amp) * min(1, dt / .12); a.step += dt * (2.5 + 7 * v)
    def point(s, p, hand=None):
        """腕を 点へ伸ばす（None で下ろす）"""
        if p is None: s.want = [None, None]; return
        b = s.body; l = (np.array(p)[:2] - (b.x, b.y)) @ np.array([-np.sin(b.byaw), np.cos(b.byaw)]); h = (0 if l > 0 else 1) if hand is None else hand; s.want[h] = np.array(p, float); s.want[1 - h] = None if hand is None else s.want[1 - h]
    def say(s, a, x, text=None): q = s.mouths.setdefault(id(a), (a, Src(a.eye()))); q[1].add(np.asarray(x, np.float32) * .3); return q
    def voice(s, x, text="あ"):
        """自分の声"""
        s.say(s.body, x, text); s.log.append((round(s.t, 2), "Ana の声", text))
        if s.partner: s.partner.heard(text, s.t + len(x) / SR)
    def gaze(s):
        """いま見ている所（名前の付く物が 見る点の 12度以内にあれば その場所）"""
        return s._gaze()[1]
    def seeing(s, all=False): q = s._gaze()[0]; return q if all else s.NAMES.get(q)
    def _gaze(s):
        e = s.body.eye(); d = s.rays(np.zeros(1), np.zeros(1))[0]; L = s.sky()[2]; c = [("相手", s.partner.a.eye(), 11) if s.partner else None, ("モニター", (4.86, 1.7, 1.4), 20) if s.monitor.on > .2 else None, ("玉", s.S[2]["p"], 10), ("玉", s.S[0]["p"], 7), ("楽器", (2.65, .2, .63), 14), ("鏡", (1.4, 0, 1.1), 20), ("雨" if s.rain > .15 else "窓", (2.2, 4., 1.5), 20)]; c = ([("鳥", s.sill.pos, 9)] if s.bird and s.t > s.bird["t0"] + .8 and s.t < s.bird["end"] else []) + [q for q in c if q]; best = (None, None); m = 1.
        for n, p, w in c: v = np.array(p, float) - e; a = np.degrees(np.arccos(np.clip(v @ d / np.linalg.norm(v), -1, 1))) / w; best, m = ((n, np.array(p, float)), a) if a < m else (best, m)
        return best

    # ---- 1歩 ----
    def tick(s):
        g = s.g; dt = DT; s.t += dt; s.k += 1; s.live(dt); tau = getattr(s, "tau", 60.); s.cloud, s.rain, s.wind = (a + (b - a) * dt / tau for a, b in zip((s.cloud, s.rain, s.wind), s.goal)); L = s.sky()[2]
        if s.t > s.next_w: c = g.random(); s.weather(*((g.uniform(0, .4), 0., g.uniform(.05, .5)) if c < .5 else (g.uniform(.5, .95), 0., g.uniform(.2, .7)) if c < .7 else (g.uniform(.85, 1), g.uniform(.3, 1), g.uniform(.2, 1))), sec=g.uniform(60, 240)); s.next_w = s.t + g.uniform(240, 900)
        s.gust += (-s.gust + g.normal(0, 9)) * dt / 1.6; f = max(0., s.wind * (1 + .5 * s.gust)); s.sway = .9 * s.sway + .1 * f * np.sin(2 * np.pi * .45 * s.t + .6 * np.sin(s.t * .9))
        fine, day = s.rain < .12, L > .2; w = s.nw.take(HOP) * .055 * f + s.nr.take(HOP) * .03 * max(0, s.rain - .03) ** .7
        if s.rain > .05 and g.random() < s.rain * .5: n = int(SR * .012); i = int(g.integers(HOP - 1)); s.out.add((g.normal(0, 1, n) * np.exp(-np.arange(n) / 50) * g.uniform(.02, .07)).astype(np.float32), i)
        if s.t > s.next_b:
            if fine and day and s.bird is None: o, _ = song(g, int(g.integers(3))); s.out.add(o * g.uniform(.03, .09)); s.log.append((round(s.t, 1), "外でさえずり", None))
            s.next_b = s.t + g.exponential(7) + 2
        for i, q in enumerate(s.ins):
            if s.t > s.next_i[i]:
                if fine and L < .3: q.add(bell(g) * .05)
                s.next_i[i] = s.t + g.uniform(2.2, 5)
        s.visit(g, fine and day); me = s.mouths.get(id(s.body)); ear = np.zeros((HOP, 2)); m = s.monitor.sound(HOP) * .35 * s.monitor.on
        for q, x in [(s.out, s.out.take(HOP) + w), (s.sill, s.sill.take(HOP))] + [(q, q.take(HOP)) for q in s.ins] + [(q, m[:, i]) for i, q in enumerate(s.spk)] + [(q, q.take(HOP)) for q in (s.bsrc, s.toy.src)] + [(q, s.talk(a, q)) for a, q in s.mouths.values()]: ear += s.hear(q, x, glass=q in (s.out, s.sill, *s.ins))
        return ear.astype(np.float32)

    def live(s, dt):
        """体・返し手・玉・楽器の 1歩"""
        b = s.body; b.t = s.t; s.v += (s.moved / dt - s.v) * .2; s.moved = 0.; s.follow(b, dt, s.v > .15); s.stride(b, s.v, dt); s.next_bl = AV.blink(b, s.t, s.next_bl, s.g2); b.lid = max(b.lid, s.shut)      # shut：網が自分で閉じる（まぶたの出口）
        for h in (0, 1):
            if s.want[h] is not None: b.reach[h] = s.want[h] if b.reach[h] is None or b.arm[h] < .05 else b.reach[h] + (s.want[h] - b.reach[h]) * min(1, dt / .05)
            b.arm[h] += np.clip(float(s.want[h] is not None) - b.arm[h], -dt / .25, dt / .2)
        b.P = b.parts(0, True); b.face()
        for h in (0, 1): s.toy.hit(b.tip[h] if b.arm[h] > .6 and s.want[h] is not None else np.full(3, 9.), h, lambda n, k: s.log.append((round(s.t, 2), n, k)))
        s.toy.tick(dt)
        if s.partner: s.partner.tick(dt); s.partner.a.P = s.partner.a.parts(1)
        p, v = s.S[2]["p"], s.ball; n = np.hypot(*v)
        if n > .01:
            for k in (0, 1):
                q = p.copy(); q[k] += v[k] * dt; bad = not s.room_for(q)
                if bad: s.kick(abs(v[k])); v[k] *= -.6
                else: p[k] = q[k]
            v *= np.exp(-dt / 1.1)
        s.bsrc.pos = np.array(p, float); c = s.bird
        if c and s.v > .45 and c["t0"] + 1.2 < s.t < c["end"] and np.hypot(s.x - s.sill.pos[0], s.y - s.sill.pos[1]) < 1.2: c["end"] = s.t; s.log.append((round(s.t, 2), "小鳥が逃げた", None))
    def talk(s, a, q):
        x = q.take(HOP); q.pos = a.neck() + np.array([4.5, 0, 1.5]) * a.px @ a.headR(); e = float(np.sqrt((x ** 2).mean())) / .3; a.peak = max(getattr(a, 'peak', .05) * .9995, e, .05); m = min(1., (e / a.peak) ** .8); a.mouth += (m - a.mouth) * (.6 if m > a.mouth else .4); return x      # 声の大きさ ÷ その人の いつもの大きい声

    def hear(s, q, x, glass):
        c, n = np.cos(s.yaw), np.sin(s.yaw); r = np.array([n, -c, 0]); h = s.body.neck() + np.array([0, 0, .15]); v = q.pos - h; a = float(v @ r / max(np.linalg.norm(v), .1)); o = np.empty((HOP, 2)); G = []; from_ = lambda y, z, k: _lp(y, z, k)
        for e, sg in ((0, -1), (1, 1)):
            d = np.linalg.norm(q.pos - (h + sg * .09 * r)); G.append((.8 if glass else 1.) / max(d, .25) * (1 + .3 * sg * a)); y, q.lp[e] = from_(x, q.lp[e], .27); m = .75 * max(0., -sg * a); o[:, e] = x * (1 - m) + y * m
        q.g = G if q.g is None else q.g; u = np.linspace(0, 1, HOP, endpoint=False)[:, None]; o *= np.array(q.g) * (1 - u) + np.array(G) * u; q.g = G; return o

    def visit(s, g, ok):
        """小鳥が 窓の縁へ来る：飛んで来る 1.2秒 → 跳ねる・さえずる → 飛び去る。雨や夜なら 来ない・いれば 去る"""
        b = s.bird
        if b is None:
            if s.t > s.next_v and ok: s.bird = dict(t0=s.t, end=s.t + g.uniform(9, 25), x=g.uniform(1.45, 2.95), kind=int(g.integers(3)), sing=s.t + g.uniform(1.8, 3), on=[], hop=s.t + 1.5, dx=0., face=1.); s.log.append((round(s.t, 1), "小鳥が窓へ来た", None))
            elif s.t > s.next_v: s.next_v = s.t + g.uniform(20, 60)
            return
        if not ok: b["end"] = min(b["end"], s.t)
        if s.t > b["end"] + 1.: s.bird = None; s.next_v = s.t + g.exponential(70) + 25; s.sill.q = s.sill.q[:0]; return
        if s.t > b["hop"] and s.t < b["end"]: b["hop"] = s.t + g.exponential(1.2) + .4; b["dx"] = g.uniform(-.09, .09); b["x0"], b["th"] = b["x"], s.t; b["x"] = float(np.clip(b["x"] + b["dx"], 1.35, 3.05)); b["face"] = np.sign(b["dx"]) or 1.
        if s.t > b["sing"] and s.t < b["end"] - 1: o, on = song(g, b["kind"]); s.sill.add(o * .14); b["on"] = [(s.t + p, s.t + q) for p, q in on]; b["sing"] = s.t + len(o) / SR + g.uniform(1.2, 4); s.log.append((round(s.t, 1), "窓の小鳥がさえずる", None))

    def outside(s):
        o = [(p + np.array([s.sway * .5 * max(0, p[2] - .3) / 3, 0, 0]), r, c) for p, r, c in s.tree]; b = s.bird
        if b:
            a = np.clip((s.t - b["t0"]) / 1.2, 0, 1); z = np.clip((s.t - b["end"]) / 1., 0, 1); u = (1 - a) ** 2 + z ** 2; h = np.clip((s.t - b.get("th", -9)) / .16, 0, 1); x = b.get("x0", b["x"]) * (1 - h) + b["x"] * h; p = np.array([x + 1.6 * u, 4.1 + 2.6 * u, .985 + .045 * np.sin(np.pi * h) + 1.3 * u]); sg = any(q <= s.t <= w for q, w in b["on"]); c = ((.75, .55, .3), (.45, .5, .62), (.85, .8, .3))[b["kind"]]; f = b["face"]; fly = u > .002; w = np.sin(s.t * 60) * .035 * fly
            s.sill.pos = p; o += [(p, .05, np.array(c)), (p + (-.055 * f, 0, .0), .028, np.array(c) * .7), (p + (.035 * f, -.01, .05 + .008 * sg), .032, np.array(c) * 1.1), (p + (.068 * f, -.012, .052 + .012 * sg), .010, np.array((.95, .6, .15))), (p + (.046 * f, -.04, .06), .0065, np.array((.02, .02, .02))), (p + (0, .02, .02 + w), .035, np.array(c) * .8)] + ([(p + (.066 * f, -.012, .038), .008, np.array((.95, .45, .1)))] if sg else [])
        return np.array([(tuple(p), r, tuple(c)) for p, r, c in o], SP)

    def look(s, D, eye=None):
        """D [点, 3] ＝ 光の向き ⇒ 色 [点, 3]（0〜1、明るさのまま）。eye を渡すと 外から見た図（人が見る用。網には渡さない）"""
        c, sun, L = s.sky(); s.lock.acquire(); T = s.monitor.frame(s.t); s.lock.release(); T = np.ascontiguousarray(T); O = s.outside(); D = np.ascontiguousarray(D, "f4"); o = np.empty_like(D); f = lambda x: np.ascontiguousarray(x, "f4"); p = lambda x: x.ctypes.data_as(ctypes.c_void_p); H = [s.body] + ([s.partner.a] if s.partner else []); P = [getattr(a, "P", None) if getattr(a, "P", None) is not None else a.parts(i, i == 0) for i, a in enumerate(H)]; n = np.cumsum([0] + [len(q) for q in P]); G = np.array([(*a.ball(), n[i], n[i + 1]) for i, a in enumerate(H)], AV.GR); P = np.concatenate(P).copy(); P["flag"] = P["flag"] & (-1 if eye is None else ~1); K = np.ascontiguousarray(np.stack([a.K for a in H])); B = np.concatenate([s.B, np.array(s.toy.boxes(), BX)]); A = [f(s.body.eye() if eye is None else eye), SIZE, WIN, f(sun), f(np.r_[c, s.cloud, s.rain, s.gust, s.t % 1000, L]), f([2.5, 2., 2.5, 1.5 * np.clip((.42 - L) * 6, 0, 1)])]
        s.L.cast(len(D), p(D), *map(p, A), p(B), len(B), p(s.S), len(s.S), p(O), len(O), p(T), T.shape[1], T.shape[0], ctypes.c_float(s.monitor.on), p(P), p(G), len(G), p(K), p(MIR), p(o)); o = np.nan_to_num(o); d = s.body.lid; return o if d <= 0 or eye is not None else o * (1 - d) + o.mean(0) * np.array([.12, .04, .03]) * d   # まぶたの裏

    def rays(s, u, v, f=300.):
        """画素（右 u・下 v）⇒ 光の向き。首の向き ＋ 見る点"""
        w, p = s.yaw - np.radians(s.gx), s.pitch + np.radians(s.gy); c, n, cp, sp = np.cos(w), np.sin(w), np.cos(p), np.sin(p); F = np.array([c * cp, n * cp, sp]); r = np.array([n, -c, 0]); U = np.cross(r, F); d = F + np.multiply.outer(np.asarray(u) / f, r) - np.multiply.outer(np.asarray(v) / f, U); return d / np.linalg.norm(d, axis=-1, keepdims=True)


class Eye:
    """目：見る点から離れるほど 間隔が広がる網膜（1px ×（1 ＋ 距離/40px）、587px まで。組み表_原点の形_案 §9）。体は 網の目の場所（u, v）の並びのまま 視野の同じ向きに置く（真ん中 ＝ 見る点）
    体の種類：輪郭の明暗 on/off 7割・明るさ（明・暗）1割5分・色（赤−緑・青−黄）1割5分。まわりの明るさに対する 濃淡で撃つ（明るい部屋でも 暗い部屋でも 同じ物は 同じくらい）"""
    def __init__(s, u, v, R0=40., far=587., na=256, form=None):
        """form：体を 真ん中からの距離へ どう配るか。"広い"＝01-01 に回した形（外へ寄りすぎ。決めの並びの 真ん中の 1/3 しか無い）・"決め"＝【み】12-20 19:58 の並び（1px ×（1＋距離/40px）、300px より外は 距離の2乗で疎に）・"人"＝人の網膜の比（Watson 2014、doi 10.1167/14.7.15、4方向の平均）。体の数は どれも同じ"""
        s.form = form = form or os.environ.get("EYE", "広い"); R0 = 5.5 if form == "人" else R0      # 5.5px ＝ 1.05度（1px ＝ 0.19度）
        K = np.log(1 + far / R0); s.nr, s.na = (191 if form == "人" else int(R0 * K) + 1), na; r = R0 * (np.exp(np.linspace(0, K, s.nr)) - 1); th = np.arange(na) / na * 2 * np.pi; s.U, s.V = np.multiply.outer(r, np.cos(th)), np.multiply.outer(r, np.sin(th)); x, y = 2 * np.asarray(u) - 1, 2 * np.asarray(v) - 1
        q = np.maximum(np.hypot(x, y), 1e-9); e = q * np.maximum(np.abs(x), np.abs(y)) / q; s.ri = np.minimum((e * (s.nr - 1)).round().astype(int), s.nr - 1) if form == "広い" else s.rings(r, e ** 2); s.ai = np.round(np.arctan2(y, x) / (2 * np.pi) * na).astype(int) % na; n = len(x)
        s.kind = np.random.default_rng(5).permutation(np.r_[np.arange(int(n * .7)) % 2, 2 + np.arange(int(n * .15)) % 2, 4 + np.arange(n - int(n * .7) - int(n * .15)) % 4])
    def rings(s, r, q):
        """並びの上の面積の割合 q（0〜1）⇒ 輪。輪ごとの体の数 ＝ 決めた密度 × 輪の面積"""
        if s.form == "人": d = np.degrees(np.arctan(r / 300)); P = ((.9851, 1.058, 22.14), (.9935, 1.035, 16.35), (.9729, 1.084, 7.633), (.996, .9932, 12.13)); D = np.mean([(a * (1 + d / b) ** -2 + (1 - a) * np.exp(-d / c)) for a, b, c in P], 0) / (1 + d / 41.03) * np.gradient(d, r) * np.sin(np.radians(d)); D[0] = 0
        else: D = (1 + r / 40) ** -2. * np.minimum(1, 300 / np.maximum(r, 1)) ** 2 * r
        n = D * np.gradient(r); c = np.cumsum(n) / n.sum(); return np.minimum(np.searchsorted(c, np.clip(q, 0, 1)), s.nr - 1)
    def blur(s, z, k):
        """並びの上で ならす（離れた所ほど 広く ならすのと同じ）"""
        c = np.cumsum(np.concatenate([z[:, -k:], z, z[:, :k]], 1), 1); c = np.concatenate([np.zeros_like(c[:, :1]), c], 1); z = (c[:, 2 * k + 1:] - c[:, :-2 * k - 1]) / (2 * k + 1); c = np.concatenate([np.repeat(z[:1], k, 0), z, np.repeat(z[-1:], k, 0)]); c = np.concatenate([np.zeros_like(c[:1]), np.cumsum(c, 0)]); return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    def see(s, room): s.raw = room.look(room.rays(s.U, s.V).reshape(-1, 3)).reshape(s.nr, s.na, 3); return s.raw
    def fire(s, raw):
        """⇒ 目の体ごとの強さ 0〜1"""
        g = raw.mean(2); m = s.blur(s.blur(g, 12), 12) + .01; c = s.blur(g, 1); e = (c - s.blur(g, 4)) / m; b = (c - m) / m; q = s.blur(raw, 2); rg = (q[..., 0] - q[..., 1]) / m; by = (q[..., 2] - (q[..., 0] + q[..., 1]) / 2) / m; o = np.stack([e / .25, -e / .25, b / .6, -b / .6, rg / .5, -rg / .5, by / .5, -by / .5]); return np.clip(o[s.kind, s.ri, s.ai], 0, 1).astype(np.float32)


class Ear:
    """耳：左右 × 40帯（40〜8000Hz、人の耳の並び）× n本（小さい音から撃つ〜大きい音でだけ撃つ）。直前 1024点（43ms）の強さ。左右の大きさの差は そのまま残す（片耳ずつ そろえ直さない）
    体の並び：網の耳の体 i ＝ 高さの順（低い → 高い）・左右は 1体おき（いまの網の入口の並びのまま）"""
    def __init__(s, n=800, lo=-13., hi=-1.):
        import genten_movie_in as I; s.fb = I.fbank().T.astype(np.float32); s.w = np.hanning(1025)[:-1].astype(np.float32); s.b = np.zeros((1024, 2), np.float32); s.n = n; s.lo, s.hi = lo, hi; i = np.arange(n); s.band, s.side = i * 40 // n, i % 2; m = n // 80; s.th = np.linspace(.05, .85, m)[(i // 2) % m]
    def hear(s, x):
        s.b = np.concatenate([s.b[len(x):], x]); P = np.abs(np.fft.rfft(s.b * s.w[:, None], axis=0)) ** 2; s.mel = np.log(P.T @ s.fb + 1e-7); return s.mel            # [左右, 40]
    def fire(s): z = np.clip((s.mel - s.lo) / (s.hi - s.lo), 0, 1.2); return np.clip((z[s.side, s.band] - s.th) / .2, 0, 1).astype(np.float32)


_LP = {}
def _lp(x, z, k):
    """1次の低い音だけ通す（scipy は使わない。arkhe の scipy は numpy と合わず 読めない、60 環境）"""
    if (k, len(x)) not in _LP: p = (1 - k) ** np.arange(len(x) + 1.); _LP[k, len(x)] = ((k * p[:-1])[:80], p[1:])
    h, p = _LP[k, len(x)]; y = np.convolve(x, h)[:len(x)] + z * p; return y, float(y[-1])


class EyeView:
    """人が見るための絵：目に届いた光（seen）と、目の体の撃ちから 絵に戻した物（back）。どちらも 網には渡さない"""
    def __init__(s, E, w=240, h=150, k=2.6):
        y, x = np.mgrid[0:h, 0:w]; X, Y = (x + .5 - w / 2) * k, (y + .5 - h / 2) * k; r = np.hypot(X, Y); ring = np.hypot(E.U, E.V)[:, 0]; s.E, s.w, s.h = E, w, h; s.i = np.clip(np.round(np.interp(r, ring, np.arange(E.nr))).astype(int), 0, E.nr - 1); s.j = np.round(np.arctan2(Y, X) / (2 * np.pi) * E.na).astype(int) % E.na; s.n = [[E.blur(s.grid(E.kind == q, 1.), k) for k in (1, 2, 4, 8, 16)] for q in range(8)]
    def grid(s, m, v): g = np.zeros((s.E.nr, s.E.na), np.float32); np.add.at(g, (s.E.ri[m], s.E.ai[m]), v if np.isscalar(v) else v[m]); return g
    def seen(s, raw): return (np.clip(raw[s.i, s.j], 0, 1) ** (1 / 1.9) * 255).astype(np.uint8)
    def back(s, f):
        """明るさの体・色の体・輪郭の体の撃ちを それぞれの場所で ならし、明るさ＋色＋輪郭 に足し合わせる（まわりの明るさ そのものは 目が捨てるので 灰色を土台にする）"""
        B = s.E.blur; g = []
        for q in range(8):      # 体が まばらな所は まわりの広い範囲から
            z = s.grid(s.E.kind == q, f); o = None
            for k, c in zip((16, 8, 4, 2, 1), s.n[q][::-1]): x = B(z, k) / np.maximum(c, 1e-6); o = x if o is None else np.where(c * (2 * k + 1) ** 2 > 1.5, x, o)
            g.append(o)
        b = (g[2] - g[3]) * .6 + (g[0] - g[1]) * .25; rg, by = (g[4] - g[5]) * .5, (g[6] - g[7]) * .5; G = 1 + b; c = np.stack([G + rg / 2 - by / 3, G - rg / 2 - by / 3, G + by * 2 / 3], -1); return (np.clip(c * .32, 0, 1)[s.i, s.j] ** (1 / 1.9) * 255).astype(np.uint8)
