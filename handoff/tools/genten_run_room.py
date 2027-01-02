"""genten_run_room — 網を 3Dの部屋の体（Ana）につないで暮らさせる（みわ 01-01。組み表_部屋_案）。学びは 一度も止めない・片方の感覚だけにもしない【み】08:53
  使い方：python3 genten_run_room.py [分 10] [乱数 0]   SMALL=1 なら 小さい網を CPU で（通しの確かめ）。TOI=0 で 案7・HIPK=0 で 海馬の戻りをそろえない・DAY=13.5 で 時刻を決める（無ければ この PC の時計）・FAKE=1 で VOICEVOX を使わない・HARE=1 で ずっと晴れ・目の体は 人の網膜の比に配る（EYE=広い で 01-01 までの形）・視線の核（上丘の役）つき（CORE=0 で 無し）・SPREAD=1 で 撃ちの目標を 体ごとに散らす（書き先に _散）・ELEM=12 で 焼き直した素子 v12（書き先に _素12）。書き先は 形ごとに別
  見る：回している間 http://127.0.0.1:8770/room（部屋）・http://127.0.0.1:8770（発火）。終わったら ~/genten_out/room_…/ の 部屋.mp4・見る.html・結果.txt（VIEW=0 で 見る窓を切る）
  時計は 網の側：網の 1歩が 10.67ms より遅ければ 部屋も 同じだけ ゆっくり流れる（音も絵も 網から見れば 実際の速さ）。この PC のスピーカーからは 音を出さない
  守り：GPU は 1歩ごとに待って休む・見張り（genten_guard）・遅くなったら／撃ちが跳ねたら 止まる。終わりの姿は net.pt（もう一度回すと 続きから。FRESH=1 で 始めから）。5分ごとに 途中.pt を残し、落ちた時は 同じ物をもう一度貼ると 残りの分だけ回す（落ちた所までの 撃ちの記録は 無い）
  読むもの（暮らしの中の撃ちを 書き留めるだけ。組み表_部屋_案 §5）：出来事のあとの 誤差の撃ち・同じ出来事が来た時に 奥が似るか・自分で目を動かした時と 外が動いた時の差・一斉の撃ち
"""
import os, sys, time, io, shutil, subprocess, wave
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k_] = "4"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import genten_read_room as RR, genten_net_try as G, genten_net_gpu as B, genten_film, genten_room as M, genten_avatar as AV, genten_body as BD
A = sys.argv[1:] + [None] * 2; MIN, sd = float(A[0] or 10), int(A[1] or 0); ev = os.environ.get; SMALL = "SMALL" in os.environ; CORE = ev('CORE', '1') != '0'; EYE = ev('EYE', '人'); SPREAD = ev('SPREAD', '0') != '0'; ELEM = ev('ELEM', '11'); TOI, HIPK = int(ev("TOI", 1)), int(ev("HIPK", 20)); DUTY = float(ev("ANAPLEX_DUTY", ".85")); dev = "cpu" if SMALL else "cuda"; st = 1000 / G.STEP; KEEP = int(float(ev('KEEP', 5)) * 60 * st)      # 途中.pt を残す間（分）
O = os.path.join(os.path.expanduser("~"), "genten_out", f"room_{'small' if SMALL else 'big'}_{'案8' if TOI else '案7'}_{sd}_目{EYE}{'_核' if CORE else ''}{'_散' if SPREAD else ''}{'' if ELEM == '11' else '_素' + ELEM}"); os.makedirs(O, exist_ok=True); LOG = open(f"{O}/結果.txt", "a"); G.Net.kap *= 1 / 30; torch.set_num_threads(2 if SMALL else 4)
OUT = (("声", 840), ("見る点", 64), ("まぶた", 16), ("首", 64), ("キーとマウス", 136)) + ((("視線の核", 256),) if CORE else ()); FORM = dict(try_=("r0", "tg", "lf", "s1") + (("gz",) if CORE else ()) + (("sd",) if SPREAD else ()), nearP=3, toI=TOI, entI=0, hipK=HIPK, outs=OUT, npz=os.path.join(HERE, f'../data/genten_elem_v{ELEM}.npz'))
def P(*a, **k): x = " ".join(map(str, a)); print("\r" + x + " " * 20, flush=True); LOG.write(x + "\n"); LOG.flush()
try: import PIL.Image, PIL.ImageDraw
except ImportError: sys.exit("絵を描く部品（Pillow）が ありません。 sudo apt install python3-pil を入れてから もう一度")
GD = None if SMALL else B.the_guard()
if not SMALL:
    if not torch.cuda.is_available(): sys.exit("GPU が見えません")
    import torch._inductor.config as _ic; _ic.assert_indirect_indexing = False
    f_, t_ = torch.cuda.mem_get_info()
    if f_ < 7 * 2**30: sys.exit("GPU の空きが 7GiB より少ないので始めません（ほかの物を閉じてから もう一度）")


class Cam:
    """人が見るための窓：外からの図と Ana の目の高さ。見ている人がいる時と、録る分（1秒に約6枚）だけ描く。網には渡さない"""
    W, H = 480, 270
    def __init__(s, R, path):
        s.R = R; y, x = np.mgrid[0:s.H, 0:s.W]; s.x, s.y = x.ravel() + .5 - s.W / 2, y.ravel() + .5 - s.H / 2; s.w, s.h = 320, 180; y, x = np.mgrid[0:s.h, 0:s.w]; s.u, s.v = (x.ravel() + .5 - s.w / 2) * 2, (y.ravel() + .5 - s.h / 2) * 2; s.e = None; s.jpg = b""; s.ex = ThreadPoolExecutor(1); s.fu = None; s.path = path; s.wav = wave.open(path + "_.wav", "wb"); s.wav.setnchannels(2); s.wav.setsampwidth(2); s.wav.setframerate(M.SR)
        s.ff = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.W}x{s.H + s.h}", "-r", str(M.SR / M.HOP / 16), "-i", "-", "-threads", "1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", path + "_.mp4"], stdin=subprocess.PIPE) if ev("MP4", "1") != "0" and shutil.which("ffmpeg") else None
    def shot(s):
        from PIL import Image, ImageDraw
        R = s.R; b = R.body; o = R.partner.a if R.partner else b; c = np.array([(b.x + o.x) / 2, (b.y + o.y) / 2, .85]) if np.hypot(b.x - o.x, b.y - o.y) < 2 else np.array([b.x, b.y, .85]); K = np.array([(.25, .25, 2.3), (4.5, .3, 2.3), (.25, 3.7, 2.3), (4.5, 3.3, 2.3)]); d = np.hypot(*(K[:, :2] - c[:2]).T); q = K[np.argmin(abs(d - 2.6) + (0 if s.e is None else .5 * np.linalg.norm(K - s.e, axis=1)))]; s.e = q.astype(float) if s.e is None else s.e + (q - s.e) * .04
        F = c - s.e; F /= np.linalg.norm(F); r = np.cross(F, [0, 0, 1]); r /= np.linalg.norm(r); U = np.cross(r, F); D = F + np.multiply.outer(s.x / 330, r) - np.multiply.outer(s.y / 330, U); f = lambda a, h, w: (np.clip(a, 0, 1) ** (1 / 1.9) * 255).astype(np.uint8).reshape(h, w, 3)
        a = f(R.look(D / np.linalg.norm(D, axis=1, keepdims=True), eye=s.e), s.H, s.W); e = f(R.look(R.rays(s.u, s.v)), s.h, s.w); can = np.zeros((s.H + s.h, s.W, 3), np.uint8); can[:s.H] = a; can[s.H:, :s.w] = e; can[s.H + s.h // 2, s.w // 2 - 4:s.w // 2 + 5] = can[s.H + s.h // 2 - 4:s.H + s.h // 2 + 5, s.w // 2] = (255, 90, 60); return Image.fromarray(can), ImageDraw
    def step(s, k, x, lines):
        """1歩ごとに 音を録る。16歩に1枚 別の糸で描く（網を待たせない）"""
        s.wav.writeframes((np.clip(x * .9, -1, 1) * 32767).astype(np.int16).tobytes())
        if k % 16: return
        if s.fu: s.fu.result()
        s.fu = s.ex.submit(s.draw, list(lines[-9:]))
    def draw(s, lines):
        im, D = s.shot(); d = D.Draw(im)
        for i, l in enumerate(lines): d.text((s.w + 8, s.H + 6 + 18 * i), l, font=s.font(), fill=(230, 230, 230))
        if s.ff:
            try: s.ff.stdin.write(im.tobytes())
            except (BrokenPipeError, OSError): s.ff = None
        b = io.BytesIO(); im.save(b, "JPEG", quality=80); s.jpg = b.getvalue()
    def font(s):
        if not hasattr(s, "fo"):
            from PIL import ImageFont; import glob; c = sorted(p for p in glob.glob("/usr/share/fonts/**/*", recursive=True) if ("CJK" in p or "ipa" in p.lower() or "Noto" in p and "JP" in p or "takao" in p.lower()) and p.endswith((".ttc", ".ttf", ".otf")) and "Mono" not in p and "Serif" not in p); s.fo = ImageFont.truetype(next((p for p in c if "Regular" in p), c[0]), 12) if c else ImageFont.load_default()
        return s.fo
    def close(s):
        s.ex.shutdown(wait=True)
        s.wav.close()
        if s.ff: s.ff.stdin.close(); s.ff.wait(); subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", s.path + "_.mp4", "-i", s.path + "_.wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", s.path]); [os.path.exists(s.path + e) and os.remove(s.path + e) for e in ("_.mp4", "_.wav")]


PAGE = """<!DOCTYPE html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Ana の部屋</title><body style="margin:0;background:#14161a;color:#e9ebee;font:15px sans-serif;text-align:center"><p><a href="/" style="color:#ffd479">発火と視界</a></p><img id=a style="width:min(100vw,120vh);image-rendering:auto"><p>上：外から ／ 左下：Ana が見ている所（赤い印が 見る点）</p><script>const a=document.getElementById("a");const f=()=>{const i=new Image();i.onload=()=>{a.src=i.src;setTimeout(f,170)};i.onerror=()=>setTimeout(f,1000);i.src="/room.jpg?"+Date.now()};f()</script>"""


class Read:
    """暮らしの撃ちの書き留め。出来事から 72歩（0.77秒）の間の 奥の表現の体の撃ちの数・1歩ごとの 所ごとの撃ち"""
    def __init__(s, net, N, dz):
        cls = net.cls; ns = net.ns; d = np.asarray(net.depth[:ns]) / dz; c = np.asarray(cls); s.rep = np.flatnonzero(c == G.REP); s.deep = s.rep[d[s.rep] > 11.5]; er = lambda k, side: np.flatnonzero((c[:ns] == k) & (np.asarray(net.side[:ns]) == side) & (d <= 6)); s.gp = [s.rep, s.deep, er(G.EP, 0), er(G.EM, 0), er(G.EP, 1), er(G.EM, 1)]; s.nm = ["表現", "奥", "耳側の来た", "耳側の来ない", "目側の来た", "目側の来ない"]
        s.ix = [torch.as_tensor(i, device=net.recv.device) for i in s.gp]; s.on = []; s.ev = []; s.pat = []; s.L = []; s.buf = []; s.g = np.random.default_rng(9)
    def step(s, k, y, tags):
        for t in tags:
            if len(s.on) < 12: s.on.append([k, t, torch.zeros(len(s.deep), device=y.device)])
        for o in s.on: o[2] += y[s.ix[1]]
        for o in [o for o in s.on if k - o[0] >= 71]: s.on.remove(o); s.ev.append((o[0], o[1])); s.pat.append(o[2].clamp(max=255).to(torch.uint8))
        s.buf.append(torch.stack([y[i].mean() for i in s.ix]))
        if len(s.buf) == 100: s.L.append(torch.stack(s.buf).cpu().numpy()); s.buf = []
        if len(s.pat) > 8 and s.pat[-9].is_cuda: s.pat = [p.cpu() for p in s.pat]
    def tell(s, sec0, move, rain):
        L = np.concatenate(s.L) * st; n = len(L); X = np.stack([p.cpu().numpy() for p in s.pat]).astype(np.float32) if s.pat else np.zeros((0, 1)); t = np.array([e[0] for e in s.ev]); w = np.array([e[1] for e in s.ev]); h = n // 2; P(f"■ 暮らしの撃ち（学びは止めていない。前半／後半）"); P("  平均 " + "・".join(f"{a} {L[:h, i].mean():.2f}／{L[h:, i].mean():.2f}Hz" for i, a in enumerate(s.nm)))
        b = L[:, 0]; P(f"  一斉の撃ち（表現の体が 平均の 3倍を越えた歩）{(b[:h] > 3 * b[:h].mean()).mean():.1%}／{(b[h:] > 3 * b[h:].mean()).mean():.1%}・いちばん高い1歩 {b.max():.0f}Hz")
        rain = np.asarray(rain[:n], np.float32)
        if len(X) > 20: RR.tell(dict(L=L, X=X, t=t.astype(float), w=w, rain=rain), P)
        m = np.asarray(move[:n]); E = L[:, 4:6].mean(1); P("  目側の誤差：自分で目や首を動かしている間 ÷ 止まっている間 " + "／".join(f"{E[a:b][m[a:b] == 1].mean() / max(E[a:b][m[a:b] == 0].mean(), 1e-9):.2f}" if (m[a:b] == 1).sum() > 50 else "-" for a, b in ((0, h), (h, n)))); np.savez_compressed(f"{O}/撃ち_{sec0:.0f}秒から.npz", L=L.astype(np.float32), X=X.astype(np.uint8), t=t, w=w, names=s.nm, move=m, rain=rain)


def core_tell(cr, log, sec0, net):
    """視線の核：同じ強さの押しに 核が どれだけ撃つかが 時間とともに変わるか（一枚が こらえる・向ける を覚えると ここが動く）・目を跳ばした元"""
    a, b = (np.stack([x[i] for x in cr]).astype(np.float32) for i in (0, 1)); m = len(a) // 4 * 4; P("■ 視線の核（時間を4つに分けて）"); E = (0, .05, .15, .3, .6, 9)
    for q in range(4):
        x, y = a[m // 4 * q:m // 4 * (q + 1)], b[m // 4 * q:m // 4 * (q + 1)]; t0, t1 = (m / 4 * (q + k) / st for k in (0, 1)); g = [w for t, w in log if t0 <= t < t1]
        P(f"  {t0 + sec0:.0f}〜{t1 + sec0:.0f}秒 押しごとの撃ち " + "・".join(f"{lo:g}〜 {y[(x >= lo) & (x < hi)].mean() * st / 2:.0f}Hz" for lo, hi in zip(E, E[1:]) if ((x >= lo) & (x < hi)).sum() > 50) + "／ 目を跳ばした " + "・".join(f"{w} {g.count(w)}回" for w in sorted(set(g))))
    a_, b_ = net.outs["視線の核"]; r = (net.Sum[a_:b_, 0] / net.S0[a_:b_, 0]).cpu().numpy(); P(f"  一枚から核への線の総量（始め ＝ 1。縛っているので ほぼ動かないはず）：中央 {np.median(r):.2f}・いちばん大きい {r.max():.2f}・小さい {r.min():.2f}")
    np.savez_compressed(f"{O}/核_{sec0:.0f}秒から.npz", push=a.astype(np.float16), spk=b.astype(np.uint8), t=np.array([t for t, _ in log]), w=np.array([w for _, w in log]))


def main():
    P(f"== {time.strftime('%m-%d %H:%M')} 部屋で暮らす・{'小さい網（通しの確かめ）' if SMALL else '本番の大きさ'}・{'案8' if TOI else '案7'}・乱数 {sd}・{MIN:g}分"); T0 = time.time()
    if not SMALL:
        N = G.Net(G.small(seed=0, **{**FORM})); b = B.Big(N, dev, compile=True, room=5); p0 = B.pins(N, np.random.default_rng(1)); [N.step(p0) for _ in range(8)]; b.capture(learn=(True,), draw=(False,)); ok = B.check(N, b, 40, P); del N, b; torch.cuda.empty_cache()
        if not ok: sys.exit("⚠️ GPU の答えが写しと合いません。ここまでの字をそのまま貼ってください")
    print("網を組んでいます（本番は 2〜3分）", flush=True); N = G.Net((G.small if SMALL else G.full)(seed=sd, dev="cpu", **FORM, **({} if SMALL else dict(lean=1, dz=3.5)))); s = B.Big(N, dev, compile=not SMALL, room=5 if SMALL else float(ev("ROOM", 5))); p0 = B.pins(N, np.random.default_rng(1))
    for _ in range(8): N.step(p0)
    if not SMALL: s.tune(os.path.join(os.path.dirname(O), "big_下書き.json"), say=P); s.capture(learn=(True,), draw=(False, True))
    ok = B.check(N, s, 3, P)
    if not ok: sys.exit("⚠️ GPU の答えが写しと合いません。ここまでの字をそのまま貼ってください")
    s.put(N); [v.zero_() for v in s.cntr.values()]; dz = s.c.get("dz", 1.); ent = N.ent; e = next(e for e in ent if e["name"] == "目"); u, v = np.asarray(e["u"]), np.asarray(e["v"]); del N.w, N.tag, N.recv, N.bun, N.hin
    R = M.Room(sd, hour=float(ev("DAY")) if ev("DAY") else None); R.next_v = R.g.uniform(10, 30); HARE = ev('HARE', '0') != '0'
    if HARE: R.cloud, R.rain, R.wind = .2, 0., .2; R.goal = (.2, 0., .2); R.next_w = 1e9      # 晴れのまま（雨で声が埋もれたのか 網が崩れたのかを 分ける）
    body = BD.Body(R, s.outs, s.n, u, v, s.c["ears"], seed=sd, fake="FAKE" in os.environ); R.partner = AV.Partner(R, seed=sd, voice=AV.Voice(url="http://127.0.0.1:1") if "FAKE" in os.environ else None)
    if CORE: body.core.th = float(ev("CORETH", 55 if SMALL else 40))      # 本番は 核の返りが 1〜2割弱い（押し .8 で 57Hz、小さい網 64Hz【測】容器）⇒ 跳ぶ間が 同じ 約0.7秒になる所
    P(f"体 {s.n:,}・線 {s.E:,}本・組み立て {time.time() - T0:.0f}秒・Ana の声 {'VOICEVOX' if body.throat.vv else '仮の音（' + body.throat.why + '）'}・返し手の声 {'VOICEVOX' if R.partner.v.ok else '仮の音'}・返し手の見た目 {'もらったスキン' if R.partner.a.extra or os.environ.get('ANAPLEX_SKIN') else '仮'}")
    pt = f"{O}/net.pt"; done = 0.
    if os.path.exists(pt) and "FRESH" not in os.environ: d = torch.load(pt, weights_only=True); s.restore(d["net"]); done = d["sec"]; P(f"前の続き（{done / 60:.1f}分 暮らした網）から")
    mid, goal = f"{O}/途中.pt", done + MIN * 60
    if os.path.exists(mid) and "FRESH" not in os.environ:
        d = torch.load(mid, weights_only=True)
        if d["sec"] > done: s.restore(d["net"]); done, goal = d["sec"], d["goal"]; P(f"⚠️ 前の回が途中で落ちていた。{done / 60:.1f}分の姿から、残り {(goal - done) / 60:.1f}分を回す（落ちた所までの 撃ちの記録は 無い）")
        del d
    tail = f"_{done:.0f}秒から" if done else ""      # 続きの時は 前の記録を消さない
    F = genten_film.Film(s, f"{O}/見る{tail}.html", f"部屋で暮らす・{'小さい網' if SMALL else '本番の大きさ'}・{'案8' if TOI else '案7'}・乱数 {sd}（{time.strftime('%m-%d %H:%M')}）", port=int(ev("VIEW", 8770)), dz=dz, ents=ent); F.eye = M.EyeView(body.eye); cam = Cam(R, f"{O}/部屋{tail}.mp4"); rd = Read(s, N, dz)
    if F.url: F.pages.update({"/room": lambda: (PAGE.encode(), "text/html; charset=utf-8"), "/room.jpg": lambda: (cam.jpg, "image/jpeg")}); P(f"見る（この PC の中だけ）：部屋 {F.url}/room ・発火 {F.url}")
    nq = 300; cr = []; wk = []; wi = body.ix['前']; a0 = body.a0; oi = slice(a0, a0 + body.m); ear = torch.zeros(s.c["ears"], device=s.dev); eye = torch.zeros(s.c["eyes"], device=s.dev); Hz = G.DT / 1000; n = int((goal - done) * st); move = []; rain = []; see = []; lid = np.zeros(2); foot = 0.; xy = (R.x, R.y); lines = []; nlog = 0; nb = 0; TM = np.zeros(4); hot = 0; acc = 0.; t1 = time.time(); H = []; rep = rd.ix[0]; said = []; gz = 0.; p = pv = None; ex = ThreadPoolExecutor(1); nx = body.sense(); fu = None
    try:
        for k in range(n):
            z0 = time.perf_counter(); ef, af = nx; raw = body.raw; push = body.drive(); cam.step(k, body.sound, lines); fu = ex.submit(body.sense); z1 = time.perf_counter();      # 次の1歩の 部屋・目・耳は 網が回っている間に作る（体の動きが 目と耳へ届くのが 1歩 遅れる）
            p = torch.cat([(2 + 58 * torch.from_numpy(af)) * Hz, (1 + 25 * torch.from_numpy(ef)) * Hz]).to(s.dev); pv, rv = (p, raw) if k % 4 == 0 else (pv, rv); s.push[oi] = torch.from_numpy(push).to(s.dev)
            if k % 72 == 0: F.mark(" ".join(x[1] for x in R.log[nlog:][-2:]) or "部屋で暮らす", done + k / st, k // 72 % 20 == 0)
            y = s.step(p); z2 = time.perf_counter(); F.push(y, pv, rv); o = y[oi].cpu().numpy(); z3_ = time.perf_counter(); nx = fu.result(); z4 = time.perf_counter(); rain.append(R.rain); w = body.act(o); move.append(0 if body.still > .1 else 1); see.append(R.seeing(True) if k % 8 == 0 else see[-1]); lid += (R.shut > .5, R.body.lid > .5); foot += np.hypot(R.x - xy[0], R.y - xy[1]); xy = (R.x, R.y)
            tags = []
            for q in R.log[nlog:]:
                if q[1] in ("返し手", "Ana の声", "けんばん", "玉が鳴った", "外でさえずり", "窓の小鳥がさえずる"): tags.append(q[1]); lines.append(f"{int(R.t // 60)}:{R.t % 60:04.1f} {'返し手「' + q[2][0] + '」' if q[1] == '返し手' else 'Ana「' + q[2] + '」' if q[1] == 'Ana の声' else q[1]}")
            nlog = len(R.log)
            for q in body.log[nb:]: tags += [q[1]] * (q[1] != "明暗の所へ")
            nb = len(body.log)
            if k == nq: tags.append("何もない時"); nq = k + int(R.g.integers(300, 820))
            rd.step(k, y, tags); wk.append((push[wi].mean(), o[wi].mean())); cr.append((push[body.core.sl].reshape(-1, 2).mean(1).astype(np.float16), o[body.core.sl].reshape(-1, 2).sum(1).astype(np.uint8))) if CORE else None; z3 = time.perf_counter(); m = R.body; r_ = float(y[rep].mean()) * st if k % 8 == 0 else None
            if r_ is not None: acc += (r_ - acc) * .1; m.glow = float(np.clip(acc / 8, 0, 1))      # 毛先の光 ＝ 表現の体の撃ち（8Hz で いちばん明るい）
            TM += (z1 - z0, z2 - z1, z3 - z2 - (z4 - z3_), z4 - z3_); H.append(z2 - z1)
            if k % KEEP == KEEP - 1 and k < n - 1000: torch.save(dict(net=s.state(), sec=done + (k + 1) / st, goal=goal), mid + "_"); os.replace(mid + "_", mid)
            if k % 94 == 93:
                if int(s.cntr["bad"]): raise RuntimeError(f"線の番号が {int(s.cntr['bad'])}本 範囲の外へ出ました（計算が化けた印）。この回の数は使えません")
                hot = hot + 1 if acc > 40 or acc != acc else 0
                if hot >= 5: raise RuntimeError(f"表現の体が 5秒より長く {acc:.0f}Hz を越えたので止めました")
                print(f"\r  部屋の中 {(done + (k + 1) / st) / 60:.1f}分・表現 {acc:.1f}Hz・Ana の声 {sum(x[1] == 'Ana の声' for x in R.log)}回・1歩 {(time.time() - t1) / (k + 1) * 1000:.0f}ms・あと 約{(n - k) * (time.time() - t1) / (k + 1) / 60:.0f}分   ", end="", flush=True)
    except KeyboardInterrupt: P("止めました（ここまでを書き出します）")
    k = len(rd.L) * 100 + len(rd.buf); c = {a: int(b) for a, b in s.cntr.items()}; T = TM / max(k, 1) * 1000; P(f"  {k / st / 60:.1f}分 暮らした。1歩 {(time.time() - t1) / max(k, 1) * 1000:.1f}ms（反射と渡し {T[0]:.1f}・網 {T[1]:.1f}（中央 {np.median(H) * 1000:.1f}）・体と書き留め {T[2]:.1f}・部屋を待った {T[3]:.1f}）・次の周へ回した送り手 {c['carry']:,}・海馬の取りこぼし {c['lost']:,}" + ("" if SMALL else f"・VRAM 山 {torch.cuda.max_memory_reserved() / 2**30:.1f}GiB"))
    from collections import Counter; E_ = Counter(x[1] for x in R.log); vt = np.array([x[0] for x in R.log if x[1] == "Ana の声"]); P("  出来事：" + "・".join(f"{a} {b}回" for a, b in E_.most_common()) + (f"（Ana の声を 1秒より長くあいた所で区切ると {1 + int((np.diff(vt) > 1).sum())}続き ＝ 1分に {(1 + int((np.diff(vt) > 1).sum())) / (k / st / 60):.1f}）" if len(vt) else "")); P("  反射：" + "・".join(f"{a} {b}回" for a, b in Counter(x[1] for x in body.log).items()) + f"・Ana が言った音 {' '.join(str(x[2]) for x in R.log if x[1] == 'Ana の声')[:160]}・声の遅れ {body.throat.late}回")
    P(f"  体：歩いた {foot:.1f}m・目や首を動かしていた {np.mean(move):.0%}・目を閉じていた {lid[1] / max(k, 1):.0%}（うち 網が自分で {lid[0] / max(k, 1):.0%}、残りは まばたき）・見ていた物 " + "・".join(f"{a or 'ほか'} {b / max(len(see), 1):.0%}" for a, b in Counter(see).most_common()))
    if rd.L: rd.tell(done, move, rain)
    if CORE: core_tell(cr, body.log, done, s)
    W = np.array(wk); q = len(W) // 4; P("  歩く反射（ふつうの出口。押した時の撃ち、時間を4つに）" + "・".join(f"{W[q * i:q * (i + 1)][W[q * i:q * (i + 1), 0] > .5, 1].mean() * st:.0f}Hz" if (W[q * i:q * (i + 1), 0] > .5).sum() > 20 else "-" for i in range(4)))
    ex.shutdown(wait=True); done += k / st; torch.save(dict(net=s.state(), sec=done), pt + "_"); os.replace(pt + "_", pt); os.path.exists(mid) and os.remove(mid); cam.close(); P(f"おわり {time.strftime('%H:%M')}。書き先 {O}（結果.txt・部屋{tail}.mp4・見る{tail}.html {F.save():.0f}MB）")


if __name__ == "__main__":
    try: main()
    except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
