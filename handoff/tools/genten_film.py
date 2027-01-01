"""genten_film — 発火と視界の記録係（みわ 2027-01-01 00:30「リアルタイムか回したあとに視覚的に見れる仕組み…毎回使えるようなの」）。どの回しにも付けられる
  F = Film(net, "…/見る.html", 題, port=8770)  net ＝ 写し（G.Net）か GPU の形（genten_net_gpu.Big）
  F.mark(札, 秒, keep, kind)：ここから1つの場面（ふつう 72歩）。keep なら 1体ずつの撃ちを残す。残さなくても 回し全体の流れ（所ごとの平均）には載る
  F.push(y, p)：1歩ぶん。y ＝ step が返す撃ちの数・p ＝ その歩に入れた 入口の見込み（目と耳に何を見せているかは ここから描く）
  F.eye ＝ EyeView と F.push(y, p, raw) を渡すと、視界は 視野の形・色つき（目に届いた光／目の撃ちから戻した絵）になる（部屋）。渡さなければ これまでの灰色（入口の見込みを そのまま並べた物）
  F.save()：見る.html を書く（1枚で完結。ブラウザで開くだけ）。回している間は http://127.0.0.1:8770 で いまの発火が見える（この PC の中だけ。外からは見えない）
  軽さ：1歩ごとは GPU の中で写すだけ。72歩に1度まとめて取り出す。網のくじ・学びには触らない（付けても 答えは同じ）
  ⚠️ 見る.html には 見せた絵や動画が そのまま写る ⇒ 録画を見せた回しの物は arkhe の外へ出さない（公開 repo・貼り付けも）
"""
import base64, json, os, threading, time, zlib
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); EH, AH = 30., 70.      # 絵・音の明るさの上（Hz）


class Film:
    def __init__(s, net, path, title, port=None, dz=1., ents=None, L=72):
        import genten_net_try as G; s.path, s.title, s.L, s.st = path, title, L, 1000 / G.STEP; s.kHz = 1000 / G.DT; s.n, s.ns = net.n, net.ns; c = net.c; s.W, s.H = c["W"], c["H"]; ns = s.ns; dev = net.recv.device
        s.pos = (np.asarray(net.Y[:ns]).astype(int) * s.W + np.asarray(net.X[:ns]).astype(int)); cls = np.asarray(net.cls); k = cls[:ns]; s.kind = np.where(k == G.REP, 0, np.where(np.isin(k, (G.EP, G.EM)), 1, 2)).astype(np.uint8)
        d = np.asarray(net.depth[:ns]) / dz; sd = np.asarray(net.side[:ns]); s.names = ["耳のそば", "耳側の手前", "耳側の中", "奥", "目側の中", "目側の手前", "目のそば"]; band = np.digitize(d, (.5, 6, 11.5), right=True); s.reg = np.where(band == 3, 3, np.where(sd == 0, band, 6 - band)).astype(np.uint8)
        s.rep = k == G.REP; s.nr = np.maximum(np.bincount(s.reg[s.rep], minlength=7), 1); s.hip = np.flatnonzero(cls == G.HE); s.buf = torch.zeros(L, s.n, dtype=torch.uint8, device=dev)
        im = lambda v: np.bincount(s.pos, v, s.W * s.H).astype(np.uint8); s.clips, s.hist, s.scenes, s.blob, s.sid = [], [], [], [], {}; s.maps = [s.put(im(s.reg).tobytes()), s.put(im(s.kind).tobytes())]
        s.E, s.V = c["ears"], c["eyes"]; e = next(e for e in (ents or net.ent) if e["name"] == "目"); u, v = np.asarray(e["u"]), np.asarray(e["v"]); x0, x1, y0, y1 = e["rect"]; a, b = (x1 - x0) * s.W, (y1 - y0) * s.H; asp = c.get("eyeAsp"); a, b = (asp, 1.) if asp else (a, b); m = 128 / max(a, b); s.gw, s.gh = max(8, round(a * m)), max(8, round(b * m)); s.rect = e["rect"]; s.sig = max(2., c["near"] / 4) / ((x1 - x0) * s.W) * s.gw
        if s.V > 2 * s.gw * s.gh: s.px = np.minimum((v * s.gh).astype(int), s.gh - 1) * s.gw + np.minimum((u * s.gw).astype(int), s.gw - 1); s.pn = np.bincount(s.px, minlength=s.gw * s.gh); s.near = None
        else: gy, gx = np.divmod(np.arange(s.gw * s.gh), s.gw); s.near = np.stack([(((gx[i] + .5) / s.gw - u) ** 2 * a * a + ((gy[i] + .5) / s.gh - v) ** 2 * b * b).argmin() for i in range(len(gx))])
        s.lab = None; s.i = 0; s.ps = []; s.seq = 0; s.asked = 0.; s.live = None; s.eye = None; s.raw = {}; s.pages = {}; s.lock = threading.Lock(); s.url = None
        if port: s.serve(port)

    def put(s, b): z = zlib.compress(b, 6); s.blob.append(z); return len(s.blob) - 1

    # ---- 1歩ごと ----
    def mark(s, label, sec, keep=True, kind="育てる"): s.flush(); s.lab = (label, float(sec), bool(keep), kind)

    def push(s, y, p, raw=None):
        if s.lab is None: return
        if s.eye is not None and raw is not None and id(p) not in s.raw: s.raw[id(p)] = raw
        s.buf[s.i].copy_(y[:s.n]); s.ps.append(p); s.i += 1
        if s.i == s.L: s.flush()

    def scene(s, p, tmp=None, raw=None):
        """入口の見込み p から 見せている絵と音の高さの並びを描く（同じ物は1度だけ）"""
        p = p.detach().cpu().numpy() * s.kHz; ear = p[:s.E].reshape(40, -1).mean(1) if s.E % 40 == 0 else np.interp(np.arange(40), np.arange(s.E) * 40 / s.E, p[:s.E]); e = p[s.E:s.E + s.V]; g = e[s.near] if s.near is not None else np.bincount(s.px, e, s.gw * s.gh) / np.maximum(s.pn, 1)
        b = np.r_[np.clip(ear / AH, 0, 1), np.clip(g / EH, 0, 1)] if raw is None else np.clip(ear / AH, 0, 1); b = (b * 255).round().astype(np.uint8).tobytes()
        if raw is not None: b += s.eye.seen(raw).tobytes() + s.eye.back(np.clip((e - 1) / 25, 0, 1)).tobytes()      # 目に届いた光・目の撃ちから戻した絵（色つき、視野の形）
        k = hash(b)
        if tmp is not None and k not in s.sid: i = -1 - k % (1 << 40); tmp[i] = zlib.compress(b, 1); return i      # 残さない場面の絵は いまを見るだけに使って 捨てる（部屋では 絵が毎回ちがう）
        if k not in s.sid: s.scenes.append(s.put(b)); s.sid[k] = len(s.scenes) - 1
        return s.sid[k]

    def flush(s):
        if not s.i: s.ps = []; return
        label, sec, keep, kind = s.lab; n, s.i = s.i, 0; a = s.buf[:n].cpu().numpy(); ps, s.ps = s.ps, []; raw, s.raw = s.raw, {}; r = a[:, :s.ns]; q = r[:, s.rep]; f = q.sum(1) / q.shape[1] * s.st; hz = [round(float(x), 2) for x in np.bincount(s.reg[s.rep], q.sum(0), 7) / s.nr / n * s.st]
        h = dict(t=round(sec, 1), hz=hz, m=round(float(f.mean()), 2), top=round(float(f.max()), 1), hip=round(float(a[:, s.hip].mean() * s.st), 2), k=kind, c=-1)
        seen = s.url and time.time() - s.asked < 15                          # 残さない場面は 見ている人がいる時だけ作る
        if keep or seen: C = s.clip(r, ps, label, sec, kind, n, keep, raw)
        with s.lock:
            if keep: h["c"] = len(s.clips); s.clips.append({**{k_: v_ for k_, v_ in C.items() if k_ != "tmp"}, "z": s.put(C["z"])})
            s.hist.append(h)
            if seen: s.seq += 1; s.live = {**C, "seq": s.seq, "h": h}

    def clip(s, r, ps, label, sec, kind, n, keep=True, raw={}):
        t, i = np.nonzero(r); o = np.argsort(t * (s.W * s.H) + s.pos[i], kind="stable"); t, i = t[o], i[o]; p = s.pos[i]; out = bytearray()      # 歩ごとに 撃った体の番地の差（1バイト。255 ＝ まだ続く）
        e = np.searchsorted(t, np.arange(n + 1)); D = []; m = []
        for k in range(n):
            d = np.diff(np.r_[0, p[e[k]:e[k + 1]]]); q, w = np.divmod(d, 255); x = np.full(int(q.sum()) + len(d), 255, np.uint8); x[np.cumsum(q + 1) - 1] = w; D.append(x); m.append(len(x))
        seen = {}; sc = []; tmp = None if keep else {}
        for x in ps[:n]:
            if id(x) not in seen: seen[id(x)] = s.scene(x, tmp, raw.get(id(x)))
            sc.append(seen[id(x)])
        return dict(label=label, t=round(sec, 1), k=kind, n=n, m=m, sc=sc, z=np.concatenate(D).tobytes() if D else b"", tmp=tmp or {})

    # ---- 出す ----
    def head(s): return dict(title=s.title, cw=s.eye.w if s.eye else 0, ch=s.eye.h if s.eye else 0, W=s.W, H=s.H, names=s.names, maps=s.maps, gw=s.gw, gh=s.gh, sig=s.sig, EH=EH, AH=AH, step=1000 / s.st, clips=s.clips, hist=s.hist, scenes=s.scenes)

    def pack(s):
        with s.lock: h = s.head(); b = list(s.blob); o = np.cumsum([0] + [len(x) for x in b]).tolist(); j = json.dumps({**h, "off": o}, ensure_ascii=False).encode()
        return len(j).to_bytes(4, "little") + j + b"".join(b)

    def html(s, data): return open(os.path.join(HERE, "genten_film.html"), encoding="utf-8").read().replace("/*DATA*/", data)

    def save(s):
        s.flush(); p = s.path + "_"; open(p, "w", encoding="utf-8").write(s.html(f'"{base64.b64encode(s.pack()).decode()}"')); os.replace(p, s.path); return os.path.getsize(s.path) / 1e6

    def serve(s, port):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        F = s

        class H(BaseHTTPRequestHandler):
            def log_message(q, *a): pass

            def do_GET(q):
                u = q.path.split("?")[0]; ty = "application/octet-stream"; code = 200
                if u == "/": b, ty = F.html("null").encode(), "text/html; charset=utf-8"
                elif u == "/film": b = F.pack()
                elif u == "/live":
                    F.asked = time.time()
                    with F.lock: v = F.live; a = int((q.path.split("?") + ["0"])[1] or 0); r = v is not None and v["seq"] != a; sc = {i: base64.b64encode(v["tmp"][i] if i in v["tmp"] else F.blob[F.scenes[i]]).decode() for i in set(v["sc"])} if r else None
                    b = json.dumps({**{k_: x_ for k_, x_ in v.items() if k_ != "tmp"}, "z": base64.b64encode(v["z"]).decode(), "S": sc} if r else {}, ensure_ascii=False).encode(); ty = "application/json"
                elif u in F.pages: b, ty = F.pages[u]()                  # 道具が足した頁（部屋の様子など）
                else: b, code = b"", 404
                try: q.send_response(code); q.send_header("Content-Type", ty); q.send_header("Content-Length", str(len(b))); q.send_header("Cache-Control", "no-store"); q.end_headers(); q.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError): pass
        for k in range(10):
            try: v = ThreadingHTTPServer(("127.0.0.1", port + k), H); break
            except OSError: v = None
        if v: v.daemon_threads = True; threading.Thread(target=v.serve_forever, daemon=True).start(); s.url = f"http://127.0.0.1:{v.server_address[1]}"
