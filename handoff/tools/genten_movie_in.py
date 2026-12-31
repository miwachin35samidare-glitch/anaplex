"""genten_movie_in — 動画（1本 か フォルダ）を 小さい網の目と耳の強さに変える（みわ 12-31 10:17「道具を作って」）。学ばない固定の変換。動画も 変えた物も その機械の中だけに置く（repo に上げない）
  使い方：python3 genten_movie_in.py 動画かフォルダ  ⇒ ~/genten_out/movie_in/○.npz と、目に見えている絵の見本 ○_目.png を書く
  耳 200本：40帯（40〜8000Hz、24kHz・1024点・256ずつ ＝ 1歩 10.67ms。前の網の ear.py と同じ）× 5本（小さい音から撃つ〜大きい音でだけ撃つ）
  目 400点：画面に散らした点。輪郭の明暗 on/off 7割・明るさ（明・暗）1割5分・色（赤−緑・青−黄）1割5分（本番の目と同じ種類。粗い）。4歩（43ms）ごとに変わる
"""
import glob, hashlib, json, os, shutil, subprocess, sys
import numpy as np
SR, NF, HOP, HOLD, VW, VH = 24000, 1024, 256, 4, 64, 36; OUT = os.path.join(os.path.expanduser("~"), "genten_out", "movie_in"); EXT = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg")


def files(p):
    p = os.path.abspath(os.path.expanduser(p)); assert os.path.exists(p), f"見つかりません：{p}"
    f = sorted(x for x in glob.glob(os.path.join(glob.escape(p), "**", "*"), recursive=True) if x.lower().endswith(EXT)) if os.path.isdir(p) else [p]; assert f, f"動画がありません：{p}"; return f


def fbank():
    m = lambda f: 2595 * np.log10(1 + f / 700); hz = 700 * (10 ** (np.linspace(m(40.), m(8000.), 42) / 2595) - 1); b = hz * NF / SR; k = np.arange(NF // 2 + 1.); fb = np.stack([np.clip(np.minimum((k - b[i]) / (b[i + 1] - b[i]), (b[i + 2] - k) / (b[i + 2] - b[i + 1])), 0, None) for i in range(40)]); return fb * (2 / (hz[2:] - hz[:-2]))[:, None]


def run(a): r = subprocess.run(a, capture_output=True); return r.stdout, r.stderr.decode(errors="ignore")[-400:]


def one(f):
    """1本 ⇒ 耳の対数メル [歩, 40]・目の絵 [歩/4, 36, 64, 3]"""
    fps = SR / HOP / HOLD; v, e = run(["ffmpeg", "-nostdin", "-v", "error", "-i", f, "-map", "0:v:0", "-vf", f"fps={fps},scale={VW}:{VH}:force_original_aspect_ratio=decrease:flags=area,pad={VW}:{VH}:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]); assert len(v) >= VW * VH * 3, f"絵が読めません：{f}\n{e}"
    v = np.frombuffer(v[:len(v) // (VW * VH * 3) * VW * VH * 3], np.uint8).reshape(-1, VH, VW, 3); a, e = run(["ffmpeg", "-nostdin", "-v", "error", "-i", f, "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-af", "aresample=async=1:first_pts=0", "-f", "s16le", "-"]); assert len(a) > SR, f"音が入っていません（音つきの動画が要ります）：{f}\n{e}"
    a = np.r_[np.zeros(NF // 2, np.float32), np.frombuffer(a[:len(a) // 2 * 2], np.int16).astype(np.float32) / 32768, np.zeros(NF, np.float32)]; n = min((len(a) - NF) // HOP, len(v) * HOLD) // HOLD * HOLD; w = np.hanning(NF + 1)[:-1].astype(np.float32); fb = fbank().T; L = np.empty((n, 40), np.float32)
    for i in range(0, n, 4096): q = np.arange(i, min(n, i + 4096)); L[q] = np.log((np.abs(np.fft.rfft(a[q[:, None] * HOP + np.arange(NF)] * w, axis=1)) ** 2) @ fb + 1e-6)
    return L, v[:n // HOLD]


def blur(z, s):
    """箱のぼかし（幅 2s+1、端は のばす）"""
    for ax in (1, 2):
        p = [(0, 0)] * z.ndim; p[ax] = (s + 1, s); c = np.cumsum(np.pad(z, p, mode="edge"), axis=ax, dtype=np.float32); n = z.shape[ax]; z = (np.take(c, np.arange(2 * s + 1, 2 * s + 1 + n), ax) - np.take(c, np.arange(n), ax)) / (2 * s + 1)
    return z


def eyes(v, u, w):
    """目の点 [枚, 400]（0〜1）。点の並び u, w（0〜1）は 網の目の体の並びと同じ順"""
    m = len(u); x, y = np.clip((u * VW).astype(int), 0, VW - 1), np.clip((w * VH).astype(int), 0, VH - 1); kind = np.random.default_rng(5).permutation(np.r_[np.arange(int(m * .7)) % 2, 2 + np.arange(int(m * .15)) % 2, 4 + np.arange(m - int(m * .7) - int(m * .15)) % 4]); o = np.empty((len(v), m), np.float32)
    for i in range(0, len(v), 1024):
        z = v[i:i + 1024].astype(np.float32) / 255; g = z.mean(3); e = blur(g, 1) - blur(g, 5); rg = blur(z[..., 0] - z[..., 1], 2); by = blur(z[..., 2] - (z[..., 0] + z[..., 1]) / 2, 2); b = blur(g, 2) - .5; S = [e, -e, b, -b, rg, -rg, by, -by]
        for k in range(8): j = np.flatnonzero(kind == k); o[i:i + 1024, j] = S[k][:, y[j], x[j]]
    for K in ((0, 1), (2, 3), (4, 5, 6, 7)): j = np.isin(kind, K); o[:, j] /= max(np.percentile(np.abs(o[:, j]), 95), .02)
    return np.clip(o, 0, 1), kind


def make(p, say=print):
    assert shutil.which("ffmpeg"), "ffmpeg がありません。先に sudo apt install ffmpeg を"; F = files(p); key = hashlib.sha1(json.dumps([[f, os.path.getsize(f), int(os.path.getmtime(f))] for f in F] + ["v1"]).encode()).hexdigest()[:10]; os.makedirs(OUT, exist_ok=True); q = os.path.join(OUT, key + ".npz")
    if os.path.exists(q): return q
    Ls, Vs = [], []
    for f in F: say(f"  読んでいます：{os.path.basename(f)}", flush=True); L, v = one(f); Ls.append(L); Vs.append(v)
    L, v = np.concatenate(Ls), np.concatenate(Vs); lo, hi = np.percentile(L.max(1), 5), np.percentile(L, 99.5); lo = max(min(lo, hi - 5), hi - 12); z = (L - lo) / (hi - lo); th = np.linspace(.15, .75, 5); ear = np.clip((z[:, :, None] - th) / .25, 0, 1).reshape(len(L), 200)      # 帯ごとに5本、閾値が違う（前の網の 聴神経と同じ考え）
    g = np.random.default_rng(77); u, w = g.random(400), g.random(400); eye, kind = eyes(v, u, w); np.savez_compressed(q[:-4] + "_tmp.npz", ear=(ear * 255).astype(np.uint8), eye=(eye * 255).astype(np.uint8), u=u, w=w, cut=np.cumsum([len(x) for x in Ls]), names=np.array([os.path.basename(f) for f in F])); os.replace(q[:-4] + "_tmp.npz", q)
    try: look(v, eye, kind, u, w, q[:-4] + "_目.png")
    except Exception as e: say("  （見本の絵は書けませんでした：", e, "）")
    return q


def look(v, eye, kind, u, w, out):
    """見本：上 ＝ 動画を 64×36 に縮めた絵、下 ＝ 目の点が受ける明暗（白 ＝ 明るい側の点・黒 ＝ 暗い側の点が強い）"""
    k = np.linspace(0, len(v) - 1, 8).astype(int)[1:7]; T = []
    for i in k:
        s = np.full((VH, VW), 128.); c = eye[i] * np.where(np.isin(kind, (0, 2)), 127, np.where(np.isin(kind, (1, 3)), -128, 0)); ok = kind < 4; s[np.clip((w[ok] * VH).astype(int), 0, VH - 1), np.clip((u[ok] * VW).astype(int), 0, VW - 1)] += c[ok]; T.append(np.concatenate([v[i], np.repeat(s.clip(0, 255).astype(np.uint8)[..., None], 3, 2)]))
    im = np.concatenate(T, 1).repeat(4, 0).repeat(4, 1); subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{im.shape[1]}x{im.shape[0]}", "-i", "-", "-frames:v", "1", out], input=im.tobytes(), check=True)


def tell(q):
    d = np.load(q); e, i = d["ear"], d["eye"]; n = len(e) * HOP / SR; print(f"動画 {len(d['names'])}本・{n / 60:.1f}分 ／ 耳 平均 {2 + 58 * e.mean() / 255:.1f}Hz（単語の暮らしは 約13Hz）・静かな時間 {(e.max(1) < 26).mean():.0%} ／ 目 平均 {1 + 25 * i.mean() / 255:.1f}Hz（単語の暮らしは 約6Hz）・絵の動き {np.abs(np.diff(i.astype(int), axis=0)).mean() / 255:.3f}\n見本：{q[:-4]}_目.png", flush=True); return n


if __name__ == "__main__": tell(make(sys.argv[1]))
