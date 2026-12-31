"""genten_guard — GPU を使う道具の守り（画面を止めない）。12-31 22:37 に画面が落ちたあとに作った
  g = Guard()：別のプロセスの見張りを立てる。g.sync()：GPU の終わりを待つ。待ちが LIMIT 秒（既定 0.5）を越えたら 見張りが この道具を落とす。arkhe は 画面の仕事が 2秒待たされると GPU をリセットし、画面が戻らないことがある（12-31 22:35）。待ち時間は のばさない【み】12-31 23:15 ⇒ 2秒より ずっと前に止める
  立てると、GPU の値を読む所（.cpu・.item・.tolist・int()・float()・bool()）の待ちも 見張りに入る。genten_net_gpu.Big は GPU なら 自分で立て、1歩ごとに 待って休む ⇒ 道具の側で入れ忘れても効く
  g.do(f, duty)：f を GPU へ投げ、終わりを待ち、掛かった時間に合わせて休む（グラフに撮る時・測る時・まとめて写す時も これを通す。休みなしで続けて投げない）
"""
import mmap, os, shutil, subprocess, sys, tempfile, time

WATCH = """
import mmap, os, signal, struct, sys, time
f = open(sys.argv[1], 'r+b'); m = mmap.mmap(f.fileno(), 8); pid = int(sys.argv[2]); lim = float(sys.argv[3])
while True:
    time.sleep(.05)
    try: os.kill(pid, 0)
    except OSError: break
    if os.getppid() != pid: break
    t = struct.unpack('d', m[:8])[0]
    if t and time.monotonic() - t > lim:
        print(f'\\n⚠️ GPU が {lim:g}秒 返ってこないので、画面を守るために 見張りが止めました', flush=True); os.kill(pid, signal.SIGKILL); break
"""

LOGW = """
import os, re, signal, subprocess, sys, threading, time
pid = int(sys.argv[1]); p = subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
def gone():
    while os.getppid() == pid: time.sleep(.5)
    p.kill(); os._exit(0)
threading.Thread(target=gone, daemon=True).start()
for l in p.stdout:
    if re.search(r'ring (gfx|comp|sdma)\\S* timeout', l):
        print('\\n⚠️ 画面の側が GPU を待ちきれなくなった記録が出たので、見張りが網を止めました：' + l.strip()[-90:], flush=True); os.kill(pid, signal.SIGKILL); break
p.kill()
"""


class Guard:
    def __init__(s, on=True, limit=float(os.environ.get("GPU_LIMIT", .5)), sync=None):
        import struct; s.on, s.st, s.busy = on, struct, False; s.f = tempfile.NamedTemporaryFile(prefix="genten_guard_"); s.f.write(b"\0" * 8); s.f.flush(); s.m = mmap.mmap(s.f.fileno(), 8); s._sync = sync
        if on and sync is None: import torch; s._sync = torch.cuda.synchronize
        if on and sync is None: s.patch()
        s.p = subprocess.Popen([sys.executable, "-c", WATCH, s.f.name, str(os.getpid()), str(limit)]) if on else None
        cmd = os.environ.get("GUARD_LOG", "journalctl _TRANSPORT=kernel -f -n0 -o cat").split()      # カーネルの記録も見る：画面の側の時間切れが1つでも出たら すぐ網を止める（2つ目の見張り。網が回っている間だけ。root は要らない）
        s.q = subprocess.Popen([sys.executable, "-c", LOGW, str(os.getpid()), *cmd]) if on and shutil.which(cmd[0]) else None

    def patch(s):
        import torch; T = torch.Tensor
        for k in ("cpu", "item", "tolist", "__int__", "__float__", "__bool__"):
            f = getattr(T, k)
            def g(x, *a, f=f, **kw): 
                if x.is_cuda and not s.busy: s.sync()      # 計算の終わりだけを見張る（大きな写しに掛かる時間は 数えない）
                return f(x, *a, **kw)
            setattr(T, k, g)

    def wait(s, f):
        """f ＝ GPU の終わりを待つ所（読み出しも）。待っている間だけ 見張りの時計を進める"""
        if not s.on: return f()
        s.busy = True; s.m[:8] = s.st.pack("d", time.monotonic())
        try: return f()
        finally: s.m[:8] = s.st.pack("d", 0.); s.busy = False

    def sync(s):
        if s.on: s.wait(s._sync)

    def do(s, f, duty=.8):
        t = time.perf_counter(); r = f(); a = time.perf_counter(); s.sync(); b = time.perf_counter()
        if s.on: time.sleep(max(.001, min((b - t) * (1 / duty - 1), .5)))
        return r, b - t
