"""genten_guard — GPU を使う道具の守り（画面を止めない）。12-31 22:37 に画面が落ちたあとに作った
  g = Guard()：別のプロセスの見張りを立てる。g.sync()：GPU の終わりを待つ。待ちが LIMIT 秒（既定 3）を越えたら 見張りが この道具を落とす（画面の仕事は 10秒待つと GPU がリセットされる）
  g.do(f, duty)：f を GPU へ投げ、終わりを待ち、掛かった時間に合わせて休む（グラフに撮る時・測る時・まとめて写す時も これを通す。休みなしで続けて投げない）
"""
import mmap, os, subprocess, sys, tempfile, time

WATCH = """
import mmap, os, signal, struct, sys, time
f = open(sys.argv[1], 'r+b'); m = mmap.mmap(f.fileno(), 8); pid = int(sys.argv[2]); lim = float(sys.argv[3])
while True:
    time.sleep(.1)
    try: os.kill(pid, 0)
    except OSError: break
    if os.getppid() != pid: break
    t = struct.unpack('d', m[:8])[0]
    if t and time.monotonic() - t > lim:
        print(f'\\n⚠️ GPU が {lim:g}秒 返ってこないので、画面を守るために 見張りが止めました', flush=True); os.kill(pid, signal.SIGKILL); break
"""


class Guard:
    def __init__(s, on=True, limit=float(os.environ.get("GPU_LIMIT", 3)), sync=None):
        import struct; s.on, s.st = on, struct; s.f = tempfile.NamedTemporaryFile(prefix="genten_guard_"); s.f.write(b"\0" * 8); s.f.flush(); s.m = mmap.mmap(s.f.fileno(), 8); s._sync = sync
        if on and sync is None: import torch; s._sync = torch.cuda.synchronize
        s.p = subprocess.Popen([sys.executable, "-c", WATCH, s.f.name, str(os.getpid()), str(limit)]) if on else None

    def wait(s, f):
        """f ＝ GPU の終わりを待つ所（読み出しも）。待っている間だけ 見張りの時計を進める"""
        if not s.on: return f()
        s.m[:8] = s.st.pack("d", time.monotonic())
        try: return f()
        finally: s.m[:8] = s.st.pack("d", 0.)

    def sync(s):
        if s.on: s.wait(s._sync)

    def do(s, f, duty=.8):
        t = time.perf_counter(); r = f(); a = time.perf_counter(); s.sync(); b = time.perf_counter()
        if s.on: time.sleep(max(.001, min((b - t) * (1 / duty - 1), .5)))
        return r, b - t
