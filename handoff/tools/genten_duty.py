"""genten_duty — 回っている 小さい網の計算（genten_net_try_wheel.py）の コア1つごとの使用率を抑える。計算は止めず、0.2秒ごとに ほんの少しだけ休ませる（答えは変わらない）
  使い方：python3 genten_duty.py [使用率 0.9]。別の窓で動かしておく。計算が全部終わると 自分で終わる。Ctrl+C で外すと 元の使用率に戻る
"""
import os, sys, time, signal, glob, fcntl
D = min(max(float(sys.argv[1]) if len(sys.argv) > 1 else .9, .1), 1.); QUIET = "-q" in sys.argv; P = .2; me = os.getuid()


def find(key):
    r = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid == me and any(os.path.basename(a) in key for a in open(d + "/cmdline", "rb").read().decode(errors="ignore").split("\0")[:6]) and int(d[6:]) != os.getpid(): r.append(int(d[6:]))
        except (OSError, ValueError): pass
    return r


def sig(p, s):
    try: os.kill(p, s)
    except OSError: pass


def main():
    os.makedirs(os.path.expanduser("~/genten_out"), exist_ok=True); lk = open(os.path.expanduser("~/genten_out/.duty.lock"), "w")
    try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print("もう動いています"); return
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, lambda *_: sys.exit(0))
    W, R = ("genten_net_try_wheel.py", "genten_net_try_same.py"), ("genten_run_s1med.py", "genten_run_outeta.py", "genten_run_rule.py", "genten_run_swap.py"); ps = []; t1 = 0; none = 0
    try:
        while True:
            if time.time() > t1:                                                    # 2秒ごとに 計算を探し直す（次の本が始まっても効く）
                ps = find(W); t1 = time.time() + 2; none = 0 if ps or find(R) else none + 1
                if not QUIET: print(f"\r抑えている計算 {len(ps)}本・コアの使用率 {D * 100:.0f}% まで   ", end="", flush=True)
                if none > 3: break
            for p in ps: sig(p, signal.SIGSTOP)
            time.sleep(P * (1 - D))
            for p in ps: sig(p, signal.SIGCONT)
            time.sleep(P * D)
    except KeyboardInterrupt: pass
    finally:
        for p in set(ps) | set(find(W)): sig(p, signal.SIGCONT)                     # 必ず 動く状態に戻して終わる
        if not QUIET: print("\n外しました（計算は続いています）" if find(W) else "\n計算が全部終わったので 終わります")


if __name__ == "__main__": main()
