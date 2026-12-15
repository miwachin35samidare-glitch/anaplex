"""平均場（独立な入力の1つの体）と 試し台の切片（bench_slice）を並べる道具（容器・12-16）"""
import os, sys, math, time, importlib
import numpy as np, torch
SL = '/home/claude/w/sl'
sys.path.insert(0, SL); sys.path.insert(0, '/home/claude/w/tree')
os.environ['ANAPLEX_TREE'] = '/home/claude/w/tree'
ARGV = ['bench_slice.py', '1500', '--mode', 'poisson', '--neuron2', 'cond=1', '--arrive', 'cycle', '--density', '1.0',
        '--dens-mult', 'auto,auto', '--dens-inh', '600', '--w-allen', '--ext-indep', '--ext-ln', '0.5,1.15',
        '--th', '13.3,10.4', '--reset-frac', '0.35,0.76', '--kernel']
KW = dict(n_ch=318, n_ext=661, mode='poisson', ext_hz=3.3, stp=True, ei_slice=0.0, neuron=dict(cond=1.0), arrive='cycle',
          inh_local=False, inh_inh=0, tc_scale=1.0, density=(1.0, ('auto', 'auto')), n_inh=600)


def _argv(extra, ext):
    a = list(ARGV)
    i = a.index('--ext-ln'); a[i + 1] = f'{ext},1.15'
    return a + list(extra)


def load_bs(extra=(), ext='0.5'):
    sys.argv = _argv(extra, ext)
    cwd = os.getcwd(); os.chdir(SL)
    import bench_slice as BS
    importlib.reload(BS)
    os.chdir(cwd)
    return BS


def bench(extra=(), ext='0.5', n_step=1500, seed=0):
    BS = load_bs(extra, ext)
    cwd = os.getcwd(); os.chdir(SL)
    s_, cyc_all, dr = BS.run(n_step, seed=seed, **KW)
    os.chdir(cwd)
    skip = min(500, n_step // 4)
    st = BS.stats(cyc_all, 318, skip)
    c_ = cyc_all[skip:]
    hz = c_.sum(axis=(0, 1)) / (c_.shape[0] * BS.DT / 1000.0)
    return s_, st, hz


class MF:
    """切片の配線から 受け手ごとの入力の和を取り、独立なポアソンの入力で1つの体の撃ち方を回す"""
    def __init__(self, extra=(), ext='0.5', seed=0, inh_indep=None):
        BS = load_bs(extra, ext)
        cwd = os.getcwd(); os.chdir(SL)
        s = BS.Slice(seed=seed, **KW)
        os.chdir(cwd)
        self.s = s; self.BS = BS
        N = s.n_r; n_ch = s.n_ch; col = s.n_cells
        src = s.src.numpy(); rr = s.rr.numpy(); amp = s.amp.numpy()
        grp = np.where(src < col, 0, np.where(src < col + n_ch, 1, np.where(src < col + n_ch + s.n_ext, 2, 3)))
        conv = (s.conv_e * s.gs).numpy(); gsv = s.gs.numpy()

        def sums(mask, scale):
            a = amp[mask] * scale[rr[mask]]
            return np.bincount(rr[mask], weights=a, minlength=N), np.bincount(rr[mask], weights=a * a, minlength=N)
        self.S1E, self.S2E = sums(grp == 1, conv)
        self.S1I, self.S2I = sums(grp == 3, gsv)
        if getattr(s, 'iind', None) is not None:          # --inh-indep：表現への抑制は 人の数の別々の送り手（重さ ＝ 和 ÷ K）
            Kh, wI = s.iind
            wI = wI.numpy()
            self.S1I[:n_ch] += Kh * wI; self.S2I[:n_ch] += Kh * wI * wI
        lam, pr_, pi_, gi = s.indep
        self.lam = lam.numpy(); pr_ = pr_.numpy(); pi_ = pi_.numpy()
        isrep = np.arange(N) < n_ch
        self.w1 = np.where(isrep, pr_.mean(), pi_.mean()); self.w2 = np.where(isrep, (pr_ ** 2).mean(), (pi_ ** 2).mean())
        self.conv = conv; self.N = N; self.n_ch = n_ch
        self.tau = s.tau.numpy(); self.th = s.th.numpy(); self.vres = s.vres.numpy()
        self.de = s.de.numpy(); self.di = s.di.numpy(); self.r2 = int(s.nr['r2']); self.DTC = s.cyc_ms; self.EREV = BS.E_REV_MV

    @staticmethod
    def _eff(m, v):
        m = np.maximum(m, 1e-12)
        a = np.where(v > 0, v / m, 0.0)
        l = np.where(a > 0, m / np.maximum(a, 1e-30), 0.0)
        return l, a

    def simulate(self, nuE, nuI, ext_scale=1.0, cycles=20000, burn=2000, seed=1, ivar=1.0):
        rng = np.random.default_rng(seed)
        pE, pI = nuE * self.DTC / 1000.0, nuI * self.DTC / 1000.0
        lE, aE = self._eff(pE * self.S1E, pE * self.S2E)
        lI, aI = self._eff(pI * self.S1I, pI * self.S2I * ivar)
        lx = self.lam * ext_scale
        lX, aX = self._eff(lx * self.w1 * self.conv, lx * self.w2 * self.conv ** 2)
        N = self.N
        v = np.zeros(N); Ge = np.zeros(N); Gi = np.zeros(N); lf = np.full(N, -100); cnt = np.zeros(N)
        for c in range(cycles):
            xe = aX * rng.poisson(lX) + aE * rng.poisson(lE)
            xi = aI * rng.poisson(lI)
            Ge = Ge * self.de + xe; Gi = Gi * self.di + xi
            gt = 1.0 + Ge + Gi; vinf = self.EREV * Ge / gt
            v = vinf + (v - vinf) * np.exp(-self.DTC * gt / self.tau)
            f = (v > self.th) & ((c - lf) >= self.r2)
            v = np.where(f, self.vres, v); lf = np.where(f, c, lf)
            if c >= burn:
                cnt += f
        return cnt / ((cycles - burn) * self.DTC / 1000.0)

    def solve(self, ext_scale=1.0, nu0=(2.0, 6.0), it=12, damp=0.5, cycles=12000, ivar=1.0):
        nuE, nuI = nu0
        for k in range(it):
            hz = self.simulate(nuE, nuI, ext_scale, cycles=cycles, seed=k + 1, ivar=ivar)
            e, i = hz[:self.n_ch].mean(), hz[self.n_ch:].mean()
            nuE = (1 - damp) * nuE + damp * e; nuI = (1 - damp) * nuI + damp * i
        return nuE, nuI, hz
