"""genten_pred_replay — 録った撃ち（genten_learn_small --task words --hist）の上で、予測の線の学びだけを何通りも速く試す（組み表_原点の形_案 §9-4、12-24。CPU・C）
  この小さい網では 予測の線は表現の体へ戻らない ⇒ 表現の撃ちは予測の学びによらず同じ ⇒ 録り直さずに比べられる
  誤差の体（帯 40本ぶん）の中：実際の跡 a（録ったもの）・予測の跡 p（電流 5ms → 跡 30ms）・樹状突起側の抑え g（電流 5ms → 跡 10ms）・効く予測 ＝ p ÷（1 ＋ 0.2 g）（素子 v8 の手本と同じ）
  物差し：抜けた3つ目の 変わり目 15〜50ms に、正しい続きの帯と取り違えの帯の 効く予測が どれだけ違うか（言い分け：1 完全・0 区別なし）
  【人では未確認】予測の線・それを止める抑えの線を「実際 − 効く予測」の差で動かす ／【人と違う】撃った late 周あとに付ける（§7b）
"""
import ctypes, os, subprocess, sys, tempfile
import numpy as np

SRC = r"""
#include <math.h>
#include <string.h>
#include <stdlib.h>
/* w[ns][nb]：先頭 ne 本が興奮（予測）、残り ni 本が樹状突起側の抑え。idx/ptr：周ごとに撃った送り手 */
void run(int T,int ns,int ne,int nb,const int*ptr,const int*idx,const float*a,float*w,int learn,int late,int late_i,float eta,float eta_i,
         int full,int sgn,int rnd,float*pout,float*gout,float ksh){
  float *cp=calloc(nb,4),*p=calloc(nb,4),*cg=calloc(nb,4),*g=calloc(nb,4),*d=calloc(nb,4),*tag=calloc((size_t)ns*nb,4),*zc=calloc(ns,4),*z=calloc(ns,4);
  const float D5=exp(-1.067/5),D30=exp(-1.067/30),D10=exp(-1.067/10);
  for(int t=0;t<T;t++){
    for(int b=0;b<nb;b++){cp[b]*=D5;cg[b]*=D5;}
    if(t>0) for(int k=ptr[t-1];k<ptr[t];k++){int i=idx[k];const float*wi=w+(size_t)i*nb; float*c=i<ne?cp:cg; for(int b=0;b<nb;b++)c[b]+=wi[b];}
    for(int b=0;b<nb;b++){p[b]=p[b]*D30+(1-D30)*cp[b];g[b]=g[b]*D10+(1-D10)*cg[b];float e=ksh>0?p[b]/(1+ksh*g[b]):p[b]-g[b];d[b]=a[(size_t)t*nb+b]-e;if(pout)pout[(size_t)t*nb+b]=e;if(gout)gout[(size_t)t*nb+b]=g[b];}
    if(!learn)continue;
    if(full){
      for(int i=0;i<ns;i++)zc[i]*=D5;
      if(t>0)for(int k=ptr[t-1];k<ptr[t];k++)zc[idx[k]]+=1;
      for(int i=0;i<ns;i++){z[i]=z[i]*D30+(1-D30)*zc[i];float zz=z[i]*(1-D5);if(zz>1e-5f){float*q=tag+(size_t)i*nb;float s=i<ne?zz:-zz;for(int b=0;b<nb;b++)q[b]+=s*d[b];}}
    }else{
      int u=t-late; if(u>=0)for(int k=ptr[u];k<ptr[u+1];k++){int i=idx[k];if(i<ne){float*q=tag+(size_t)i*nb;for(int b=0;b<nb;b++)q[b]+=d[b];}}
      u=t-late_i; if(u>=0&&ns>ne)for(int k=ptr[u];k<ptr[u+1];k++){int i=idx[k];if(i>=ne){float*q=tag+(size_t)i*nb;for(int b=0;b<nb;b++)q[b]-=d[b];}}
    }
    if((t+1)%rnd==0){for(int i=0;i<ns;i++){float h=i<ne?eta:eta_i;float*q=tag+(size_t)i*nb,*wi=w+(size_t)i*nb;for(int b=0;b<nb;b++){float v=wi[b]+h*q[b];wi[b]=(v<0&&!sgn)?0:v;q[b]=0;}}}
  }
  free(cp);free(p);free(cg);free(g);free(d);free(tag);free(zc);free(z);
}
"""
_d = tempfile.mkdtemp()
open(_d + "/r.c", "w").write(SRC)
subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", _d + "/r.c", "-o", _d + "/r.so", "-lm"])
_L = ctypes.CDLL(_d + "/r.so")
_P = lambda x, t: None if x is None else x.ctypes.data_as(ctypes.POINTER(t))


class Rec:
    def __init__(self, path):
        d = np.load(path)
        self.NE, self.NI, self.cyc, self.typ, self.sym = int(d["NE"]), int(d["NI"]), int(d["cyc"]), d["typ"], d["sym"]
        self.d = {}
        for m in ("train", "omit"):
            S = np.unpackbits(d[m + "_S"], axis=1)[:, :self.NE + 2 * self.NI].astype(bool)
            self.d[m] = dict(S=S, a=np.ascontiguousarray(d[m + "_a"]), s=d[m + "_s"], e=d[m + "_e"], o=d[m + "_o"])

    def senders(self, m, inh):
        """撃った送り手（興奮 ＋ inh なら 樹状突起側の抑え）を 周ごとの並びに"""
        S = self.d[m]["S"]
        S = np.concatenate([S[:, :self.NE], S[:, self.NE + self.NI:]], 1) if inh else S[:, :self.NE]
        t, i = np.nonzero(S)
        return np.concatenate([[0], np.cumsum(np.bincount(t, minlength=len(S)))]).astype(np.int32), i.astype(np.int32), S.shape[1]

    def disc(self, p):
        q = self.d["omit"]; e, o, s = q["e"], q["o"], q["s"]
        ag = np.arange(len(e)) % self.cyc
        m = (e >= 0) & (s < 0) & (ag >= 15 / 1.067) & (ag < 50 / 1.067)
        ce, co = self.sym[e[m]], self.sym[o[m]]
        x, y = p[m][ce & ~co].mean(), p[m][co & ~ce].mean()
        return x, y, (x - y) / (x + y)


def go(r, eta=0.01, late=40, inh=False, eta_i=0.02, late_i=None, full=False, sgn=False, passes=1, w=None, seed=0, ksh=0.2, wi0=0.05):
    ptr, idx, ns = r.senders("train", inh)
    g = np.random.default_rng(seed); NB = r.sym.shape[1]
    if w is None:
        w = (g.random((ns, NB)) * 0.02).astype(np.float32)
        if inh:
            w[r.NE:] = g.random((ns - r.NE, NB)) * 2 * wi0
    a = r.d["train"]["a"]; p = np.empty_like(a); f = ctypes.c_float
    call = lambda T, P, I, a, L, p: _L.run(T, ns, r.NE, NB, _P(P, ctypes.c_int), _P(I, ctypes.c_int), _P(a, f), _P(w, f), L, late, late if late_i is None else late_i, f(eta), f(eta_i), int(full), int(sgn), 400, _P(p, f), None, f(ksh))
    for _ in range(passes):
        call(len(a), ptr, idx, a, 1, p)
    n = len(a) // 4
    win = 1 - ((a[-n:] - p[-n:]) ** 2).sum() / ((a[-n:] - a[-n:].mean(0)) ** 2).sum()
    ptr, idx, _ = r.senders("omit", inh); ao = r.d["omit"]["a"]; po = np.empty_like(ao)
    call(len(ao), ptr, idx, ao, 0, po)
    return dict(win=win, disc=r.disc(po), w=w, po=po)
