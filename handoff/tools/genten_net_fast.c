/* genten_net_fast.c — genten_net（写し genten_net_try）の 1周と 40歩で1回りの所を そのまま C に。CPU の試し用。くじは外（torch）から受け取る ⇒ 同じくじなら元と同じ答え
   gcc -O3 -march=native -ffast-math -shared -fPIC -o genten_net_fast.so genten_net_fast.c -lm */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>
typedef int64_t L;
typedef struct {
  L n, N, nx, E, lag_, late, round_, va, vb, pa, pb, fp, fi, fn, ti; int learn;
  const L *start, *degp; int32_t *recv; const uint8_t *bun; const int32_t *snd;
  float *w, *tag, *I, *cur, *trk, *rate, *yf, *amean, *mark, *spk, *pre50, *srate, *pre_g; uint8_t *ring, *fired, *own;
  const float *W1, *B1, *W2, *B2, *dq, *dth, *d0, *offset, *tg; const uint8_t *is_err, *is_out, *exc, *quiet; const int32_t *typ;
  const L *br, *bco; const uint8_t *bnear; float *S0, *Sum, *cnt, *fac, *acc, *moved, *nswap; const float *px, *py; const uint8_t *isp, *is_rep; float *pv, *pvf, *pvm, *mkp, *ef, *jf; const float *eref, *iref;
  float target, clip, etaW, etaP, etaI, smax, prune, pprune, near, S1x, pos;
} P;
void cycle(P *p, L t, float S2, const float *u, const float *ux, const float *pin) {
  const double DT = 1.067; const float D10 = exp(-DT / 10), D5 = exp(-DT / 5), D2 = exp(-DT / 2), DR = exp(-DT / 2000), D30 = exp(-DT / 30), D50 = exp(-DT / 50), k1 = 1000 / DT;
  const float tis = p->ti == 2 ? -1.f : 0.f;   /* toI：抑えの体へ入る線（isp 8）の印に掛ける */
  _mm_setcsr(_mm_getcsr() | 0x8040);      /* とても小さい数を 0 に（遅くなるのを防ぐ） */
  L n = p->n, N = p->N; float *I = p->I; memset(I, 0, n * 4 * sizeof(float)); if (p->fp) memset(p->pv, 0, n * sizeof(float)); if (p->fp >= 2) memset(p->jf, 0, n * sizeof(float)); uint8_t *lag = p->ring + ((t - p->lag_) & 63) * N;
  for (int ph = 0; ph < 2; ph++) for (L s = 0; s < N; s++) {
    if (!(ph ? lag[s] : p->fired[s])) continue;
    L a = ph ? p->start[s] : p->start[s] + p->degp[s], b = ph ? p->start[s] + p->degp[s] : p->start[s + 1]; float g = p->pre_g[s];
    if (p->fp) for (L e = a; e < b; e++) {                       /* nearP：isp 1 ＝ 一枚からの見込みに数える束・2 ＝ その見込みとの差で学ぶ束 */
      int32_t r = p->recv[e]; uint8_t q = p->isp[p->bun[e]]; I[r] += p->w[e]; if (q & 1) p->pv[r >> 2] += p->w[e]; if (q & 4) p->jf[r >> 2] += p->w[e]; if (p->learn) p->tag[e] += g * (q & 2 ? p->mkp[r >> 2] : q & 8 ? p->mark[r] * tis : p->mark[r]);
    } else
    for (L e = a; e < b; e++) { int32_t r = p->recv[e]; I[r] += p->w[e]; if (p->learn) p->tag[e] += g * p->mark[r]; }
  }
  for (L i = 0; i < n; i++) {
    float *c = p->cur + 4 * i, *k = p->trk + 7 * i, *in = I + 4 * i; for (int j = 0; j < 4; j++) c[j] = c[j] * D5 + in[j];
    float a0 = k[0] * p->d0[i] + (1 - p->d0[i]) * c[0], a1 = k[1] * D10 + (1 - D10) * c[1], a2 = k[2] * D10 + (1 - D10) * c[2], q = k[6] * p->dq[i] + (1 - p->dq[i]) * (p->is_err[i] ? c[3] : c[0]);
    float f[8] = {a0, a1, a2, k[3], k[4], k[5], q, p->offset[i]}, h[32]; int ty = p->typ[i]; const float *W = p->W1 + ty * 256; memcpy(h, p->B1 + ty * 32, sizeof h);
    for (int j = 0; j < 8; j++) for (int m = 0; m < 32; m++) h[m] += f[j] * W[j * 32 + m];
    float lg = p->B2[ty]; const float *W2 = p->W2 + ty * 32; for (int m = 0; m < 32; m++) h[m] = tanhf(h[m]); for (int m = 0; m < 32; m++) lg += h[m] * W2[m];
    float s = u[i] < 1.f / (1.f + expf(-lg)) ? 1.f : 0.f; p->own[i] = s > 0;
    k[0] = a0; k[1] = a1; k[2] = a2; k[3] = k[3] * D10 + (1 - D10) * s; k[4] = k[4] * p->dth[i] + (1 - p->dth[i]) * s; k[5] = k[5] * D2 + (1 - D2) * s; k[6] = q;
  }
  uint8_t *new = p->ring + (t & 63) * N; uint8_t *old = p->ring + ((t - p->late) & 63) * N;
  static uint8_t oldc[1 << 20]; memcpy(oldc, old, N); memcpy(new, p->own, n); for (L i = 0; i < p->nx; i++) new[n + i] = ux[i] < pin[i];
  if (p->learn) {
    for (L i = 0; i < n; i++) {
      float sp = p->own[i] ? k1 : 0, a = p->trk[7 * i]; p->rate[i] = p->rate[i] * DR + (1 - DR) * sp; p->yf[i] = p->yf[i] * D30 + (1 - D30) * sp; p->amean[i] = p->amean[i] * DR + (1 - DR) * a;
      float rel; if (p->is_err[i]) rel = fminf(a / fmaxf(p->amean[i], 1e-4f), p->clip) - 1; else rel = (fminf(p->yf[i] / fmaxf(p->rate[i], .3f), p->clip) - 1) * fminf(p->rate[i] / p->tg[i], 1.f);
      if (i >= p->pa && i < p->pb && rel < 0) rel = 0;   /* outPos（声の体）：同じこと */
      if (p->pos > 0 && p->is_out[i] && p->tg[i] != p->target && rel < 0) rel = 0;   /* e3 の emPos：撃っていない・ふだんより少ない間は 印を付けない */
      float v = p->rate[i] / p->tg[i] - 1; if ((p->is_err[i] || p->quiet[i]) && v < 0) v = 0; float *m = p->mark + 4 * i; m[0] = rel * (p->is_out[i] ? 1.f : S2); m[1] = m[2] = v;
      if (p->is_rep[i]) {
        if (p->fp) { p->pvf[i] = p->pvf[i] * D30 + (1 - D30) * p->pv[i]; p->pvm[i] = p->pvm[i] * DR + (1 - DR) * p->pv[i]; p->mkp[i] = (fminf(p->yf[i] / fmaxf(p->rate[i], .3f), p->clip) - fminf(p->pvf[i] / fmaxf(p->pvm[i], 1e-6f), p->clip)) * fminf(p->rate[i] / p->tg[i], 1.f) * S2; }
        if (p->fp >= 2) { p->ef[i] = p->ef[i] * D30 + (1 - D30) * p->jf[i]; p->jf[n + i] = p->jf[n + i] * DR + (1 - DR) * p->jf[i]; p->mkp[i] = (fminf(p->ef[i] / fmaxf(p->jf[n + i], 1e-6f), p->clip) - (p->fp == 3 ? fminf(p->pvf[i] / fmaxf(p->pvm[i], 1e-6f), p->clip) : 1.f)) * fminf(p->rate[i] / p->tg[i], 1.f) * S2; }      /* nearP 2・3：先生は 下からの入り（ef ＝ 30ms の跡、jf の前半 ＝ この周・後半 ＝ ふだん） */
        if (p->fi == 2) m[1] = m[2] = p->yf[i] / p->tg[i] - 1;
        if (p->fi == 1) { p->ef[i] = p->ef[i] * D30 + (1 - D30) * I[4 * i]; for (int j = 0; j < 2; j++) { float *q = p->jf + 2 * i + j; *q = *q * D30 + (1 - D30) * I[4 * i + 1 + j]; m[1 + j] = fminf(p->ef[i] / p->eref[i], p->clip) - fminf(*q / p->iref[2 * i + j], p->clip); } }
      }
    }
    for (L s = 0; s < N; s++) { p->srate[s] = p->srate[s] * DR + (1 - DR) * k1 * new[s]; p->pre_g[s] = p->exc[s] ? p->target / fmaxf(p->srate[s], .5f) : 1.f; p->pre50[s] = p->pre50[s] * D50 + (1 - D50) * new[s]; }
    for (L s = 0; s < N; s++) if (oldc[s]) for (L e = p->start[s]; e < p->start[s] + p->degp[s]; e++) { L r = p->recv[e] >> 2; if (p->is_err[r]) p->tag[e] += (p->trk[7 * r] - p->trk[7 * r + 6]) * S2; }
  }
  memcpy(p->fired, new, N); for (L s = 0; s < N; s++) p->spk[s] += new[s];
}
/* 40歩で1回り：この切れ a..b の 印 → 重さ・付け替え。qr：くじ（m 個）、ar：組の相手を決める数 */
void sweep(P *p, L a0, L a1, float S1, L ar, const float *qr, int acc, float *nw, int32_t *r4o, uint8_t *ok) {
  L m = a1 - a0; float dec = exp(-(double)p->round_ * 10.67 / 2000), lim = 2.5f * p->near;
  for (L i = 0; i < m; i++) {
    L e = a0 + i; int b = p->bun[e], ru = p->br[b], co = p->bco[b]; L r = p->recv[e] >> 2, x = r * 5 + co; float w = p->w[e], t = p->tag[e], S = p->Sum[x], c = p->cnt[x], dw = 0;
    if (ru == 0) dw = p->etaW * S / c * t; else if (ru == 1) dw = p->etaP * t / p->cnt[r * 5 + 4]; else if (ru == 2) dw = p->etaI * t / c; else if (ru == 3 || ru == 6) dw = p->etaW * S / c * t * ((ru == 3 ? S1 : p->S1x) - 1); else if (ru == 7) dw = p->etaW * S / c * t * S1 * (1 - dec);      /* 7：ふつうの興奮の決まり × ①。印は 2秒残り、①が 1 のままなら 足し合わせて ふつうの学びと同じ量 */
    float cap = ru == 2 ? 1200 / c : ru == 1 ? 1e9f : p->smax * (p->Sum[r * 5] + p->Sum[r * 5 + 1] + (p->fn && p->is_rep[r] ? p->Sum[r * 5 + 4] : 0)); if ((ru == 4 || ru == 5) && w > cap) cap = w;
    float v = w + dw; v = v < 0 ? 0 : v; v = v > cap ? cap : v; if (ru == 0 || ru >= 3) v *= p->fac[x]; p->moved[b] += fabsf(v - w); nw[i] = v; p->tag[e] = ru == 3 || ru >= 6 ? t * dec : 0;
    r4o[i] = p->recv[e]; ok[i] = ((ru < 4 || ru >= 6) && v < p->prune * (p->S0[x] / c) * (S / fmaxf(p->S0[x], 1e-9f))) ? 1 : 0;
  }
  for (L i = 0; i < m; i++) if (ok[i]) {
    L j = ((ar - i) % m + m) % m, e = a0 + i, rj = r4o[j] >> 2, s = p->snd[e]; int b = p->bun[e];
    if (s == rj || (p->bnear[b] && (fabsf(p->px[s] - p->px[rj]) > lim || fabsf(p->py[s] - p->py[rj]) > lim))) ok[i] = 2;
  }
  for (L i = 0; i < m; i++) {
    L e = a0 + i, j = ((ar - i) % m + m) % m; int b = p->bun[e], co = p->bco[b]; float v = nw[i];
    if (ok[i] == 1 && ok[j] == 1 && b == p->bun[a0 + j] && i != j && (qr[i] < p->pprune || qr[j] < p->pprune)) { p->recv[e] = r4o[j]; L x = (r4o[j] >> 2) * 5 + co; L r_ = r4o[j] >> 2; if (!(p->br[b] == 3 && r_ >= p->va && r_ < p->vb) && !(p->fn == 2 && (p->isp[b] & 2))) v = (p->br[b] == 1 ? .25f : .5f) * p->Sum[x] / p->cnt[x];      /* va〜vb（outS=2 の声の体）：付け替えた線は 元の細さのまま（重さを足さない） */
      p->tag[e] = 0; p->nswap[b] += 1; }
    p->w[e] = v; if (acc) p->acc[(L)(p->recv[e] >> 2) * 5 + co] += v;
  }
}
