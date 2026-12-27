/* genten_cry_alone.c — 泣き・笑いの集まりだけ（一枚なし・学びなし）を、焼いた素子のまま たくさん並べて回す。素子の式は genten_net_fast.c の cycle と同じ
   gcc -O3 -march=native -ffast-math -shared -fPIC -o genten_cry_alone.so genten_cry_alone.c -lm */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>
typedef int64_t L;
static inline uint64_t rot(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline float rnd(uint64_t *s) { uint64_t r = s[0] + s[3], t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rot(s[3], 45); return (r >> 40) * (1.f / 16777216.f); }
static inline int poi(uint64_t *s, float el) { int k = 0; float p = rnd(s); while (p > el) { k++; p *= rnd(s); } return k; }   /* el = exp(-平均) */
static L WA = 0, WB = -1;   /* 一枚からの入り（ext）が来ている間 [WA, WB) 歩。WB < 0 ＝ ずっと */
void window(L a, L b) { WA = a; WB = b; }
static const float *DRV = 0;   /* 網から録った入り [周 × 体]（興奮の口。0 なら使わない） */
void drive(const float *d) { DRV = d; }
/* G 個の集まり × K 体。start/recv/w：送り手ごとの線（recv ＝ 受け手 × 3 ＋ 口）。ext [G×3]：1周に来る 一枚からの撃ちの平均（興奮・細・樹）、we [G×3]：その1発の重さ。Kx > 0：始めの Kx 体が興奮・残りが集まりの中の抑えで、ext は 抑えだけに入る。frac [T×G]：1歩に1回でも撃った（興奮の）体の割合、cnt [T×G]：1歩の撃ちの和 */
void run(L G, L K, L T, const L *start, const int32_t *recv, const float *w, const int32_t *typ, const float *offset, const float *dq, const float *dth, const float *d0,
         const float *W1, const float *B1, const float *W2, const float *B2, const float *ext, const float *we, uint64_t *seed, float *cur, float *trk, uint8_t *fired, float *I, uint8_t *stepf, float *frac, float *cnt, const float *kick, L Kx) {
  const double DT = 1.067; const float D10 = exp(-DT / 10), D5 = exp(-DT / 5), D2 = exp(-DT / 2); L n = G * K; _mm_setcsr(_mm_getcsr() | 0x8040);
  float el[3];
  for (L t = 0; t < T; t++) { memset(stepf, 0, n);
    for (int c10 = 0; c10 < 10; c10++) {
      memset(I, 0, n * 3 * sizeof(float));
      for (L s = 0; s < n; s++) if (fired[s]) for (L e = start[s]; e < start[s + 1]; e++) I[recv[e]] += w[e];
      for (L g = 0; g < G; g++) { const float *x = ext + 3 * g; int on = x[0] + x[1] + x[2] > 0 && t >= WA && (WB < 0 || t < WB); if (on) for (int j = 0; j < 3; j++) el[j] = expf(-x[j]);
        for (L i = g * K; i < (g + 1) * K; i++) {
          float *in = I + 3 * i, *c = cur + 3 * i, *k = trk + 7 * i; if (on) for (int j = 0; j < 3; j++) if (x[j] > 0 && i - g * K >= Kx) in[j] += we[3 * g + j] * poi(seed, el[j]);
          if (DRV) in[0] += DRV[(t * 10 + c10) * n + i];
          for (int j = 0; j < 3; j++) c[j] = c[j] * D5 + in[j];
          float a0 = k[0] * d0[i] + (1 - d0[i]) * c[0], a1 = k[1] * D10 + (1 - D10) * c[1], a2 = k[2] * D10 + (1 - D10) * c[2], q = k[6] * dq[i] + (1 - dq[i]) * c[0];
          float f[8] = {a0, a1, a2, k[3], k[4], k[5], q, offset[i]}, h[32]; int ty = typ[i]; const float *W = W1 + ty * 256; memcpy(h, B1 + ty * 32, sizeof h);
          for (int j = 0; j < 8; j++) for (int m = 0; m < 32; m++) h[m] += f[j] * W[j * 32 + m];
          float lg = B2[ty]; const float *V = W2 + ty * 32; for (int m = 0; m < 32; m++) { float z = h[m]; z = z > 4.97f ? 4.97f : z < -4.97f ? -4.97f : z; float z2 = z * z; lg += V[m] * (z * (135135 + z2 * (17325 + z2 * (378 + z2))) / (135135 + z2 * (62370 + z2 * (3150 + z2 * 28)))); }
          float s = rnd(seed) < 1.f / (1.f + expf(-lg)) ? 1.f : 0.f; if (t < 20 && kick[g] > 0 && rnd(seed) < kick[g]) s = 1.f; fired[i] = s > 0; stepf[i] |= s > 0; if (Kx == 0 || i - g * K < Kx) cnt[t * G + g] += s;
          k[0] = a0; k[1] = a1; k[2] = a2; k[3] = k[3] * D10 + (1 - D10) * s; k[4] = k[4] * dth[i] + (1 - dth[i]) * s; k[5] = k[5] * D2 + (1 - D2) * s; k[6] = q;
        } } }
    for (L g = 0; g < G; g++) { float a = 0; L Ke = Kx > 0 ? Kx : K; for (L i = g * K; i < g * K + Ke; i++) a += stepf[i]; frac[t * G + g] = a / Ke; } }
}
