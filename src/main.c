/**
 * @file main.c
 * @brief Student implementation of mel spectrogram core functions.
 *
 * Implements three RVV-accelerated kernels:
 *   1. fft()             - In-place Cooley-Tukey radix-2 FFT
 *   2. power_spectrum()  - |Z|^2 of interleaved complex STFT
 *   3. mel_filter_bank() - Row-wise dot product against mel matrix
 *
 * All vector loops follow the canonical stripmined RVV form:
 *     for (i = 0; i < n; i += vl) { vl = vsetvl(n - i); ... }
 *
 * Python source of truth: scripts/mel_spectrogram.py
 */

#include "mel_spectrogram.h"
#include <math.h>
#include <riscv_vector.h>
#include <stddef.h>

/* =================================================================== */
/*                                FFT                                  */
/* =================================================================== */

/*
 * Precomputed twiddle factors for the largest stage (len == n).
 *   tw_cos[k] = cos(-2*pi*k/n),   tw_sin[k] = sin(-2*pi*k/n),  k = 0..n/2-1
 *
 * For any intermediate stage with butterfly length `len` (len | n), the
 * twiddle w_k = exp(-2*pi*j*k/len) coincides with tw[k * (n/len)].  So we
 * reuse one global table and walk it with a stride of n/len.
 *
 * The cache key `tw_n_cached` avoids recomputing cos/sin when the same
 * `n` is used again (the common case for the 512-point STFT pipeline).
 */
static float tw_cos[MAX_FFT_N / 2];
static float tw_sin[MAX_FFT_N / 2];
static size_t tw_n_cached = 0;

static void init_twiddles(size_t n)
{
  if (tw_n_cached == n)
    return;
  tw_n_cached = n;
  const float base = -2.0f * (float)M_PI / (float)n;
  const size_t half = n / 2;
  for (size_t k = 0; k < half; k++)
  {
    tw_cos[k] = cosf(base * (float)k);
    tw_sin[k] = sinf(base * (float)k);
  }
}

void fft(float *__restrict real, float *__restrict imag, size_t n)
{
  if (n < 2)
    return;

  init_twiddles(n);

  /* ---- Phase 1: bit-reversal permutation (scalar) ------------------ */
  /* This is O(n) with small constants; not worth vectorizing for the   */
  /* problem sizes under test (n <= 4096).                              */
  for (size_t i = 1, j = 0; i < n; i++)
  {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
    {
      float tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      float ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
  }

  /* ---- Phase 2: log2(n) butterfly stages --------------------------- */
  /* At stage `s`, len = 2^s and half = len/2.  Each group of `len`     */
  /* consecutive elements performs `half` independent butterflies:      */
  /*                                                                     */
  /*     t         = w_k * a[i + k + half]                              */
  /*     a[i+k]    += t                                                 */
  /*     a[i+k+h]  = a[i+k](orig) - t                                   */
  /*                                                                     */
  /* The `k` loop is fully data-parallel: vectorize with LMUL=2 so we    */
  /* hold wr, wi, ar, ai, br, bi, tr, ti simultaneously without spills.  */
  for (size_t len = 2; len <= n; len <<= 1)
  {
    const size_t half = len >> 1;
    const size_t tw_stride = n / len; /* in elements          */
    const ptrdiff_t tw_bstride = tw_stride * (ptrdiff_t)sizeof(float);

    for (size_t i = 0; i < n; i += len)
    {
      float *pr0 = real + i; /* lower half (indices i..i+half) */
      float *pi0 = imag + i;
      float *pr1 = real + i + half; /* upper half                     */
      float *pi1 = imag + i + half;

      size_t k = 0;
      while (k < half)
      {
        size_t vl = __riscv_vsetvl_e32m2(half - k);

        /* Strided load of twiddles from the shared precomputed table.  */
        vfloat32m2_t wr = __riscv_vlse32_v_f32m2(
            tw_cos + k * tw_stride, tw_bstride, vl);
        vfloat32m2_t wi = __riscv_vlse32_v_f32m2(
            tw_sin + k * tw_stride, tw_bstride, vl);

        /* Unit-stride load of the upper (odd) butterfly operand.       */
        vfloat32m2_t ar = __riscv_vle32_v_f32m2(pr1 + k, vl);
        vfloat32m2_t ai = __riscv_vle32_v_f32m2(pi1 + k, vl);

        /* t = w * a  -- complex multiply via two FMAs.                 */
        /*   tr = wr*ar - wi*ai                                          */
        /*   ti = wr*ai + wi*ar                                          */
        vfloat32m2_t tr = __riscv_vfmul_vv_f32m2(wr, ar, vl);
        tr = __riscv_vfnmsac_vv_f32m2(tr, wi, ai, vl);
        vfloat32m2_t ti = __riscv_vfmul_vv_f32m2(wr, ai, vl);
        ti = __riscv_vfmacc_vv_f32m2(ti, wi, ar, vl);

        /* Load lower (even) operand and emit the butterfly outputs.    */
        vfloat32m2_t br = __riscv_vle32_v_f32m2(pr0 + k, vl);
        vfloat32m2_t bi = __riscv_vle32_v_f32m2(pi0 + k, vl);

        __riscv_vse32_v_f32m2(pr1 + k,
                              __riscv_vfsub_vv_f32m2(br, tr, vl), vl);
        __riscv_vse32_v_f32m2(pi1 + k,
                              __riscv_vfsub_vv_f32m2(bi, ti, vl), vl);
        __riscv_vse32_v_f32m2(pr0 + k,
                              __riscv_vfadd_vv_f32m2(br, tr, vl), vl);
        __riscv_vse32_v_f32m2(pi0 + k,
                              __riscv_vfadd_vv_f32m2(bi, ti, vl), vl);

        k += vl;
      }
    }
  }
}

/* =================================================================== */
/*                           power_spectrum                            */
/* =================================================================== */

/*
 * Memory layout for `stft_data` (per frame):
 *     [ re_0, im_0, re_1, im_1, ... , re_{K-1}, im_{K-1} ]
 *
 * Total elements to produce: `total = num_frames * N_FREQ_BINS`.  We walk
 * the output index `i` and use two strided loads (stride = 8 bytes) to
 * harvest real parts into one vector register and imag parts into another.
 * Fused multiply-accumulate then yields re^2 + im^2 in a single pass.
 */
void power_spectrum(const float *__restrict stft_data, size_t num_frames,
                    float *__restrict output)
{
  const size_t total = num_frames * (size_t)N_FREQ_BINS;
  const ptrdiff_t pair_stride = 2 * (ptrdiff_t)sizeof(float);

  size_t i = 0;
  while (i < total)
  {
    size_t vl = __riscv_vsetvl_e32m4(total - i);

    /* Gather all re[] and im[] in two passes of strided loads.        */
    vfloat32m4_t re = __riscv_vlse32_v_f32m4(stft_data + 2 * i,
                                             pair_stride, vl);
    vfloat32m4_t im = __riscv_vlse32_v_f32m4(stft_data + 2 * i + 1,
                                             pair_stride, vl);

    /* p = re*re + im*im                                               */
    vfloat32m4_t p = __riscv_vfmul_vv_f32m4(re, re, vl);
    p = __riscv_vfmacc_vv_f32m4(p, im, im, vl);

    __riscv_vse32_v_f32m4(output + i, p, vl);
    i += vl;
  }
}

/* =================================================================== */
/*                          mel_filter_bank                            */
/* =================================================================== */

/*
 * Computes  output[f][m] = <power[f], mel_bank[m]>  for every (frame, mel).
 *
 * Core idea:
 *   - Inner reduction uses LMUL=4 so one vfmacc processes up to 16 f32 lanes.
 *   - We block along the mel dimension by 2 so each `power` load is reused
 *     for two independent dot products, halving memory traffic on power.
 *   - Tail-undisturbed (`_tu`) keeps partial sums alive across stripmine
 *     iterations where `vl < vlmax` (n_freq_bins = 257, not a multiple of
 *     vlmax).  A final vfredusum collapses each accumulator to a scalar.
 *   - An odd remaining mel (when n_mels is odd) falls through to a single
 *     dot-product loop using the same pattern.
 */
void mel_filter_bank(const float *__restrict power,
                     const float *__restrict mel_bank, size_t num_frames,
                     size_t n_mels, size_t n_freq_bins,
                     float *__restrict output)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m4();

  for (size_t frame = 0; frame < num_frames; frame++)
  {
    const float *p_row = power + frame * n_freq_bins;
    float *out_row = output + frame * n_mels;

    size_t m = 0;

    /* ---- 2-way blocked path: two mels share each power load --------- */
    for (; m + 1 < n_mels; m += 2)
    {
      const float *mel_row0 = mel_bank + (m + 0) * n_freq_bins;
      const float *mel_row1 = mel_bank + (m + 1) * n_freq_bins;

      vfloat32m4_t vacc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
      vfloat32m4_t vacc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

      size_t k = 0;
      while (k < n_freq_bins)
      {
        size_t vl = __riscv_vsetvl_e32m4(n_freq_bins - k);
        vfloat32m4_t vp = __riscv_vle32_v_f32m4(p_row + k, vl);
        vfloat32m4_t vm0 = __riscv_vle32_v_f32m4(mel_row0 + k, vl);
        vfloat32m4_t vm1 = __riscv_vle32_v_f32m4(mel_row1 + k, vl);
        vacc0 = __riscv_vfmacc_vv_f32m4_tu(vacc0, vp, vm0, vl);
        vacc1 = __riscv_vfmacc_vv_f32m4_tu(vacc1, vp, vm1, vl);
        k += vl;
      }

      __riscv_vsetvl_e32m4(vlmax);
      vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
      vfloat32m1_t vsum0 =
          __riscv_vfredusum_vs_f32m4_f32m1(vacc0, vzero, vlmax);
      vfloat32m1_t vsum1 =
          __riscv_vfredusum_vs_f32m4_f32m1(vacc1, vzero, vlmax);
      out_row[m] = __riscv_vfmv_f_s_f32m1_f32(vsum0);
      out_row[m + 1] = __riscv_vfmv_f_s_f32m1_f32(vsum1);
    }

    /* ---- Odd leftover (single dot product) -------------------------- */
    for (; m < n_mels; m++)
    {
      const float *mel_row = mel_bank + m * n_freq_bins;
      vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
      size_t k = 0;
      while (k < n_freq_bins)
      {
        size_t vl = __riscv_vsetvl_e32m4(n_freq_bins - k);
        vfloat32m4_t vp = __riscv_vle32_v_f32m4(p_row + k, vl);
        vfloat32m4_t vm = __riscv_vle32_v_f32m4(mel_row + k, vl);
        vacc = __riscv_vfmacc_vv_f32m4_tu(vacc, vp, vm, vl);
        k += vl;
      }
      __riscv_vsetvl_e32m4(vlmax);
      vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
      vfloat32m1_t vsum =
          __riscv_vfredusum_vs_f32m4_f32m1(vacc, vzero, vlmax);
      out_row[m] = __riscv_vfmv_f_s_f32m1_f32(vsum);
    }
  }
}
