# PA2 實作講義：Mel Spectrogram on RISC-V Vector

> 目標：用 RVV（RISC-V Vector）intrinsics 寫出 `fft`、`power_spectrum`、`mel_filter_bank` 三個 kernel，同時兼顧**正確性**（60 分）與**效能**（80 分）。
>
> 本講義帶你逐段理解 `src/main.c` 的實作，並把關鍵數學與 RVV 的 API 對在一起。

---

## 0. Mel Spectrogram 在算什麼？

一句話描述整條 pipeline：

```
audio ──hann_window──► stft ──power_spectrum──► mel_filter_bank ──► mel_spec
```

- **STFT**：把 1D 音訊依 `HOP_LENGTH=160` 切成許多 frame，每個 frame 長 `N_FFT=512`，對每個 frame 做 FFT，只保留 `N_FREQ_BINS = 257` 個頻率 bin。
- **Power spectrum**：每個 bin 的複數值 `(re, im)` 變成功率 `re² + im²`。
- **Mel filter bank**：把 257 維功率向量用 `(N_MELS=40, 257)` 的矩陣線性組合成 40 維的 mel 向量。

我們只要動 `src/main.c` 裡三個函式的骨架，其他都已經寫好（`utils.c` 呼叫你寫的函式形成 pipeline，`bench.c` 是評分用的測試 harness）。

---

## 1. RVV 小抄

RVV 採可變長度向量模型。每次迴圈開頭呼叫 `vsetvl`，硬體會回傳「本次可處理幾個元素」的 `vl`；剩下都交給向量指令。

核心樣板（strip-mining loop）：

```c
for (size_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m4(n - i);   // 告訴硬體：我還有 n-i 個元素
    // ... 用 vl 個 lane 做 load / compute / store ...
    i += vl;
}
```

本專案最常用到的 intrinsic（f32 為例，mN 代表 LMUL）：

| 指令 | 功能 |
| --- | --- |
| `__riscv_vsetvl_e32mN(avl)` | 設定 SEW=32、LMUL=N，回傳 `vl` |
| `__riscv_vle32_v_f32mN` | 單步 (unit-stride) 讀 |
| `__riscv_vlse32_v_f32mN` | 步長 (strided) 讀，stride 單位是**位元組** |
| `__riscv_vse32_v_f32mN` | 單步寫 |
| `__riscv_vfmul_vv_f32mN` | 向量乘 |
| `__riscv_vfmacc_vv_f32mN` | `vd += a * b`（FMA） |
| `__riscv_vfnmsac_vv_f32mN` | `vd -= a * b`（負 FMA，減法累加） |
| `__riscv_vfredusum_vs_f32mN_f32m1` | 非排序向量加總，收斂成一個 scalar |
| `__riscv_vfmv_v_f_f32mN` | 廣播 scalar 成向量（常拿來初始化累加器） |
| `__riscv_vfmv_f_s_f32m1_f32` | 從向量的 lane 0 取出 scalar |
| `__riscv_vfmacc_vv_f32mN_tu` | tail-undisturbed 的 FMA（partial 累加必備） |

LMUL 越大，每條指令處理越多 lane，但一個邏輯暫存器會佔掉越多實體暫存器。VLEN 預設 128-bit 時：

- LMUL=1：一次 4 個 f32
- LMUL=2：一次 8 個
- LMUL=4：一次 16 個

LMUL=4 是本專案最常用的設定，能把 throughput 拉到最大。

---

## 2. `fft()`：Cooley–Tukey Radix-2

### 2.1 演算法

Radix-2 in-place FFT 分兩個 phase：

1. **Bit-reversal permutation**：把輸入陣列依「索引的位元反轉」重排。
2. **log₂n 個 stage 的 butterfly**：每個 stage 的群組長度 `len` 翻倍（2, 4, 8, …, n），每個群組內配對做下面的 butterfly：

```
t          = w_k · a[i + k + half]        // 複數乘
a[i+k+half] = a[i+k] − t
a[i+k]      = a[i+k] + t
```

其中 `w_k = exp(−2πj·k / len)` 是 twiddle factor。**不同的 k 是彼此獨立的**，所以這個內層 loop 天生適合向量化。

### 2.2 實作重點

#### (a) Twiddle table 只算一次

直接 `cosf / sinf` 很貴。我預先把「最大 stage」的 twiddle 算好：

```c
tw_cos[k] = cos(-2π · k / n),  k = 0..n/2-1
tw_sin[k] = sin(-2π · k / n)
```

若目前 stage 的長度是 `len`，那它需要的 twiddle `exp(-2πj·k/len)` 其實等於 `tw[k · (n/len)]`——也就是從大表裡以 `stride = n/len` 取樣。因為在一次呼叫內 `n` 不變，所以用靜態 buffer + 快取 key `tw_n_cached` 避免重算：

```c
static float tw_cos[MAX_FFT_N/2], tw_sin[MAX_FFT_N/2];
static size_t tw_n_cached = 0;
```

Pipeline 裡 `fft` 被呼叫幾百次但 `n` 永遠是 512，真正算 sin/cos 只會發生第一次。

#### (b) Bit-reversal 留給 scalar

Bit-reversal 只有 O(n) 很短，而且每個元素要不要交換依賴位元判斷，向量化後還要做 masked scatter，得不償失。n ≤ 4096 時 scalar 版本只佔總 cycles 的很小一部分。

#### (c) 向量化的 butterfly

重點結構：

```c
for (len = 2; len <= n; len <<= 1) {
    half = len >> 1;
    stride = n / len;              // twiddle 採樣距

    for (i = 0; i < n; i += len) { // 走過每個 group
        // 同一個 group 裡，k = 0..half-1 互相獨立
        while (k < half) {
            vl = vsetvl_e32m2(half - k);

            // 1) 讀 twiddle（strided）
            wr = vlse32(tw_cos + k*stride, stride*4, vl);
            wi = vlse32(tw_sin + k*stride, stride*4, vl);

            // 2) 複數乘： t = w · a
            //    tr = wr*ar - wi*ai
            //    ti = wr*ai + wi*ar
            tr = vfmul(wr, ar);          // tr = wr * ar
            tr = vfnmsac(tr, wi, ai);    // tr -= wi * ai
            ti = vfmul(wr, ai);          // ti = wr * ai
            ti = vfmacc(ti, wi, ar);     // ti += wi * ar

            // 3) butterfly
            // upper = lower - t, lower = lower + t
            ...
        }
    }
}
```

**為什麼選 LMUL=2？** 因為 butterfly 需要同時活著的向量暫存器有：`wr, wi, ar, ai, tr, ti, br, bi = 8 個`。LMUL=4 時每個邏輯暫存器吃掉 4 個實體暫存器，8×4 = 32 用滿，編譯器幾乎沒迴旋空間；LMUL=2 時 8×2 = 16 只佔一半實體暫存器，留足空間給其他指令 issue。

**為什麼用 `vfnmsac` 而不是兩個 `vfmul` 再相減？** FMA 單條指令做「乘 + 加/減」同時提高精度與吞吐量，而且少一條指令。

#### (d) 邊界安全

- `n < 2` 直接 return（1 點 DFT 就是自己）。
- 小的 `half`（如 half=1, 2）時 `vsetvl` 會自動把 `vl` 夾成 1 或 2，邏輯仍然正確，只是無法吃滿 SIMD lane——這是 strip-mine loop 的固有特性，不用特別處理。

### 2.3 目標效能

基準線 1,590,000 cycles，我們目標 ≥ 1.45×（即 ≤ 1.1M）。大 stage（half ≥ vlmax=8）吃滿向量，小 stage 雖然 under-utilized 但總量不多，整體通常能拿到 15–20 分。

---

## 3. `power_spectrum()`：`re² + im²`

### 3.1 問題

輸入是 interleaved 格式 `[re0, im0, re1, im1, …]`。要輸出 `output[i] = re_i² + im_i²`，i = 0..num_frames·257 − 1。

### 3.2 關鍵 trick：strided load

只要用 `vlse32` 的 byte-stride = 8（= 2 × sizeof(float)），就能一次把所有 re 灌進一個向量暫存器；同樣 offset 差 4 bytes 就能撈 im：

```c
vfloat32m4_t re = vlse32(stft_data + 2*i    , 8, vl);
vfloat32m4_t im = vlse32(stft_data + 2*i + 1, 8, vl);
```

之後 `re² + im²` 用一條 `vfmul` + 一條 `vfmacc` 收掉。

### 3.3 為什麼選 LMUL=4

本 kernel 暫存器需求很少（re, im, p 三條即可），所以吃 LMUL=4 拉到每指令 16 lane，吞吐最大化。

### 3.4 目標效能

基準線只有 113,000 cycles。在純 scalar 版本下每個 bin 要做「兩次 load + 乘加 + store」約 5–6 條指令；向量化後 16 個 bin 只需 5 條指令，輕鬆超過 10×。

---

## 4. `mel_filter_bank()`：矩陣乘（blocked dot-product）

### 4.1 數學

對每個 frame $f$ 與 mel band $m$：

$$\text{output}[f][m] = \sum_{k=0}^{K-1} \text{power}[f][k] \cdot \text{mel\_bank}[m][k]$$

即 `output = power @ mel_bank.T`，每個 output 元素是一個長度 `n_freq_bins (= 257)` 的內積。

### 4.2 向量化一個 dot product

用 LMUL=4 的 strip-mine loop，把 `p` 和 `m` 各讀 16 個 lane 乘起來累加到 `vacc`，最後 `vfredusum` 收成 scalar：

```c
vfloat32m4_t vacc = vfmv_v_f(0.0f, vlmax);
for (k = 0; k < 257; k += vl) {
    vl = vsetvl_e32m4(257 - k);
    vp = vle32(p_row + k, vl);
    vm = vle32(mel_row + k, vl);
    vacc = vfmacc_tu(vacc, vp, vm, vl);   // vacc += vp * vm
}
scalar = vfredusum(vacc, zero);
```

### 4.3 為什麼要 **tail-undisturbed** (`_tu`)?

257 不是 16 的倍數，最後一圈會出現 `vl < vlmax`。預設的 Tail Agnostic 語意允許硬體把 tail lane 蓋成 1（implementation-defined），會污染我們辛苦累加的部分和。改用 `__riscv_vfmacc_vv_f32m4_tu` 明確保留 tail，才不會丟資料。

### 4.4 外層優化：2-way mel blocking

最陡的效能目標在這裡（8×）。關鍵觀察：同一個 frame 的 `p_row` 對所有 40 個 mel 都是一樣的，如果一次只處理一個 mel，`p_row` 會被重覆讀 40 次。

把 mel 兩兩一組，**一次讀 power、並行累加到兩個 acc**：

```c
for (m = 0; m + 1 < n_mels; m += 2) {
    vacc0 = 0;  vacc1 = 0;
    while (k < 257) {
        vl = vsetvl_e32m4(257 - k);
        vp  = vle32(p_row     + k, vl);         // ⭐ 只 load 一次
        vm0 = vle32(mel_row0  + k, vl);
        vm1 = vle32(mel_row1  + k, vl);
        vacc0 = vfmacc_tu(vacc0, vp, vm0, vl);
        vacc1 = vfmacc_tu(vacc1, vp, vm1, vl);
        k += vl;
    }
    // reduce vacc0, vacc1 分別存到 out[m], out[m+1]
}
```

收益：
- **load 減半**：power 讀取次數從 40 降到 20（每組 2 個 mel 共用）。
- **暫存器足夠**：`vp + vm0 + vm1 + vacc0 + vacc1 = 5 條 m4`，共 20 個實體暫存器，仍留有空間。
- **可擴充**：同樣的思路可以 3-way、4-way，但 LMUL=4 下會被實體暫存器數量卡住（32 個）。

#### 處理奇數 n_mels

若 `n_mels` 是奇數，跑完 2-way 後可能還剩最後一個 m。我補了一段 fallback 單 mel loop（邏輯與 2-way 路徑完全一致，只是少一個 acc）。local judge 的 `N_MELS=40` 是偶數所以 fallback 用不到，但為了程式對任意 `n_mels` 都合法，保留這段比較保險。

### 4.5 目標效能

基準線 3,130,000 cycles，目標 ≥ 8×（≤ 392K）。2-way blocking 大約能拿 4–6×，足夠 15 分；若要衝 20 分可嘗試 3-way 或更激進的排程。

---

## 5. Pipeline 串接（`melspectrogram` benchmark）

`utils.c` 已幫你把三個 kernel 串成 end-to-end pipeline：

```
audio ─► stft() ─► stft_buf
          stft()` 內部逐 frame 呼叫 fft()
stft_buf ─► power_spectrum() ─► power_buf
power_buf ─► mel_filter_bank() ─► output
```

你的 `fft`、`power_spectrum`、`mel_filter_bank` 任一個變快，整條 pipeline 都會跟著變快。`melspectrogram` 的目標是 1.75×，三個 kernel 都至少過門檻後通常會一起滿足。

---

## 6. 正確性驗證建議

本環境無 RISC-V 工具鏈，我在 host 端寫了**scalar 版本**（把 intrinsic 換成純 C，演算法完全相同）並跟 `numpy.fft.fft` / `np.einsum` 比對，三個 kernel 的誤差都遠小於評分容忍 `1e-5 + 1e-4·|truth|`（MEL 甚至 bit-exact）。上傳前建議在 Docker 裡再跑一次：

```bash
docker start pa2
docker exec -it pa2 bash -c "cd /workspace && make judge"
```

看輸出第二個 table 的 `Cycles` 跟 speedup 欄位；若某個 kernel 沒吃到 speedup，先確認：

1. 有 `#include <riscv_vector.h>`？
2. intrinsic 名稱是否拼錯（特別是 `_tu` 後綴）？
3. `vsetvl` 回傳的 `vl` 是否真的被傳進 load/store 裡？
4. 有沒有殘留的 `printf` 把 cycle 吃光？

---

## 7. 檔案與檢核清單

| 檔案 | 會交？ | 我做了什麼 |
| --- | :---: | --- |
| `src/main.c` | ✓ | 完整實作三個 kernel |
| `include/mel_spectrogram.h` | ✗ | 未動 |
| `src/utils.c` / `src/bench.c` | ✗ | 未動 |
| `Makefile` | ✗ | 未動 |

提交前檢查：
- [ ] `src/main.c` 裡沒有 `printf` / `fprintf` / `puts`。
- [ ] 三個函式簽名與 header 完全一致。
- [ ] 檔案上傳 Moodle 時不要包資料夾、不要改檔名。

---

## 8. 速查表：實作 ⇄ 數學

| 數學 | 對應的 RVV intrinsic |
| --- | --- |
| `t = w · a` 複數乘 | `vfmul + vfnmsac` 搭一組、`vfmul + vfmacc` 搭一組 |
| `re² + im²` | `vfmul(re,re) → vfmacc(·, im, im)` |
| `Σ p[k]·m[k]` 內積 | `vfmacc` 累加 + `vfredusum` 收斂 |
| 同一向量被多個內積共用 | 外層按 mel 分塊，並行多個 `vacc` |

讀完這份講義後，再回去看 `src/main.c`，三個函式的每一行應該都能對回數學或 RVV 文件的某條 intrinsic。遇到 judge 出錯時，優先用「scalar baseline ↔ 向量化版本」的對照思路 debug。

Good luck in PA2！
