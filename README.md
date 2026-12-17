# Decode What Attention Reads: Bias-Matched Decoding of Low-Bit KV Caches

[Paper](https://www.alphaxiv.org/abs/2612.bias-matched-decoding-kv-caches) · [PDF](paper/bmd-kvcache.pdf) · [DOI](https://doi.org/10.83249/5vww-m906) · [Quick start](#quick-start) · [Results](#results) · [Reproducing the results](#reproducing-the-results)

Bias-matched decoding (BMD) changes how a compressed KV cache is decoded. It divides the coded keys and values by
the quantizer's gain and subtracts one term from each compressed attention score. It stores nothing, needs no model
data and no calibration, and leaves the cache format and size unchanged. This repository ships it as a patch for
[SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference).

**On SealKV's served kernels, BMD lowers the KL divergence from the BF16 model by 46.1% at K2V2 and 28.1% at K4V2
on Qwen3-8B, with zero extra bits and a median 0.87% of decode-attention time.**

<p align="center">
  <img src="assets/bmd_mechanism.png" width="49%" alt="A 2-bit KV cache misreads attention: share of attention on the compressed keys is 91% of the original with the usual decoder, 126% and 112% when only the shrink is undone, and 108% and 101% with BMD">
  <img src="assets/bmd_results.png" width="49%" alt="BMD results: 46% and 28% lower KL on SealKV's served K2V2 and K4V2 kernels, 32 to 62% lower on a held-out test, with 0 extra bits, no calibration data and 0.87% more kernel time">
</p>

*Left: the share of attention that reaches the compressed keys, relative to the BF16 model, on two 32K-token
development chunks with a 2-bit uniform cache. The usual decoder gives 91%; undoing only the shrink gives 126%
(Qwen3-8B) and 112% (Llama-3.1-8B-Instruct); BMD gives 108% and 101%. Right: the main results below.*

- **Lower KL at the same bits.** On a held-out test at 32K tokens, KL falls by 32.2% to 61.9% across Qwen3-8B,
  Llama-3.1-8B-Instruct and Qwen3-14B, with every book improved.
- **Nothing stored, nothing fitted.** Three constants per quantizer, computed once from Gaussian rows passed through
  the quantizer's own encoder and decoder.
- **One switch in SealKV.** `SEALKV_DECCOR=1` turns the correction on. With it unset, kernels and encoders are
  bit-identical to SealKV at commit `37c72bb1`.

`KxVy` is SealKV's notation: `x` bits per key element and `y` bits per value element.

## How it works

![Four decoders of the same codes, the attention mass each gives on compressed keys, and KL per held-out book](assets/fig_overview.png)

*(a) Four decoders of the same codes. (b) Attention mass on compressed keys under D0, D1 and D2, divided by the mass
the BF16 model puts on the same positions (two 32K-token development chunks, a 2-bit uniform cache). (c) KL of each
held-out book with the uncorrected cache and with BMD; every point lies below the diagonal.*

Low-bit KV quantizers choose reconstructions that minimize squared error. Such reconstructions are shrunk on
average: the decoded payload is `g · r + noise` with a gain `g < 1`. Attention reads keys through `exp(logit)`, so
the shrink lowers the logits of compressed keys while the noise raises their expected weight. BMD corrects both:

- **keys:** the payload is divided by the key gain `g_K`, and each compressed key `t` gets the logit term
  `− ½ c² γ ‖q‖² s_t²` (`c` is the softmax scale, `q` the query of one head, `s_t` the row scale the cache already
  stores);
- **values:** the payload is divided by the value gain `g_V`;
- block means, sink rows and window rows are used as stored.

The three constants `g_K`, `g_V` and `γ` depend only on the quantizer and its bit width. They are computed once from
Gaussian rows passed through the quantizer's own encoder and decoder:
`g = ⟨r, r̂⟩ / ⟨r, r⟩` and `γ = (E[r̂²] / g² − E[r²]) / E[s²]`.

## Quick start

Apply the patch to a SealKV checkout and set up the environment with SealKV's own `scripts/setup_env.sh`.

```bash
git clone https://github.com/Dao-AILab/sealkv-kv-quant-inference.git sealkv
cd sealkv
git checkout 37c72bb1e083e428bd14526ec6256a4110ba7875
git apply --check /path/to/bmd-kvcache/patch/sealkv_bmd.diff
git apply /path/to/bmd-kvcache/patch/sealkv_bmd.diff
```

Set `SEALKV_DECCOR=1` in the environment before the process starts, then serve or evaluate as in SealKV's own
instructions. Two checks, both on a GPU:

```bash
# With the switch off, kernels and encoders are bit-identical to the unmodified commit
python scripts/deccor_offident.py --official /path/to/unmodified/sealkv
# With the switch on: kernels against an FP32 reference that includes the term, and the encoder scales
SEALKV_DECCOR=1 python -m pytest tests/test_deccor.py
```

What the patch changes, what the switch does and the known limitations are in [patch/README.md](patch/README.md).

## Results

### KL divergence

![KL change with BMD at 2 to 4 bits, on the validation and final test, and in SealKV's WikiText-2 protocol](assets/fig_kl.png)

*(a) KL from BF16 against whole-cache bits per value for 2-, 3- and 4-bit caches on development books, uncorrected
and with BMD. (b) Relative KL change with BMD on the validation split and the final test, with 95% intervals.
(c) Relative KL change in SealKV's WikiText-2 protocol on one code path, and on SealKV's served kernels (diamonds).*

Next-token KL divergence from the BF16 model, BMD off against on, at identical cache size.

| Setting | Model | KL off → on | Change [95% interval] |
|---|---|---|---|
| Held-out test, 32K-token PG19, uniform 2-bit cache | Qwen3-8B | 0.0489 → 0.0316 | −35.4% [−41.1, −30.2] |
| | Llama-3.1-8B-Instruct | 0.0251 → 0.0099 | −60.6% [−68.6, −53.3] |
| | Qwen3-14B | 0.0328 → 0.0210 | −36.0% [−42.9, −29.5] |
| SealKV served kernels, K4V2 (KL ×10⁻³) | Qwen3-8B | 4.724 → 3.397 | −28.1% [−39.0, −17.0] |
| SealKV served kernels, K2V2 (KL ×10⁻³) | Qwen3-8B | 19.111 → 10.305 | −46.1% [−54.0, −37.4] |
| SealKV served kernels, K4V4 (KL ×10⁻³) | Qwen3-8B | 1.435 → 1.402 | −2.3% [−7.5, +4.0] |

In SealKV's kernels BMD costs a median 0.87% of decode-attention time over 206 shapes, and the largest batch that
fits in memory is unchanged. Where both gains are close to one, as at K4V4, the effect is small and not significant
on Qwen3-8B. Mean accuracy on six reasoning and retrieval tasks shows no significant change.

### Held-out test at 32K tokens

PG19 books 34 to 49 (15 books; book 36 is too short), contexts of
32,768 tokens, rotation seeds 0 to 2. Mean next-token KL; change with the 95% interval of a paired bootstrap over
books. The Holm-adjusted sign-test p value is 3.66e-4 in every row.

| Model | Cache (bits per value) | uncorrected | BMD | Change | 95% interval | Books improved |
|---|---|---|---|---|---|---|
| Qwen3-8B | uniform INT2 (2.549) | 0.04892 | 0.03158 | −35.4% | [−41.1%, −30.2%] | 15 of 15 |
| Qwen3-8B | NSNQuant-style (2.517) | 0.04382 | 0.02971 | −32.2% | [−38.2%, −26.3%] | 15 of 15 |
| Llama-3.1-8B-Instruct | uniform INT2 (2.549) | 0.02510 | 0.00989 | −60.6% | [−68.6%, −53.3%] | 15 of 15 |
| Llama-3.1-8B-Instruct | NSNQuant-style (2.517) | 0.02986 | 0.01136 | −61.9% | [−70.4%, −54.0%] | 15 of 15 |
| Qwen3-14B | uniform INT2 (2.549) | 0.03281 | 0.02100 | −36.0% | [−42.9%, −29.5%] | 15 of 15 |
| Qwen3-14B | NSNQuant-style (2.517) | 0.03494 | 0.02002 | −42.7% | [−50.1%, −35.6%] | 15 of 15 |

### Through SealKV's released code

BMD off against on in SealKV's own KL protocol, with both arms on one attention path.

Mean KL ×10⁻³; change with the 95% interval of a paired bootstrap over the 32 chunks.

| Model | Arm | off | on | Change | 95% interval |
|---|---|---|---|---|---|
| Qwen3-4B | CPTC_K4V4_full_nvfp4 | 1.7548 | 1.6628 | −5.24% | [−8.28%, −2.43%] |
| Qwen3-4B | CPTC_K4V2_full_nvfp4 | 5.6133 | 4.0466 | −27.91% | [−32.25%, −23.74%] |
| Qwen3-4B | sealkv_exact_k4 | 1.7388 | 1.6140 | −7.17% | [−10.44%, −3.75%] |
| Qwen3-8B | CPTC_K4V4_full_nvfp4 | 1.5986 | 1.8111 | +13.29% | [−3.83%, +35.20%] |
| Qwen3-8B | CPTC_K4V2_full_nvfp4 | 4.5933 | 3.3982 | −26.02% | [−30.33%, −21.71%] |
| Qwen3-8B | sealkv_exact_k4 | 1.5147 | 1.4735 | −2.72% | [−7.44%, +2.93%] |
| Qwen3-14B | CPTC_K4V4_full_nvfp4 | 1.2023 | 1.0491 | −12.74% | [−22.67%, −5.11%] |
| Qwen3-14B | CPTC_K4V2_full_nvfp4 | 3.6311 | 2.3070 | −36.47% | [−48.99%, −27.93%] |
| Qwen3-14B | sealkv_exact_k4 | 1.2678 | 1.1197 | −11.68% | [−24.50%, −3.71%] |

Arm names are SealKV's. `CPTC_K4V4_full_nvfp4` and `CPTC_K4V2_full_nvfp4` are its reference quantizer with 4-bit
keys and 4-bit or 2-bit values; `sealkv_exact_k4` is its served codec with 4-bit keys and values.

Hardware and software of these runs: one NVIDIA H100 80GB per job, SealKV's own environment, PyTorch 2.9.1 with
CUDA 12.8. The served-kernel runs used vLLM 0.16.0 with SealKV's plugin.

### Task accuracy

Six-task mean accuracy (%) over GPQA-Diamond, HumanEval,
AIME 2025, AIME 2026, MATH-500 and needle retrieval; the BF16 mean is 79.69.

| Setting | off | on | Change (points) | 95% interval | one-sided p |
|---|---|---|---|---|---|
| K2V2 | 79.31 | 79.47 | +0.16 | [−0.98, +1.31] | 0.396 |
| K4V2 | 80.61 | 79.99 | −0.63 | [−1.69, +0.40] | 0.879 |
| K4V4 | 79.61 | 80.54 | +0.93 | [−0.38, +2.31] | 0.091 |

No change in mean accuracy is significant, and no per-task change is significant.

## Reproducing the results

| What | Where |
|---|---|
| Apply the patch, switch it on, run its checks | [patch/README.md](patch/README.md) |
| Compute the constants of a quantizer | [eval/README.md](eval/README.md#compute-the-constants) |
| KL divergence, BMD off against on, in SealKV's protocol | [eval/README.md](eval/README.md#reproduce-the-kl-comparison-on-sealkvs-protocol) |
| Every constant used in the paper | [constants/constants.csv](constants/constants.csv) |

## Repository layout

| Path | Contents |
|---|---|
| `patch/sealkv_bmd.diff` | BMD for [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference) at commit `37c72bb1`: its CUDA encoders and decode kernels, its Python encoders and its reference engine, behind the switch `SEALKV_DECCOR=1`. |
| `eval/sealkv_kl_bmd.py` | BMD off against on in SealKV's own KL protocol, on one attention path. It also computes the constants. |
| `eval/ratio_ci.py` | Paired ratio-of-means bootstrap interval for the result files of the script above. |
| `eval/bmd_stats.py` | Paired cluster bootstrap used by the evaluation script. |
| `constants/constants.csv` | Every constant used in the paper and how it was obtained. |
| `patch/README.md`, `eval/README.md` | How to apply the patch and how to reproduce the KL comparison. |
| `paper/bmd-kvcache.pdf` | The paper. |
| `assets/` | The pictures and figures shown in this README. |

The code for the paper's own 2-bit cache and its PG19 experiments is not part of this repository.

## License

Apache-2.0 ([LICENSE](LICENSE)); notices are in [NOTICE](NOTICE). Copyright 2026 KarLex AI, Inc. SealKV is Apache-2.0 software by the
SealKV authors (Dao-AILab); the patch modifies it at commit `37c72bb1`, and the evaluation script imports it without
copying its code.

## Citation

If you use BMD, please cite the paper ([doi:10.83249/5vww-m906](https://doi.org/10.83249/5vww-m906)):

```bibtex
@misc{lex2026bmd,
  title  = {Decode What Attention Reads: Bias-Matched Decoding of Low-Bit {KV} Caches},
  author = {Lex, Vikram},
  year   = {2026},
  doi    = {10.83249/5vww-m906},
  url    = {https://www.alphaxiv.org/abs/2612.bias-matched-decoding-kv-caches},
  note   = {alphaXiv:2612.bias-matched-decoding-kv-caches}
}
```
