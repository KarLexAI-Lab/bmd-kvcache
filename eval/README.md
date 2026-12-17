# Evaluation scripts

`sealkv_kl_bmd.py` compares BMD off against on in SealKV's own KL protocol and computes the constants. `ratio_ci.py`
and `bmd_stats.py` hold the statistics. Paths in the commands below are relative to the repository root.

## Compute the constants

`gaussian_constants(arm_name, head_dim, n_rows=32768, seed=1234)` in `eval/sealkv_kl_bmd.py` draws Gaussian rows on
the GPU, passes them through SealKV's own codec and returns `g`, `γ`, the MSE and `E[step²]` for keys and values.
The evaluation script calls it on every run, prints the result and stores it in its output under `constants`.

```python
import sys
sys.path.insert(0, "/path/to/bmd-kvcache/eval")
import sealkv_kl_bmd as bmd
bmd.setup_paths("/path/to/sealkv")
print(bmd.gaussian_constants("CPTC_K4V2_full_nvfp4", 128))   # K role: 4-bit keys; V role: 2-bit values
```

`constants/constants.csv` lists every constant used in the paper. The constants of the paper's own 2-bit uniform
cache are closed-form values from Max's table, not Monte Carlo.

## Reproduce the KL comparison on SealKV's protocol

The protocol is SealKV's own `benchmarks/kld` harness, unchanged: the WikiText-2 test text, 32 chunks of 4,096
tokens, KL from the BF16-cache model scored on positions 2,048 to 4,094 of each chunk (65,504 positions in all),
with SealKV's sink of 128 rows and window of 256 rows. The script runs on an **unmodified** SealKV checkout and does
not need the patch: it applies BMD in its own block function and attention function.

Step 1. Fetch the text and produce SealKV's own result for the arm. `<WIKITEXT>` is the file that
`fetch_wikitext2.py` writes (`wiki.test.raw`).

```bash
cd /path/to/sealkv
python benchmarks/kld/fetch_wikitext2.py
python benchmarks/kld/run_kld.py --preset kvgrid --arms CPTC_K4V2_full_nvfp4 \
    --model Qwen/Qwen3-8B --wikitext <WIKITEXT> --out <SEALKV_OUT>/q8
```

`CPTC_K4V4_full_nvfp4` and `sealkv_exact_k4` are in SealKV's preset `widths` instead of `kvgrid`.

Step 2. Run the comparison, one arm per call:

```bash
python /path/to/bmd-kvcache/eval/sealkv_kl_bmd.py --sealkv /path/to/sealkv \
    --model Qwen/Qwen3-8B --wikitext <WIKITEXT> \
    --arm CPTC_K4V2_full_nvfp4 --modes off on_same null_same \
    --official-json <SEALKV_OUT>/q8/CPTC_K4V2_full_nvfp4.json --out <OUT>/q8_CPTC_K4V2.json
```

| Mode | What it runs |
|---|---|
| `off` | SealKV's arm, exactly as its `run_kld.py` runs it. |
| `on_same` | BMD. The attention function receives the same mask as `off`, with the per-key term added. |
| `null_same` | The same registration with `g = 1` and `γ = 0`. It returns early to the stock attention call, so it shows that the registration itself changes nothing. |
| `nullf_same` | `on_same`'s own attention call with the term multiplied by zero and uncorrected payloads. It shows that the changed call itself changes nothing. |
| `konly_same`, `vonly_same` | The key part or the value part of BMD alone. |

The output records two checks: `results.off.matches_official_exactly` (the `off` mean KL equals SealKV's own JSON)
and `results.null_same.bit_identical_to_off`.

`results.<mode>.vs_off` holds the paired bootstrap of the mean difference over the 32 chunks (10,000 resamples,
seed 0, percentile interval), divided by the `off` mean. For a ratio-of-means interval, run
`python eval/ratio_ci.py out.json <OUT>/q8_*.json`.

The results of these runs are in the [main README](../README.md#through-sealkvs-released-code).

## Status of the released files

- The table of results through SealKV's released code in the main README was produced with an earlier version of `eval/sealkv_kl_bmd.py`. The released version adds the `nullf_same` control and two output fields (`signs_first`, `sealed_fraction`), has clearer comments, and omits modes for a baseline that the paper does not report. It was not re-run after these edits. `eval/bmd_stats.py` and `eval/ratio_ci.py` were checked to give the same numbers as the versions used for the paper.
- The sealed-fraction check counts blocks for a context of 4,096 tokens, the protocol value. It is not correct for another `--n-ctx`.
