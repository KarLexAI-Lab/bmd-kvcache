# BMD patch for SealKV

`sealkv_bmd.diff` adds bias-matched decoding to [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference) at
commit `37c72bb1`, behind the switch `SEALKV_DECCOR=1`.

## Apply the patch

```bash
git clone https://github.com/Dao-AILab/sealkv-kv-quant-inference.git sealkv
cd sealkv
git checkout 37c72bb1e083e428bd14526ec6256a4110ba7875
git apply --check /path/to/bmd-kvcache/patch/sealkv_bmd.diff
git apply /path/to/bmd-kvcache/patch/sealkv_bmd.diff
```

Set up the environment with SealKV's own `scripts/setup_env.sh`.

The patch changes 14 SealKV source files and adds three: the correction module `sealkv/deccor.py`, the tests
`tests/test_deccor.py` and the check `scripts/deccor_offident.py`. It also appends a statement of the changes to
SealKV's `NOTICE`.

## Switching it on

Set `SEALKV_DECCOR=1` in the environment before the process starts. With it unset, every code path, extension name
and compile flag is that of SealKV `37c72bb1`. With it set:

- the encoders write `bf16(std / (2 g))` into the per-row scale slot that otherwise holds `bf16(std / 2)`. The cache
  format and size do not change; the stored scales do;
- the K4V4, K4V2 and K2V2 decode kernels are compiled with `-DSEALKV_DECCOR` and subtract the per-key term from each
  compressed-key score, using the scale they already load for the payload. Because that stored scale holds the
  `1/g_K`, the kernels subtract `½ c² γ g_K² ‖q‖² s'_t²`, which equals `½ c² γ ‖q‖² (std_t / 2)²` up to rounding;
- the corrected kernels are built under their own extension names (suffix `_deccor`), so they never share a build
  cache entry with the uncorrected kernels;
- SealKV's reference engine (`sealkv_hf/vllm_stream.py`) divides payloads by `g` when it seals a block and runs an
  eager FP32 attention with the per-key term.

The constants in `sealkv/deccor.py` are those of SealKV's reference quantizer: 4-bit `g` 0.99252 and `γ` 0.02063;
2-bit `g` 0.92017 and `γ` 0.31910.

## Checks

Both need a GPU.

```bash
# With the switch off, kernels and encoders are bit-identical to the unmodified commit
python scripts/deccor_offident.py --official /path/to/unmodified/sealkv
# With the switch on: kernels against an FP32 reference that includes the term, and the encoder scales
SEALKV_DECCOR=1 python -m pytest tests/test_deccor.py
```

## Known limitations

- The switch is read once per process. Re-installing SealKV's vLLM patch in the same process with a different
  `SEALKV_DECCOR` value is not supported.
- With the correction on, vLLM's cascade-attention path falls back to vLLM's own attention without the logit term,
  while sealed payloads are still divided by `g`.
- The corrected attention of the reference engine is a Python loop and needs eager mode (no CUDA graphs). The served
  plugin with fused kernels runs with CUDA graphs.
- The 3-bit constants (`g` 0.97142, `γ` 0.08968) are unvalidated: SealKV's release has no 3-bit decode kernel, and
  the paper reports no 3-bit result.

## Status of the released file

The results in the paper were produced with an earlier copy of this patch. The released file differs from it only in comments, docstrings and notices, and it leaves out one machine-specific environment file that no other file refers to. No Python or CUDA statement differs. `git apply --check` passes on a fresh checkout of `37c72bb1`. The checks above were not re-run on the released file.
