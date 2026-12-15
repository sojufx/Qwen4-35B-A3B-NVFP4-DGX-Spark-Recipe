# Qwen4-35B-A3B NVFP4 on One DGX Spark: 259 tok/s single, 685 tok/s at 4, with prefix caching

My production setup for [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on one
NVIDIA DGX Spark (GB10): SGLang's Qwen4 day-0 image with RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 262K context, 4 concurrent users, thinking, tool
calls and images, with prefix caching so agent turns reuse their history. No custom build: a pinned stock image, two downloads
and one launch script (which applies one one-line SGLang fix at start; see [Agent use](#agent-use)). `fastest` also
mounts a few patched SGLang files from [`patches/sglang/`](patches/sglang) into the stock image.
Three profiles:
- `lossless`: RadixArk's checkpoint as published.
- `fast`: I convert its BF16 dense layers to MXFP8 (+10–16% decode, same scores on my eval).
- `fastest`: `fast` plus an MXFP8 output head and drafter MLP, with saved GB10 kernel tactics, plus a smaller draft
  vocabulary, a learned verify cutoff and two GB10 kernel tiles (+14–21% code, +15–33% prose over `fast`).
- `lean`: `fastest` with my own checkpoint, [`sojufx/Qwen4-35B-A3B-Lean-NVFP4`](https://huggingface.co/sojufx/Qwen4-35B-A3B-Lean-NVFP4).
  It thinks about half as much (~49% less), with the same code and multi-user speed and the best score on my eval. This is
  what I run in production (v3 since 15 December 2026: NVIDIA's official NVFP4 experts).

On my Spark it decodes faster than my tuned [Qwen3.8 Flash-Next TensorFold setup](https://github.com/sojufx/sojufx-Qwen3.8-Flash-Next)
(153 / 403 tok/s) and about 3x faster than the same checkpoint on vLLM with MTP.

## sparkDash Decode Bench

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) 1.8.6 `DecodeBench` on the Spark itself (no network hop),
with the prefix cache on (this recipe). 400 output tokens per request, temperature 0, thinking off, warmed up
first. Aggregate decode tok/s, median of three runs (min–max in brackets). `fastest`: 9 December 2026, on my production
server; `fast` and `lossless`: 5 December 2026.

| Concurrent requests | Code, `fastest` | Prose, `fastest` | Code, `fast` | Prose, `fast` | Code, `lossless` | Prose, `lossless` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **259.1 tok/s** (255.8–260.2) | **119.6 tok/s** (105.7–122.8) | 213.4 (212.6–214.2) | 89.8 (86.3–100.1) | 184.9 (181.3–185.9) | 79.5 (72.3–81.0) |
| 2 | **434.3 tok/s** (421.3–443.7) | **177.3 tok/s** (170.6–177.3) | 382.4 (381.8–383.3) | 142.8 (134.8–142.8) | 303.3 (297.8–330.3) | 125.4 (120.6–129.3) |
| 4 | **684.7 tok/s** (680.9–700.8) | **246.8 tok/s** (242.6–248.9) | 577.5 (576.7–580.4) | 214.1 (208.0–227.6) | 523.3 (519.3–527.5) | 194.6 (192.8–197.1) |

Code drafts very well with DFlash2 (8-token blocks), so it runs fastest; prose is the harder case.

### `lean` profile: my checkpoint with shorter thinking

I studied [UkisAI's Swift fine-tune](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) against the base model tensor by
tensor. In the released checkpoint only 130 attention tensors differ from the base (the experts are byte-identical), so I
built my own checkpoint from those: v1 merged them as-is, converted to MXFP8, into my `fastest` build, with RadixArk's
NVFP4 experts unchanged. For v2 I push the change further: `base + 1.15 × (Swift − base)` for each of the 130 tensors,
computed in FP32 and quantized once (1.30× went shorter still but started getting reasoning problems wrong). For v3 I
compared NVIDIA's new [`nvidia/Qwen4-35B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) with RadixArk's checkpoint
tensor by tensor: same layout, and everything outside the routed experts is byte-identical. NVIDIA's 4-bit experts are
closer to BF16 (8.14% vs 8.59% mean relative error on the experts I sampled, better on every one), so v3 is v2 with all
routed experts replaced by NVIDIA's. It is published as [`sojufx/Qwen4-35B-A3B-Lean-NVFP4`](https://huggingface.co/sojufx/Qwen4-35B-A3B-Lean-NVFP4)
(Apache-2.0, credits in its card; earlier builds are the `v1` and `v2` tags). Same Spark, same server, only the checkpoint
swapped, 12–15 December 2026:

| | `fastest` | `lean` v1 | `lean` v2 | `lean` v3 |
| --- | ---: | ---: | ---: | ---: |
| Code tok/s, 1 / 2 / 4 | 249.5 / 426.4 / 658.0 | 256.8 / 428.1 / 668.2 | 259.1 / 431.5 / 709.4 | 259.5 / 445.8 / 694.6 |
| Prose tok/s, 1 / 2 / 4 | 115.0 / 168.0 / 234.7 | 117.9 / 171.6 / 247.3 | 121.8 / 169.7 / 246.5 | 112.0 / 175.6 / 245.5 |
| Mean thinking tokens, 10 reasoning problems | 294 (10/10) | 192 (10/10) | ~171 (29/30) | **~150** (29/30) |
| Graded eval ([`scripts/quality_eval.py`](scripts/quality_eval.py), 488 prompts) | 313 | 314 | 313 | **315** |

v1 and v2 speeds are from the same session on a warm server (mean of 2 runs); `fastest` vs v1 and v2 vs v3 are separate
sessions. v3's single-user prose was 111–113 in every run, but v2 also measured 109 on the same day as the v3 runs, so the
real gap is between zero and about 8%; code and multi-user speed are the same within noise. On the eval, code (48/48) and
tool calls (60/60) were perfect for all four; arithmetic with thinking was 57, 59, 59 and 59/60. The long-prompt misses
(19/20 for v1 and v2) were the right code wrapped in bold. Scores for one model vary 305–318 across runs, so the totals are
equal within noise. For v2 and v3 I checked the reasoning answers by hand, because my grader also rejects a correct integer
followed by a line of working. Benchmark a freshly started server only after warming it up: my first v2 bench right after a
restart showed a false −8.5% on 4-stream prose.

I also tried other DFlash2 drafters with v3 (incoai's, dymoo's, san-digital's). RadixArk's is still the best overall:
dymoo's at block 16 was ~40% faster on single-user code but much slower on prose, and at block 8 it lowered my eval by 4–6
points.

```bash
LEAN=1 ./scripts/download.sh   # the usual downloads plus the ~42 GB Lean checkpoint (already converted)
docker run --rm --user "$(id -u):$(id -g)" -v ~/qwen4:/models -v "$PWD/scripts:/scripts:ro" --entrypoint python3 \
  lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf /scripts/mx8_draft_convert.py \
  --source /models/Qwen4-35B-A3B-Dflash2 --output /models/Qwen4-35B-A3B-Dflash2-MXFP8-gateup
docker rm -f qwen4-sglang; PROFILE=lean ./start.sh
```

You don't need the `fast` or `fastest` target checkpoints for `lean`. My Hugging Face card has the details.

### Compared on the same Spark, same benchmark

| Setup | Code 1 / 2 / 4 | Prose 1 / 2 / 4 | TTFT 8K / 32K* |
| --- | ---: | ---: | ---: |
| **This recipe, `fastest`: + hot-token drafter, learned verify cutoff, HC and Marlin tiles (9 Dec)** | **259.1 / 434.3 / 684.7** | **119.6 / 177.3 / 246.8** | 1.88 / 7.27 s |
| This recipe, `fastest` as of 8 Dec: + MXFP8 output head and drafter MLP, tuned tactics | 244.2 / 425.1 / 652.5 | 106.9 / 158.5 / 242.2 | 1.89 / 7.28 s |
| This recipe, `fast`: dense layers MXFP8 (5 Dec) | 213.4 / 382.4 / 577.5 | 89.8 / 142.8 / 214.1 | 1.90 / 7.28 s |
| This recipe, `lossless`: SGLang + DFlash2, NVFP4, prefix cache, ReplaySSM verify (4 Dec) | 181.9 / 318.7 / 531.9 | 79.4 / 125.8 / 199.2 | 1.90 / 7.23 s |
| Same without ReplaySSM | 174.0 / 313.9 / 472.4 | 82.8 / 123.0 / 172.3 | 1.90 / 7.24 s |
| Same, prefix cache off (my first version) | 178.7 / 309.2 / 480.7 | 80.8 / 125.1 / 181.8 | 1.89 / 7.21 s |
| vLLM day-0 image, NVFP4, MTP=1, n-gram table in RAM | 56.9 / 110.6 / 189.7 | 52.9 / 96.3 / 152.5 | 1.34 / 5.13 s |
| vLLM day-0 image, NVFP4, MTP=1, n-gram table on SSD | 49.9 / 86.7 / 151.1 | 42.3 / 74.4 / 139.3 | 1.36 / 5.22 s |
| My Qwen3.8 Flash-Next on TensorFold (2 Dec) | 153.0 / 241.4 / 402.6 | 72.8 / 103.0 / 142.6 | – |

\* sparkDash prefill test, single request, salted prompts so nothing is reused.

With the cache on vs off, decode moves within run-to-run noise. The cold-prompt column is the same either way; the cache
only helps when the start of a prompt repeats.

### ReplaySSM verify

`--enable-linear-replayssm-spec` changes how the GDN (linear-attention) layers check drafted tokens: instead of saving a full
state snapshot for every draft position, it keeps a short window of raw inputs and replays it. It passed my canary and
gave me +12% code / +16% prose at 4 users. I also screened adaptive speculation, fused QK-norm+RoPE, the FlashInfer CUTLASS
MoE runner, draft block 6 and an FP8 KV cache: none beat the baseline on my Spark (the FlashInfer CuTe-DSL MoE runner does
not start on GB10).
On 5 December I also tried a 16K prefill chunk (8K prefill 7% slower, 32K no faster) and the Triton GDN prefill kernel
(prefill 9-10% slower); both lost.

### `fast` profile: MXFP8 dense layers

RadixArk's checkpoint keeps the routed experts in NVFP4 but everything else in BF16, and on GB10 decode is limited by memory
bandwidth. [`scripts/mx8_convert.py`](scripts/mx8_convert.py) rewrites 250 dense projections (shared expert, attention
Q/K/V/O, GDN input/output) to MXFP8: FP8 E4M3 weights with one E8M0 scale per 32 values, in ModelOpt's mixed-precision
format that this SGLang build already loads. That is 1.36 GB less to read per token. The router, GDN gates and recurrent
state, norms, embeddings, n-gram table, LM head, vision tower, NVFP4 experts and the drafter are unchanged. The idea comes
from [tonyd2wild's TensorFold recipe](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark), which converts BF16 dense
tensors the same way for its fast mode.

It is lossy (worst per-tensor relative error 2.7%), so before switching my own server I tested it against the BF16
(`lossless`) checkpoint. Results:

| Test (thinking off unless noted) | `fast` (MXFP8) | `lossless` (BF16) |
| --- | ---: | ---: |
| Arithmetic, 300 multi-digit problems | 128 | 126 |
| Arithmetic, thinking on, 60 problems | 57 | 57 |
| Python functions, 48, executed against tests | 48 | 48 |
| Tool calls, 60, arguments checked | 60 | 60 |
| Code hidden in a ~16K-token prompt, 20 | 20 | 20 |
| **Total** | **313 / 488** | **311 / 488** |

#### How I tested MXFP8 against BF16

- **Same everything except the dense weights.** One DGX Spark, same pinned image, same launch flags (DFlash2 block 8,
  ReplaySSM, prefix cache, 262K context, 4 concurrent). Only the mounted checkpoint differed: RadixArk's BF16-dense files vs
  the converted MXFP8 files. I swapped the two servers on the same machine minutes apart (MXFP8 first, then BF16), so
  hardware, clocks and drivers were identical.
- **The eval:** [`scripts/quality_eval.py`](scripts/quality_eval.py), 488 prompts with fixed random seeds, so both models
  get exactly the same questions. Temperature 0, 4 requests in flight, every answer graded by code, not by eye:
  - arithmetic: 300 multi-digit `a*b`, `a*b-c`, `a-b*c` problems, thinking off, "reply with only the number", exact match;
  - arithmetic with thinking on: 60 harder `a*b - c*d` problems, last number in the answer must match;
  - code: 24 small Python functions (Roman numerals, interval merge, LCS, bracket matching...), asked twice each; the
    returned code is executed against fixed test cases;
  - tool calls: 60 requests against two tool schemas (weather, currency conversion); exactly one call, right function,
    right arguments;
  - long context: 20 prompts of ~16K tokens of sensor logs with one "vault override code" hidden at a random position;
    exact recovery.
- **Paired comparison.** Each item is scored on both models. 14 items were right only on MXFP8 and 12 only on BF16, all
  of them arithmetic: 12 vs 10 with thinking off (where the model is near coin-flip, ~42%, on both) and 2 vs 2 with
  thinking on. Code, tool calls and long-context recall were identical. That is a tie, not a measurable loss.
- **A quick check before that** (9 tasks × 5 repeats: arithmetic, code, tool call, image, prose, 32K-token recall) also
  scored 35/45 on both.
- **Speed** is the sparkDash table at the top: both profiles measured on the same day with the same client. Cold prefill
  was about 1% slower with MXFP8.
- **Run-to-run note:** even BF16 does not give byte-identical text on repeated temperature-0 runs (speculative decoding and
  batching change float order), so I compare graded correctness, not exact text.

It is a small eval, not a benchmark suite. tonyd2wild reported an arithmetic drop for his MXFP8 mode on TensorFold; I did
not see one here, likely because this conversion leaves the router, GDN gates and recurrent state in BF16. If you need
output that matches RadixArk's checkpoint exactly, use `lossless`. To check on your own Spark, run the eval on each
profile and compare:

```bash
python3 scripts/quality_eval.py fast.json        # with PROFILE=fast running
python3 scripts/quality_eval.py lossless.json    # with the default profile running
```

### `fastest` profile: MXFP8 output head and drafter, with saved kernel tactics

Two more BF16 weights are read on every decode step: the output head (`lm_head`, 248,320 x 2,048, 0.97 GiB, used by the
target and shared by the DFlash2 drafter) and the drafter's MLP. `fastest` converts both:

- [`scripts/mx8_convert.py --stage C`](scripts/mx8_convert.py) takes the `fast` checkpoint and converts only `lm_head`
  to MXFP8 (-470 MiB). One shard is rewritten; the rest are hard-linked.
- [`scripts/mx8_draft_convert.py`](scripts/mx8_draft_convert.py) converts the drafter's five MLP gate/up pairs to MXFP8.
  The down projection, attention and everything else stay BF16. SGLang marks DFlash2 as not quantizable, so
  [`dflash.py`](patches/sglang/python/sglang/srt/models/dflash.py) (the pinned image's file, patched)
  loads the gate/up weights through SGLang's existing ModelOpt MXFP8 path when the drafter's `config.json` asks for it.
  It also logs the kernel tactic picked for these GEMMs (`TUNED_MXFP8` lines).

**The catch: kernel tactics.** My first try at the MXFP8 output head was 5-10% *slower* than BF16 at 1-2 users. On GB10,
FlashInfer's CUTLASS MXFP8 GEMM has several tactics, and at small batch sizes (8-32 rows: decode with 8-token draft
blocks) the default one is slower than BF16. SGLang's autotuner saves the tactic it picks per shape in a cache file.
With a tactic that swaps the operands, the same GEMMs run 43-47% faster than BF16:

| GEMM, M = 8 rows | BF16 | MXFP8, default tactic | MXFP8, tuned tactic |
| --- | ---: | ---: | ---: |
| Output head, 248,320 x 2,048 | 4,213 µs | slower than BF16 | 2,244 µs (-47%) |
| Drafter gate/up, 12,288 x 2,048 | 205 µs | slower than BF16 | 114 µs (-44%) |

[`tuning/flashinfer-autotune-gb10.json`](tuning/flashinfer-autotune-gb10.json) is my server's tactic file with those
entries. `start.sh` copies it into SGLang's cache on every start of `fastest`, so a re-tune can never leave a slower file
behind. It is keyed to this image (FlashInfer 0.7.4), GB10 and the flags in `start.sh`; check that it took effect with
`docker logs qwen4-sglang 2>&1 | grep TUNED_MXFP8`: during CUDA graph capture you should see `tactic=3` or `4` for
`target.lm_head` and `tactic=1` for `drafter.gate_up`.

**Quality and speed.** In an interleaved A/B (3 rounds, fresh server each time) `fastest` was ahead at every concurrency
in two of three rounds; the first round's server was slower (e.g. 172 code tok/s at 1 user) and I could not find why.
The three runs on my production server since are all in the table above. Eval scores with my
[`quality_eval.py`](scripts/quality_eval.py): `fastest` 305/488, output head alone 311, drafter alone 311, against
307-313 for `fast` across days. All
are within the arithmetic noise of that eval; code, tool calls and long-context recall stayed at 48/48, 60/60 and 20/20.
DFlash2 acceptance on my fixtures was 3.58 tokens per verify step against 3.81 for `fast` (overlapping ranges). The KV
pool is about the same (637K tokens).

### `fastest`, 9 December: draft vocabulary, verify cutoff and two kernel tiles

[Alssndr0's qwen4-35b-a3b-spark](https://github.com/Alssndr0/qwen4-35b-a3b-spark) runs the same image with 27 patched
SGLang files. I tried their changes one at a time on my `fastest` setup and kept two:

- **Hot-token draft head.** The drafter scores only 49,152 of the 248,320 tokens (a list built from model replies in
  coding-agent traces and open-source code), using a copy of those rows of the output head, so each draft step reads
  about a fifth of the head. The target still verifies against the full vocabulary, so output is unchanged.
- **Learned verify cutoff (VL3 + VL1).** A tiny fitted predictor estimates, inside the drafter's CUDA graph, how likely
  each drafted token is to survive. With one request running, the target verifies only the drafts above 0.11 survival
  (`VL1_TAU`), and skips work it would almost certainly throw away. In one run with it off, 1-user code fell from 262 to 77 tok/s.

Both together: +5% code and +10% prose at 1 user, +2% at 4 users, eval 315/488 (`fast` 307–313). I did not keep their
QSA gather kernel (no gain here), their ReplaySSM cache-length/deferred-fold change (−8% code at 2 users) or their FP8
drafter (I keep my MXFP8 one). Their files keep their first-line notices; [`NOTICE`](NOTICE) and
[`patches/ALSSNDR0-PATCHES.md`](patches/ALSSNDR0-PATCHES.md) have the details.

Then two GB10 kernel tiles, both found by sweeping launch settings against the real weights:

- **Hyperconnection mix** ([`hc_mix.py`](patches/sglang/python/sglang/kernels/ops/gemm/hc_mix.py)): 4 warps,
  `BLOCK_J=16`, `BLOCK_R=128` instead of 8 / 32 / 64. The kernel streams 8 MiB of weights per call and is
  bandwidth-bound; the new tile is 3% faster in isolation, about +0.4% at 1 user.
- **Marlin MoE, verify gate/up at 4 users**
  ([`moe_wna16_marlin.py`](patches/sglang/python/sglang/kernels/ops/moe/moe_wna16_marlin.py)): when the target
  verifies 32 rows (4 requests × 8 drafts), the expert gate/up GEMM uses a K128/N128, 256-thread, 1 CTA/SM tile. It won
  every paired round in isolation (+0.7–1.3% of MoE time); at 1–2 users the stock tile stays, because there it did not.
  This one is JIT-compiled on first start, which takes **over 5 minutes**; the result is cached in `CACHE_DIR`.

Things I tried on 9 December that lost: SGLang's four `SGLANG_OPT_DFLASH_*` switches (−1%), draft blocks 4 / 6 / 7 /
10 (−22% / −10% / −4% / −15%) and cutoffs 0.07 / 0.17 (−3% / −4% at 1 user). Block 8 with cutoff 0.11 is the best I found.
Kernel profile of what is left at 4 users: Marlin MoE ~40%, MXFP8 GEMMs ~15%, everything else small, so the remaining
gains need kernel work, not flags.

Check that it all loaded: `docker logs qwen4-sglang 2>&1 | grep -E "TUNED_MXFP8|Marlin C4 verify"`.

### Prefix cache: why agents need it

An agent resends the whole conversation every step. My first version ran with `--disable-radix-cache`, so every step re-read
the full history and long agent runs got slower step by step. With the radix cache on, only the new part is processed:

| 48K-token conversation | Time to first token | Tokens reused |
| --- | ---: | ---: |
| First request (cold) | 11.5 s | 0 |
| Next agent turn (same history + new message) | **0.12 s** | 48,448 |
| Exact repeat of the same request, `CACHE_LEVEL=3` | **1.9 s** | 40,960 |
| Exact repeat, SGLang default checkpoint level 2 | 11.7 s | 0 |

On this hybrid model SGLang also checkpoints the linear-attention (GDN) state. `--mamba-track-interval 1024` (`MAMBA_TRACK`)
checkpoints less often than the default 256; on my Spark 256 cost about 7% prose decode at 1 user and 1024 did not.
`--hybrid-cache-checkpoints-level 3` (`CACHE_LEVEL`) also saves the GDN state at prefill chunk boundaries. At the default
level 2, an identical resend (retries, regenerate, benchmark replays) usually re-read the whole prompt; at level 3 it reuses
everything up to the last checkpoint. Decode stayed within run-to-run noise in my 3-run screen.
Responses carry `usage.prompt_tokens_details.cached_tokens` (`--enable-cache-report`), so you can check reuse.

**Trade-off to know about:** this recipe is decode-first. Cold prompt processing is slower than vLLM. If your workload is
mostly huge new prompts with short answers, try the vLLM launcher in [`vllm/`](vllm/start-vllm.sh).

## What runs

| | |
| --- | --- |
| Hardware | 1x DGX Spark, GB10 (sm_121), 128 GB unified memory |
| Engine | SGLang 0.5.24.dev1+gcd1dc28, image `lmsysorg/sglang@sha256:ee7b5f2e…4eefaf` (Qwen4 day-0, linux/arm64) |
| Target | `RadixArk/Qwen4-35B-A3B-NVFP4`: routed experts NVFP4 W4A4, n-gram (PLE) table FP8, everything else BF16. 46.9 GB. `fast`: dense projections MXFP8 instead of BF16. `fastest`: output head MXFP8 too |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2`: 5-layer DFlash2, BF16, 0.8 GB, block 8 with block verification. `fastest`: MLP gate/up MXFP8 |
| Context | 262,144 tokens, 4 concurrent requests |
| KV cache | BF16 (target and draft) |
| n-gram table | in RAM (`--no-ple-offload-embedding`) |
| Prefix cache | SGLang radix cache, linear-attention state checkpoint every 1024 tokens, checkpoint level 3; KV pool 617K tokens |
| Memory | `--mem-fraction-static 0.65`; lowest MemAvailable during the benchmark ~32 GiB |
| Parsers | `qwen4` reasoning and tool-call parsers |

## Install

```bash
git clone https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe ~/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe
cd ~/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe
./scripts/download.sh          # ~48 GB of weights to ~/qwen4 + the pinned SGLang image, no HF login needed
./start.sh                     # serves http://127.0.0.1:8000/v1 as "qwen4-35b-a3b-nvfp4"
docker logs -f qwen4-sglang    # first boot takes several minutes (weights, JIT, CUDA graph capture)
```

That is the `lossless` profile. For `fast`, build the MXFP8 checkpoint once (CPU only, under 1 GB RAM, ~22 GB extra disk;
unchanged shards are hard-linked) and start with `PROFILE=fast`:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v ~/qwen4:/models -v "$PWD/scripts:/scripts:ro" --entrypoint python3 \
  lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf /scripts/mx8_convert.py \
  --source /models/Qwen4-35B-A3B-NVFP4 --output /models/Qwen4-35B-A3B-NVFP4-MXFP8 --stage B
docker rm -f qwen4-sglang; PROFILE=fast ./start.sh
```

For `fastest` (what I run), also build the output-head checkpoint from the `fast` one (~4 GB extra; the other shards are
hard-linked, so keep both directories on the same filesystem) and the converted drafter:

```bash
for job in "mx8_convert.py --source /models/Qwen4-35B-A3B-NVFP4-MXFP8 --output /models/Qwen4-35B-A3B-NVFP4-MXFP8-head --stage C" \
           "mx8_draft_convert.py --source /models/Qwen4-35B-A3B-Dflash2 --output /models/Qwen4-35B-A3B-Dflash2-MXFP8-gateup"; do
  docker run --rm --user "$(id -u):$(id -g)" -v ~/qwen4:/models -v "$PWD/scripts:/scripts:ro" --entrypoint bash \
    lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf -c "python3 /scripts/$job"
done
docker rm -f qwen4-sglang; PROFILE=fastest ./start.sh
```

Ready when `curl -s http://127.0.0.1:8000/v1/models` answers. Then check everything works:

```bash
python3 scripts/canary.py      # thinking on/off, tool call, image, ~66K-token prompt
```

Settings are env vars: `PROFILE` (`lossless`, `fast`, `fastest` or `lean`), `HOST`, `PORT`, `SERVED_NAME`, `CONTEXT_LENGTH`, `MAX_RUNNING`, `MEM_FRACTION`, `DRAFT_BLOCK`,
`MAMBA_TRACK`, `CACHE_LEVEL`, `SLEEP_ON_IDLE`, `STRICT_THINKING`, `IMAGE_FIX`, `MODELS_DIR`, `IMAGE`, `RESTART_POLICY`. `DRY_RUN=1 ./start.sh` prints the full docker command. I run it on port 8001 behind
my own small OpenAI-compatible proxy that holds the API key. The server itself has **no API key**, so keep `HOST` on
localhost, a LAN or a VPN you trust.

### Memory guard (recommended)

On unified memory, an out-of-memory spike can freeze the whole Spark. [`scripts/memguard.sh`](scripts/memguard.sh) stops the
server if MemAvailable falls under 10 GiB. Install it as a user service with
[`systemd/qwen4-memguard.service`](systemd/qwen4-memguard.service).

## Thinking

Thinking is on by default. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`.
Qwen4's template supports `reasoning_effort` `xhigh`, `high`, `low` and `off`; this SGLang build maps `medium` to `high`, so
clients that send `medium` still work. Model-card sampling: thinking `temperature 1.0, top_p 0.95, top_k 20`.

**Thinking budget.** For agents I now use 16,384, not 8,192: on one long agent task, 8K cut planning short (27 tool calls,
and one broken tool call when the budget ran out mid-call) and 16K finished in 14 calls.
 `start.sh` adds `--enable-strict-thinking` (`STRICT_THINKING=1`, the default). Then a per-request cap
works: `"custom_params": {"thinking_budget": 8192}`. When the budget runs out, the server closes the thinking block and the
model answers. Without the flag this SGLang build ignores the budget: a request with a 1,024-token budget on a
"list every prime below 1500" prompt thought for 9,919 tokens; with it, 1,025. Requests without a budget are not capped,
so set one in your client or proxy. Decode speed was the same within noise.

## Agent use

What I changed after running my coding agent against it for a day:

- **Images in agent chats (fixed in `start.sh`).** This SGLang build also treats the literal text `<image>` as an image
  placeholder. Once a conversation contains `<image>` anywhere (an SVG, HTML, docs), the next request with a real image has
  more placeholders than images and fails with HTTP 400. [`scripts/sglang_image_fix.py`](scripts/sglang_image_fix.py) runs
  in the container before the server and removes that alias (`IMAGE_FIX=1`, the default; real images use Qwen's vision
  tokens and are unaffected). [`scripts/imgtest.py`](scripts/imgtest.py) checks it: a 7-turn agent chat ending in an
  800×800 screenshot, with and without `<image>` in the history. My proxy also escapes Qwen's vision special tokens
  (`<|vision_start|>`, `<|image_pad|>`, ...) when they show up as plain text, so a chat about the tokenizer cannot break it.
- **Don't run agents at temperature 0.** I ran 5 small agent tasks with fake tools that tempt repetition (a test that can
  never pass, a server that is down, a grep that finds nothing, two HTML-preview tasks), up to 30 steps each:

  | Sampling | Looped | Longest run of identical tool calls |
  | --- | ---: | ---: |
  | thinking off, temperature 0 | 7/20 | 14 |
  | thinking off, temperature 0.7, top_p 0.8 | 8/20 | 1 |
  | thinking off, 0.7 + presence_penalty 1.5 | 4/10 | 15 |
  | thinking on, temperature 0.6, top_p 0.95 | 3/10 | 1 |
  | thinking on, 0.6 + 8K thinking budget | 1/10 | – |

  "Looped" counts both hitting the 30-step cap and 4+ identical calls in a row. Greedy decoding gets stuck repeating the
  exact same call; at 0.7 the model still retries, but varies what it tries. Thinking on with a budget was best, and also
  faster per task (32 s vs 53 s) because no turn could think for minutes. My proxy now turns thinking on
  when a client doesn't say, fills in `temperature 0.6, top_p 0.95, top_k 20` (thinking) or `0.7, 0.8, 20` (thinking off),
  raises temperature 0 to 0.3, sets a 16,384-token thinking budget (raising smaller ones), adds `presence_penalty 1.0` except on
  tool-call and structured-output requests (cost: ~3.5% decode; it helped my small code test, 4/6 vs 2/6), and stops a
  stream when the same 200 characters repeat 5 times.
- **Send `reasoning_content` back in agent loops.** Qwen4's chat template renders every earlier assistant turn with its
  thinking, and an empty `<think></think>` when `reasoning_content` is missing. Many OpenAI-compatible clients drop it.
  The model then copies the empty pattern and stops thinking after a few steps: on a 41-check agent exam a plain client
  scored 32/41, with thinking down to 1 token from step 7. My proxy now remembers each reply's reasoning (keyed by tool-call
  id and content) and puts it back when a client leaves it out: 41/41, with thinking on every step.
- **Retry once on HTTP 500.** When the model writes a malformed tool call, this SGLang build returns 500 ("Malformed Qwen4
  tool call"). Retrying the same request almost always succeeds; my proxy retries non-streaming requests once.
- **Add a step or repeat limit in the client.** On a task that cannot succeed (the test that needs a server that is not
  there), the model never gives up by itself.

## Notes and gotchas

- Idle, the SGLang scheduler busy-polls one CPU core (~100%), which kept my Spark's CPU at ~59°C and the fan spinning
  after requests finished. `start.sh` adds `--sleep-on-idle` (`SLEEP_ON_IDLE=1`, the default since 6 December 2026): idle
  CPU drops to ~2% and the first token after 20 s idle still arrives in ~0.07 s. An earlier screen showed ~4% slower
  single-user prose; a full sparkDash run on the `fast` profile with it on showed no loss (code 226 / 378 / 598, prose
  91 / 146 / 238 tok/s at 1 / 2 / 4, against 211 / 376 / 571 and 96 / 137 / 220 without; single-user prose varies
  ±5% run to run). `SLEEP_ON_IDLE=0` turns it off. Thanks to Pett_K on X for flagging it.
- Keep `--speculative-draft-kv-cache-dtype bf16`. RadixArk's card says the draft fails during CUDA graph capture with an FP4 KV cache.
- `CUTE_DSL_ARCH=sm_121a`, `TORCH_CUDA_ARCH_LIST=12.1a` and `FLASHINFER_CUDA_ARCH_LIST=12.1a` are set for GB10.
- On vLLM, the recipe default of 3 MTP tokens is slower on GB10 than 1, and the NVFP4 KV cache path is not built for sm_121;
  use FP8 KV (see [`vllm/start-vllm.sh`](vllm/start-vllm.sh)).
- On vLLM, keeping the n-gram table in RAM was 9.5% to 29% faster than reading it from the SSD on my Spark, at the cost of a
  smaller KV pool (1.58M vs 3.62M tokens; still enough for 4 x 262K).
- TensorFold, the engine behind my Flash-Next numbers, does not serve Qwen4-35B-A3B's shapes on CUDA yet
  ([ashhart/TensorFold#6281](https://github.com/ashhart/TensorFold/issues/6281)).
- My quality checks are small (the MXFP8 vs BF16 eval above and the agent loop test); see RadixArk's model card for full evals.
- RadixArk updated the NVFP4 repo on 7 December 2026 (MTP tensors, tokenizer, license files). The main weights did not
  change, and this recipe does not use the MTP head.

## Credits

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) for Qwen4-35B-A3B (Apache-2.0).
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter
  (Apache-2.0). This repo does not ship their weights; `scripts/download.sh` fetches them.
- [SGLang](https://github.com/sgl-project/sglang) for the Qwen4 day-0 image and DFlash support, and
  [vLLM](https://github.com/vllm-project/vllm) for the alternative launcher.
- [tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) for the first GB10 day-0 notes:
  the vLLM flags, the MTP=1 finding and the memory-guard idea.
- [Alssndr0/qwen4-35b-a3b-spark](https://github.com/Alssndr0/qwen4-35b-a3b-spark) for the hot-token draft vocabulary
  and the learned verify cutoff (Apache-2.0; see [`NOTICE`](NOTICE)).
- [UkisAI Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (Apache-2.0) for the fine-tuned
  attention weights my Lean checkpoint's attention is derived from.
- [NVIDIA nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) (Apache-2.0) for the NVFP4 routed
  experts in my Lean v3 checkpoint.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) for the benchmark.

Unofficial community recipe, not affiliated with Qwen / Alibaba, RadixArk, SGLang, vLLM or NVIDIA.
