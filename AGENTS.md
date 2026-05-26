# AGENTS.md

## Project context

This workspace is for nsys-ai / FastVideo inference optimization work.

The main goal is to use Nsight Systems profiles and nsys-ai to find inference bottlenecks, trace them back to FastVideo source code, make one small optimization or instrumentation change, re-profile, and verify with before/after diff evidence.

The core performance model is:

Step/request time = Compute + Communication + Launch/Overhead + Idle

Every performance claim should map to one of those buckets.

## Expected workflow

1. Inspect the profile with nsys-ai.
2. Diagnose the bottleneck:
   - compute
   - communication
   - launch/overhead
   - idle
   - memory
3. Use NVTX, kernel names, NCCL events, streams, and nsys-ai skill outputs as evidence.
4. Trace the finding back to likely FastVideo source code.
5. Propose one small change.
6. Re-profile after the change.
7. Compare before/after with nsys-ai diff.
8. Accept the change only if the diff verifies improvement.

## Useful nsys-ai commands

Use these commands when analyzing profiles:

- nsys-ai timeline-web <profile>.sqlite
- nsys-ai info <profile>.sqlite
- nsys-ai summary <profile>.sqlite --gpu 0
- nsys-ai overlap <profile>.sqlite --gpu 0
- nsys-ai nccl <profile>.sqlite --gpu 0
- nsys-ai skill list
- nsys-ai skill run top_kernels <profile>.sqlite
- nsys-ai skill run overlap_breakdown <profile>.sqlite
- nsys-ai skill run nccl_breakdown <profile>.sqlite
- nsys-ai skill run gpu_idle_gaps <profile>.sqlite
- nsys-ai skill run nvtx_kernel_map <profile>.sqlite
- nsys-ai skill run profile_health_manifest <profile>.sqlite
- nsys-ai diff before.sqlite after.sqlite --format json

## Useful search terms in FastVideo

When tracing inference communication or attention bottlenecks, search for:

- all_to_all
- alltoall
- all_to_all_4D
- Ulysses
- nccl
- stream
- torch.distributed
- dist.
- flash_attn
- fa2
- fa3
- attention
- sequence parallel
- tensor parallel

## Contribution rules

- Do not edit files until you have summarized the plan.
- Prefer small, surgical changes.
- Do not commit downloaded profile datasets.
- Do not commit `.sqlite` profiles unless explicitly requested.
- Do not commit API keys, auth files, local caches, or `.env`.
- Before proposing a performance fix, cite profile evidence.
- Before accepting a fix, require before/after profile evidence.
- If a claim cannot be verified from the profile, mark it as a hypothesis.

## Local-only files

Treat these as local/generated and do not commit them:

- profile_download/
- *.sqlite.timeline-cache-*
- *.timeline-cache-*
- .env
- .codex/
- .DS_Store
