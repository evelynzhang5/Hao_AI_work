
````markdown
---
name: nsys-ai-inference-optimization
description: Use this skill when working on nsys-ai or FastVideo inference optimization with Nsight Systems profiles, SQLite traces, nsys-ai skills, NCCL overlap, CUDA streams, NVTX attribution, FlashAttention backends, or before/after profile diffs. Do not use this skill for unrelated coding tasks.
---

# nsys-ai / FastVideo Inference Optimization Skill

## Purpose

Help investigate and improve FastVideo inference performance using nsys-ai and NVIDIA Nsight Systems profile artifacts.

The workflow is evidence-first:

```text
profile → diagnose → trace to source → propose one change → re-profile → diff → accept/reject
````

Do not claim an optimization worked unless there is before/after profile evidence.

This skill is especially relevant for:

- FastVideo inference optimization
    
- Nsight Systems `.sqlite` / `.nsys-rep` profiles
    
- nsys-ai timeline, summary, overlap, NCCL, and skill outputs
    
- CUDA stream analysis
    
- NCCL communication overlap
    
- NVTX attribution
    
- FlashAttention / attention backend investigation
    
- before/after profile diff verification
    

## Core performance model

Always classify time into one of these buckets:

- Compute
    
- Communication
    
- Launch / overhead
    
- Idle
    
- Memory
    

Use this formula:

```text
Step/request time = Compute + Communication + Launch/Overhead + Idle
```

For inference, the "step/request" may mean:

- one generated video
    
- one request
    
- one denoising step
    
- one transformer block
    
- one attention region
    
- one profile-selected time range
    

Every performance claim should map to a bucket and cite evidence.

## First-response behavior

When asked to help with inference optimization:

1. Identify the profile path and workload.
    
2. Ask whether the user is analyzing H100 or L40S if unclear.
    
3. Do not edit files immediately.
    
4. First produce a short analysis plan and exact commands.
    
5. Prefer running nsys-ai skills before proposing code changes.
    
6. If the evidence is incomplete, say what command/profile output is missing.
    
7. Propose only one small change at a time.
    
8. Require re-profiling and `nsys-ai diff` before accepting a change.
    

## Standard initial diagnosis commands

Use these commands for initial diagnosis:

```bash
PROFILE=<profile>.sqlite

nsys-ai info "$PROFILE"
nsys-ai summary "$PROFILE" --gpu 0
nsys-ai overlap "$PROFILE" --gpu 0
nsys-ai nccl "$PROFILE" --gpu 0
nsys-ai skill run top_kernels "$PROFILE"
nsys-ai skill run overlap_breakdown "$PROFILE"
nsys-ai skill run nccl_breakdown "$PROFILE"
nsys-ai skill run gpu_idle_gaps "$PROFILE"
nsys-ai skill run nvtx_kernel_map "$PROFILE"
nsys-ai skill run profile_health_manifest "$PROFILE"
```

For browser timeline inspection:

```bash
nsys-ai timeline-web "$PROFILE"
```

For before/after verification:

```bash
nsys-ai diff before.sqlite after.sqlite --format json
```

## Standard analysis questions

When reading a profile, answer these questions:

1. What is the profile path?
    
2. Is this H100, L40S, or another hardware profile?
    
3. Is the workload training or inference?
    
4. What is the unit of work: video, request, denoising step, token, or selected range?
    
5. What are the top kernels by time?
    
6. Is NCCL present?
    
7. If NCCL is present, what collectives appear?
    
8. Does NCCL overlap with compute?
    
9. Are compute and NCCL on the same CUDA stream?
    
10. Are there large idle gaps?
    
11. Are there many tiny kernels suggesting launch overhead?
    
12. Are there suspicious memory copies?
    
13. Do NVTX ranges map kernels back to model stages?
    
14. Which bucket dominates: compute, communication, launch/overhead, idle, or memory?
    
15. What is the smallest reasonable next change?
    
16. How will the change be verified?
    

## Output format for profile analysis

When summarizing a profile, use this table:

|Field|Answer|
|---|---|
|Profile path||
|Hardware / dataset|H100 / L40S / unknown|
|Workload unit|video / denoise step / request / unknown|
|Dominant bucket|compute / communication / launch / idle / memory|
|Top kernel evidence||
|NCCL evidence||
|Overlap evidence||
|CUDA stream evidence||
|Idle evidence||
|Memory-copy evidence||
|NVTX mapping||
|Hypothesis||
|Proposed next command||
|Proposed code/config area||
|Verification plan||

## H100 profile expectations

For H100 FastVideo profiles, pay attention to:

- attention kernels
    
- FlashAttention backend
    
- FA2 vs FA3
    
- GEMM kernels
    
- Tensor Core usage
    
- non-attention kernels after FA3 is enabled
    
- whether the profile is using Hopper-specific kernels
    

The known H100-style optimization pattern is:

```text
attention/backend bottleneck → try better Hopper-specific backend → re-profile → diff
```

Expected H100 questions:

- Are attention kernels dominating runtime?
    
- Is the workload using FA2 or FA3?
    
- Is this actually running on H100/Hopper?
    
- Are Tensor Cores being used effectively?
    
- After FA3 fixes attention, what becomes the next-largest bottleneck?
    
- Did total inference time improve in the after profile?
    

## L40S profile expectations

For L40S FastVideo profiles, pay attention to:

- NCCL
    
- AllToAll / AllToAll4D / all_to_all_4D
    
- CUDA stream IDs
    
- compute/NCCL overlap
    
- exposed communication time
    
- GPU idle gaps
    
- no NVLink / PCIe communication cost
    
- whether communication and compute are serialized
    

The known L40S-style optimization pattern is:

```text
communication serialized with compute → trace NCCL stream scheduling → propose overlap or dedicated stream change → re-profile → diff
```

Expected L40S questions:

- Is `overlap_ms` approximately zero?
    
- Is NCCL on the same stream as compute?
    
- Which stream is used?
    
- Which NVTX range launches the NCCL?
    
- Which FastVideo source function controls that communication?
    
- Is the issue AllToAll4D, AllGather, AllReduce, SendRecv, or another collective?
    
- Can communication be moved, overlapped, coalesced, pipelined, or reduced?
    

## NCCL interpretation guide

When NCCL appears, do not just say "too much communication." First classify the pattern.

Common NCCL collectives:

- AllReduce
    
    - Often gradient sync or tensor-parallel reduction.
        
    - In training, common with data parallelism.
        
    - In inference, may appear in tensor/model parallel paths.
        
- AllGather
    
    - Collects shards from multiple GPUs.
        
    - Common with FSDP, tensor parallelism, sequence parallelism, or sharded activations.
        
- ReduceScatter
    
    - Reduces then keeps output sharded.
        
    - Common in ZeRO/FSDP-style distributed strategies.
        
- SendRecv
    
    - Point-to-point communication.
        
    - Common in pipeline parallelism.
        

Always ask:

1. Does NCCL overlap with compute?
    
2. Are there long sync waits?
    
3. Does the NCCL pattern match the intended parallelism?
    
4. Is NCCL exposed on the critical path?
    
5. Is NCCL on the same CUDA stream as compute?
    
6. Which NVTX/model region caused it?
    

## CUDA stream interpretation guide

Use stream IDs to reason about serialization and overlap.

If compute and NCCL are on the same stream:

```text
compute → communication → compute → communication
```

This usually means the work is serialized.

If compute and NCCL are on different streams:

```text
compute: ██████████
comm:      █████
```

Then communication may overlap with compute, if dependencies allow.

Do not assume multiple streams automatically improve performance. Verify with overlap metrics and before/after diffs.

## NVTX interpretation guide

NVTX is the bridge from low-level kernels to model code.

Without NVTX, you may see only low-level names:

```text
cutlass_kernel...
flash_attn...
ncclKernel...
vectorized_elementwise_kernel...
```

With NVTX, you may map them to model stages:

```text
video_generation
  denoise_step_17
    transformer_block_3
      attention
      all_to_all
```

When NVTX is missing or weak:

- Say that attribution is uncertain.
    
- Prefer adding instrumentation/NVTX before making risky performance claims.
    
- Search source code for model stage names, attention blocks, distributed communication calls, and stream usage.
    

## Source tracing search terms

When tracing profile findings back to code, search for:

```bash
grep -R "all_to_all" -n .
grep -R "alltoall" -n .
grep -R "all_to_all_4D" -n .
grep -R "AllToAll" -n .
grep -R "Ulysses" -n .
grep -R "nccl" -n .
grep -R "stream" -n .
grep -R "torch.distributed" -n .
grep -R "dist\." -n .
grep -R "flash_attn" -n .
grep -R "FlashAttention" -n .
grep -R "fa2" -n .
grep -R "fa3" -n .
grep -R "attention" -n .
grep -R "sequence parallel" -n .
grep -R "tensor parallel" -n .
```

If using ripgrep:

```bash
rg "all_to_all|alltoall|all_to_all_4D|AllToAll|Ulysses|nccl|stream|torch\.distributed|dist\.|flash_attn|FlashAttention|fa2|fa3|attention|sequence parallel|tensor parallel"
```

## FastVideo inference optimization candidates

Candidate starting points:

### L40S: overlap_ms ≈ 0

Hypothesis:

```text
NCCL communication is serialized with compute, likely because compute and NCCL use the same CUDA stream.
```

Potential action:

```text
Trace the source code path that picks the NCCL stream. Consider a dedicated communication stream or corrected stream scheduling if dependencies allow.
```

Verification:

```text
After change, exposed NCCL time should decrease, overlap should increase, and total inference time should not regress.
```

### L40S: bimodal NCCL sizes

Hypothesis:

```text
Two repeated AllToAll4D sizes may create inefficient communication structure.
```

Potential action:

```text
Investigate whether the operations can be coalesced, pipelined, or scheduled more efficiently.
```

Verification:

```text
After change, NCCL breakdown should show fewer/lower exposed collectives or better overlap.
```

### L40S: idle time

Hypothesis:

```text
GPU idle gaps may come from sync, data loading, CPU scheduling, pipeline bubbles, or insufficient overlap.
```

Potential action:

```text
Add NVTX around suspected CPU-side and model-stage regions before changing performance code.
```

Verification:

```text
After instrumentation, idle gaps should map to a specific stage. After optimization, idle time should decrease.
```

### H100: FA2 vs FA3

Hypothesis:

```text
FA2 is suboptimal on Hopper/H100. FA3 may use Hopper-specific techniques and improve attention performance.
```

Potential action:

```text
Switch attention backend/config to FA3 if available and supported.
```

Verification:

```text
Before/after diff should show attention kernel time and total inference time improve.
```

### H100: non-attention kernels after FA3

Hypothesis:

```text
Once FA3 improves attention, the next-largest bottleneck may move to GEMM, MLP, normalization, memory, launch overhead, or postprocessing.
```

Potential action:

```text
Run top_kernels and NVTX attribution on the FA3 profile to find the next bottleneck.
```

Verification:

```text
Any proposed optimization should be tested against the FA3 baseline, not the old FA2 baseline.
```

## Before editing code

Before editing files, produce:

1. Profile evidence summary.
    
2. Bottleneck bucket.
    
3. Hypothesis.
    
4. Candidate source files.
    
5. One proposed change.
    
6. Expected metric movement.
    
7. Verification command.
    

Use this format:

````markdown
## Proposed optimization plan

### Evidence
- ...

### Bottleneck bucket
Communication / compute / launch / idle / memory

### Hypothesis
...

### Candidate source files
- ...

### Proposed change
...

### Expected improvement
- ...

### Verification
```bash
nsys-ai diff before.sqlite after.sqlite --format json
````

````

## Code-change rules

- Prefer the smallest change that tests the hypothesis.
- Do not refactor unrelated code.
- Do not change formatting-only files.
- Do not combine multiple optimizations in one change.
- If stream scheduling is changed, reason carefully about dependencies and correctness.
- If adding NVTX, keep ranges specific and low overhead.
- If changing attention backend, make the condition explicit and hardware-aware.
- If behavior depends on H100/Hopper, do not silently apply it to L40S/Ampere/other GPUs.
- Add comments only when they explain non-obvious performance reasoning.
- If tests or benchmarks are unavailable, state that verification requires re-profiling.

## Diff/verification rules

A performance fix is accepted only if before/after evidence supports it.

Look for:

- total inference time down
- exposed NCCL time down
- overlap up
- idle time down
- top kernel time down
- no new large memory-copy regression
- no new synchronization regression
- output correctness preserved

Possible verdicts:

- accepted
  - clear improvement in target metric and no major regression

- rejected
  - no improvement or worse performance

- inconclusive
  - profile quality poor, run-to-run noise too high, missing equivalent workload, or metrics conflict

## Common mistakes to avoid

Do not say:

```text
GPU utilization is high, so performance is good.
````

Instead say:

```text
GPU is active, but we need to know whether the time is useful compute, exposed communication, launch overhead, memory movement, or idle.
```

Do not say:

```text
There is too much NCCL.
```

Instead say:

```text
NCCL collective X appears in NVTX region Y, takes Z time, overlaps W% with compute, and is/is not exposed on the critical path.
```

Do not say:

```text
FA3 is always better.
```

Instead say:

```text
FA3 is a candidate for H100/Hopper attention-heavy profiles. Verify with before/after diff.
```

Do not say:

```text
This optimization worked.
```

unless there is before/after profile evidence.

## Local files and security

Do not commit:

- profile_download/
    
- `.sqlite` profile files unless explicitly requested
    
- `.nsys-rep` files unless explicitly requested
    
- timeline cache files
    
- API keys
    
- `.env`
    
- `.codex/`
    
- auth files
    
- large generated artifacts
    

If a file contains credentials or auth tokens, do not print it.

## Good first tasks

For a new contributor, prefer these tasks:

1. Run all relevant nsys-ai skills on the H100 and L40S profiles.
    
2. Build a bottleneck audit table.
    
3. Confirm the known H100 FA2 → FA3 story.
    
4. Confirm the known L40S overlap / stream-serialization story.
    
5. Trace one profile finding back to likely FastVideo source code.
    
6. Add NVTX instrumentation if mapping is unclear.
    
7. Propose one small optimization.
    
8. Re-profile and diff.
    

## Example user prompts this skill should handle

- "Analyze this H100 profile."
    
- "Analyze this L40S profile."
    
- "Why is inference slow?"
    
- "Is NCCL hurting this profile?"
    
- "Does communication overlap with compute?"
    
- "How do I trace this profile finding back to FastVideo code?"
    
- "What should my first inference optimization target be?"
    
- "Help me make a bottleneck audit table."
    
- "Compare before and after profiles."
    
- "Should I try FA3?"
    
- "Where is all_to_all called?"
    
- "How do I verify this optimization?"
    

````

After saving, verify it:

```bash
cat .agents/skills/nsys-ai-inference-optimization/SKILL.md | head -20
````

Then restart Codex inside `Hao_AI_work` and ask:

```text
List repo skills you can see. Do not edit files.
```

Then:

```text
Use the nsys-ai-inference-optimization skill. I want to analyze my H100 and L40S profiles and choose a first Direction 5 FastVideo inference optimization target. Do not edit files yet.
```