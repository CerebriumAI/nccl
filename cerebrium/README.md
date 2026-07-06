# Cerebrium NCCL fork — cross-GPU checkpoint/restore fix

Fork of NVIDIA/nccl. Branch `cerebrium/crossgpu-busid` = upstream `v2.21.5-1` + one patch.

## Why

A tensor-parallel (multi-GPU, NCCL) process that is `cuda-checkpoint`ed and later
restored onto **different physical GPUs** ("cross-GPU restore") crashes in NCCL
init:

```
misc/nvmlwrap.cc NCCL WARN nvmlDeviceGetHandleByPciBusId() failed: Not Found
DistBackendError: NCCL ... unhandled system error
```

Root cause (measured): after a cross-GPU restore, **libcuda's cached PCI bus-id
is the producer's (stale) value** — `cudaDeviceGetPCIBusId` returns it from a
userspace cache with no ioctl. The `cuda-checkpoint --device-map` UUID remap
fixes CUDA compute but not the cached bus-id string, so NVML can't resolve it.
Nothing below the app can intercept it (proven: LD_PRELOAD and gVisor nvproxy
both never see the read). So the fix lives in NCCL.

## The patch (`src/misc/nvmlwrap.cc`)

In `ncclNvmlDeviceGetHandleByPciBusId`, on failure: recover the CUDA device from
the stale bus-id via `cudaDeviceGetByPCIBusId` (CUDA is self-consistent — it
reverses its own cache back to the right device), then return the NVML handle by
index (NVML enumerates in CUDA device order in our sandboxes). Centralized in the
wrapper so it covers all three callers (init.cc x2 + graph/xml.cc topology).

Requires (as before): `NCCL_P2P_DISABLE=1` (cuda-checkpoint can't round-trip
P2P/IPC memory) and `NCCL_SOCKET_IFNAME=lo` (netns-portable bootstrap).

## Validated

Cross-GPU restore of a 2-GPU torch.distributed job (A10G): `allreduce` correct on
both ranks, NCCL reinit 8-20ms, recovery logged
(`CEREBRIUM: ...recovered via CUDA device N / NVML index`). Full write-up:
`~/obsidian/claude/multi-gpu-nccl-crossgpu-restore-busid.md`.

**Not yet validated:** TP=4 + H100 (NVLink/NVLS), real vLLM. See doc's TODO.

## Build

`cerebrium/build.Dockerfile` builds `build/lib/libnccl.so.2` for the GPU fleet.
Ship by overlaying it over the `nvidia-nccl-cu12` wheel's lib
(`.../site-packages/nvidia/nccl/lib/libnccl.so.2`) in the target image. Match the
NCCL version to what the app's torch expects (this branch = 2.21.5; branch new
versions off the matching upstream tag as needed).

## Customer usage (self-service, for testing multi-GPU checkpointing)

Multi-GPU (tensor-parallel) checkpoint/restore needs this patched NCCL so a
cross-GPU restore doesn't crash. Apply it in your app's `cerebrium.toml` by
overlaying the prebuilt lib over the one your `torch`/`vllm` install pulls in
(`nvidia-nccl-cu12`). **Match the version** — this release is NCCL **2.21.5**
(check yours: `python -c "import torch;print(torch.cuda.nccl.version())"`).

```toml
[cerebrium.deployment]
pre_build_commands = [
  # fetch the Cerebrium-patched libnccl.so.2 (cross-GPU checkpoint fix)
  "curl -fsSL -o /tmp/libnccl.so.2 https://github.com/CerebriumAI/nccl/releases/download/cerebrium-nccl-2.21.5/libnccl.so.2",
  # overlay it over the nvidia-nccl-cu12 wheel's copy that torch loads
  "cp /tmp/libnccl.so.2 \"$(python3 -c 'import os,nvidia.nccl;print(os.path.join(os.path.dirname(nvidia.nccl.__file__),\"lib\"))')/libnccl.so.2\"",
]
```

Also set these (checkpoint-safe transport) before NCCL initializes — e.g. at the
top of `main.py`:

```python
import os
os.environ.setdefault("NCCL_P2P_DISABLE", "1")       # cuda-checkpoint can't round-trip P2P/IPC memory
os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")    # netns-portable bootstrap across restore
```

This fixes NCCL's cross-GPU-restore crash. The rest of the checkpointing pattern
(tear NCCL down before the snapshot, bring it back after restore; `gpu_count>1`;
`enable_sleep_mode=True` for vLLM) is your app's responsibility — see the
Cerebrium checkpointing docs / examples.
