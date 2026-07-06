# Cerebrium NCCL fork — cross-GPU checkpoint/restore fix

Fork of NVIDIA/nccl. Two patch branches (same fix, version-matched): `cerebrium/crossgpu-busid` (2.21.5) and `cerebrium/crossgpu-busid-2.28.9` (2.28.9, matches current vLLM torch).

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
cross-GPU restore doesn't crash. You must overlay a patched `libnccl.so.2` that
**matches the exact NCCL version** your `torch`/`vllm` pulls in via the
`nvidia-nccl-cu12` wheel. **NCCL is NOT forward-compatible** — an older lib under
newer-compiled torch fails at import (`undefined symbol: ncclCommWindowDeregister`).
Check your version: `python -c "import torch;print(torch.cuda.nccl.version())"`.
Current vLLM ships **2.28.9** → branch `cerebrium/crossgpu-busid-2.28.9`.

**Recommended: build the matching version in a multi-stage build** (auto
version-match, no hosted artifact). Validated end-to-end on a real vLLM TP=2
cross-GPU restore.

```dockerfile
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04 AS nccl
RUN apt-get update && apt-get install -y build-essential python3 git
RUN git clone --depth 1 -b cerebrium/crossgpu-busid-2.28.9 https://github.com/CerebriumAI/nccl /nccl \
 && cd /nccl && make -j"$(nproc)" src.build NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
# ... your app image (base + pip install torch/vllm) ...
COPY --from=nccl /nccl/build/lib/libnccl.so.2.28.9 /tmp/libnccl.so.2
RUN cp /tmp/libnccl.so.2 "$(find / -path '*/nvidia/nccl/lib/libnccl.so.2' ! -path '*/.cache/*' | head -1)"
```

**Required env** — set BEFORE NCCL/torch initializes (top of `main.py`). Both the
NCCL *and* gloo bindings must be loopback so they survive restore into a new pod:

```python
import os
os.environ.setdefault("NCCL_P2P_DISABLE", "1")     # cuda-checkpoint can't round-trip P2P/IPC memory
os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")  # NCCL bootstrap survives netns/IP change
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1") # vLLM gloo/TCPStore binds loopback (else "gloo pair: Connection closed by peer <old-pod-ip>")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
```

This fixes the cross-GPU-restore crashes (NCCL `nvmlDeviceGetHandleByPciBusId Not
Found` + gloo stale-IP). The rest of the checkpointing pattern (tear NCCL down
before the snapshot / bring it back after restore via a defer-init worker
extension; `gpu_count>1`; `enable_sleep_mode=True` for vLLM) is your app's
responsibility — see the Cerebrium checkpointing docs / examples.
