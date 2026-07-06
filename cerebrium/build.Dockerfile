# Builds the Cerebrium-patched libnccl.so.2 (cross-GPU checkpoint/restore fix).
#
#   sudo nerdctl build -f cerebrium/build.Dockerfile -t cerebrium-nccl:build .
#   # extract the lib:
#   id=$(nerdctl create cerebrium-nccl:build); nerdctl cp $id:/nccl/build/lib/. ./out/; nerdctl rm $id
#
# The patch (src/misc/nvmlwrap.cc) makes NCCL survive a cross-GPU cuda-checkpoint
# restore: libcuda returns the producer's stale PCI bus-id, so
# nvmlDeviceGetHandleByPciBusId fails; we recover the device via
# cudaDeviceGetByPCIBusId (CUDA's self-consistent cache) and resolve NVML by index.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04 AS build
RUN apt-get update && apt-get install -y build-essential python3 && rm -rf /var/lib/apt/lists/*
COPY . /nccl
WORKDIR /nccl
# Cover the current GPU fleet: A100 sm_80, A10G sm_86, L40S/ADA sm_89, H100 sm_90.
# (Blackwell sm_100/120 needs CUDA >= 12.4; bump the base image when needed.)
ARG GENCODE="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90"
RUN make -j"$(nproc)" src.build NVCC_GENCODE="$GENCODE" && ls -la build/lib/libnccl.so*
