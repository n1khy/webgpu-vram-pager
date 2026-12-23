<div align="center">

<img src="assets/banner.jpg" width="800" alt="webgpu-vram-pager">

# webgpu-vram-pager

**Chunked tensor paging and ring-buffer management for WebGPU.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6.svg)](https://www.typescriptlang.org/)

</div>

`webgpu-vram-pager` partitions oversized tensors into chunks that fit within a device's `maxStorageBufferBindingSize`, manages a fixed or bounded pool of WebGPU storage buffers, and provides utilities for sub-allocation, LRU eviction selection, memory pressure monitoring, and streaming writes.

## Quick Start

```typescript
import { PagerEngine } from 'webgpu-vram-pager';

const pager = new PagerEngine({ ringBufferSize: 4, debug: true });
await pager.init();

const TWO_GB = 2 * 1024 * 1024 * 1024;
const tensor = pager.allocatePagedTensor('layer_0', TWO_GB);

// Upload data through the ring buffer pool via queue.writeBuffer
// pager.writeTensorDataQueue(tensor, arrayBuffer);

// Or upload via mapAsync staging buffers
// await pager.writeTensorDataAsync(tensor, arrayBuffer);

pager.destroy();
```

## Exported API

- **`PagerEngine`**: Initializes `WebGPUContext`, computes a safe binding limit (`95%` of `maxStorageBufferBindingSize` by default, capped by `options.maxBufferSize`), creates a `RingBufferPool`, partitions logical tensors into `PagedTensor` descriptors, and writes data via `writeTensorDataQueue`, `writeTensorDataAsync`, or `writeTensorData`.
  - `init(): Promise<void>`
  - `isInitialized(): boolean`
  - `getSafeBindingLimit(): number`
  - `getRingPool(): RingBufferPool | null`
  - `allocatePagedTensor(id: string, totalBytes: number): PagedTensor`
  - `getPhysicalBuffer(index: number): GPUBuffer`
  - `writeTensorDataQueue(tensor: PagedTensor, data: ArrayBuffer): void`
  - `writeTensorDataAsync(tensor: PagedTensor, data: ArrayBuffer): Promise<void>`
  - `writeTensorData(tensor: PagedTensor, data: ArrayBuffer): void`
  - `destroy(): void`
- **`RingBufferPool`** (options: `RingBufferOptions`): Manages a ring of `STORAGE | COPY_DST` `GPUBuffer` slabs with optional `MAP_WRITE | COPY_SRC` staging fallback and compute fence tracking (`acquireForQueue`, `acquireMapped`, `registerComputeFence`, `getBuffer`, `destroy`).
- **`VRAMAllocator`**: Byte-offset sub-allocator with configurable alignment (default `256` bytes), `allocate`, `free`, `evict`, `restore`, `defragment`, `getBufferSize`, `getAllocatedMemory`, `getAvailableMemory`, and `getFragmentationRatio`.
- **`HeadroomMonitor`** & **`PressureLevel`** (`NOMINAL`, `WARNING`, `CRITICAL`): Evaluates utilization and fragmentation snapshots (`MemorySnapshot`) from a `VRAMAllocator` and estimates eviction debt bytes.
- **`LRUEvictionPolicy`** (`EvictionRecord`): Tracks allocation access order (`track`, `touch`, `untrack`) and selects LRU eviction candidates (`selectCandidates`).
- **`WebGPUContext`**: Requests a high-performance `GPUAdapter` and `GPUDevice` with negotiated storage/compute limits (`DeviceLimits`).
- **`WeightStreamer`**: Streams a `fetch` response body into a `GPUBuffer` (`streamToBuffer`) or writes chunked `ArrayBuffer` slices (`writeLocalData`).
- **`ComputePipeline`**: Iterates over a `PagedTensor`'s chunks and dispatches a `GPUComputePipeline` per chunk (`executePagedDispatch`).
- **`computeChunkDescriptors(tensorId, totalBytes, maxChunkBytes)`**: Pure helper returning validated `ChunkDescriptor[]`.
- **Errors**: `PagerError`, `OutOfVRAMError`, `UninitializedPagerError`, `BindingSizeExceededError`.
- **Types**: `Allocation`, `VRAMBuffer`, `DeviceLimits`, `PagerOptions`, `ChunkDescriptor`, `PagedTensor`, `RingBufferOptions`, `MemorySnapshot`, `EvictionRecord`.

## Development

```bash
npm install
npm run typecheck
npm test
npm run build
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
