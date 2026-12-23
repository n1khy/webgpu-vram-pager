import { PagerEngine, WeightStreamer } from '../src/index';

async function streamLargeMatrix() {
  const pager = new PagerEngine({ debug: true, ringBufferSize: 4 });
  await pager.init();

  const TWO_GB = 2 * 1024 * 1024 * 1024;
  const pagedTensor = pager.allocatePagedTensor('large_weight_matrix', TWO_GB);

  // Example: write a local ArrayBuffer chunk-by-chunk through the ring buffer queue
  const data = new ArrayBuffer(1024 * 1024);
  const smallTensor = pager.allocatePagedTensor('sample_weights', data.byteLength);
  pager.writeTensorDataQueue(smallTensor, data);

  // Or stream directly into an acquired physical GPUBuffer with WeightStreamer
  const pool = pager.getRingPool();
  if (pool) {
    const { buffer } = pool.acquireForQueue();
    const device = await navigator.gpu.requestAdapter().then(a => a?.requestDevice());
    if (device) {
      const streamer = new WeightStreamer(device, pager.getSafeBindingLimit());
      streamer.writeLocalData(buffer, data);
    }
  }

  console.log(`Partitioned into ${pagedTensor.chunks.length} logical chunks.`);
  pager.destroy();
}

streamLargeMatrix().catch(console.error);
