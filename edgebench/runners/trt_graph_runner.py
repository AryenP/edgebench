"""TensorRT Python runner configured like trtexec's benchmark defaults:

* spin-wait synchronisation (cudaDeviceScheduleSpin, trtexec --useSpinWait): the host
  thread busy-waits instead of sleeping, removing OS wake-up latency from the measurement;
* CUDA graph (trtexec --useCudaGraph): the engine's kernel launches are captured once and
  replayed with a single cudaGraphLaunch, removing per-layer launch overhead.

Exists to cross-check trtexec "GPU Compute Time" from the same Python harness, and to
size how much of a plain batch-1 Python call is host overhead rather than GPU compute.
"""
try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

from edgebench.runners.trt_runner import TrtRunner, _ck

_SCHEDULE_SPIN = 0x01  # cudaDeviceScheduleSpin


class TrtGraphRunner(TrtRunner):
    name = "tensorrt_python_graph"

    def __init__(self, plan_path):
        self.spin = int(cudart.cudaSetDeviceFlags(_SCHEDULE_SPIN)[0]) == 0  # must precede context creation
        super().__init__(plan_path)
        self.ctx.execute_async_v3(self.stream)  # one plain enqueue before capture (as trtexec does)
        _ck(cudart.cudaStreamSynchronize(self.stream))
        _ck(cudart.cudaStreamBeginCapture(self.stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
        self.ctx.execute_async_v3(self.stream)
        self.graph = _ck(cudart.cudaStreamEndCapture(self.stream))
        self.graph_exec = _ck(cudart.cudaGraphInstantiate(self.graph, 0))
        self.fallback_note = f"cuda_graph=on spin_wait={'on' if self.spin else 'refused'}"

    def time_s1(self):
        _ck(cudart.cudaEventRecord(self.ev0, self.stream))
        _ck(cudart.cudaGraphLaunch(self.graph_exec, self.stream))
        _ck(cudart.cudaEventRecord(self.ev1, self.stream))
        _ck(cudart.cudaEventSynchronize(self.ev1))
        return float(_ck(cudart.cudaEventElapsedTime(self.ev0, self.ev1)))
