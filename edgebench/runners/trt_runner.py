"""TensorRT Python-API runner: preallocated device buffers, execute_async_v3 on a
dedicated stream, timed with CUDA events (S1) or wall clock incl. copies (S2).
"""
import time

import numpy as np
import tensorrt as trt

try:
    from cuda.bindings import runtime as cudart
except ImportError:  # older cuda-python
    from cuda import cudart


def _ck(ret):
    err, rest = ret[0], ret[1:]
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return rest[0] if len(rest) == 1 else (rest if rest else None)


class TrtRunner:
    name = "tensorrt_python"

    def __init__(self, plan_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(plan_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = _ck(cudart.cudaStreamCreate())
        self.ev0 = _ck(cudart.cudaEventCreate())
        self.ev1 = _ck(cudart.cudaEventCreate())
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(n))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(n)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            dptr = _ck(cudart.cudaMalloc(nbytes))
            host = np.zeros(shape, dtype)
            is_in = self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
            self.bufs[n] = dict(shape=shape, dtype=dtype, nbytes=nbytes, dptr=dptr, host=host, is_in=is_in)
            self.ctx.set_tensor_address(n, int(dptr))
        self.inputs = [n for n, b in self.bufs.items() if b["is_in"]]
        self.outputs = [n for n, b in self.bufs.items() if not b["is_in"]]
        self.input_shape = self.bufs[self.inputs[0]]["shape"]
        self.version = trt.__version__

    @property
    def device_memory_bytes(self):
        return int(getattr(self.engine, "device_memory_size_v2", self.engine.device_memory_size))

    def _h2d(self):
        for n in self.inputs:
            b = self.bufs[n]
            _ck(cudart.cudaMemcpyAsync(int(b["dptr"]), b["host"].ctypes.data, b["nbytes"],
                                       cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))

    def _d2h(self):
        for n in self.outputs:
            b = self.bufs[n]
            _ck(cudart.cudaMemcpyAsync(b["host"].ctypes.data, int(b["dptr"]), b["nbytes"],
                                       cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))

    def infer(self, x):
        """Full round trip (used for accuracy). x: np array matching the input shape."""
        b = self.bufs[self.inputs[0]]
        np.copyto(b["host"], x.astype(b["dtype"], copy=False))
        self._h2d()
        self.ctx.execute_async_v3(self.stream)
        self._d2h()
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return self.bufs[self.outputs[0]]["host"].astype(np.float32)

    def load_input(self, x):
        b = self.bufs[self.inputs[0]]
        np.copyto(b["host"], x.astype(b["dtype"], copy=False))
        self._h2d()
        _ck(cudart.cudaStreamSynchronize(self.stream))

    def time_s1(self):
        """Model compute only, device-resident tensors. Returns ms (CUDA events)."""
        _ck(cudart.cudaEventRecord(self.ev0, self.stream))
        self.ctx.execute_async_v3(self.stream)
        _ck(cudart.cudaEventRecord(self.ev1, self.stream))
        _ck(cudart.cudaEventSynchronize(self.ev1))
        return float(_ck(cudart.cudaEventElapsedTime(self.ev0, self.ev1)))

    def time_s2(self):
        """S1 + host<->device copies of input and output. Returns ms (wall clock)."""
        t0 = time.perf_counter()
        self._h2d()
        self.ctx.execute_async_v3(self.stream)
        self._d2h()
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return (time.perf_counter() - t0) * 1e3

    def close(self):
        for b in self.bufs.values():
            cudart.cudaFree(b["dptr"])
        del self.ctx, self.engine
