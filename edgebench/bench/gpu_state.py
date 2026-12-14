"""GPU state via NVML (nvidia-ml-py): clocks, temperature, power, used memory."""
import time


def _nvml():
    import pynvml
    pynvml.nvmlInit()
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)


def snapshot():
    try:
        nv, h = _nvml()
    except Exception as e:  # CPU-only environment
        return {"error": str(e)[:80]}
    out = {"t": time.time()}

    def grab(key, fn):
        try:
            out[key] = fn()
        except Exception:
            out[key] = None
    grab("sm_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
    grab("mem_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
    grab("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
    grab("power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0)
    grab("mem_used_mb", lambda: nv.nvmlDeviceGetMemoryInfo(h).used / 2**20)
    grab("util_pct", lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu)
    return out


def mem_used_mb():
    return snapshot().get("mem_used_mb")


def wait_cool(max_c=60, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        t = snapshot().get("temp_c")
        if t is None or t < max_c:
            return t
        time.sleep(5)
    return snapshot().get("temp_c")


if __name__ == "__main__":
    import json
    print(json.dumps(snapshot(), indent=2))
