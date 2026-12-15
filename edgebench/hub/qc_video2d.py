"""Qualcomm AI Hub Models video classifiers: Conv3d -> exactly equivalent Conv2d.

Qualcomm's published numbers for ResNet-(2+1)D show TFLite far slower than QNN on the same phone
with every layer on the NPU (Galaxy S25, float: 240.8 ms vs 7.2 ms; w8a8: 501 ms vs 2.2 ms;
qai_hub_models 0.68.0 perf.yaml). In torchvision's r2plus1d_18 every Conv3d has a kernel of
(1,k,k), (k,1,1) or (1,1,1), so the whole network can be written with 4-D tensors only:

  activations are kept as (T, C, H, W): time is the batch axis (the model is batch 1)
  (1,k,k) conv, stride (st,s,s)  ->  x[::st] then Conv2d(k, stride s)          same weights
  (k,1,1) conv, stride (st,1,1)  ->  (T,C,H,W) -> (1,C,T,H*W), Conv2d((k,1), stride (st,1)), back
  BatchNorm3d                    ->  BatchNorm2d with the same statistics

No retraining; the weights are reshaped, not changed.

Stages: submit | collect [--wait]     State: results/raw/qc_video2d_state.json
Run in .venv-qaihm:  python -m edgebench.hub.qc_video2d submit
"""
import argparse
import json
import types
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch
from torch import nn

STATE = Path("results/raw/qc_video2d_state.json")
OUT = Path("results/raw/qc_video2d.json")
DEVICE = "Samsung Galaxy S25 (Family)"
RUNTIMES = ("TFLITE", "QNN_DLC")
N_PROFILE = 3
VARIANTS = ("stock", "conv2d", "pad4d", "shiftcat", "shiftsum", "cat_n4", "padslice_n4", "dilated_n4")


class Spatial(nn.Module):
    """Conv3d with kernel (1,kh,kw) on a (T,C,H,W) tensor."""

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        self.st = c.stride[0]
        self.conv = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size[1:], c.stride[1:], c.padding[1:], bias=c.bias is not None)
        self.conv.weight = nn.Parameter(c.weight.detach().squeeze(2).clone())
        if c.bias is not None:
            self.conv.bias = nn.Parameter(c.bias.detach().clone())

    def forward(self, x):
        if self.st > 1:
            x = x[:: self.st]
        return self.conv(x)


class Temporal(nn.Module):
    """Conv3d with kernel (kt,1,1) on a (T,C,H,W) tensor."""

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        self.conv = nn.Conv2d(c.in_channels, c.out_channels, (c.kernel_size[0], 1), (c.stride[0], 1), (c.padding[0], 0), bias=c.bias is not None)
        self.conv.weight = nn.Parameter(c.weight.detach().squeeze(-1).clone())
        if c.bias is not None:
            self.conv.bias = nn.Parameter(c.bias.detach().clone())

    def forward(self, x):
        t, c, h, w = x.shape
        y = self.conv(x.permute(1, 0, 2, 3).reshape(1, c, t, h * w))
        return y.reshape(y.shape[1], y.shape[2], h, w).permute(1, 0, 2, 3)


class TemporalShift(nn.Module):
    """Conv3d with kernel (3,1,1) on a (T,C,H,W) tensor, with no transposes.

    y[t] = W0 x[t-1] + W1 x[t] + W2 x[t+1]: the neighbouring frames are obtained by shifting
    along the batch axis, then either concatenated on channels for one 1x1 conv ("cat") or
    passed through three 1x1 convs and summed ("sum").
    """

    def __init__(self, c: nn.Conv3d, mode: str):
        super().__init__()
        assert c.kernel_size[0] == 3 and c.padding[0] == 1 and c.bias is None
        self.st, self.mode = c.stride[0], mode
        w = c.weight.detach()[:, :, :, 0, 0]  # (out, in, 3)
        if mode == "cat":
            self.conv = nn.Conv2d(3 * c.in_channels, c.out_channels, 1, bias=False)
            self.conv.weight = nn.Parameter(torch.cat([w[:, :, 0], w[:, :, 1], w[:, :, 2]], 1)[:, :, None, None].clone())
        else:
            self.convs = nn.ModuleList()
            for i in range(3):
                k = nn.Conv2d(c.in_channels, c.out_channels, 1, bias=False)
                k.weight = nn.Parameter(w[:, :, i, None, None].clone())
                self.convs.append(k)

    def forward(self, x):
        z = torch.zeros_like(x[:1])
        prev, nxt = torch.cat([z, x[:-1]]), torch.cat([x[1:], z])
        if self.st > 1:
            prev, x, nxt = prev[:: self.st], x[:: self.st], nxt[:: self.st]
        if self.mode == "cat":
            return self.conv(torch.cat([prev, x, nxt], 1))
        return self.convs[0](prev) + self.convs[1](x) + self.convs[2](nxt)


class TemporalPadSlice(nn.Module):
    """(3,1,1) conv on (T,C,H,W): one zero-pad concat on the batch axis, three slices, three 1x1 convs."""

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        assert c.kernel_size[0] == 3 and c.padding[0] == 1 and c.bias is None
        self.st = c.stride[0]
        self.convs = nn.ModuleList()
        for i in range(3):
            k = nn.Conv2d(c.in_channels, c.out_channels, 1, bias=False)
            k.weight = nn.Parameter(c.weight.detach()[:, :, i, 0, 0, None, None].clone())
            self.convs.append(k)

    def forward(self, x):
        t = x.shape[0]
        z = torch.zeros_like(x[:1])
        xp = torch.cat([z, x, z])
        return sum(self.convs[i](xp[i : i + t : self.st]) for i in range(3))


class TemporalDilated(nn.Module):
    """(3,1,1) conv on (T,C,H,W): frames stacked along height, then a (3,1) conv with dilation H.

    Row t*H+h of the stacked image has its temporal neighbours exactly H rows away, and zero
    padding of H rows is the temporal zero padding.
    """

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        assert c.kernel_size[0] == 3 and c.padding[0] == 1 and c.bias is None
        self.st = c.stride[0]
        self.weight = nn.Parameter(c.weight.detach()[:, :, :, :, 0].clone())  # (out, in, 3, 1)

    def forward(self, x):
        t, c, h, w = x.shape
        y = nn.functional.conv2d(x.permute(1, 0, 2, 3).reshape(1, c, t * h, w), self.weight, dilation=(h, 1), padding=(h, 0))
        y = y.reshape(y.shape[1], t, h, w).permute(1, 0, 2, 3)
        return y[:: self.st] if self.st > 1 else y


TEMPORAL = {"permute": lambda c: Temporal(c), "cat": lambda c: TemporalShift(c, "cat"), "sum": lambda c: TemporalShift(c, "sum"),
            "padslice": TemporalPadSlice, "dilated": TemporalDilated}


class Pad4d(nn.Module):
    """A strided Conv3d whose zero padding is applied in a 4-D view of the tensor.

    The network stays 5-D; only the explicit 5-D PAD that the TFLite converter emits in front of
    a strided Conv3d is replaced by reshape -> 4-D pad -> reshape, and the conv runs unpadded.
    """

    def __init__(self, c: nn.Conv3d):
        super().__init__()
        self.pad = c.padding
        self.conv = nn.Conv3d(c.in_channels, c.out_channels, c.kernel_size, c.stride, 0, bias=c.bias is not None)
        self.conv.load_state_dict(c.state_dict())

    def forward(self, x):
        n, c, t, h, w = x.shape
        pt, ph, pw = self.pad
        if pt:
            x = nn.functional.pad(x.reshape(n, c, t, h * w), (0, 0, pt, pt)).reshape(n, c, t + 2 * pt, h, w)
            t = t + 2 * pt
        if ph or pw:
            x = nn.functional.pad(x.reshape(n, c * t, h, w), (pw, pw, ph, ph)).reshape(n, c, t, h + 2 * ph, w + 2 * pw)
        return self.conv(x)


def convert_pad4d(mod: nn.Module):
    for name, ch in list(mod.named_children()):
        if isinstance(ch, nn.Conv3d) and max(ch.stride) > 1 and max(ch.padding) > 0:
            setattr(mod, name, Pad4d(ch))
        else:
            convert_pad4d(ch)


def convert(mod: nn.Module, temporal: str = "permute"):
    for name, ch in list(mod.named_children()):
        if isinstance(ch, nn.Conv3d):
            k = ch.kernel_size
            assert ch.groups == 1 and ch.dilation == (1, 1, 1), name
            if k[0] == 1:
                assert ch.padding[0] == 0
                setattr(mod, name, Spatial(ch))
            else:
                assert k[1:] == (1, 1) and ch.stride[1:] == (1, 1) and ch.padding[1:] == (0, 0), (name, k)
                setattr(mod, name, TEMPORAL[temporal](ch))
        elif isinstance(ch, nn.BatchNorm3d):
            b = nn.BatchNorm2d(ch.num_features, ch.eps, ch.momentum, ch.affine, ch.track_running_stats)
            b.load_state_dict(ch.state_dict())
            setattr(mod, name, b.eval())
        else:
            convert(ch, temporal)


class As2D(nn.Module):
    def __init__(self, net, temporal="permute", mean=None, std=None):
        super().__init__()
        self.norm = mean is not None
        if self.norm:  # normalise in the 4-D layout instead of on the 5-D input
            self.register_buffer("mean", mean.reshape(1, 3, 1, 1))
            self.register_buffer("std", std.reshape(1, 3, 1, 1))
        self.body = nn.Sequential(net.stem, net.layer1, net.layer2, net.layer3, net.layer4)
        convert(self.body, temporal)
        self.avgpool, self.fc = net.avgpool, net.fc

    def forward(self, v):  # (1, C, T, H, W)
        x = v[0].permute(1, 0, 2, 3)  # (T, C, H, W)
        if self.norm:
            x = (x - self.mean) / self.std
        x = self.body(x)
        return self.fc(self.avgpool(x.permute(1, 0, 2, 3).unsqueeze(0)))


def build(variant):
    from qai_hub_models.models.resnet_2plus1d import Model
    m = Model.from_pretrained().eval()
    if variant == "conv2d":
        m.model = As2D(m.model)
    elif variant in ("shiftcat", "shiftsum"):
        m.model = As2D(m.model, variant[5:])
    elif variant == "pad4d":
        convert_pad4d(m.model)
    elif variant.endswith("_n4"):  # also move input normalisation into the 4-D layout
        m.model = As2D(m.model, variant[:-3], m.input_mean, m.input_std)
        m.forward = types.MethodType(lambda self, video: torch.softmax(self.model(video), dim=1), m)
    return m.eval()


def opts(m, runtime, precision="float"):
    from qai_hub_models import Precision
    from qai_hub_models.models.common import TargetRuntime
    return m.get_hub_compile_options(getattr(TargetRuntime, runtime), getattr(Precision, precision))


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def submit():
    s = load()
    ref = None
    for variant in VARIANTS:
        ms = s.setdefault(variant, {})
        m = build(variant)
        name, ts0 = next(iter(m.get_input_spec().items()))
        shape, dtype = tuple(ts0.shape), ts0.dtype
        xs = [torch.rand(shape, generator=torch.Generator().manual_seed(i)) for i in range(3)]
        with torch.no_grad():
            ys = [m(x) for x in xs]
            if variant == "stock":
                ref = ys
                ref_logits = [m.model((x - m.input_mean) / m.input_std) for x in xs]
            else:
                lg = [m.model(x) if variant.endswith("_n4") else m.model((x - m.input_mean) / m.input_std) for x in xs]
                ms["max_abs_diff_probs"] = max(float((a - b).abs().max()) for a, b in zip(ref, ys))
                ms["max_abs_diff_logits"] = max(float((a - b).abs().max()) for a, b in zip(ref_logits, lg))
                ms["logit_abs_max"] = max(float(a.abs().max()) for a in ref_logits)
                ms["top1_same"] = all(int(a.argmax()) == int(b.argmax()) for a, b in zip(ref, ys))
                print("equivalence", {k: ms[k] for k in ("max_abs_diff_probs", "max_abs_diff_logits", "logit_abs_max", "top1_same")})
                assert ms["max_abs_diff_logits"] < 1e-3 and ms["top1_same"]
        if "model_id" not in ms:
            p = Path(f"artifacts/qcv_r2plus1d_{variant}.pt")
            torch.jit.save(torch.jit.trace(m, xs[0], check_trace=False), str(p))
            ms["model_id"] = hub.upload_model(str(p), name=f"edgebench qaihm resnet_2plus1d {variant}").model_id
            save(s)
        src = hub.get_model(ms["model_id"])
        for rt in RUNTIMES:
            k = f"compile.float.{rt}"
            if k not in ms:
                o = opts(m, rt)
                ms.setdefault("options", {})[rt] = o
                ms[k] = hub.submit_compile_job(model=src, device=hub.Device(DEVICE), input_specs={name: (shape, dtype)}, options=o,
                                               name=f"edgebench qaihm resnet_2plus1d {variant} float {rt}").job_id
                save(s)
                print("compile", variant, rt, ms[k])
    for variant, ms in s.items():
        for rt in RUNTIMES:
            k = f"profile.float.{rt}"
            if k in ms:
                continue
            j = hub.get_job(ms[f"compile.float.{rt}"])
            tm = j.get_target_model()  # blocks
            if tm is None:
                ms[f"compile_failed.{rt}"] = j.get_status().message
                save(s)
                print("COMPILE FAILED", variant, rt, (j.get_status().message or "")[:300])
                continue
            ms[k] = [hub.submit_profile_job(model=tm, device=hub.Device(DEVICE),
                                            name=f"edgebench qaihm resnet_2plus1d {variant} float {rt} #{i}").job_id for i in range(N_PROFILE)]
            save(s)
            print("profile", variant, rt, ms[k])
    print("SUBMIT_DONE")


def collect(wait):
    s = load()
    runs = []
    for variant, ms in s.items():
        for rt in RUNTIMES:
            for i, jid in enumerate(ms.get(f"profile.float.{rt}", [])):
                j = hub.get_job(jid)
                if wait:
                    j.wait()
                st = j.get_status()
                r = {"variant": variant, "runtime": rt, "repeat": i, "job_id": jid, "status": st.code}
                if st.success:
                    p = j.download_profile()
                    e = p["execution_summary"]
                    r["min_ms"] = e["estimated_inference_time"] / 1000
                    t = e.get("all_inference_times") or []
                    r["p50_ms"] = float(np.median(t)) / 1000 if t else None
                    r["peak_mem_mb"] = e.get("estimated_inference_peak_memory", 0) / 1e6
                    det = p.get("execution_detail", [])
                    cu = {}
                    for L in det:
                        cu[L.get("compute_unit", "?")] = cu.get(L.get("compute_unit", "?"), 0) + 1
                    r["layers"] = cu
                    tot = sum(L.get("execution_time", 0) for L in det) or 1
                    agg = {}
                    for L in det:
                        agg[L.get("type", "?")] = agg.get(L.get("type", "?"), 0) + L.get("execution_time", 0)
                    r["time_by_type"] = sorted(((k, round(v / tot, 3)) for k, v in agg.items()), key=lambda kv: -kv[1])[:8]
                    r["n_by_type"] = {}
                    for L in det:
                        r["n_by_type"][L.get("type", "?")] = r["n_by_type"].get(L.get("type", "?"), 0) + 1
                elif st.failure:
                    r["message"] = (st.message or "")[:300]
                runs.append(r)
    out = {"qai_hub": str(hub.__version__), "device": DEVICE, "equivalence": {v: {k: ms.get(k) for k in ("max_abs_diff_probs", "max_abs_diff_logits", "logit_abs_max", "top1_same")} for v, ms in s.items() if v != "stock"},
           "options": {v: ms.get("options") for v, ms in s.items()}, "compile_failed": {v: {k: x for k, x in ms.items() if k.startswith("compile_failed")} for v, ms in s.items()}, "runs": runs}
    OUT.write_text(json.dumps(out, indent=1))
    for rt in RUNTIMES:
        for variant in s:
            v = [r for r in runs if r["variant"] == variant and r["runtime"] == rt]
            ok = [r["min_ms"] for r in v if "min_ms" in r]
            print(rt, variant, "min_ms", [round(x, 2) for x in ok], "status", [r["status"] for r in v], v[0].get("layers") if v else None)
            if v and "time_by_type" in v[0]:
                print("   time share by layer type:", v[0]["time_by_type"])
    print(out["compile_failed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["submit", "collect"])
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    submit() if a.stage == "submit" else collect(a.wait)
