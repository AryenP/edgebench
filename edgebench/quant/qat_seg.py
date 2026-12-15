"""Quantization-aware training for LRASPP-MobileNetV3-Large (the INT8 accuracy fix).

Post-training INT8 costs this model 4.2 mIoU (Table 7). Here the network is fine-tuned with
fake quantization in the loop so the weights adapt to 8-bit rounding:

  1. fold every Conv+BatchNorm pair, so the weights being quantized are the deployed weights;
  2. insert Q/DQ on conv inputs and weights (ModelOpt PyTorch quantization, per-channel
     weights, per-tensor activations), calibrate on the 300 calibration images;
  3. fine-tune by self-distillation: the student (fake-quantized) is trained to match the
     logits of the frozen FP32 teacher (per-pixel KL) on VOC2012 JPEGs that are NOT in the
     val list. No segmentation labels are used, so the val set stays untouched and the
     ~15.7k unlabeled VOC images can be used instead of only the 1,464 labelled train images;
  4. export Q/DQ ONNX on CPU (the legacy exporter segfaults on CUDA in this PyTorch build).

Variants:  full  = every conv quantized
           sefp  = squeeze-excite convs left unquantized (the best PTQ placement in Table 7)

Run in the edgebench:qat image:  /opt/quant/bin/python -m edgebench.quant.qat_seg --variant full
Writes artifacts/lraspp_mnv3.int8_qat[_sefp].onnx and results/env/qat_lraspp_<variant>.json.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from edgebench.data import voc

MEAN = torch.tensor(voc.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(voc.STD).view(1, 3, 1, 1)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["out"]


def fold_bn(module):
    """Fold Conv2d -> BatchNorm2d pairs inside every Sequential (eval-mode statistics)."""
    n = 0
    for child in module.children():
        n += fold_bn(child)
    if isinstance(module, torch.nn.Sequential):
        keys = list(module._modules.keys())
        for a, b in zip(keys, keys[1:]):
            conv, bn = module._modules[a], module._modules[b]
            if isinstance(conv, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
                module._modules[a] = torch.nn.utils.fusion.fuse_conv_bn_eval(conv.eval(), bn.eval())
                module._modules[b] = torch.nn.Identity()
                n += 1
    return n


class Unlabeled(torch.utils.data.Dataset):
    """VOC2012 JPEGs outside the val list, preprocessed exactly like evaluation (+ random flip)."""

    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        u8 = voc.load_u8(self.names[i])
        if np.random.rand() < 0.5:
            u8 = u8[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(u8))


def miou(model, n=None, bs=16):
    u8, masks, ids = voc.load_eval()
    n = n or len(ids)
    conf = np.zeros((voc.NUM_CLASSES, voc.NUM_CLASSES), np.int64)
    model.eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            x = torch.from_numpy(np.ascontiguousarray(u8[i:min(i + bs, n)])).cuda().float().div_(255)
            x = (x - MEAN.cuda()) / STD.cuda()
            pred = model(x).argmax(1).cpu().numpy()
            for j in range(pred.shape[0]):
                conf += voc.confusion(pred[j], np.asarray(masks[i + j]))
    return voc.metrics(conf)["mIoU"] * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "sefp"], default="full")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--calib", choices=["max", "mse"], default="mse")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cv2.setNumThreads(1)
    import modelopt.torch.quantization as mtq

    suffix = "int8_qat" if a.variant == "full" else "int8_qat_sefp"
    out = Path(f"artifacts/lraspp_mnv3.{suffix}.onnx")
    w = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    teacher = Wrap(torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=w)).cuda().eval()
    student = copy.deepcopy(teacher)
    n_folded = fold_bn(student)
    log = {"variant": a.variant, "args": vars(a), "bn_folded": n_folded, "torch": torch.__version__}
    log["teacher_fp32_mIoU"] = miou(teacher)
    log["student_folded_fp32_mIoU"] = miou(student)
    print(f"teacher {log['teacher_fp32_mIoU']:.2f}  folded {log['student_folded_fp32_mIoU']:.2f}  (bn folded: {n_folded})", flush=True)

    cfg = {"quant_cfg": [{"quantizer_name": "*", "enable": False},
                         {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
                         {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": None}}],
           "algorithm": a.calib}
    if a.variant == "sefp":  # squeeze-excite: block.2 of the inverted-residual blocks that have one
        cfg["quant_cfg"] += [{"quantizer_name": "*block.2.fc1*", "enable": False},
                             {"quantizer_name": "*block.2.fc2*", "enable": False}]
    cal = torch.from_numpy(np.load("artifacts/calib_lraspp_mnv3.npy"))  # already normalised float32

    def forward_loop(m):
        with torch.no_grad():
            for i in range(0, len(cal), 16):
                m(cal[i:i + 16].cuda())

    mtq.quantize(student, cfg, forward_loop)
    n_q = sum(1 for _, mod in student.named_modules() if mod.__class__.__name__ == "TensorQuantizer" and getattr(mod, "is_enabled", False))
    log["enabled_quantizers"] = n_q
    log["ptq_torch_mIoU"] = miou(student)
    print(f"after calibration ({a.calib}), before training: {log['ptq_torch_mIoU']:.2f}  quantizers: {n_q}", flush=True)

    val = set(voc.ids("val"))
    names = sorted(p.stem for p in (voc.VOC / "JPEGImages").glob("*.jpg") if p.stem not in val)
    assert not (set(names) & val)
    log["train_images"] = len(names)
    dl = torch.utils.data.DataLoader(Unlabeled(names), batch_size=a.bs, shuffle=True, num_workers=8,
                                     drop_last=True, persistent_workers=True)
    steps = int(a.epochs * len(dl))
    if a.max_steps:
        steps = min(steps, a.max_steps)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    mean, std = MEAN.cuda(), STD.cuda()
    step, t0, hist = 0, time.time(), []
    student.train()  # no BatchNorm left after folding; train() only matters for the quantizers
    while step < steps:
        for u8 in dl:
            x = (u8.cuda(non_blocking=True).float().div_(255) - mean) / std
            with torch.no_grad():
                t = teacher(x)
            s = student(x)
            loss = F.kl_div(F.log_softmax(s, 1), F.softmax(t, 1), reduction="none").sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0 or step == steps:
                hist.append([step, float(loss)])
                print(f"step {step}/{steps} loss {float(loss):.5f} {time.time() - t0:.0f}s", flush=True)
            if step >= steps:
                break
    log["steps"] = steps
    log["train_seconds"] = time.time() - t0
    log["loss_history"] = hist
    log["qat_torch_mIoU"] = miou(student)
    print(f"after QAT (torch fake-quant): {log['qat_torch_mIoU']:.2f}", flush=True)

    torch.save(student.state_dict(), f"artifacts/lraspp_mnv3.{suffix}.pth")
    student = student.cpu().eval()
    torch.onnx.export(student, torch.randn(1, 3, *voc.HW), str(out), opset_version=17,
                      input_names=["input"], output_names=["logits"], dynamo=False)
    import onnx
    ops = [n.op_type for n in onnx.load(str(out)).graph.node]
    log["onnx_nodes"] = len(ops)
    log["onnx_qdq"] = [ops.count("QuantizeLinear"), ops.count("DequantizeLinear")]
    Path(f"results/env/qat_lraspp_{a.variant}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "loss_history"}, indent=1))


if __name__ == "__main__":
    main()
