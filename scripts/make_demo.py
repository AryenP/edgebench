"""Render docs/demo.gif: a terminal recording of real commands run in the bench container.

Each command below is executed for real and its captured output is drawn; nothing in the
GIF is typed by hand. Run with: scripts/dk.sh -- python scripts/make_demo.py
"""
import subprocess
import textwrap
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

E = "artifacts/engines_trt10"
TRT = "--duration=3 --noDataTransfers --useSpinWait --useCudaGraph"
F = "grep -E 'Throughput|GPU Compute Time: min' | sed -E 's/^.*\\[I\\] //; s/, percentile\\(9[05]%\\)[^,]*//g; s/, max = [^,]*//; s/, mean = [^,]*//'"
STEPS = [
    ("# EdgeBench: YOLOX-s on an RTX 4070, three precisions, same engine files as the tables", None),
    (f"trtexec --loadEngine={E}/yolox_s.fp32.b1.plan {TRT} | grep -E 'Throughput|Compute'",
     f"trtexec --loadEngine={E}/yolox_s.fp32.b1.plan {TRT} 2>&1 | {F}"),
    (f"trtexec --loadEngine={E}/yolox_s.fp16.b1.plan {TRT} | grep -E 'Throughput|Compute'",
     f"trtexec --loadEngine={E}/yolox_s.fp16.b1.plan {TRT} 2>&1 | {F}"),
    (f"trtexec --loadEngine={E}/yolox_s.int8_entropy.b1.plan {TRT} | grep -E 'Throughput|Compute'",
     f"trtexec --loadEngine={E}/yolox_s.int8_entropy.b1.plan {TRT} 2>&1 | {F}"),
    ("# accuracy of the INT8 engine vs FP32, paired bootstrap over 4,500 COCO images", None),
    ("python scripts/demo_bootstrap.py", "python scripts/demo_bootstrap.py"),
    ("# every table comes from one CSV", None),
    ("make report && sed -n 5,11p results/tables.md",
     "python -m edgebench.report.aggregate && python -m edgebench.report.tables > /dev/null && sed -n 5,11p results/tables.md"),
]

W, H, PAD, FS, COLS = 1100, 620, 18, 15, 116
BG, FG, DIM, GREEN = (25, 25, 25), (230, 230, 230), (140, 140, 140), (0, 184, 148)
font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"), FS)
LH = FS + 5
ROWS = (H - 2 * PAD) // LH


def frame(lines):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for i, (txt, col) in enumerate(lines[-ROWS:]):
        d.text((PAD, PAD + i * LH), txt, font=font, fill=col)
    return im


def wrap(s):
    return textwrap.wrap(s, COLS, subsequent_indent="    ", break_long_words=True) or [""]


def main():
    lines, frames, durs = [], [], []

    def push(ms):
        frames.append(frame(lines))
        durs.append(ms)

    for shown, cmd in STEPS:
        col = DIM if cmd is None else FG
        prompt = "$ "
        typed = wrap(prompt + shown)
        for wl in typed:  # typing effect, 6 chars per frame
            lines.append(("", col))
            for k in range(0, len(wl) + 1, 6):
                lines[-1] = (wl[:k], col)
                push(40)
            lines[-1] = (wl, col)
        push(500)
        if cmd is None:
            continue
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.rstrip("\n")
        push(1500)  # the command really takes longer; the wait is shortened in the recording
        for ol in out.split("\n"):
            for wl in wrap(ol):
                lines.append((wl, GREEN))
        push(4500)
        lines.append(("", FG))
    push(6000)
    Path("docs").mkdir(exist_ok=True)
    pal = [f.quantize(colors=16, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save("docs/demo.gif", save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    print(f"docs/demo.gif: {len(frames)} frames, {sum(durs) / 1000:.0f} s, {Path('docs/demo.gif').stat().st_size / 1e6:.2f} MB")
    frames[-1].save("docs/demo_last_frame.png")


if __name__ == "__main__":
    main()
