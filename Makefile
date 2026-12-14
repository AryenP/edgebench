# EdgeBench: PyTorch -> ONNX -> FP32/FP16/INT8 on TensorRT, ONNX Runtime and Snapdragon (AI Hub).
# Run from WSL2 Ubuntu with Docker Desktop (WSL integration on). Every target is idempotent.
SHELL := /bin/bash
DK := scripts/dk.sh
DATA ?= $(HOME)/data

.PHONY: setup data export quant engines bench-gpu eval hub report bench shell-bench gpu-check seg clean-results

setup:            ## tools venv + bench image
	bash scripts/setup_tools.sh
	docker build -t edgebench:trt10 -f docker/Dockerfile.bench .

gpu-check:        ## section 3.2 visibility checks -> results/env/gpu_check.txt
	bash scripts/gpu_check.sh

data:             ## COCO val2017 + YOLOX-s weights (never committed)
	bash scripts/get_data.sh

export:           ## splits, FP32 ONNX (b1/b8/b32), gate G1, calib + eval caches
	bash scripts/tools_stage.sh

quant:            ## FP16 + INT8 (Q/DQ) ONNX variants, ORT CPU INT8
	$(DK) -- bash scripts/quant_yolox.sh
	$(DK) -- python -m edgebench.quant.int8_ort

engines:          ## strongly typed TensorRT engines
	$(DK) -- bash scripts/engines_yolox.sh

bench-gpu:        ## latency: trtexec + python harness on TRT / ORT TRT / ORT CUDA / ORT CPU
	$(DK) -- bash edgebench/bench/trtexec_sweep.sh
	$(DK) -- bash scripts/bench_gpu.sh
	$(DK) -- bash scripts/bench_graph.sh
	$(DK) -- bash scripts/bench_e2e.sh
	$(DK) -- bash scripts/bench_e2e_gpu.sh
	$(DK) -- bash scripts/torch_baseline.sh

eval:             ## COCO mAP per backend x precision + gate G2
	$(DK) -- bash scripts/eval_yolox.sh
	$(DK) -- bash scripts/bootstrap.sh

seg:              ## segmentation model: export, quantize, engines, latency, mIoU
	bash scripts/seg_all.sh

hub:              ## Qualcomm AI Hub jobs (needs `qai-hub configure`)
	bash scripts/hub_all.sh

report:           ## results.csv, tables, plots
	$(DK) -- bash scripts/report.sh

bench: export quant engines bench-gpu eval seg hub report

shell-bench:
	$(DK) -- bash
