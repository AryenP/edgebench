#!/usr/bin/env bash
# results.csv -> layer analysis -> tables -> plots. Run inside the bench container.
cd /workspace/edgebench
python -m edgebench.report.aggregate
python -m edgebench.report.layer_analysis
python -m edgebench.report.tables > /dev/null && echo "results/tables.md written"
python -m edgebench.report.plots
python -m edgebench.report.inject
