"""Copy generated tables into README.md / docs between <!-- BEGIN:tableN --> ... <!-- END:tableN -->
markers, so no number in the docs is typed by hand."""
import re
from pathlib import Path

from edgebench.report.tables import qc_finding


def sections():
    txt = Path("results/tables.md").read_text()
    out = {}
    for m in re.finditer(r"## Table (\d+)[^\n]*\n(.*?)(?=\n## Table |\Z)", txt, re.S):
        out[f"table{m.group(1)}"] = m.group(2).strip()
    out["hubjobs"] = hub_jobs()
    out["qcfinding"] = qc_finding()
    return out


def hub_jobs():
    import csv
    p = Path("results/raw/hub_jobs.csv")
    if not p.exists():
        return "_no AI Hub jobs recorded_"
    groups = {}
    for r in csv.DictReader(p.open()):
        if r["kind"] != "profile":
            continue
        groups.setdefault((r["model"], r["variant"], r["device"]), []).append(f"[{r['job_id']}]({r['url']})")
    lines = ["| Model | Precision | Device | Profile jobs |", "|---|---|---|---|"]
    lines += [f"| {m} | {v} | {d} | {' · '.join(j)} |" for (m, v, d), j in groups.items()]
    return "\n".join(lines)


def main():
    sec = sections()
    for f in ("README.md", "docs/METHOD.md", "docs/WRITEUP.md"):
        p = Path(f)
        if not p.exists():
            continue
        t = p.read_text()
        for k, v in sec.items():
            t = re.sub(rf"(<!-- BEGIN:{k} -->).*?(<!-- END:{k} -->)", lambda m: f"{m.group(1)}\n{v}\n{m.group(2)}", t, flags=re.S)
        p.write_text(t)
        print("injected", f)


if __name__ == "__main__":
    main()
