"""Plan of X0q runs for the BMC telemetry fetch: node, job, own GPUs, DCGM span (+-30 s pad), co-tenant jobs from sacct."""
import json, subprocess, sys
from pathlib import Path
import pandas as pd
ROOT = Path("<RUNS_ROOT>/outputs/runs")
rows = []
for study in sys.argv[2:]:
    for done in sorted((ROOT / study).glob("*/rep*/done.marker")):
        run = done.parent
        sel = json.loads((run / "logs/selected_gpus.json").read_text())
        assert sel["exclusive_node"] and len(sel["node_gpus"]) == 4, run
        g = pd.read_csv(run / "artifacts/gpu_metrics.csv", usecols=["timestamp"])
        t = pd.to_datetime(g.timestamp, format="ISO8601").dt.tz_localize("Europe/Berlin").astype("int64") / 1e9
        rows.append(dict(study=study, cell=run.parent.name, repetition=int(run.name[3:]), node=sel["node"],
                         pci_bus_ids=",".join(x["pci_bus_id"] for x in sel["selected_gpus"]),
                         t0=t.min(), t1=t.max(), fetch_t0=t.min() - 30, fetch_t1=t.max() + 30,
                         run_dir=str(run), job=sel["job_id"]))
plan = pd.DataFrame(rows)
def others(r):
    """Jobs other than the run's own that overlap its span on its node (all users)."""
    fmt = lambda s: pd.Timestamp(s, unit="s", tz="UTC").tz_convert("Europe/Berlin").strftime("%Y-%m-%dT%H:%M:%S")
    out = subprocess.run(["sacct", "-a", "-X", "-n", "-P", "-N", r.node, "-S", fmt(r.t0), "-E", fmt(r.t1),
                          "-s", "R,CD,F,CA,TO,OOM,NF,PR", "-o", "JobID"], capture_output=True, text=True, check=True).stdout
    ids = {x.split("_")[0] for x in out.split() if x}
    return ",".join(sorted(ids - {str(r.job)}))
plan["co_jobs"] = plan.apply(others, axis=1)
plan["co"] = (plan.co_jobs != "").astype(int)
plan.to_csv(sys.argv[1], sep="\t", index=False)
print(plan.groupby("study").agg(runs=("cell", "size"), nodes=("node", "nunique"), cotenant=("co", "sum")))
print(plan[plan.co == 1][["cell", "repetition", "node", "job", "co_jobs"]].to_string())
