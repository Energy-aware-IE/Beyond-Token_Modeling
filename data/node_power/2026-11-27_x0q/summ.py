"""X0q vs X0 BF16: per run GPU (DCGM), node, CPU-side and idle-GPU energy over the active windows; node-model check."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from energy_ie_llm.analysis.energy_model.collect import repetition_windows

LAG = 2.5  # BMC/IPMI lag vs DCGM (P1.1), as the node power model
MODEL = json.loads(Path("data/node_power/2026-11-26_x0/node_power_model.json").read_text())
Q = Path("<RUNS_ROOT>/tmp/x0q")
X0 = Path("<RUNS_ROOT>/tmp/x0")
BUS = ["06", "26", "A6", "C6"]

def epoch(s: str) -> float:
    """ISO local (Europe/Berlin) time -> POSIX seconds."""
    t = pd.Timestamp(s)
    return (t.tz_localize("Europe/Berlin") if t.tzinfo is None else t).timestamp()

def integ(t, v, a, b):
    """Trapezoid of v(t) over [a, b] with interpolated edges; the series must cover [a, b]."""
    assert t.min() <= a and t.max() >= b, f"no cover {a} {b}"
    g = np.concatenate([[a], t[(t > a) & (t < b)], [b]])
    return np.trapezoid(np.interp(g, t, v), g)

def run_row(study, cell, rep, run_dir, cache_csv, source):
    """Sum over the run's windows of DCGM and BMC telemetry energies."""
    sel = json.loads((Path(run_dir) / "logs/selected_gpus.json").read_text())
    own = [BUS.index(g["pci_bus_id"].split(":")[1].upper()) for g in sel["selected_gpus"]]
    m = pd.read_csv(cache_csv)
    series = {k.split(".", 3)[3]: x.sort_values("t") for k, x in m.groupby("metric")}
    wins = repetition_windows(Path(run_dir), study)
    assert wins, run_dir
    acc = dict(dcgm_j=0.0, time_s=0.0, node_j=0.0, cpu_side_j=0.0, sockets_j=0.0, own_bmc_j=0.0, idle_j=0.0,
               model_node_j=0.0, gen_tokens=0.0, prompt_tokens=0.0)
    for w in wins:
        a, b = epoch(w.active_start) + LAG, epoch(w.active_end) + LAG
        e = {k: integ(x.t.values, x.value.values, a, b) for k, x in series.items()}
        acc["dcgm_j"] += w.energy_j; acc["time_s"] += w.time_s
        acc["node_j"] += e["power"]; acc["cpu_side_j"] += e["cpu.power.acc"]
        acc["sockets_j"] += e["cpu0.power"] + e["cpu1.power"]
        acc["own_bmc_j"] += sum(e[f"gpu{i}.power"] for i in own)
        acc["idle_j"] += sum(e[f"gpu{i}.power"] for i in range(4) if i not in own)
        acc["model_node_j"] += MODEL["base_w"] * w.time_s + MODEL["gpu_factor"] * (w.energy_j + (4 - len(own)) * MODEL["idle_gpu_w"] * w.time_s)
        acc["gen_tokens"] += w.n_gen_tokens; acc["prompt_tokens"] += w.n_prompt_tokens
    task, model = cell.split("__")[:2]
    kv = "fp8" if "kv_cache_format_fp8" in cell else "bf16"
    return dict(source=source, study=study, task=task, model=model.split("-")[0], n_gpus=len(own),
                weights="bf16" if "__none__none__" in cell else "fp8", kv=kv, rep=rep, node=sel["node"],
                n_windows=len(wins), **acc)

rows = []
plan = pd.read_csv(Q / "plan.tsv", sep="\t")
for r in plan.itertuples():
    rows.append(run_row(r.study, r.cell, r.repetition, r.run_dir, Q / "cache" / r.study / r.cell / f"rep{r.repetition}.csv", "X0q"))
x0 = pd.read_csv(X0 / "plan.tsv", sep="\t")
x0 = x0[x0.cell.str.match(r"^(ner|re)__(gemma-4-12B|llama-3-3-70B)") & ~x0.cell.str.contains("json_schema")]
for r in x0.itertuples():
    rows.append(run_row("X0_node_boundary", r.cell, r.repetition, r.run_dir, X0 / "cache/x0" / r.cell / f"rep{r.repetition}.csv", "X0"))
d = pd.DataFrame(rows)
d["model_err"] = d.model_node_j / d.node_j - 1
d["node_over_gpu"] = d.node_j / d.dcgm_j
d["bmc_vs_dcgm"] = d.own_bmc_j / d.dcgm_j
d["cpu_side_w"] = d.cpu_side_j / d.time_s
d["idle_w_per_gpu"] = d.idle_j / d.time_s / (4 - d.n_gpus)
d.to_csv(Q / "x0q_runs.csv", index=False)
pd.set_option("display.width", 250)
k = ["task", "model", "n_gpus", "weights", "kv"]
agg = d.groupby(k).agg(n=("rep", "size"), time_s=("time_s", "mean"), gpu_kj=("dcgm_j", lambda x: x.mean() / 1e3),
                       node_kj=("node_j", lambda x: x.mean() / 1e3), node_over_gpu=("node_over_gpu", "mean"),
                       cpu_side_w=("cpu_side_w", "mean"), idle_w=("idle_w_per_gpu", "mean"), bmc_vs_dcgm=("bmc_vs_dcgm", "mean"),
                       model_err_mean=("model_err", "mean"), model_err_absmax=("model_err", lambda x: x.abs().max()))
print(agg.round(3).to_string())
# FP8 vs BF16 (X0, same task/LLM, TP2 Llama or TP1 Gemma): ratio of geometric means
gm = d.groupby(k)[["dcgm_j", "node_j", "time_s"]].agg(lambda x: np.exp(np.log(x).mean()))
out = []
for (task, model, n, w, kv), row in gm.iterrows():
    if w == "bf16": continue
    ref = gm.loc[(task, model, 2 if model == "llama" else 1, "bf16", "bf16")]
    out.append(dict(task=task, model=model, n_gpus=n, kv=kv, gpu_ratio=row.dcgm_j / ref.dcgm_j,
                    node_ratio=row.node_j / ref.node_j, time_ratio=row.time_s / ref.time_s))
cmp = pd.DataFrame(out); cmp.to_csv(Q / "fp8_vs_bf16.csv", index=False)
print(cmp.round(3).to_string())
