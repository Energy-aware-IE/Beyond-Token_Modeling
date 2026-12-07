"""Per-run node/CPU/GPU energy of finished X0 runs over the DCGM span (preliminary)."""
import json, sys
import numpy as np, pandas as pd
S = sys.argv[1]
plan = pd.read_csv(f"{S}/plan.tsv", sep="\t")
rows = []
def integ(t, v, a, b):
    """Trapezoid of v(t) over [a, b] with interpolated edges."""
    assert t.min() <= a and t.max() >= b, "no cover"
    grid = np.concatenate([[a], t[(t > a) & (t < b)], [b]])
    return np.trapezoid(np.interp(grid, t, v), grid)
for _, r in plan.iterrows():
    run = r.run_dir
    g = pd.read_csv(f"{run}/artifacts/gpu_metrics.csv")
    ts = pd.to_datetime(g.timestamp, format="ISO8601")
    ts = ts.dt.tz_localize("Europe/Berlin") if ts.dt.tz is None else ts
    g["t"] = ts.astype("int64") / 1e9
    a, b = g.t.min(), g.t.max()
    dcgm = sum(integ(x.t.values, x.power_usage.values, a, b) for _, x in g.sort_values("t").groupby("gpu"))
    own = sorted(g.gpu.unique())
    m = pd.read_csv(f"{S}/cache/{r.study}/{r.cell}/rep{r.repetition}.csv").sort_values("t")
    e = {k.split(".", 3)[3]: integ(x.t.values, x.value.values, a, b) for k, x in m.groupby("metric")}
    task, model = r.cell.split("__")[:2]
    arm = "schema" if "json_schema" in r.cell else "json"
    rows.append(dict(task=task, model=model.split("-")[0], arm=arm, rep=r.repetition, node=r.node, span_s=b - a,
        node_kj=e["power"]/1e3, gpu_side_kj=e["gpu.power.acc"]/1e3, cpu_side_kj=e["cpu.power.acc"]/1e3,
        sockets_kj=(e["cpu0.power"]+e["cpu1.power"])/1e3,
        own_bmc_kj=sum(e[f"gpu{i}.power"] for i in own)/1e3,
        idle_kj=sum(e[f"gpu{i}.power"] for i in range(4) if i not in own)/1e3, dcgm_kj=dcgm/1e3))
d = pd.DataFrame(rows)
d["dcgm_share_of_node"] = d.dcgm_kj / d.node_kj
d["cpu_side_share"] = d.cpu_side_kj / d.node_kj
d["idle_share"] = d.idle_kj / d.node_kj
d["sockets_W"] = d.sockets_kj * 1e3 / d.span_s
d["cpu_side_W"] = d.cpu_side_kj * 1e3 / d.span_s
d["bmc_vs_dcgm"] = d.own_bmc_kj / d.dcgm_kj
d["sum_check"] = (d.gpu_side_kj + d.cpu_side_kj) / d.node_kj
d.to_csv(f"{S}/x0_runs.csv", index=False)
cols = ["span_s", "node_kj", "dcgm_kj", "dcgm_share_of_node", "cpu_side_share", "idle_share", "cpu_side_W", "sockets_W", "bmc_vs_dcgm"]
agg = d.groupby(["task", "arm", "model"])[cols].agg(["mean"]).droplevel(1, axis=1)
agg.insert(0, "n", d.groupby(["task", "arm", "model"]).size())
pd.set_option("display.width", 250)
print(agg.round(3).to_string())
print("sum_check range", d.sum_check.min().round(4), d.sum_check.max().round(4))
print("share spread within cell (max-min of dcgm_share):", d.groupby(["task","arm","model"]).dcgm_share_of_node.agg(lambda x: x.max()-x.min()).max().round(4))
