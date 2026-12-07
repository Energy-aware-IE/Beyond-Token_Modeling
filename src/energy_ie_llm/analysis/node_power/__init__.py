"""Node-level power from BMC telemetry of the cluster next to our GPU telemetry (ICS 2027 energy validation, P1.1).

Three steps (, docs/handoff/ics2027_energy_validation_plan.md):

1. ``node-power plan``: one row per run of an energy-model window table (node, the run's GPU PCI bus ids, time span).
2. ``scripts/fetch_node_power.py (site-specific, not included)``: an isolated PEP 723 script (the telemetry client pins an old protobuf, so it stays out of
   the project environment) downloads the 1 Hz BMC telemetry series of each planned run into a CSV cache.
3. ``node-power validate``: integrates the BMC power of each run's own GPUs over every window and compares it with
   the window's DCGM energy.
"""
