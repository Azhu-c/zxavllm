#!/usr/bin/env python3
"""将 analyze_dp_load.py 的结果画为负载、均衡度、KV/设备利用率和换出局部图。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

VERSION = "plot_dp_load 1.0"
DEVICE_METRICS = ("cube_pct", "vector_pct", "npu_util_pct")
LOAD_NAMES = ("Running blocks", "Waiting blocks", "Running requests", "Waiting requests")


def number(value):
    try:
        value = float(str(value).strip().rstrip("%"))
        return value if math.isfinite(value) else math.nan
    except (TypeError, ValueError):
        return math.nan


def integer(value, default=None):
    value = number(value)
    return int(value) if math.isfinite(value) and value.is_integer() else default


def flag(value):
    text = str(value).strip().lower()
    return True if text in ("true", "1") else False if text in ("false", "0") else None


def decoded(value, default):
    try:
        return json.loads(value) if value not in (None, "") else default
    except (ValueError, TypeError):
        return default


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)


@lru_cache(maxsize=16384)
def clock(value):
    if not value:
        return math.nan
    try:
        pattern = "%Y-%m-%d %H:%M:%S.%f" if "." in value else "%Y-%m-%d %H:%M:%S"
        return (datetime.strptime("2000-" + value, pattern) - datetime(2000, 1, 1)).total_seconds()
    except ValueError:
        return math.nan


@dataclass
class Data:
    # key=(run,wave,step,rank); value=(run blocks,wait blocks,run count,wait count,total,valid)
    loads: dict = field(default_factory=dict)
    kv: dict = field(default_factory=dict)
    devices: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    scheduled: dict = field(default_factory=dict)
    planned: dict = field(default_factory=dict)
    comparable: dict = field(default_factory=dict)
    rank_count: int = 0
    warnings: list = field(default_factory=list)
    source: str = ""


def action_signature(action):
    return (*action["key"], tuple(action["out"]), tuple(action["incoming"]), action["freeze"])


def load_data(directory, context_directory=None, expected_ranks=None):
    data = Data()
    summary = decoded((directory / "summary.json").read_text(encoding="utf-8-sig"), {}) if (directory / "summary.json").exists() else {}
    data.rank_count = integer(summary.get("ranks"), 0)
    for row in rows(directory / "step_metrics.csv"):
        key = tuple(integer(row.get(name)) for name in ("run", "wave", "step"))
        if None not in key:
            data.comparable[key] = flag(row.get("comparable"))
        data.rank_count = max(data.rank_count, integer(row.get("expected_ranks"), 0))
    source = next((directory / name for name in ("rank_changes.csv", "rank_steps.csv", "context_steps.csv")
                   if (directory / name).exists()), None)
    if source:
        data.source = source.name
        for row in rows(source):
            key = tuple(integer(row.get(name)) for name in ("run", "wave", "step", "rank"))
            if None in key:
                continue
            data.rank_count = max(data.rank_count, key[3] + 1)
            context = source.name == "context_steps.csv"
            valid = flag(row.get("valid")) is not False and flag(row.get("changed_state")) is not True
            if context and flag(row.get("observed")) is not True:
                valid = False
            values = tuple(number(row.get(name)) for name in
                           (("run_blocks", "wait_blocks", "running_count", "waiting_count", "total_blocks")
                            if context else ("running_total", "waiting_total", "running_count", "waiting_count", "total")))
            if not context or valid or key not in data.loads:
                data.loads[key] = (*values, valid)
            value = number(row.get("kv_pct"))
            if math.isfinite(value) and 0 <= value <= 100:
                data.kv[key] = value
    seen_actions = set()
    for row in rows(directory / "dyntralb_actions.csv"):
        key = tuple(integer(row.get(name)) for name in ("run", "wave", "step", "rank"))
        if None in key:
            continue
        action = dict(key=key, out=decoded(row.get("out_blocks"), []), incoming=decoded(row.get("in_blocks"), []),
                      freeze=flag(row.get("freeze")), timestamp=row.get("timestamp", ""))
        identity = (*key, row.get("block"), row.get("source_line"))
        if identity not in seen_actions:
            data.actions.append(action)
            seen_actions.add(identity)
    primary_signatures = {action_signature(action) for action in data.actions}

    context_directory = context_directory or (directory if (directory / "context_steps.csv").exists() else None)
    if context_directory:
        skipped = 0
        context_actions = set()
        for row in rows(context_directory / "context_steps.csv"):
            key = tuple(integer(row.get(name)) for name in ("run", "wave", "step", "rank"))
            if None in key:
                continue
            for plan in decoded(row.get("plans"), []):
                action = dict(key=key, out=plan.get("out", []), incoming=plan.get("incoming", []),
                              freeze=flag(plan.get("freeze")), timestamp="")
                identity = (*key, plan.get("block"), plan.get("source_line"))
                if identity not in context_actions and action_signature(action) not in primary_signatures:
                    data.actions.append(action)
                    context_actions.add(identity)
            schedules = decoded(row.get("schedules"), [])
            if len(schedules) != 1 or flag(row.get("observed")) is not True:
                continue
            before = data.loads.get(key)
            incoming = tuple(number(row.get(name)) for name in ("run_blocks", "wait_blocks", "running_count", "waiting_count"))
            if before is None or not before[5] or any(not math.isfinite(x) or x != y for x, y in zip(incoming, before[:4])):
                skipped += 1
                continue
            requests, blocks = schedules[0].get("requests", []), schedules[0].get("blocks", [])
            if len(requests) >= 4 and blocks:
                data.scheduled[key] = (float(blocks[0]), float(requests[0]), float(requests[1]), float(requests[3]))
        if skipped:
            data.warnings.append(f"跳过 {skipped} 条与主表调度前状态不一致的 schedule 上下文。")
        event_keys = {}
        for row in rows(context_directory / "events.csv"):
            key = tuple(integer(row.get(name)) for name in ("run", "wave", "step", "rank"))
            if None not in key:
                event_keys[row.get("event_id")] = (*key, tuple(decoded(row.get("out"), [])), tuple(decoded(row.get("incoming"), [])))
        for row in rows(context_directory / "planner_inputs.csv"):
            event_key = event_keys.get(row.get("event_id"))
            if event_key and integer(row.get("rank")) == event_key[3]:
                before = data.loads.get(event_key[:4])
                values = (number(row.get("run_planned")), number(row.get("count_planned")))
                if before and before[0] == number(row.get("run_before")) and all(math.isfinite(x) for x in values):
                    data.planned[event_key] = values

    raw_samples = directory / "utilization_samples.csv"
    if raw_samples.exists():
        for index, row in enumerate(rows(raw_samples)):
            run, rank = integer(row.get("run")), integer(row.get("rank"))
            if run is None or rank is None:
                continue
            data.rank_count = max(data.rank_count, rank + 1)
            wave, step = integer(row.get("wave")), integer(row.get("step"))
            kv = number(row.get("kv_pct"))
            if wave is not None and step is not None and math.isfinite(kv) and 0 <= kv <= 100:
                data.kv[(run, wave, step, rank)] = kv
            if row.get("kind") == "step_device_util" or any(row.get(metric + "_raw", row.get(metric, "")) != "" for metric in DEVICE_METRICS):
                values = {metric: number(row.get(metric)) for metric in DEVICE_METRICS}
                values = {name: value if not math.isfinite(value) or 0 <= value <= 100 else math.nan for name, value in values.items()}
                data.devices.append(dict(run=run, rank=rank, worker=row.get("worker_id") or row.get("device") or "reported",
                                         pid=row.get("pid", ""), time=clock(row.get("timestamp", "")),
                                         unix=number(row.get("ts_unix_ms")) / 1000, order=index, values=values))
    else:
        # Older/compact result folders may contain only the wide timeline.
        for index, row in enumerate(rows(directory / "utilization_timeline.csv")):
            run = integer(row.get("run"))
            if run is None:
                continue
            rank_ids = sorted({value for name in row if name.startswith("DP")
                               for value in [integer(name.split("_")[0][2:])] if value is not None})
            for rank in rank_ids:
                if rank is None:
                    continue
                data.rank_count = max(data.rank_count, rank + 1)
                parsed = {metric: decoded(row.get(f"DP{rank}_{metric}"), None) for metric in DEVICE_METRICS}
                reported_workers = decoded(row.get(f"DP{rank}_util_workers"), [])
                if not any(value is not None for value in parsed.values()) and not reported_workers:
                    continue
                workers = sorted({key for value in parsed.values() if isinstance(value, dict) for key in value}) or reported_workers or ["reported"]
                for worker in workers:
                    values = {metric: number(value.get(worker) if isinstance(value, dict) else value) for metric, value in parsed.items()}
                    values = {metric: value if not math.isfinite(value) or 0 <= value <= 100 else math.nan for metric, value in values.items()}
                    data.devices.append(dict(run=run, rank=rank, worker=worker, pid="", time=clock(row.get("timestamp", "")),
                                             unix=math.nan, order=index, values=values))
    if expected_ranks is not None:
        data.rank_count = max(data.rank_count, expected_ranks)
    if not data.loads and not data.devices and not data.kv:
        raise ValueError("未找到可绘制数据；输入应为 analyze_dp_load 的结果目录，或含 context_steps.csv 的上下文目录。")
    return data


def out_events(data, group=None, dp=None):
    return [a for a in data.actions if a["out"] and a["freeze"] is False
            and (group is None or a["key"][:2] == group) and (dp is None or a["key"][3] in dp)]


def group_arrays(data, group):
    import numpy as np
    steps = sorted({key[2] for key in data.loads if key[:2] == group} | {key[2] for key in data.kv if key[:2] == group})
    matrices = [np.full((len(steps), data.rank_count), np.nan) for _ in range(4)]
    kv = np.full((len(steps), data.rank_count), np.nan)
    for index, step in enumerate(steps):
        for rank in range(data.rank_count):
            key = (*group, step, rank)
            point = data.loads.get(key)
            if point and point[5]:
                for metric in range(4):
                    matrices[metric][index, rank] = point[metric]
            kv[index, rank] = data.kv.get(key, np.nan)
    return np.asarray(steps, dtype=float), matrices, kv


def balance_arrays(data, group, steps, matrices):
    import numpy as np
    output = np.full((len(steps), 5), np.nan)
    for index, step in enumerate(steps):
        values = matrices[0][index]
        if data.comparable.get((*group, int(step))) is False or not np.isfinite(values).all():
            continue
        mean, maximum, minimum = float(values.mean()), float(values.max()), float(values.min())
        output[index] = [minimum, mean, maximum, maximum - mean, float(values.std() / mean * 100) if mean else 0]
    return output


def broken_line(x, y, gap=1, identities=None):
    """Insert NaNs at missing step/time gaps; never connect disjoint windows."""
    import numpy as np
    xx, yy = [], []
    for index, (a, b) in enumerate(zip(x, y)):
        if index and (a - x[index - 1] > gap or identities is not None and identities[index] != identities[index - 1]):
            xx.append((a + x[index - 1]) / 2)
            yy.append(math.nan)
        xx.append(a); yy.append(b)
    return np.asarray(xx), np.asarray(yy)


def compact_heatmap(steps, matrices, max_rows):
    import numpy as np
    width = max(1, math.ceil(len(steps) / max_rows))
    bins, labels, members = [], [], []
    index = 0
    while index < len(steps):
        if index and steps[index] - steps[index - 1] > 1:
            bins.append(None); labels.append(f"{int(steps[index - 1]) + 1}..{int(steps[index]) - 1} missing"); members.append([])
        end = index + 1
        while end < min(index + width, len(steps)) and steps[end] - steps[end - 1] <= 1:
            end += 1
        bins.append((index, end))
        labels.append(str(int(steps[index])) if end == index + 1 else f"{int(steps[index])}..{int(steps[end - 1])}")
        members.append([int(value) for value in steps[index:end]])
        index = end
    output = []
    for matrix in matrices:
        compact = np.full((len(bins), matrix.shape[1]), np.nan)
        for row, bounds in enumerate(bins):
            if bounds:
                section = matrix[bounds[0]:bounds[1]]
                for rank in range(matrix.shape[1]):
                    finite = section[:, rank][np.isfinite(section[:, rank])]
                    if len(finite):
                        compact[row, rank] = finite.max()
        output.append(compact)
    return labels, members, output, width


def prepare_device_times(samples):
    """Use epoch fractions only after aligning to the printed log clock.

    This avoids mixing host timezone with a yearless server log timestamp.
    """
    offsets = [math.floor(s["unix"]) - math.floor(s["time"]) for s in samples
               if math.isfinite(s["unix"]) and math.isfinite(s["time"])]
    offset = statistics.median(offsets) if offsets else None
    prepared = []
    for sample in samples:
        value = sample["unix"] - offset if offset is not None and math.isfinite(sample["unix"]) else sample["time"]
        if math.isfinite(value):
            prepared.append(dict(sample, plot_time=value))
    return prepared


class Plotter:
    def __init__(self, data, args):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt, self.data, self.args = plt, data, args
        self.files = []
        self.colors = [plt.get_cmap("tab10")(i % 10) for i in range(data.rank_count)]
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .6,
                             "axes.titlesize": 12, "axes.labelsize": 10, "legend.fontsize": 8,
                             "savefig.facecolor": "white", "figure.facecolor": "white"})

    def save(self, fig, name, note=""):
        if note:
            fig.text(.08, .016, note, fontsize=8, color="#555555", ha="left")
        for extension in self.args.formats:
            filename = name + "." + extension
            fig.savefig(self.args.outdir / filename, dpi=self.args.dpi, bbox_inches="tight")
            self.files.append(filename)
        self.plt.close(fig)

    def mark_events(self, axes, events):
        for axis in axes:
            for action in events:
                axis.axvline(action["key"][2], color="#c43e36", linestyle="--", linewidth=.9, alpha=.55)
        if len(events) <= 8:
            for index, action in enumerate(events):
                axes[0].text(action["key"][2], 1.015 + .045 * (index % 2), f"Out DP{action['key'][3]}",
                             transform=axes[0].get_xaxis_transform(), fontsize=8, color="#a02c28")

    def group_plots(self, group, selected_dp):
        import numpy as np
        steps, matrices, kv = group_arrays(self.data, group)
        mask = np.ones(len(steps), dtype=bool)
        if self.args.start_step is not None: mask &= steps >= self.args.start_step
        if self.args.end_step is not None: mask &= steps <= self.args.end_step
        steps = steps[mask]; matrices = [matrix[mask] for matrix in matrices]; kv = kv[mask]
        if not len(steps): return
        events = [a for a in out_events(self.data, group, selected_dp) if steps[0] <= a["key"][2] <= steps[-1]]
        suffix = f"run{group[0]}_wave{group[1]}"
        fig, axes = self.plt.subplots(4, 1, figsize=(15, 12), sharex=True)
        for metric, axis in enumerate(axes):
            for rank in selected_dp:
                axis.plot(*broken_line(steps, matrices[metric][:, rank]), color=self.colors[rank],
                          linewidth=1.1, marker="." if len(steps) < 80 else None, label=f"DP{rank}")
            axis.set_ylabel(LOAD_NAMES[metric]); axis.set_ylim(bottom=0)
        self.mark_events(axes, events)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=min(len(selected_dp), 8))
        axes[-1].set_xlabel("EngineCore step")
        fig.suptitle(f"DP load snapshots | run {group[0]}, wave {group[1]}", y=.99)
        fig.subplots_adjust(top=.88, hspace=.25, bottom=.08)
        self.save(fig, "01_load_curves_" + suffix,
                  "Snapshots are BEFORE scheduling. Red dashed lines: Out non-empty and Freeze=False. Missing data are gaps.")

        balance = balance_arrays(self.data, group, steps, matrices)
        fig, axes = self.plt.subplots(3, 1, figsize=(15, 9), sharex=True)
        for column, label, color in ((2, "Maximum", "#c43e36"), (1, "Mean", "#247ba0"), (0, "Minimum", "#777777")):
            axes[0].plot(*broken_line(steps, balance[:, column]), label=label, color=color, marker="." if len(steps) < 80 else None)
        axes[0].legend(); axes[0].set_ylabel("Running blocks")
        axes[1].plot(*broken_line(steps, balance[:, 3]), color="#383838", marker="." if len(steps) < 80 else None)
        axes[1].set_ylabel("Bubble = max - mean\n(blocks)")
        axes[2].plot(*broken_line(steps, balance[:, 4]), color="#7653a4", marker="." if len(steps) < 80 else None)
        axes[2].set_ylabel("Running-load CV (%)"); axes[2].set_xlabel("EngineCore step")
        for axis in axes: axis.set_ylim(bottom=0)
        self.mark_events(axes, events)
        fig.suptitle(f"Load balance across ALL {self.data.rank_count} DP ranks | run {group[0]}, wave {group[1]}", y=.99)
        fig.subplots_adjust(hspace=.25, top=.90, bottom=.09)
        self.save(fig, "02_balance_" + suffix, "Lower bubble means better balance under the max-minus-mean criterion. Incomplete/invalid steps are blank.")

        labels, members, compact, width = compact_heatmap(steps, matrices, self.args.max_heatmap_rows)
        fig, axes = self.plt.subplots(2, 2, figsize=(15, 11))
        cmap = self.plt.get_cmap("viridis").copy(); cmap.set_bad("#e6e8eb")
        for metric, axis in enumerate(axes.flat):
            values = compact[metric][:, selected_dp]
            finite = values[np.isfinite(values)]
            maximum = max(1, float(finite.max())) if len(finite) else 1
            image = axis.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=0, vmax=maximum)
            axis.grid(False); axis.set_title(LOAD_NAMES[metric]); axis.set_xlabel("DP rank")
            axis.set_ylabel("Step (top to bottom)" if metric % 2 == 0 else "")
            axis.set_xticks(range(len(selected_dp)), [f"DP{rank}" for rank in selected_dp])
            ticks = sorted(set(range(0, len(labels), max(1, len(labels) // 18))) | {len(labels) - 1})
            axis.set_yticks(ticks, [labels[index] for index in ticks], fontsize=8)
            fig.colorbar(image, ax=axis, fraction=.04, pad=.025)
            step_rows = {step: row for row, values in enumerate(members) for step in values}
            for action in events:
                if action["key"][2] in step_rows:
                    axis.scatter(selected_dp.index(action["key"][3]) - .3, step_rows[action["key"][2]] - .3, marker="*", s=65,
                                 c="#e74635", edgecolors="white", linewidths=.5)
            if len(labels) <= 15 and len(selected_dp) <= 10:
                for y, row in enumerate(compact[metric][:, selected_dp]):
                    for x, value in enumerate(row):
                        if math.isfinite(value):
                            axis.text(x, y, f"{value:g}", ha="center", va="center", fontsize=8,
                                      color="white" if image.norm(value) < .55 else "#111111")
        fig.suptitle(f"DP load heatmaps | run {group[0]}, wave {group[1]}", y=.995)
        fig.subplots_adjust(hspace=.3, wspace=.48, top=.94, bottom=.09)
        self.save(fig, "03_heatmaps_" + suffix,
                  f"Gray: missing data/step gap. Red star: Out plan. Bin width: {width} observed steps; values are per-rank bin maxima.")

        if np.isfinite(kv[:, selected_dp]).any():
            fig, axis = self.plt.subplots(figsize=(15, 4.5))
            for rank in selected_dp:
                axis.plot(*broken_line(steps, kv[:, rank]), color=self.colors[rank], label=f"DP{rank}", marker="." if len(steps) < 80 else None)
            self.mark_events([axis], events)
            axis.set(xlabel="EngineCore step", ylabel="KV pool used (%)", ylim=(0, 100))
            axis.legend(ncol=min(8, len(selected_dp))); axis.set_title(f"Physical KV pool occupancy | run {group[0]}, wave {group[1]}")
            fig.subplots_adjust(bottom=.2)
            self.save(fig, "04_kv_cache_" + suffix, "KV pool occupancy is distinct from logical Run+Wait blocks and from device memory utilization.")

    def device_plots(self, run, selected_dp):
        samples = prepare_device_times([s for s in self.data.devices if s["run"] == run and s["rank"] in selected_dp])
        if not samples: return
        events = [a for a in out_events(self.data, dp=selected_dp) if a["key"][0] == run]
        times = [s["plot_time"] for s in samples] + [clock(a["timestamp"]) for a in events if math.isfinite(clock(a["timestamp"]))]
        origin = math.floor(min(times))
        streams = defaultdict(list)
        for sample in samples: streams[(sample["rank"], sample["worker"])].append(sample)
        worker_ids = defaultdict(list)
        for rank, worker in sorted(streams): worker_ids[rank].append(worker)
        fig, axes = self.plt.subplots(3, 1, figsize=(15, 10), sharex=True)
        styles = ("-", "--", ":", "-.")
        for (rank, worker), records in sorted(streams.items()):
            records.sort(key=lambda s: (s["plot_time"], s["order"]))
            x = [s["plot_time"] - origin for s in records]
            style = styles[worker_ids[rank].index(worker) % len(styles)]
            label = f"DP{rank}" if len(worker_ids[rank]) == 1 else f"DP{rank} / {worker}"
            for metric, axis in zip(DEVICE_METRICS, axes):
                y = [s["values"][metric] for s in records]
                axis.plot(*broken_line(x, y, self.args.util_gap_seconds, [s["pid"] for s in records]),
                          label=label, color=self.colors[rank], linestyle=style, linewidth=1.2, marker=".", markersize=5)
        for metric, axis in zip(DEVICE_METRICS, axes):
            axis.set_ylabel(metric + " (%)"); axis.set_ylim(0, 100)
            for action in events:
                t = clock(action["timestamp"])
                if math.isfinite(t): axis.axvspan(t - origin, t - origin + 1, color="#c43e36", alpha=.06)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=min(4, len(labels)))
        axes[-1].set_xlabel("Seconds from run log origin (timestamps; not EngineCore steps)")
        fig.suptitle(f"Per-worker device utilization | run {run}", y=.995)
        fig.subplots_adjust(top=.83 if len(labels) > 8 else .89, hspace=.25, bottom=.1)
        self.save(fig, f"05_device_utilization_run{run}",
                  "Raw samples, no worker averaging or step filling. Red bands: Out log seconds (1s precision). Driver-window rates are not per-step MFU.")

    def event_plot(self, event, number):
        import numpy as np
        run, wave, step, rank = event["key"]
        steps = np.arange(max(0, step - self.args.event_window), step + self.args.event_window + 1, dtype=float)
        before = np.full((len(steps), 4), np.nan); after = np.full((len(steps), 4), np.nan)
        for index, value in enumerate(steps):
            key = (run, wave, int(value), rank)
            point = self.data.loads.get(key)
            if point and point[5]: before[index] = point[:4]
            if key in self.data.scheduled: after[index] = self.data.scheduled[key]
        if not np.isfinite(before).any(): return
        fig, axes = self.plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        axes[0].plot(steps, before[:, 0], "o-", color=self.colors[rank], label="Pre-schedule Running blocks")
        axes[1].plot(steps, before[:, 2], "o-", color=self.colors[rank], label="Pre-schedule Running requests")
        axes[2].plot(steps, before[:, 3], "o-", color="#777777", label="Pre-schedule Waiting requests")
        if np.isfinite(after).any():
            axes[0].plot(steps, after[:, 0], "s--", color="#e08a2e", label="After schedule() Running blocks")
            axes[1].plot(steps, after[:, 1], "s--", color="#e08a2e", label="After schedule() Running requests")
            axes[2].plot(steps, after[:, 2], "s--", color="#555555", label="After schedule() Waiting requests")
            axes[2].plot(steps, after[:, 3], "^:", color="#7653a4", label="After schedule() Waiting for remote KV")
        planned = self.data.planned.get((*event["key"], tuple(event["out"]), tuple(event["incoming"])))
        if planned:
            axes[0].scatter([step], [planned[0]], marker="X", s=90, color="#c43e36", label="Planned Running blocks", zorder=6)
            axes[1].scatter([step], [planned[1]], marker="X", s=90, color="#c43e36", label="Planned Running requests", zorder=6)
        for axis in axes:
            axis.axvline(step, color="#c43e36", linestyle="--", alpha=.6)
            axis.set_ylim(bottom=0); axis.legend(loc="best", fontsize=8)
        # Local zooms intentionally show the small pause/restore change clearly.
        for axis, column_before, column_after, planned_value in (
                (axes[0], 0, 0, planned[0] if planned else math.nan),
                (axes[1], 2, 1, planned[1] if planned else math.nan)):
            values = np.concatenate((before[:, column_before], after[:, column_after], [planned_value]))
            finite = values[np.isfinite(values)]
            if len(finite):
                margin = max(1, (finite.max() - finite.min()) * .18)
                axis.set_ylim(max(0, finite.min() - margin), finite.max() + margin)
        axes[0].set_ylabel("Blocks"); axes[1].set_ylabel("Running requests"); axes[2].set_ylabel("Waiting requests")
        from matplotlib.ticker import MaxNLocator
        axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[-1].set_xlabel("EngineCore step")
        axes[-1].set_xticks(steps[::max(1, len(steps) // 15)])
        fig.suptitle(f"Out event {number}: run {run}, wave {wave}, DP{rank}, step {step}\n"
                     f"Out={event['out']}   In={event['incoming']}   Freeze=False", y=.99)
        fig.subplots_adjust(top=.88, hspace=.25, bottom=.09)
        self.save(fig, f"06_event_{number:03d}_run{run}_wave{wave}_step{step}_DP{rank}",
                  "Snapshot changes normally appear at the next step. After-schedule/planned points require matching --context-dir data.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="analyze_dp_load.py 生成的结果目录")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("-o", "--outdir", type=Path)
    parser.add_argument("--context-dir", type=Path, help="可选：同一日志的换出上下文结果目录，补充实际 schedule/计划点")
    parser.add_argument("--run", type=int); parser.add_argument("--wave", type=int)
    parser.add_argument("--ranks", type=int, help="预期 DP 总数；默认读取 summary 或由数据推断")
    parser.add_argument("--dp", help="只显示这些 DP，例如 6,7；全局均衡度仍使用全部 DP")
    parser.add_argument("--start-step", type=int); parser.add_argument("--end-step", type=int)
    parser.add_argument("--formats", nargs="+", choices=("png", "svg", "pdf"), default=["png"])
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--max-heatmap-rows", type=int, default=600)
    parser.add_argument("--util-gap-seconds", type=float, default=2.5)
    parser.add_argument("--event-window", type=int, default=5)
    parser.add_argument("--max-event-plots", type=int, default=50)
    parser.add_argument("--no-event-plots", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not args.result_dir.is_dir(): parser.error("result_dir 必须为提取结果目录")
    if args.context_dir is not None and not args.context_dir.is_dir(): parser.error("--context-dir 目录不存在")
    if args.event_window < 0 or args.max_event_plots < 0 or args.max_heatmap_rows < 1 or args.dpi < 30:
        parser.error("窗口/数量参数不正确")
    if not math.isfinite(args.util_gap_seconds) or args.util_gap_seconds <= 0: parser.error("--util-gap-seconds 必须为正")
    if args.ranks is not None and args.ranks < 1: parser.error("--ranks 必须为正")
    if args.start_step is not None and args.end_step is not None and args.start_step > args.end_step: parser.error("起始step不能大于结束step")
    args.outdir = args.outdir or args.result_dir.with_name(args.result_dir.name + "_plots")
    if (args.outdir / "plots_manifest.json").exists() and not args.overwrite: parser.error("图已存在，请使用新目录或 --overwrite")
    data = load_data(args.result_dir, args.context_dir, args.ranks)
    selected = list(set(integer(value) for value in args.dp.split(","))) if args.dp else list(range(data.rank_count))
    if any(value is None or value < 0 or value >= data.rank_count for value in selected): parser.error("--dp 超出已有rank范围")
    selected.sort()
    args.outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dyntralb-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        plotter = Plotter(data, args)
        groups = sorted({key[:2] for key in data.loads} | {key[:2] for key in data.kv})
        groups = [key for key in groups if (args.run is None or key[0] == args.run) and (args.wave is None or key[1] == args.wave)]
        for group in groups: plotter.group_plots(group, selected)
        for run in sorted({sample["run"] for sample in data.devices}):
            if args.run is None or run == args.run: plotter.device_plots(run, selected)
        events = [event for event in out_events(data, dp=selected)
                  if (args.run is None or event["key"][0] == args.run) and (args.wave is None or event["key"][1] == args.wave)
                  and (args.start_step is None or event["key"][2] >= args.start_step)
                  and (args.end_step is None or event["key"][2] <= args.end_step)]
        if not args.no_event_plots:
            for index, event in enumerate(events[:args.max_event_plots], 1): plotter.event_plot(event, index)
        manifest = dict(version=VERSION, input=str(args.result_dir.resolve()), context=str(args.context_dir.resolve()) if args.context_dir else None,
                        source_table=data.source, expected_ranks=data.rank_count, displayed_dp=selected,
                        files=plotter.files, matching_out_events=len(events),
                        event_plots_limit=args.max_event_plots, warnings=data.warnings,
                        notes=["负载图是调度前快照，换出标记表示计划；实际schedule点只来自匹配的上下文。",
                               "均衡度只用完整有效步骤的全体DP Running；不把缺失补零。",
                               "设备利用率图直接用原始采样，以时间为横轴，不用worker_call当step，不用step表的邻近填充值。",
                               "--wave/--start-step/--end-step只筛选step图；设备利用率图仍显示所选run的完整采样。",
                               "热力图按step分箱取每个DP的最大值，灰色表示缺失；均衡曲线始终由原始逐步值计算。"])
        (args.outdir / "plots_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"生成 {len(plotter.files)} 个图文件：{args.outdir.resolve()}")
    print("01负载曲线；02均衡度；03热力图；04物理KV占用；05设备利用率；06换出事件局部图。")
    for warning in data.warnings: print("提示：" + warning)
    if not plotter.files: print("所选范围没有可绘制数据，请检查过滤参数和采样时间戳。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ImportError as error:
        print(f"缺少绘图库：{error}\n请运行：python -m pip install 'matplotlib>=3.5'", file=sys.stderr)
        sys.exit(2)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(2)
