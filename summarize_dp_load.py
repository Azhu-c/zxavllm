#!/usr/bin/env python3
"""把 analyze_dp_load.py 的结果目录汇总为少量终端文本，不写文件。

Python 3.9+，仅标准库。无需导入 analyze_dp_load.py。
  python -u summarize_dp_load.py result_util
  python -u summarize_dp_load.py result_bl result_lb
  python -u summarize_dp_load.py result_util --json

只读小表/CSV，不读取可能很大的 analysis.json，不打印逐step明细或负载数组。
平均/P95按step或原始设备采样等权；均不是按耗时加权的性能指标。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import sys

VERSION = 1
DEVICE_METRICS = ("cube_pct", "vector_pct", "npu_util_pct")
LOAD_FIELDS = ("total", "running_total", "waiting_total", "running_count", "waiting_count")


def number(value):
    try:
        value = float(str(value).strip().rstrip("%"))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def integer(value):
    value = number(value)
    return int(value) if value is not None and value.is_integer() else None


def percent(value):
    value = number(value)
    return value if value is not None and 0 <= value <= 100 else None


def yes(value):
    return str(value).strip().lower() in ("1", "true")


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)


def key(row, names):
    result = tuple(integer(row.get(name)) for name in names)
    return result if None not in result else None


def describe(values):
    values = sorted(value for value in values if value is not None and math.isfinite(value))
    if not values:
        return dict(n=0, mean=None, p95=None, max=None)
    position = (len(values) - 1) * .95
    lower, upper = math.floor(position), math.ceil(position)
    p95 = values[lower] + (values[upper] - values[lower]) * (position - lower)
    return dict(n=len(values), mean=statistics.fmean(values), p95=p95, max=values[-1])


def cv(values):
    mean = statistics.fmean(values)
    return statistics.pstdev(values) / mean * 100 if mean else 0.0


def summarize(directory):
    for name in ("step_metrics.csv", "rank_changes.csv"):
        if not (directory / name).is_file():
            raise ValueError(f"{directory} 缺少 {name}；请先运行 analyze_dp_load.py")
    metadata_path = directory / "summary.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig")) if metadata_path.exists() else {}
    expected = integer(metadata.get("ranks")) or 0
    step_rows, load_rows, kv_rows = {}, {}, {}
    devices = defaultdict(list)
    plans = defaultdict(list)
    run_ranks = defaultdict(set)
    notes = []

    for row in rows(directory / "step_metrics.csv"):
        identity = key(row, ("run", "wave", "step"))
        if identity is not None:
            step_rows[identity] = yes(row.get("comparable"))
            run_ranks[identity[0]]
            expected = max(expected, integer(row.get("expected_ranks")) or 0)
    for row in rows(directory / "rank_changes.csv"):
        identity = key(row, ("run", "wave", "step", "rank"))
        if identity is None:
            continue
        run, _wave, _step, rank = identity
        run_ranks[run].add(rank)
        values = {name: number(row.get(name)) for name in LOAD_FIELDS}
        values["valid"] = (yes(row.get("valid")) and not yes(row.get("changed_state"))
                           and all(values[name] is not None and values[name] >= 0 for name in LOAD_FIELDS))
        load_rows[identity] = values
        if "kv_pct" in row:
            kv_rows[identity] = (0, percent(row.get("kv_pct")), "step_table")

    raw_path = directory / "utilization_samples.csv"
    raw_kv = {}
    raw_kv_unmatched = Counter()
    if raw_path.exists():
        for row in rows(raw_path):
            identity = key(row, ("run", "rank"))
            if identity is None:
                continue
            run, rank = identity
            run_ranks[run].add(rank)
            if row.get("kv_pct_raw", "") or row.get("kv_pct", ""):
                step_identity = key(row, ("run", "wave", "step", "rank"))
                if step_identity is None:
                    raw_kv_unmatched[run] += 1
                else:
                    priority = int(row.get("phase") == "before_step")
                    old = raw_kv.get(step_identity)
                    if old is None or priority >= old[0]:
                        raw_kv[step_identity] = (priority, percent(row.get("kv_pct", "")), row.get("association", ""))
            if (row.get("kind") == "step_device_util"
                    or any(row.get(name, "") or row.get(name + "_raw", "") for name in DEVICE_METRICS)):
                worker = row.get("worker_id") or f"rank={row.get('worker_rank', '?')}/device={row.get('device', '?')}"
                devices[(run, rank, worker)].append({name: percent(row.get(name)) for name in DEVICE_METRICS})
        # 原始KV表包含未关联/无效记录；不再从逐step表补充，避免混用统计口径。
        kv_rows = raw_kv
        kv_source = "utilization_samples.csv"
    else:
        kv_source = "rank_changes.csv"
        notes.append("没有utilization_samples.csv：KV取step表；设备利用率不使用step补值汇总。")

    for row in rows(directory / "dyntralb_actions.csv"):
        identity = key(row, ("run", "rank"))
        if identity is not None:
            run_ranks[identity[0]].add(identity[1])
            plans[identity[0]].append(row)

    expected = max(expected, max((rank + 1 for ranks in run_ranks.values() for rank in ranks), default=0))
    report = dict(version=VERSION, directory=directory.name, input=Path(metadata.get("input", "unknown")).name,
                  expected_ranks=expected, parser_issues=metadata.get("issues"), kv_source=kv_source,
                  notes=notes, runs=[])
    for run in sorted(run_ranks):
        rank_ids = list(range(expected))
        all_steps = {identity[1:]: usable for identity, usable in step_rows.items() if identity[0] == run}
        shared = []
        for (wave, step), comparable in all_steps.items():
            states = [load_rows.get((run, wave, step, rank)) for rank in rank_ids]
            if comparable and states and all(state and state["valid"] for state in states):
                shared.append((wave, step))
        balance = defaultdict(list)
        active_steps = 0
        for wave, step in shared:
            states = [load_rows[(run, wave, step, rank)] for rank in rank_ids]
            running = [state["running_total"] for state in states]
            total = [state["total"] for state in states]
            balance["run_cv_pct"].append(cv(running))
            balance["run_bubble_blocks"].append(max(running) - statistics.fmean(running))
            balance["run_gap_blocks"].append(max(running) - min(running))
            balance["total_cv_pct"].append(cv(total))
            balance["running_reqs_cv_pct"].append(cv([state["running_count"] for state in states]))
            balance["running_reqs_sum"].append(sum(state["running_count"] for state in states))
            balance["waiting_reqs_sum"].append(sum(state["waiting_count"] for state in states))
            active_steps += sum(running) > 0

        kv_steps = defaultdict(dict)
        contextual_kv = 0
        for (sample_run, wave, step, rank), (_priority, value, association) in kv_rows.items():
            if sample_run == run and value is not None:
                kv_steps[(wave, step)][rank] = value
                contextual_kv += association not in ("explicit_wave_step", "step_table")
        for states in kv_steps.values():
            if len(states) == expected and set(states) == set(rank_ids):
                values = list(states.values())
                balance["kv_gap_pp"].append(max(values) - min(values))

        out_rows = [row for row in plans[run] if str(row.get("freeze")).lower() == "false"
                    and (number(row.get("out_count")) or 0) > 0]
        in_rows = [row for row in plans[run] if str(row.get("freeze")).lower() == "false"
                   and (number(row.get("in_count")) or 0) > 0]
        out_steps = {identity for row in out_rows if (identity := key(row, ("wave", "step"))) is not None}
        out_by_rank = Counter(integer(row.get("rank")) for row in out_rows)
        rank_reports = []
        for rank in rank_ids:
            states = [load_rows[(run, wave, step, rank)] for wave, step in shared]
            kv = [value for (sample_run, _wave, _step, sample_rank), (_priority, value, _assoc) in kv_rows.items()
                  if sample_run == run and sample_rank == rank]
            valid_kv = [value for value in kv if value is not None]
            thresholds = {str(threshold): dict(count=sum(value >= threshold for value in valid_kv),
                          pct=sum(value >= threshold for value in valid_kv) / len(valid_kv) * 100 if valid_kv else None)
                          for threshold in (85, 90, 95)}
            rank_reports.append(dict(rank=rank, load_steps=len(states),
                load={name: describe([state[name] for state in states]) for name in LOAD_FIELDS},
                kv=describe(valid_kv), kv_missing_steps=len(kv) - len(valid_kv), kv_thresholds=thresholds,
                out_plan_rows=out_by_rank[rank]))
        device_reports = [dict(rank=rank, worker=worker, records=len(samples),
                              **{name: describe([sample[name] for sample in samples]) for name in DEVICE_METRICS})
                          for (sample_run, rank, worker), samples in sorted(devices.items()) if sample_run == run]
        report["runs"].append(dict(run=run, steps=len(all_steps), comparable_steps=len(shared),
            excluded_steps=len(all_steps) - len(shared), active_run_steps=active_steps,
            balance={name: describe(balance[name]) for name in (
                "run_cv_pct", "run_bubble_blocks", "run_gap_blocks", "total_cv_pct", "running_reqs_cv_pct",
                "running_reqs_sum", "waiting_reqs_sum", "kv_gap_pp")},
            kv_contextual_steps=contextual_kv, kv_unmatched_records=raw_kv_unmatched[run],
            plans=dict(rows=len(plans[run]), out_rows=len(out_rows), out_steps=len(out_steps),
                       out_unmatched_rows=sum(key(row, ("wave", "step")) is None for row in out_rows),
                       in_rows=len(in_rows)), ranks=rank_reports, devices=device_reports))
    return report


def fmt(value):
    return "NA" if value is None else f"{value:.2f}"


def text_report(report):
    lines = [f"BEGIN_DP_SUMMARY v{VERSION} dir={report['directory']} log={report['input']}",
             f"expected_ranks={report['expected_ranks']} parser_issues={report['parser_issues']} kv_source={report['kv_source']}"]
    for run in report["runs"]:
        lines += [f"RUN={run['run']} steps={run['steps']} comparable={run['comparable_steps']} "
                  f"excluded={run['excluded_steps']} active_run_steps={run['active_run_steps']}",
                  "BALANCE metric                 n       mean        p95        max"]
        for name, stat in run["balance"].items():
            lines.append(f"{name:<29}{stat['n']:>6}{fmt(stat['mean']):>11}{fmt(stat['p95']):>11}{fmt(stat['max']):>11}")
        lines += ["LOAD: 所有DP共同有效step等权；B=blocks，Req=请求数；以下均值及最大WaitReq。",
                  "DP       n   TotalB     RunB    WaitB   RunReq  WaitReq MaxWaitReq OutRows"]
        for row in run["ranks"]:
            load = row["load"]
            values = [load[name]["mean"] for name in LOAD_FIELDS] + [load["waiting_count"]["max"]]
            lines.append(f"DP{row['rank']:<5}{row['load_steps']:>5}" + "".join(f"{fmt(value):>9}" for value in values)
                         + f"{row['out_plan_rows']:>8}")
        lines += ["KV: n=有效KV step，miss=数据源中该step的值为空/无效；阈值列为次数/占比%，累计计数。",
                  "DP       n miss     mean      p95      max         >=85%         >=90%         >=95%"]
        for row in run["ranks"]:
            stat = row["kv"]
            cells = [f"{row['kv_thresholds'][str(t)]['count']}/{fmt(row['kv_thresholds'][str(t)]['pct'])}" for t in (85, 90, 95)]
            lines.append(f"DP{row['rank']:<5}{stat['n']:>5}{row['kv_missing_steps']:>5}"
                         + "".join(f"{fmt(stat[name]):>9}" for name in ("mean", "p95", "max"))
                         + "".join(f"{cell:>15}" for cell in cells))
        lines.append(f"KV关联：contextual_cells={run['kv_contextual_steps']} unmatched_records={run['kv_unmatched_records']}")
        lines.append("UTIL: 原始设备采样等权，不用step补值；每个worker独立；每格=n/mean%/p95%。")
        lines.append("DP   worker                              records          cube              vector                 npu")
        for row in run["devices"]:
            cells = [f"{row[name]['n']}/{fmt(row[name]['mean'])}/{fmt(row[name]['p95'])}" for name in DEVICE_METRICS]
            lines.append(f"DP{row['rank']:<3}{row['worker']:<36}{row['records']:>7}" + "".join(f"{cell:>20}" for cell in cells))
        if not run["devices"]:
            lines.append("NA (没有原始设备采样)")
        plans = run["plans"]
        lines.append(f"PLAN rows={plans['rows']} out_rows={plans['out_rows']} out_steps={plans['out_steps']} "
                     f"out_unmatched_rows={plans['out_unmatched_rows']} in_rows={plans['in_rows']} (Out/In非空且Freeze=False，仅计划)")
    lines += ["口径：P95为线性插值；CV单位%，KV gap单位百分点；KV gap仅取各DP都有值的同run/wave/step。",
              "step/采样等权，不是时间加权；请求数为队列快照，不能相加当作独立请求总数或吞吐。"]
    lines += ["提示：" + note for note in report["notes"]]
    lines.append("END_DP_SUMMARY")
    return "\n".join(lines)


def rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {name: rounded(item) for name, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", nargs="+", type=Path, help="analyze_dp_load.py 输出目录，可同时提供两组")
    parser.add_argument("--json", action="store_true", help="输出紧凑JSON，仍只写终端")
    args = parser.parse_args(argv)
    try:
        reports = [summarize(directory) for directory in args.directories]
    except (OSError, ValueError) as error:
        parser.exit(2, f"汇总失败：{error}\n")
    if args.json:
        print(json.dumps(rounded(reports), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    else:
        print("\n\n".join(text_report(report) for report in reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
