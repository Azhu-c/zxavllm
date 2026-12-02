#!/usr/bin/env python3
"""Read available profiler summaries without running/exporting torch_npu data.

Stdlib only, read-only. It can run while the original export is still working.
Per-rank device-kernel summaries are preliminary, not matched-step bubble time.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def field(row, *names):
    return next((row[norm(name)] for name in names if norm(name) in row), None)


def number(value):
    try:
        parsed = float(str(value).replace(",", "").strip())
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def attention(name):
    name = str(name or "").lower()
    if name.startswith(("aclnn", "npu::", "enqueue", "dequeue")):
        return False
    return bool(re.search(r"attention|flash.?attn|paged.?attn", name))


def rank_of(directory):
    ranks = set()
    for path in directory.glob("profiler_info*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("rank_id")
            if value is not None:
                ranks.add(int(value))
        except (OSError, ValueError, TypeError):
            pass
    if len(ranks) == 1:
        return next(iter(ranks))
    if ranks:
        return None
    # The experiment uses Decoder TP=1. Avoid the misleading rank0 substring
    # that can occur in every worker name; the explicit dp field is the fallback.
    match = re.search(r"(?:^|_)dp(\d+)(?:_|$)", directory.name)
    return int(match[1]) if match else None


def expected_ranks(run):
    path = run / "decoder-effective-args.json"
    try:
        args = json.loads(path.read_text(encoding="utf-8"))
        for index, value in enumerate(args):
            if value == "--data-parallel-size":
                return int(args[index + 1])
            if value.startswith("--data-parallel-size="):
                return int(value.split("=", 1)[1])
    except (OSError, ValueError, TypeError, IndexError):
        pass
    return 8


def read_summary(path, aggregate):
    before = path.stat()
    count, total, names, invalid = 0.0, 0.0, Counter(), 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header yet")
        headers = [norm(h) for h in reader.fieldnames]
        if not any(h in headers for h in ("optype", "opname", "name", "type", "kernelname")):
            raise ValueError("Unrecognized operator name column: " + str(reader.fieldnames))
        if aggregate and not any(h in headers for h in ("count", "calls", "occurrences")):
            raise ValueError("Unrecognized call count column: " + str(reader.fieldnames))
        duration_names = ("Total Time(us)", "Total Duration(us)") if aggregate else ("Duration(us)",)
        if not any(norm(h) in headers for h in duration_names):
            raise ValueError("No supported microsecond duration column: " + str(reader.fieldnames))
        for raw in reader:
            row = {norm(k): v for k, v in raw.items() if k is not None}
            name = field(row, "OP Type", "Op Name", "Name", "Type", "Kernel Name")
            if not attention(name):
                continue
            calls = number(field(row, "Count", "Calls", "Occurrences")) if aggregate else 1.0
            duration = number(field(row, *duration_names))
            if calls is None or calls <= 0 or duration is None or duration < 0:
                invalid += 1
                continue
            count += calls
            total += duration
            names[str(name)] += calls
    after = path.stat()
    return {"calls": count, "total_us": total, "mean_us": total / count if count else None,
            "names": names, "invalid_rows": invalid,
            "changed_during_read": (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)}


def available_stats(directory):
    output = directory / "ASCEND_PROFILER_OUTPUT"
    preferred = output / "op_statistic.csv"
    candidates = ([preferred] if preferred.is_file() else [])
    # CANN can finish its summary CSV before the final PyTorch timeline exists.
    raw = [p for p in directory.rglob("op_statistic*.csv") if p != preferred]
    candidates.extend(sorted(raw, key=lambda p: p.stat().st_mtime_ns, reverse=True))
    kernel = output / "kernel_details.csv"
    if kernel.is_file():
        candidates.append(kernel)
    errors = []
    for path in candidates:
        try:
            result = read_summary(path, aggregate=path.name != "kernel_details.csv")
            if result["calls"]:
                return path, result, errors
            errors.append(f"{path.relative_to(directory)}: no matching device attention rows")
        except (OSError, ValueError, csv.Error, UnicodeError) as error:
            errors.append(f"{path.relative_to(directory)}: {error}")
    return None, None, errors


def log_status(session):
    path = session / "profiler-export.log"
    if not path.is_file():
        return
    # Read line-by-line; the exporter may append while this report is running.
    started, cann, finished = [], [], []
    owner = unknown = 0
    problems = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = re.sub(r"[|/\\\-]\x08", "", raw).strip()
            if "Start parsing profiling data" in line:
                started.append(line)
            if "CANN profiling data parsed" in line:
                cann.append(line)
            elif re.search(r"profiling data parsed in a total time", line, re.I):
                finished.append(line)
            owner += "Permission mismatch" in line
            unknown += "Unknown communication op type" in line
            if re.search(r"Traceback|MemoryError|No space left|PermissionError|\[ERROR\]|^Killed", line):
                problems.append(line)
    print(f"导出日志：已开始 {len(started)} 个目录；CANN 子阶段完成记录 {len(cann)} 条；整目录完成记录 {len(finished)} 条。")
    if started:
        print("最近开始：" + started[-1])
    if cann:
        print("最近 CANN 进展：" + cann[-1])
    print(f"属主警告行={owner}，未知通信类型警告行={unknown}。警告次数不是算子耗时或等待时间。")
    for line in problems[-3:]:
        print("需要检查：" + line)


def report(session, status_only=False, details=False):
    session = Path(session)
    if not session.is_dir():
        raise ValueError("结果目录不存在：" + str(session))
    print("只读现有文件：不调用 torch_npu.analyse，不启动模型，不写入结果。", flush=True)
    log_status(session)
    runs = sorted(p for p in session.iterdir() if p.is_dir() and (p / "profiler").is_dir())
    if not runs:
        print("没有找到各轮的 profiler 目录。请传入 results/p_full 这一层。")
        return
    for run in runs:
        directories = sorted(p for p in (run / "profiler").rglob("*ascend_pt") if p.is_dir())
        traces = [(p, p / "ASCEND_PROFILER_OUTPUT/trace_view.json") for p in directories]
        present = [(directory, path) for directory, path in traces if path.is_file()]
        print(f"\n{run.name}: 原始目录={len(directories)}，检测到 trace={len(present)}；预期 {expected_ranks(run)} 个 rank。", flush=True)
        print("trace 文件存在不等于已验证完整；导出仍运行时，下面只是已写出数据的初步统计。")
        if status_only:
            continue
        print("rank  attention-calls  mean(us)  summed-kernel(ms)  状态")
        ready = 0
        for directory in sorted(directories, key=lambda p: (rank_of(p) is None, rank_of(p) or 0, p.name)):
            rank = rank_of(directory)
            label = "?" if rank is None else str(rank)
            if details:
                print(f"  正在读取 R{label} 的现有设备汇总 ...", flush=True)
            path, result, errors = available_stats(directory)
            if result is None:
                print(f"R{label:>2}  尚无可用 attention 汇总；等待这个目录导出，无需重跑请求。")
                if details:
                    for error in errors[:2]:
                        print("     " + error)
                elif errors:
                    print("     文件存在但未能读取匹配统计；加 --details 显示表头或单位问题。")
                continue
            ready += 1
            state = "读取期间文件变化，仅部分数据" if result["changed_during_read"] else "已有文件统计"
            print(f"R{label:>2} {result['calls']:16.0f} {result['mean_us']:9.3f} {result['total_us']/1000:18.3f}  {state}", flush=True)
            if details:
                print("     来源：" + str(path.relative_to(run)))
                print("     算子：" + "; ".join(f"{name}({count:.0f})" for name, count in result["names"].most_common(3)))
        print(f"当前可读 attention 汇总目录：{ready}/{len(directories)}。不同导出文件没有相加，避免重复计数。")
        summary = run / "profile-summary.json"
        if summary.is_file():
            try:
                value = json.loads(summary.read_text(encoding="utf-8"))
                print("已有逐步对齐报告：groups=" + str(value.get("correlated_attention_groups")) +
                      ", status=" + str(value.get("alignment_status")))
            except (OSError, ValueError):
                print("已有逐步对齐报告尚不可读。")
        else:
            print("尚无逐步对齐报告；这些全程均值不能直接解释 attention 空泡。")
        if present:
            print("一个现有时间线文件：" + str(present[0][1]))
    print("\nmean(us) 是已有设备 attention 算子的平均耗时；summed-kernel(ms) 是耗时累加，不是端到端时间或空泡。")
    print("定位空泡需要对齐同一 decode step/层，并检查 attention 结束之后是否真的在等依赖或通信。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, nargs="?", default=Path("results/p_full"))
    parser.add_argument("--status-only", action="store_true", help="Only report export availability; skip CSV reads")
    parser.add_argument("--details", action="store_true", help="Show source paths, operator names and CSV diagnostics")
    args = parser.parse_args()
    try:
        report(args.session, args.status_only, args.details)
    except (OSError, ValueError, UnicodeError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
