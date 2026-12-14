#!/usr/bin/env python3
"""在服务器本地精简 DyntraLB 1.2 的 analysis.json，只向终端打印统计和指定事件。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace


def read_events(stream, chunk=65536):
    """Incrementally decode a JSON array. Keep at most one large event and read-ahead."""
    decoder = json.JSONDecoder()
    buf = ""

    def peek():
        nonlocal buf
        buf = buf.lstrip()
        while not buf:
            buf = stream.read(chunk)
            if not buf:
                return ""
            buf = buf.lstrip()
        return buf[0]

    if peek() != "[":
        raise ValueError("需要交换提取器的 analysis.json，顶层应为事件数组")
    buf = buf[1:]
    first = True
    while peek() != "]":
        if not first:
            if peek() != ",":
                raise ValueError("事件之间缺少逗号，或报告不完整")
            buf = buf[1:]
        if peek() != "{":
            raise ValueError("事件记录不完整或格式不符")
        while True:
            try:
                event, end = decoder.raw_decode(buf)
                break
            except json.JSONDecodeError:
                extra = stream.read(max(chunk, len(buf)))
                if not extra:
                    raise ValueError("事件 JSON 损坏或报告被截断") from None
                buf += extra
        buf = buf[end:]
        first = False
        if not {"event_id", "execution_check", "input_checks", "contexts"} <= event.keys():
            raise ValueError("请使用 extract_dyntralb_swap_context.py 1.2 的 analysis.json")
        yield event
    buf = buf[1:]
    if peek():
        raise ValueError("事件数组后存在多余内容")


def selection(spec):
    if spec == "all":
        return lambda _: True
    ranges = []
    for part in spec.split(","):
        match = re.fullmatch(r"([1-9]\d*)(?:-([1-9]\d*))?", part.strip())
        if not match:
            raise argparse.ArgumentTypeError("示例 --events 17-18,37-47 或 --events all")
        lo, hi = match.groups()
        if int(lo) > int(hi or lo):
            raise argparse.ArgumentTypeError("事件范围起点应小于等于终点")
        ranges.append(range(int(lo), int(hi or lo) + 1))
    return lambda event_id: any(event_id in r for r in ranges)


def rows_at(event, offset, n):
    rows = [r for r in event["contexts"] if r["relative_step"] == offset]
    if not n or len(rows) != n or {r["rank"] for r in rows} != set(range(n)):
        return []
    if any(r["event_id"] != event["event_id"] or r["run"] != event["run"]
           or r["wave"] != event["wave"] or r["step"] != event["step"] + offset
           or not r["observed"] or not r["valid"] or r["changed_state"] for r in rows):
        return []
    return sorted(rows, key=lambda r: r["rank"])


def snapshot(rows):
    if not rows or any(r["run_blocks"] is None or r["running_count"] is None for r in rows):
        return None
    return tuple(r["run_blocks"] for r in rows), sum(r["running_count"] for r in rows)


def measures(event, n):
    """Columns: observed T, projected T, scheduled T, observed T+1, observed T+2."""
    rows = rows_at(event, 0, n)
    before = snapshot(rows)
    plan = schedule = None
    checks = event["input_checks"]
    unique = rows and all(len(r["plans"]) == 1 and r["plans"][0]["block"] == event["block"]
                          for r in rows)
    if unique and before:
        if (checks["status"] == "CONSISTENT_INPUT" and checks.get("complete")
                and list(before[0]) == checks["run_before_by_rank"]
                and before[1] == checks["running_requests_before"]
                and len(checks["run_planned_by_rank"]) == n):
            plan = tuple(checks["run_planned_by_rank"]), checks["running_requests_planned"]
        if all(len(r["schedules"]) == 1 and r["schedules"][0]["blocks"]
               and r["schedules"][0]["requests"] for r in rows):
            schedule = (tuple(r["schedules"][0]["blocks"][0] for r in rows),
                        sum(r["schedules"][0]["requests"][0] for r in rows))
    return before, plan, schedule, snapshot(rows_at(event, 1, n)), snapshot(rows_at(event, 2, n))


def bubble(state):
    loads = state[0]
    return max(loads) - sum(loads) / len(loads)


def delta(states, col):
    if not states[0] or not states[col]:
        return None
    return bubble(states[col]) - bubble(states[0])


def compare(group, col):
    diffs = [delta(states, col) for states in group]
    valid = [x for x in diffs if x is not None]
    counts = [sum(x < 0 for x in valid), valid.count(0), sum(x > 0 for x in valid),
              len(diffs) - len(valid)]
    mean = f"{sum(valid)/len(valid):+.3f}" if valid else "NA"
    return "/".join(map(str, counts)) + "  平均Δ=" + mean


def replay_status(event, replay):
    if replay is None:
        return event.get("replay", {}).get("status", "NOT_RUN")
    # Use the existing 1.2 replay implementation only when explicitly requested.
    from extract_dyntralb_swap_context import replay_plan
    rows = event["planner_inputs"]
    if not rows or event["input_checks"]["status"] != "CONSISTENT_INPUT":
        return "UNKNOWN"
    actions = [dict(rank=r["rank"], out_blocks=r["out"], in_blocks=r["incoming"],
                    freeze=r["freeze"]) for r in rows]
    result = replay_plan(SimpleNamespace(rank_count=len(rows)), {"actions": actions}, rows, replay)
    return result["status"]


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(map(str, x)) + "]"
    return f"{x:g}" if isinstance(x, float) else str(x)


def detail(event, states, policy, vectors):
    check, rank = event["execution_check"], event["rank"]
    def series(fn):
        return "/".join(fmt(fn(s)) if s else "NA" for s in states)
    key = "/".join(fmt(event[k]) for k in ("run", "wave", "step"))
    target = series(lambda s: s[0][rank]) if rank is not None else "NA"
    restore = check["restoration"]["status"]
    lines = [f"#{event['event_id']} {key} DP{fmt(rank)} {fmt(event['out'])}>{fmt(event['incoming'])}"
             f" {check['status']} B={series(bubble)} N={series(lambda s: s[1])} DP={target}"
             f" KV={fmt(check.get('remote_kv_wait_count'))} PAUSE={len(check.get('pause_records', []))}"
             f" {restore} {policy}"]
    if vectors:
        lines.append("  各DP负载 " + series(lambda s: s[0]))
    return lines


def counts(values):
    return " ".join(f"{k}={n}" for k, n in sorted(Counter(values).items())) or "无"


def summarize(events, selected=None, vectors=False, ranks=None, replay=None):
    groups = defaultdict(list)
    statuses, restores, lines = [], [], []
    flags = defaultdict(Counter)
    unlinked = 0
    for event in events:
        check = event["execution_check"]
        status = check["status"]
        statuses.append(status)
        restore = check["restoration"]["status"]
        restores.append(restore)
        flags[status]["恢复"] += restore == "RESTORATION_CONSISTENT"
        flags[status]["PAUSE"] += bool(check.get("pause_records"))
        remote = check.get("remote_kv_wait_count")
        flags[status]["KV"] += remote is not None and remote > 0
        flags[status]["KV未知"] += remote is None
        key = tuple(event[k] for k in ("run", "wave", "step"))
        n = ranks or len(event.get("planner_inputs", [])) or sum(
            r["relative_step"] == 0 for r in event["contexts"])
        policy = replay_status(event, replay)
        if None in key:
            unlinked += 1
            states = (None,) * 5
        else:
            states = measures(event, n)
            groups[key].append((event["block"], states, policy, status, event["input_checks"]["status"]))
        if selected and selected(event["event_id"]):
            lines.extend(detail(event, states, policy, vectors))

    results, policies, inputs = [], [], []
    by_status = defaultdict(list)
    conflicts = 0
    for records in groups.values():
        block, states, policy, _, check = records[0]
        if any((b, s, p, c) != (block, states, policy, check) for b, s, p, _, c in records):
            conflicts += 1
            states, policy, check = (None,) * 5, "UNKNOWN", "UNKNOWN"
        results.append(states)
        policies.append(policy)
        inputs.append(check)
        kinds = {r[3] for r in records}
        by_status[next(iter(kinds)) if len(kinds) == 1 else "混合"].append(states)

    yield f"换出事件={len(statuses)}  独立决策步={len(groups)}  未关联事件={unlinked}  冲突步={conflicts}"
    yield "T+1 执行  " + counts(statuses)
    yield "换回检查  " + counts(restores)
    for status, f in sorted(flags.items()):
        yield (f"{status}  见PAUSE={f['PAUSE']}  该DP远端等待>0={f['KV']}"
               f"  等待数未知={f['KV未知']}  换回尺寸一致={f['恢复']}")
    yield "按 run/wave/step 去重。B=max(Running blocks)−均值，越小越均衡。各列相对 T，改善/持平/变差/缺证。"
    for col, label in enumerate(("计划", "调度", "T+1", "T+2"), 1):
        yield f"{label}  {compare(results, col)}"
    for kind, subset in sorted(by_status.items()):
        yield f"{kind} 的 {len(subset)} 步，T+1  {compare(subset, 3)}"
    better = [s for s in results if s[0] and s[3] and delta(s, 3) < 0]
    yield f"T+1 改善 {len(better)} 步，其中全局 Running 请求数减少 {sum(s[3][1] < s[0][1] for s in better)} 步。"
    paired = [s for s in results if s[0] and s[1] and s[3] and delta(s, 1) < 0]
    yield f"计划改善且有 T+1 的 {len(paired)} 步，T+1  {compare(paired, 3)}"
    yield "输入检查  " + counts(inputs) + "  规划重放  " + counts(policies)
    if "NOT_RUN" in policies:
        yield "NOT_RUN 表示未重放，无法据此核验收益门槛。"
    if selected:
        yield "#事件 run/wave/T DP Out>In 状态  B均衡差/N全局运行数/DP目标负载 各按 T/计划/调度/T+1/T+2 排列。KV 为目标DP远端等待数。"
        yield from lines or ["未匹配指定事件编号"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="结果目录或 analysis.json 路径")
    parser.add_argument("--events", type=selection, help="额外显示指定事件明细，如 17-18,37-47 或 all")
    parser.add_argument("--vectors", action="store_true", help="指定事件另列各 DP 的 Running blocks")
    parser.add_argument("--ranks", type=int, help="预期 DP 数，默认从报告推断")
    parser.add_argument("--planner", type=Path, help="可选，执行指定的可信 CPU-only planner 源码重放")
    parser.add_argument("--planner-config", type=Path, help="可选，balance_load 实际参数 JSON")
    args = parser.parse_args()
    if args.ranks is not None and args.ranks <= 0:
        parser.error("--ranks 应为正整数")
    if bool(args.planner) != bool(args.planner_config):
        parser.error("--planner 和 --planner-config 必须一起提供")
    if args.vectors and not args.events:
        parser.error("--vectors 需配合 --events")
    report = args.report / "analysis.json" if args.report.is_dir() else args.report
    replay = None
    if args.planner:
        from extract_dyntralb_swap_context import load_replay
        replay = load_replay(args.planner, args.planner_config)
    with report.open(encoding="utf-8-sig") as stream:
        for line in summarize(read_events(stream), args.events, args.vectors, args.ranks, replay):
            print(line)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, ImportError, TypeError, AttributeError, SyntaxError) as exc:
        sys.exit(f"无法汇总，检查报告格式及可选重放参数。{exc}")
