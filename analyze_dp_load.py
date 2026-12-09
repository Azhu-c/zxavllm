#!/usr/bin/env python3
"""提取并分析每步 DP 负载与路由日志（Python 3.9+，仅标准库）。

Standard library only. Reads the input log without changing it.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TAG = re.compile(r"\[kv_blocks_(step|route)\]")
ATTR = re.compile(r"\b(seq|wave|step)\s*=\s*(\d+)\b")
PID = re.compile(r"\bpid\s*=\s*(\d+)")
TIME = re.compile(r"\b\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?")
STATE = re.compile(
    r"(?P<meta>.*?)\bDP(?P<rank>\d+)\s*\|\s*Run\((?P<nr>\d+)\)\s*:\s*"
    r"(?P<running>\[[^\]]*\])\s*\|\s*Wait\((?P<nw>\d+)\)\s*:\s*"
    r"(?P<waiting>\[[^\]]*\])\s*\|\s*total\s*=\s*(?P<total>\d+)"
    r"\s+block_size\s*=\s*(?P<block_size>\d+)"
)
HEADER = re.compile(
    r"(?P<meta>.*?)\btotals\s*=\s*(?P<totals>\[[^\]]*\]|unavailable)\s+"
    r"selected\s*=\s*DP(?P<selected>\d+)\s+pinned\s*=\s*(?P<pinned>True|False|true|false|0|1)"
)
POLICY = re.compile(r"\bpolicy\s*=\s*([A-Za-z0-9_-]+)")
ENGINE = re.compile(r"\bEngineCore_DP(\d+)")
MOD_HEADER = re.compile(r"\[dyntra_lb\]\s*modifications\b", re.I)
MOD_ACTION = re.compile(
    r"\bDP(?P<rank>\d+)\s*\|\s*Out\s*[:=]\s*(?P<out>\[[^\]]*\])\s*\|\s*"
    r"In\s*[:=]\s*(?P<in>\[[^\]]*\])\s*\|\s*Freeze\s*[:=]\s*(?P<freeze>True|False)\b", re.I)
PCT_TAG = re.compile(r"\[(step_kv_memory|step_device_util)\]")
PCT_VALUE = re.compile(r"\b(kv_pct|cube_pct|vector_pct|npu_util_pct)\s*[:=]\s*([^\s,|;]+)", re.I)
KEY_VALUE = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*([^\s,|;]+)")
PERCENT_FIELDS = ("kv_pct", "cube_pct", "vector_pct", "npu_util_pct")
DEVICE_PERCENT_FIELDS = ("cube_pct", "vector_pct", "npu_util_pct")
RECORD_START = re.compile(r"\([^\r\n()]*\bpid\s*=\s*\d+\)\s+(?:INFO|DEBUG|WARNING|WARN|ERROR|CRITICAL)\b")
VERSION = "analyze_dp_load 2.0 (worker-util timeline + npu_util_pct)"


@lru_cache(maxsize=16384)
def log_seconds(timestamp):
    """Compare printed log timestamps directly; no host-timezone/epoch conversion."""
    if not timestamp:
        return None
    try:
        pattern = "%Y-%m-%d %H:%M:%S.%f" if "." in timestamp else "%Y-%m-%d %H:%M:%S"
        value = datetime.strptime("2000-" + timestamp, pattern)
        return (value - datetime(2000, 1, 1)).total_seconds()
    except ValueError:
        return None

# Keep the user's requested absolute-deviation sum as the final column.
IMBALANCE_FIELDS = [
    "load_avg", "imbalance_l1_normalized", "imbalance_cv",
    "imbalance_max_avg_excess", "imbalance_l1",
]

# Each rank occupies one adjacent group of columns, with steps down the rows.
RANK_LOAD_FIELDS = (
    "total", "running_count", "running_blocks", "waiting_count", "waiting_blocks", "request_count",
)
RANK_ACTION_FIELDS = ("lb_out", "lb_in", "lb_freeze", "lb_action_count", "lb_association")
RANK_PERCENT_FIELDS = (*PERCENT_FIELDS, "pct_association", "pct_source_lines", "util_workers",
                       "util_sample_time", "util_sample_age_s", "util_worker_call")
RANK_STEP_FIELDS = (*RANK_LOAD_FIELDS, *RANK_PERCENT_FIELDS, *RANK_ACTION_FIELDS)


def percentage_values(samples):
    result = dict.fromkeys(RANK_PERCENT_FIELDS, "")
    selected = []
    kv_samples = [sample for sample in samples if sample["kv_pct_raw"] != ""]
    if kv_samples:
        chosen = max(kv_samples, key=lambda s: (s["phase"] == "before_step", s["record_index"]))
        result["kv_pct"] = chosen["kv_pct"]
        selected.append(chosen)
    workers = defaultdict(list)
    for sample in samples:
        if any(sample[metric + "_raw"] != "" for metric in DEVICE_PERCENT_FIELDS):
            workers[sample["worker_id"]].append(sample)
    selected_workers = {}
    for metric in DEVICE_PERCENT_FIELDS:
        values = {}
        for worker_id, records in sorted(workers.items()):
            candidates = [record for record in records if record[metric + "_raw"] != ""]
            if candidates:
                chosen = max(candidates, key=lambda s: (s["phase"] == "before_execute", s["record_index"]))
                values[worker_id] = chosen[metric] if chosen[metric] != "" else None
                selected.append(chosen)
                selected_workers[worker_id] = chosen
            else:
                values[worker_id] = None
        if len(values) == 1:
            value = next(iter(values.values()))
            result[metric] = value if value is not None else ""
        elif values:
            result[metric] = json.dumps(values, ensure_ascii=False, sort_keys=True)
    if selected:
        result["pct_association"] = ";".join(sorted({s["association"] for s in selected}))
        result["pct_source_lines"] = json.dumps(sorted({s["source_line"] for s in selected}))
    if workers:
        result["util_workers"] = json.dumps(sorted(workers))
    for field, source in (("util_sample_time", "timestamp"), ("util_sample_age_s", "target_age_s"),
                          ("util_worker_call", "worker_call")):
        values = {worker: sample.get(source, "") for worker, sample in sorted(selected_workers.items())}
        if len(values) == 1:
            result[field] = next(iter(values.values()))
        elif values:
            result[field] = json.dumps(values, ensure_ascii=False)
    return result


def rank_step_values(state, rank, actions=(), samples=()):
    result = {}
    for attribute in RANK_LOAD_FIELDS:
        value = getattr(state, attribute) if state is not None else ""
        if state is not None and attribute.endswith("_blocks"):
            value = json.dumps(value)
        result[f"DP{rank}_{attribute}"] = value
    result.update({f"DP{rank}_{key}": value for key, value in percentage_values(samples).items()})
    values = dict.fromkeys(RANK_ACTION_FIELDS, "")
    if actions:
        # Multiple plans in one step remain ordered, rather than overwriting one another.
        values.update(lb_out=json.dumps(actions[0]["out_blocks"] if len(actions) == 1 else [a["out_blocks"] for a in actions]),
                      lb_in=json.dumps(actions[0]["in_blocks"] if len(actions) == 1 else [a["in_blocks"] for a in actions]),
                      lb_freeze=actions[0]["freeze"] if len(actions) == 1 else json.dumps([a["freeze"] for a in actions]),
                      lb_action_count=len(actions),
                      lb_association=";".join(dict.fromkeys(a["association"] for a in actions)))
    result.update({f"DP{rank}_{key}": value for key, value in values.items()})
    return result


def load_imbalance(values):
    """Rank-population load dispersion; no metrics for incomplete data.

    L1 = sum(abs(Li - mean)); normalized L1 = L1 / sum(Li).
    CV uses population standard deviation (divide variance by N, not N-1).
    All-zero loads are treated as balanced: the three relative metrics are
    assigned 0 by convention, since their mathematical denominators are 0.
    """
    if not values or any(type(value) is not int or value < 0 for value in values):
        return dict.fromkeys(IMBALANCE_FIELDS, "")
    count, total = len(values), sum(values)
    if total == 0:
        return dict.fromkeys(IMBALANCE_FIELDS, 0.0)
    # Integer-centered differences avoid cancellation when the absolute
    # loads are large but their differences are small.
    centered = [count * value - total for value in values]
    absolute_sum = sum(abs(value) for value in centered)
    return dict(
        load_avg=round(total / count, 8),
        imbalance_l1_normalized=round(absolute_sum / (count * total), 8),
        imbalance_cv=round(math.sqrt(sum(value * value for value in centered) / count) / total, 8),
        imbalance_max_avg_excess=round((count * max(values) - total) / total, 8),
        imbalance_l1=round(absolute_sum / count, 8),
    )


def integers(text):
    values = json.loads(text)
    if not isinstance(values, list) or any(type(value) is not int or value < 0 for value in values):
        raise ValueError("expected a list of non-negative integers")
    return values


@dataclass
class Observation:
    run: int
    wave: int | None
    step: int | None
    rank: int
    total: int
    running_count: int
    waiting_count: int
    running_total: int
    waiting_total: int
    block_size: int
    signature: str
    valid: bool
    source_line: int
    timestamp: str
    pid: str
    running_blocks: list[int] = field(default_factory=list)
    waiting_blocks: list[int] = field(default_factory=list)
    record_index: int = 0

    @property
    def request_count(self):
        return self.running_count + self.waiting_count


@dataclass
class Route:
    run: int
    seq: int
    selected: int
    pinned: bool
    totals: list[int]
    source_line: int
    timestamp: str
    pid: str
    context: dict[int, Observation]
    policy: str = "kv_aware"
    explicit_wave: int | None = None
    explicit_step: int | None = None
    details: dict[int, Observation] = field(default_factory=dict)
    duplicate_headers: int = 0
    wave: int | None = None
    step: int | None = None
    association: str = "unmatched_no_prior_step"
    snapshot_match: str = "not_available"


class Extractor:
    def __init__(self, ranks=None, max_context_lines=1000, strict_metric_steps=False, util_max_age_seconds=2.0):
        self.requested_ranks = ranks
        self.max_context_lines = max_context_lines
        self.active_run = 1
        self.engine_pid_runs = {}
        self.current_rank_pids = {}
        self.api_pid_runs = {}
        self.active_api_pid = None
        self.latest = defaultdict(dict)
        self.steps = {}
        self.observations = []
        self.observation_counts = Counter()
        self.conflicts = set()
        self.routes = []
        self.route_index = {}
        self.issues = []
        self.rank_count = ranks or 0
        self.lines_read = 0
        self.lb_blocks = []
        self.lb_actions = []
        self.lb_active = {}
        self.lb_last = {}
        self.lb_index = defaultdict(list)
        self.strict_metric_steps = strict_metric_steps
        self.util_samples = []
        self.util_index = defaultdict(list)
        self.util_step_context = {}
        self.util_max_age_seconds = util_max_age_seconds
        self.record_index = 0
        self.step_anchors = {}
        self.global_step_anchors = {}
        self.util_history = defaultdict(lambda: defaultdict(list))
        self.util_history_keys = {}
        self.util_step_cache = {}

    def issue(self, line, kind, message):
        self.issues.append(dict(source_line=line, kind=kind, message=message))

    def state_run(self, rank, pid):
        if not pid:
            return self.active_run
        if pid in self.engine_pid_runs:
            return self.engine_pid_runs[pid]
        if rank in self.current_rank_pids and self.current_rank_pids[rank] != pid:
            self.active_run += 1
            self.current_rank_pids.clear()
            self.active_api_pid = None
        self.current_rank_pids[rank] = pid
        self.engine_pid_runs[pid] = self.active_run
        return self.active_run

    def api_run(self, pid):
        if not pid:
            return self.active_run
        if pid in self.api_pid_runs:
            return self.api_pid_runs[pid]
        if self.active_api_pid is not None and pid != self.active_api_pid:
            self.active_run += 1
            self.current_rank_pids.clear()
        self.active_api_pid = pid
        self.api_pid_runs[pid] = self.active_run
        return self.active_run

    def parse_state(self, match, run, line, timestamp, pid, attrs):
        running = integers(match["running"])
        waiting = integers(match["waiting"])
        rank, total = int(match["rank"]), int(match["total"])
        nr, nw, block_size = int(match["nr"]), int(match["nw"]), int(match["block_size"])
        valid = nr == len(running) and nw == len(waiting) and total == sum(running) + sum(waiting) and block_size > 0
        if not valid:
            self.issue(line, "invalid_state", "Run/Wait counts, array sum, total or block_size disagree; printed total retained")
        self.rank_count = max(self.rank_count, rank + 1)
        signature = hashlib.sha256(json.dumps([running, waiting, block_size], separators=(",", ":")).encode()).hexdigest()
        return Observation(run, attrs.get("wave"), attrs.get("step"), rank, total, nr, nw,
                           sum(running), sum(waiting), block_size, signature, valid, line, timestamp, pid,
                           running, waiting, self.record_index)

    def route_key(self, run, pid, seq):
        key = (run, pid, seq)
        if key in self.route_index or pid:
            return key
        candidates = [key for key in self.route_index if key[0] == run and key[2] == seq]
        return candidates[0] if len(candidates) == 1 else key

    def feed(self, raw, line):
        self.lines_read = line
        text = ANSI.sub("", raw)
        starts = list(RECORD_START.finditer(text))
        if len(starts) > 1:
            for index, start in enumerate(starts):
                end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
                self._feed_record(text[start.start():end], line)
        else:
            self._feed_record(text, line)

    def _feed_record(self, text, line):
        self.record_index += 1
        text = text.rstrip().rstrip("\\").rstrip()
        self.feed_dyntralb(text, line)
        tags = list(TAG.finditer(text))
        for index, tag in enumerate(tags):
            prefix = text[tags[index - 1].end() if index else 0:tag.start()]
            pids, timestamps = PID.findall(prefix), TIME.findall(prefix)
            pid, timestamp = (pids[-1] if pids else ""), (timestamps[-1] if timestamps else "")
            end = tags[index + 1].start() if index + 1 < len(tags) else len(text)
            body = text[tag.end():end].strip()
            try:
                if tag[1] == "route" and (head := HEADER.search(body)):
                    attrs = {name: int(value) for name, value in ATTR.findall(head["meta"])}
                    if "seq" not in attrs:
                        raise ValueError("route header has no seq")
                    unavailable = head["totals"] == "unavailable"
                    totals = [] if unavailable else integers(head["totals"])
                    if not totals and not unavailable:
                        raise ValueError("empty route totals")
                    policy_match = POLICY.search(body)
                    policy = policy_match[1] if policy_match else "kv_aware"
                    run = self.api_run(pid)
                    selected = int(head["selected"])
                    pinned = head["pinned"].lower() in ("true", "1")
                    key = (run, pid, attrs["seq"])
                    old = self.route_index.get(key)
                    if old and (old.selected, old.pinned, old.totals, old.policy) == (selected, pinned, totals, policy):
                        old.duplicate_headers += 1
                        continue
                    if old:
                        self.issue(line, "repeated_seq", "Same API PID/run/seq has different route headers; both retained")
                    route = Route(run, attrs["seq"], selected, pinned, totals, line, timestamp, pid,
                                  dict(self.latest[run]), policy=policy,
                                  explicit_wave=attrs.get("wave"), explicit_step=attrs.get("step"))
                    self.routes.append(route)
                    self.route_index[key] = route
                    self.rank_count = max(self.rank_count, len(totals), selected + 1)
                    if unavailable:
                        self.issue(line, "snapshot_unavailable", "Native diagnostic snapshot unavailable; target retained, load metrics left blank")
                    elif selected >= len(totals):
                        self.issue(line, "invalid_selected_rank", "Selected rank is outside the totals array")
                    elif policy == "kv_aware" and not pinned and totals[selected] != min(totals):
                        self.issue(line, "selection_not_minimum", "Unpinned selected rank does not have the minimum printed total")
                    continue
                state = STATE.search(body)
                if not state:
                    raise ValueError("unrecognized or incomplete KV log record")
                attrs = {name: int(value) for name, value in ATTR.findall(state["meta"])}
                if tag[1] == "step":
                    if "wave" not in attrs or "step" not in attrs:
                        raise ValueError("step record has no wave/step")
                    run = self.state_run(int(state["rank"]), pid)
                    observation = self.parse_state(state, run, line, timestamp, pid, attrs)
                    key = (run, observation.wave, observation.step, observation.rank)
                    old = self.steps.get(key)
                    if old and (old.signature, old.total) != (observation.signature, observation.total):
                        self.conflicts.add(key)
                        self.issue(line, "step_state_changed", "Same rank/wave/step has multiple states; wide table uses last observation")
                    self.steps[key] = observation
                    self.observation_counts[key] += 1
                    self.observations.append(observation)
                    # Do not move context backwards if an older record arrives later.
                    latest = self.latest[run].get(observation.rank)
                    if latest is None or (observation.wave, observation.step) >= (latest.wave, latest.step):
                        self.latest[run][observation.rank] = observation
                else:
                    if "seq" not in attrs:
                        raise ValueError("route detail has no seq")
                    run = self.api_run(pid)
                    route = self.route_index.get(self.route_key(run, pid, attrs["seq"]))
                    if route is None:
                        self.issue(line, "orphan_route_detail", "No matching preceding route header")
                        continue
                    observation = self.parse_state(state, run, line, timestamp, pid, attrs)
                    route.details[observation.rank] = observation
                    if observation.rank < len(route.totals) and observation.total != route.totals[observation.rank]:
                        self.issue(line, "route_total_disagrees", "Route detail total differs from route header")
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.issue(line, "parse_error", str(error))
        self.feed_percentages(text, line)

    def feed_percentages(self, text, line):
        if not PCT_VALUE.search(text):
            return
        tags = list(PCT_TAG.finditer(text))
        segments = []
        for index, tag in enumerate(tags):
            prefix = text[tags[index - 1].end() if index else 0:tag.start()]
            end = tags[index + 1].start() if index + 1 < len(tags) else len(text)
            segments.append((tag[1], prefix, text[tag.end():end]))
        if not segments:
            segments = [("inline", text, text)]
        for kind, prefix, body in segments:
            raw_values = {key.lower(): value for key, value in PCT_VALUE.findall(body)}
            if not raw_values:
                continue
            attrs = dict(KEY_VALUE.findall(body))
            pids, times = PID.findall(prefix), TIME.findall(prefix)
            pid, timestamp = (pids[-1] if pids else ""), (times[-1] if times else "")
            dp, engine = re.search(r"\bDP(\d+)\b", body), ENGINE.search(prefix)
            rank = int(dp[1]) if dp else int(engine[1]) if engine else ""
            # A worker PID is not an EngineCore PID and must never trigger an engine restart.
            if engine and rank == int(engine[1]):
                run = self.state_run(rank, pid)
            else:
                engine_pid = self.current_rank_pids.get(rank)
                run = self.engine_pid_runs.get(engine_pid, self.active_run)
            if rank != "":
                self.rank_count = max(self.rank_count, rank + 1)
            else:
                self.issue(line, "percentage_missing_rank", "Percentage sample retained without a DP rank")
            parsed = {}
            for metric in PERCENT_FIELDS:
                raw = raw_values.get(metric, "")
                parsed[metric + "_raw"] = raw
                parsed[metric] = ""
                if raw.lower().rstrip("%") in ("", "unavailable", "unsupported", "none", "null", "n/a", "na", "-"):
                    continue
                try:
                    value = float(raw.rstrip("%"))
                    if not math.isfinite(value) or not 0 <= value <= 100:
                        raise ValueError("expected a finite percentage in [0, 100]")
                    parsed[metric] = value
                except ValueError as error:
                    self.issue(line, "invalid_percentage", f"{metric}={raw}: {error}; raw value retained")
            wave = int(attrs["wave"]) if attrs.get("wave", "").isdigit() else None
            step = int(attrs["step"]) if attrs.get("step", "").isdigit() else None
            candidates = []
            state = self.latest[run].get(rank)
            if state is not None:
                candidates.append((state.source_line, state.wave, state.step))
            context = self.util_step_context.get((run, rank))
            if context is not None:
                candidates.append(context)
            candidate = max(candidates) if candidates else None
            context_line, context_wave, context_step = candidate if candidate is not None else (None, None, None)
            if rank == "":
                wave, step, association = None, None, "unmatched_missing_rank"
            elif wave is not None and step is not None:
                association = "explicit_wave_step"
                self.util_step_context[(run, rank)] = (line, wave, step)
            elif self.strict_metric_steps:
                wave, step, association = None, None, "unmatched_explicit_step_required"
            elif candidate is None:
                wave, step, association = None, None, "unmatched_no_prior_dp_step"
            elif self.max_context_lines and line - context_line > self.max_context_lines:
                wave, step, association = None, None, "unmatched_context_too_old"
            elif (wave is not None and wave != context_wave) or (step is not None and step != context_step):
                wave, step, association = None, None, "unmatched_conflicting_partial_step"
            else:
                wave, step, association = context_wave, context_step, "context_prior_dp_step"
            worker_rank, device = attrs.get("rank", ""), attrs.get("device", "")
            worker_id = f"rank={worker_rank}/device={device}" if worker_rank or device else f"pid={pid or 'unknown'}"
            sample = dict(run=run, wave=wave, step=step, rank=rank, kind=kind, worker_rank=worker_rank,
                          device=device, worker_id=worker_id, worker_call=attrs.get("worker_call", ""),
                          phase=attrs.get("phase", ""), **parsed, util_source=attrs.get("util_source", ""),
                          util_status=attrs.get("util_status", ""), association=association,
                          context_wave=context_wave, context_step=context_step, context_line=context_line,
                          source_line=line, record_index=self.record_index, timestamp=timestamp,
                          ts_unix_ms=attrs.get("ts_unix_ms", ""), pid=pid,
                          scheduled_tokens=attrs.get("scheduled_tokens", ""), scheduled_reqs=attrs.get("scheduled_reqs", ""))
            self.util_samples.append(sample)
            if wave is not None and step is not None and rank != "":
                self.util_index[(run, wave, step, rank)].append(sample)

    def feed_dyntralb(self, text, line):
        header, action = MOD_HEADER.search(text), MOD_ACTION.search(text)
        engine, pid_match, timestamp = ENGINE.search(text), PID.search(text), TIME.search(text)
        pid = pid_match[1] if pid_match else ""
        owner = int(engine[1]) if engine else None
        relevant = header or action or re.search(r"\bDP\d+\s*\|\s*Out\s*[:=]", text)
        if not relevant:
            # Other ranks' interleaved logging must not close rank 0's block.
            if re.search(r"\]\s*=+\s*$|\[dyntra_lb\]\s*requests_by_rank|_has_global_unfinished_reqs|\[kv_blocks_step\]", text):
                self.lb_active.pop((pid, owner), None)
            return
        run = self.state_run(owner, pid) if owner is not None else self.active_run
        stream = (pid, owner)
        if header or stream not in self.lb_active:
            attrs = {key: int(value) for key, value in ATTR.findall(text)}
            block = dict(block=len(self.lb_blocks) + 1, run=run, pid=pid, owner=owner,
                         source_line=line, last_line=line, next_header_line=None,
                         timestamp=timestamp[0] if timestamp else "",
                         explicit_wave=attrs.get("wave"), explicit_step=attrs.get("step"),
                         context=dict(self.latest[run]), actions=[])
            previous = self.lb_last.get(stream)
            if previous is not None:
                previous["next_header_line"] = line
            self.lb_blocks.append(block)
            self.lb_active[stream] = self.lb_last[stream] = block
            if not header:
                self.issue(line, "dyntralb_missing_header", "Operation retained without a preceding modifications header")
        block = self.lb_active[stream]
        if header and not action:
            return
        if not action:
            self.issue(line, "dyntralb_parse_error", "Incomplete Out/In/Freeze operation; no defaults substituted")
            return
        try:
            out_blocks, in_blocks = integers(action["out"]), integers(action["in"])
        except (ValueError, TypeError) as error:
            self.issue(line, "dyntralb_parse_error", str(error))
            return
        rank = int(action["rank"])
        self.rank_count = max(self.rank_count, rank + 1)
        attrs = {key: int(value) for key, value in ATTR.findall(text)}
        record = dict(run=run, wave=attrs.get("wave"), step=attrs.get("step"),
                      block=block["block"], rank=rank, freeze=action["freeze"].lower() == "true",
                      out_count=len(out_blocks), out_blocks=out_blocks, out_total=sum(out_blocks),
                      in_count=len(in_blocks), in_blocks=in_blocks, in_total=sum(in_blocks),
                      association="explicit_row" if "wave" in attrs and "step" in attrs else "",
                      header_line=block["source_line"], source_line=line,
                      timestamp=timestamp[0] if timestamp else "", pid=pid)
        block["last_line"] = line
        block["actions"].append(record)
        self.lb_actions.append(record)

    def finish_dyntralb(self):
        owner_states = defaultdict(list)
        for state in self.observations:
            owner_states[(state.run, state.pid, state.rank)].append(state)
        owner_lines = {key: [state.source_line for state in states] for key, states in owner_states.items()}
        self.lb_index = defaultdict(list)
        for block in self.lb_blocks:
            wave, step = block["explicit_wave"], block["explicit_step"]
            association = "explicit_header" if wave is not None and step is not None else ""
            if not association:
                # The first following owner-rank step in this planning interval is
                # a stronger reference than a stale preceding owner snapshot.
                stream = (block["run"], block["pid"], block["owner"])
                states, lines = owner_states[stream], owner_lines.get(stream, [])
                index = bisect_right(lines, block["last_line"])
                following = states[index] if index < len(states) else None
                in_interval = following is not None and (
                    block["next_header_line"] is None or following.source_line < block["next_header_line"])
                fresh = in_interval and (not self.max_context_lines or
                                         following.source_line - block["source_line"] <= self.max_context_lines)
                if fresh:
                    wave, step = following.wave, following.step
                    association = "context_following_owner_step"
                else:
                    contexts = [state for state in block["context"].values()
                                if not self.max_context_lines or block["source_line"] - state.source_line <= self.max_context_lines]
                    votes = Counter((state.wave, state.step) for state in contexts)
                    if len(votes) == 1:
                        wave, step = next(iter(votes))
                        association = "context_uniform_prior_steps"
                    elif votes:
                        candidate, count = votes.most_common(1)[0]
                        if candidate == max(votes) and count >= max(2, self.rank_count // 2 + 1):
                            wave, step = candidate
                            association = "context_latest_step_majority"
                    if not association:
                        wave, step = None, None
                        association = "unmatched_ambiguous_context" if votes else "unmatched_no_fresh_step"
            block.update(wave=wave, step=step, association=association)
            seen = Counter(record["rank"] for record in block["actions"])
            if not block["actions"]:
                self.issue(block["source_line"], "dyntralb_empty_block", "No complete operations in modifications block")
            for rank, count in seen.items():
                if count > 1:
                    self.issue(block["source_line"], "dyntralb_repeated_rank", f"DP{rank} has multiple operations in one block; all retained")
            missing = [rank for rank in range(self.rank_count) if rank not in seen]
            if missing and block["actions"]:
                self.issue(block["source_line"], "dyntralb_incomplete_block", "Missing operation ranks: " + ", ".join(map(str, missing)))
            for record in block["actions"]:
                if record["association"] != "explicit_row":
                    record.update(wave=wave, step=step, association=association)
                if record["wave"] is not None and record["step"] is not None:
                    self.lb_index[(record["run"], record["wave"], record["step"], record["rank"])].append(record)

    def prepare_utilization(self):
        self.step_anchors = {key: (state.timestamp, state.record_index) for key, state in self.steps.items()}
        self.global_step_anchors = {}
        self.util_history = defaultdict(lambda: defaultdict(list))
        self.util_history_keys = {}
        self.util_step_cache = {}
        for sample in self.util_samples:
            if sample["wave"] is not None and sample["step"] is not None and sample["rank"] != "":
                key = (sample["run"], sample["wave"], sample["step"], sample["rank"])
                if key not in self.step_anchors or not self.step_anchors[key][0]:
                    self.step_anchors[key] = (sample["timestamp"], sample["record_index"])
            seconds = log_seconds(sample["timestamp"])
            if (seconds is not None and sample["rank"] != "" and sample["kind"] == "step_device_util"
                    and sample["association"] != "explicit_wave_step"):
                self.util_history[(sample["run"], sample["rank"])][sample["worker_id"]].append(
                    (seconds, sample["record_index"], sample))
        for (run, rank), workers in self.util_history.items():
            for worker, history in workers.items():
                history.sort(key=lambda item: item[:2])
                self.util_history_keys[(run, rank, worker)] = [item[:2] for item in history]
        for key, anchor in sorted(self.step_anchors.items(), key=lambda item: item[1][1]):
            if log_seconds(anchor[0]) is not None:
                self.global_step_anchors.setdefault(key[:3], anchor)

    def samples_for_step(self, run, wave, step, rank):
        key = (run, wave, step, rank)
        if key in self.util_step_cache:
            return self.util_step_cache[key]
        timestamp, position = self.step_anchors.get(key, self.global_step_anchors.get(key[:3], ("", 0)))
        target = log_seconds(timestamp)
        records = []
        for sample in self.util_index.get(key, ()):
            sample_time = log_seconds(sample["timestamp"])
            age = target - sample_time if target is not None and sample_time is not None else None
            is_device = any(sample[metric + "_raw"] != "" for metric in DEVICE_PERCENT_FIELDS)
            if (is_device and age is not None and self.util_max_age_seconds > 0
                    and abs(age) > self.util_max_age_seconds and sample["association"].startswith("context_")):
                continue
            records.append(dict(sample, target_age_s=round(age, 6) if age is not None else ""))
        present = {record["worker_id"] for record in records
                   if any(record[metric + "_raw"] != "" for metric in DEVICE_PERCENT_FIELDS)}
        if target is not None and not self.strict_metric_steps and self.util_max_age_seconds > 0:
            # Sampling is normally once per second. Reuse a nearby device sample
            # only within this run and DP, retaining its time, call and signed age.
            for worker, history in self.util_history.get((run, rank), {}).items():
                if worker in present:
                    continue
                keys = self.util_history_keys[(run, rank, worker)]
                index = bisect_left(keys, (target, position))
                candidates = history[max(0, index - 1):min(len(history), index + 1)]
                if not candidates:
                    continue
                seconds, sample_position, sample = min(candidates, key=lambda item: (
                    abs(target - item[0]), item[1] > position, abs(position - item[1])))
                if abs(target - seconds) <= self.util_max_age_seconds:
                    records.append(dict(sample, association="time_nearest_sample", target_age_s=round(target - seconds, 6)))
        self.util_step_cache[key] = records
        return records

    def finish(self):
        self.prepare_utilization()
        self.finish_dyntralb()
        if self.requested_ranks and self.rank_count > self.requested_ranks:
            self.issue(0, "rank_count_exceeded", "Observed more ranks than --ranks; all observed ranks retained")
        for route in self.routes:
            context = route.context.get(route.selected)
            detail = route.details.get(route.selected)
            if context and detail:
                route.snapshot_match = "equal" if context.valid and detail.valid and context.signature == detail.signature else "different"
            if route.explicit_wave is not None and route.explicit_step is not None:
                route.wave, route.step = route.explicit_wave, route.explicit_step
                route.association = "explicit_header"
            elif context is None:
                route.association = "unmatched_no_prior_step"
            elif self.max_context_lines and route.source_line - context.source_line > self.max_context_lines:
                route.association = "unmatched_context_too_old"
            elif route.snapshot_match == "different":
                route.association = "unmatched_snapshot_differs"
            else:
                route.wave, route.step = context.wave, context.step
                contexts = [route.context.get(rank) for rank in range(len(route.totals))]
                same_step = bool(route.totals) and all(item and (item.wave, item.step) == (context.wave, context.step) for item in contexts)
                route.association = "context_all_ranks_same_step" if same_step else "context_selected_rank"
        return self


def write_csv(path, fields, rows):
    # UTF-8 BOM makes Chinese Windows/Excel viewers recognize the encoding.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dyntralb_action_text(extractor, changes_only=False):
    lines = ["DyntraLB 每步调度计划（Out / In / Freeze）",
             "Out=计划从运行队列暂停/换出；In=计划允许从等待队列换入；数组元素是请求 blocks，非 request_id。",
             "Freeze=True 表示冻结换入，不表示现有 Running 全部停止；这些日志不保证计划已全部执行。",
             "上下文关联的 wave/step 见 association；未关联记录仍按日志顺序保留。", ""]
    if changes_only:
        lines.append("仅展示 Out 或 In 数组非空的计划；全部冻结状态见 dyntralb_actions.txt。")
    printed = 0
    for block in extractor.lb_blocks:
        records = [record for record in block["actions"]
                   if not changes_only or record["out_count"] or record["in_count"]]
        if not records:
            continue
        for record in records:
            step = record["step"] if record["step"] is not None else "NA"
            wave = record["wave"] if record["wave"] is not None else "NA"
            lines.append(
                f"run={record['run']} wave={wave} step={step} block={record['block']} DP{record['rank']} | "
                f"Out({record['out_count']}): {record['out_blocks']} (blocks={record['out_total']}) | "
                f"In({record['in_count']}): {record['in_blocks']} (blocks={record['in_total']}) | "
                f"Freeze={record['freeze']} | association={record['association']} | line={record['source_line']}")
            printed += 1
    if not printed:
        lines.append("日志中没有符合条件的完整操作记录。")
    return "\n".join(lines) + "\n"


def export_dyntralb(extractor, directory):
    fields = ["run", "wave", "step", "block", "rank", "freeze", "out_count", "out_blocks", "out_total",
              "in_count", "in_blocks", "in_total", "association", "header_line", "source_line", "timestamp", "pid"]
    rows = ({key: json.dumps(record[key]) if key in ("out_blocks", "in_blocks") else record[key] for key in fields}
            for record in extractor.lb_actions)
    write_csv(directory / "dyntralb_actions.csv", fields, rows)
    for name, changes_only in (("dyntralb_actions.txt", False), ("dyntralb_changes.txt", True)):
        (directory / name).write_text(dyntralb_action_text(extractor, changes_only), encoding="utf-8")


def utilization_timeline(extractor):
    buckets = defaultdict(lambda: defaultdict(list))
    for sample in extractor.util_samples:
        if sample["rank"] == "":
            continue
        label = sample["timestamp"].split(".", 1)[0] if sample["timestamp"] else f"record#{sample['record_index']}"
        buckets[(sample["run"], label)][sample["rank"]].append(sample)
    rows = []
    for (run, timestamp), ranks in sorted(buckets.items()):
        row = dict(run=run, timestamp=timestamp)
        for rank in range(extractor.rank_count):
            row.update({f"DP{rank}_{key}": value for key, value in percentage_values(ranks.get(rank, ())).items()})
        rows.append(row)
    return rows


def utilization_text(extractor):
    lines = ["KV / Cube / Vector / NPU 百分比提取（数值范围 0～100，例如 6.92 表示 6.92%）",
             "缺失或 unavailable 留空；同一 DP 的多个 worker 分别保留，不做百分比相加或平均。",
             "worker_call 未用作 step；time_nearest_sample 表示同 run/DP 内邻近时间采样，保留原时间和时间差。",
             "Cube/Vector/NPU 是设备近期统计窗口的利用率，不是该 step 单独的计算利用率。", "",
             "所有 run 的原始采样（无需 EngineCore step，完整横向表见 utilization_timeline.csv）："]
    for sample in extractor.util_samples:
        values = " ".join(f"{key}={sample[key + '_raw'] or '-'}" for key in PERCENT_FIELDS)
        lines.append(f"run={sample['run']} time={sample['timestamp'] or '-'} DP{sample['rank']} "
                     f"worker_call={sample['worker_call']} | {values} | line={sample['source_line']}")
    lines.extend(["", "逐 step 关联或邻近采样："])
    for run, wave, step, rank in sorted(set(extractor.step_anchors) | set(extractor.util_index)):
        samples = extractor.samples_for_step(run, wave, step, rank)
        if not samples:
            continue
        values = percentage_values(samples)
        text_values = " ".join(f"{key}={values[key] if values[key] != '' else '-'}" for key in PERCENT_FIELDS)
        lines.append(f"run={run} wave={wave} step={step} DP{rank} | {text_values} | "
                     f"association={values['pct_association']} | age_s={values['util_sample_age_s']} | lines={values['pct_source_lines']}")
    if not extractor.util_samples:
        lines.append("原日志没有 kv_pct / cube_pct / vector_pct / npu_util_pct 字段，相关列留空。")
    return "\n".join(lines) + "\n"


def export_utilization(extractor, directory):
    fields = ["run", "wave", "step", "rank", "kind", "worker_rank", "device", "worker_id", "worker_call", "phase",
              *PERCENT_FIELDS, *[key + "_raw" for key in PERCENT_FIELDS], "util_source", "util_status", "association",
              "context_wave", "context_step", "context_line", "source_line", "record_index", "timestamp", "ts_unix_ms", "pid",
              "scheduled_tokens", "scheduled_reqs"]
    write_csv(directory / "utilization_samples.csv", fields, extractor.util_samples)
    timeline = utilization_timeline(extractor)
    timeline_fields = ["run", "timestamp", *[f"DP{rank}_{key}" for rank in range(extractor.rank_count) for key in RANK_PERCENT_FIELDS]]
    write_csv(directory / "utilization_timeline.csv", timeline_fields, timeline)
    (directory / "utilization.txt").write_text(utilization_text(extractor), encoding="utf-8")
    return timeline


def export(extractor, directory, input_path):
    ranks = list(range(extractor.rank_count))
    grouped_routes = defaultdict(list)
    for route in extractor.routes:
        if route.wave is not None and route.step is not None:
            grouped_routes[(route.run, route.wave, route.step)].append(route)
    step_keys = sorted({key[:3] for key in extractor.steps} | set(grouped_routes) |
                       {key[:3] for key in extractor.lb_index} | {key[:3] for key in extractor.util_index})
    step_rows = []
    for run, wave, step in step_keys:
        states = {rank: extractor.steps.get((run, wave, step, rank)) for rank in ranks}
        routes = grouped_routes[(run, wave, step)]
        present = [rank for rank, state in states.items() if state is not None]
        missing = [rank for rank in ranks if rank not in present]
        row = dict(run=run, wave=wave, step=step,
                   dispatch_count=len(routes), dispatches="; ".join(f"seq={route.seq}->DP{route.selected}" for route in routes),
                   complete=int(not missing), missing_ranks=";".join(f"DP{rank}" for rank in missing),
                   association_methods=";".join(sorted({route.association for route in routes})),
                   routing_policies=";".join(sorted({route.policy for route in routes})),
                   changed_rank_states=";".join(f"DP{rank}" for rank in ranks if (run, wave, step, rank) in extractor.conflicts))
        for rank in ranks:
            cell_key = (run, wave, step, rank)
            row.update(rank_step_values(states[rank], rank, extractor.lb_index.get(cell_key, ()), extractor.samples_for_step(*cell_key)))
        row.update(load_imbalance([states[rank].total for rank in ranks] if not missing else None))
        step_rows.append(row)
    matrix_fields = ["run", "wave", "step", *[f"DP{rank}_{attribute}" for rank in ranks for attribute in RANK_STEP_FIELDS]]
    step_fields = [*matrix_fields,
                   "dispatch_count", "dispatches",
                   "association_methods", "complete", "missing_ranks", "changed_rank_states", "routing_policies", *IMBALANCE_FIELDS]
    write_csv(directory / "steps.csv", step_fields, step_rows)
    write_csv(directory / "steps_matrix.csv", matrix_fields,
              ({field: row[field] for field in matrix_fields} for row in step_rows))

    route_rows = []
    for route in extractor.routes:
        context = route.context.get(route.selected)
        selected_total = route.totals[route.selected] if route.selected < len(route.totals) else ""
        row = dict(run=route.run, seq=route.seq, wave=route.wave, step=route.step,
                   policy=route.policy,
                   selected=f"DP{route.selected}", pinned=route.pinned, selected_total=selected_total,
                   minimum_total=min(route.totals) if route.totals else "",
                   selected_is_minimum=int(selected_total == min(route.totals)) if route.totals else "",
                   association=route.association, selected_snapshot_match=route.snapshot_match,
                   candidate_wave=context.wave if context else None, candidate_step=context.step if context else None,
                   context_line=context.source_line if context else None,
                   context_gap_lines=route.source_line - context.source_line if context else None,
                   source_line=route.source_line, timestamp=route.timestamp, api_pid=route.pid,
                   duplicate_headers=route.duplicate_headers)
        row.update({f"DP{rank}_total_before": route.totals[rank] if rank < len(route.totals) else "" for rank in ranks})
        row.update(load_imbalance(route.totals if len(route.totals) == len(ranks) else None))
        route_rows.append(row)
    route_fields = ["run", "seq", "wave", "step", "selected", "pinned", "policy", "selected_total", "minimum_total", "selected_is_minimum",
                    *[f"DP{rank}_total_before" for rank in ranks], "association", "selected_snapshot_match", "candidate_wave", "candidate_step",
                    "context_line", "context_gap_lines", "source_line", "timestamp", "api_pid", "duplicate_headers", *IMBALANCE_FIELDS]
    write_csv(directory / "routes.csv", route_fields, route_rows)

    long_fields = ["run", "wave", "step", "rank", "total", "request_count", "running_count", "waiting_count", "running_total", "waiting_total",
                   "block_size", "valid", "source_line", "timestamp", "pid", "running_blocks", "waiting_blocks"]
    long_rows = ({key: json.dumps(getattr(state, key)) if key.endswith("_blocks") else getattr(state, key)
                 for key in long_fields} for state in extractor.observations)
    write_csv(directory / "rank_steps.csv", long_fields, long_rows)
    export_dyntralb(extractor, directory)
    util_timeline = export_utilization(extractor, directory)
    write_csv(directory / "issues.csv", ["source_line", "kind", "message"], extractor.issues)
    methods = Counter(route.association for route in extractor.routes)
    summary = dict(input=str(input_path.resolve()), lines_read=extractor.lines_read, ranks=extractor.rank_count,
                   runs=len({key[0] for key in step_keys} | {route.run for route in extractor.routes} |
                            {a["run"] for a in extractor.lb_actions} | {s["run"] for s in extractor.util_samples}),
                   step_rows=len(step_rows), step_observations=len(extractor.observations), route_decisions=len(extractor.routes),
                   associated_routes=sum(route.wave is not None and route.step is not None for route in extractor.routes),
                   unmatched_routes=sum(route.wave is None or route.step is None for route in extractor.routes),
                   association_counts=dict(methods), incomplete_steps=sum(not row["complete"] for row in step_rows),
                   policy_counts=dict(Counter(route.policy for route in extractor.routes)),
                   changed_step_rank_cells=len(extractor.conflicts), issues=len(extractor.issues),
                   dyntralb_blocks=len(extractor.lb_blocks), dyntralb_operations=len(extractor.lb_actions),
                   dyntralb_changed_operations=sum(bool(a["out_count"] or a["in_count"]) for a in extractor.lb_actions),
                   dyntralb_unmatched_operations=sum(a["step"] is None or a["wave"] is None for a in extractor.lb_actions),
                   dyntralb_association_counts=dict(Counter(a["association"] for a in extractor.lb_actions)),
                   utilization_samples=len(extractor.util_samples),
                   utilization_unmatched_samples=sum(s["wave"] is None or s["step"] is None for s in extractor.util_samples),
                   utilization_association_counts=dict(Counter(s["association"] for s in extractor.util_samples)),
                   utilization_timeline_rows=len(util_timeline), util_max_age_seconds=extractor.util_max_age_seconds,
                   percentage_value_counts={metric: sum(sample[metric] != "" for sample in extractor.util_samples)
                                            for metric in PERCENT_FIELDS},
                   utilization_time_matched_step_cells=sum("time_nearest_sample" in row[f"DP{rank}_pct_association"]
                                                          for row in step_rows for rank in ranks),
                   percentage_units="0..100, e.g. 6.92 means 6.92%; missing/unavailable values are blank; multiple workers are keyed JSON objects",
                   imbalance_columns=IMBALANCE_FIELDS,
                   imbalance_definition="L1=sum|Li-avg|; normalized_L1=L1/sum(Li); population_CV=std_population/avg; max_avg_excess=max(Li)/avg-1; relative metrics are 0 by convention for all-zero loads; incomplete-rank rows are blank.",
                   note="Step totals are directly parsed. Routes without wave/step use the preceding selected-rank step context; this is not an exact event-step timestamp.")
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (directory / "steps.txt").open("w", encoding="utf-8") as handle:
        handle.write("每行一个 run/wave/step；横向为各 DP 的负载、Run/Wait、kv_pct/cube_pct/vector_pct/npu_util_pct、DyntraLB Out/In/Freeze计划。\n")
        handle.write("分发目标直接取 selected；未显式记录 step 的分发按相邻日志关联，关联方式见 routes.csv。\n")
        for row in step_rows:
            totals = " ".join(
                f"DP{rank} blocks={row[f'DP{rank}_total'] if row[f'DP{rank}_total'] != '' else 'NA'}"
                f" 请求={row[f'DP{rank}_request_count'] if row[f'DP{rank}_request_count'] != '' else 'NA'}"
                f" Run({row[f'DP{rank}_running_count'] if row[f'DP{rank}_running_count'] != '' else 'NA'}):"
                f" {row[f'DP{rank}_running_blocks'] if row[f'DP{rank}_running_blocks'] != '' else 'NA'}"
                f" Wait({row[f'DP{rank}_waiting_count'] if row[f'DP{rank}_waiting_count'] != '' else 'NA'}):"
                f" {row[f'DP{rank}_waiting_blocks'] if row[f'DP{rank}_waiting_blocks'] != '' else 'NA'}"
                f" kv_pct={row[f'DP{rank}_kv_pct'] if row[f'DP{rank}_kv_pct'] != '' else 'NA'}"
                f" cube_pct={row[f'DP{rank}_cube_pct'] if row[f'DP{rank}_cube_pct'] != '' else 'NA'}"
                f" vector_pct={row[f'DP{rank}_vector_pct'] if row[f'DP{rank}_vector_pct'] != '' else 'NA'}"
                f" npu_util_pct={row[f'DP{rank}_npu_util_pct'] if row[f'DP{rank}_npu_util_pct'] != '' else 'NA'}"
                f" util_time={row[f'DP{rank}_util_sample_time'] or 'NA'}"
                f" util_age_s={row[f'DP{rank}_util_sample_age_s'] if row[f'DP{rank}_util_sample_age_s'] != '' else 'NA'}"
                f" Out={row[f'DP{rank}_lb_out'] if row[f'DP{rank}_lb_out'] != '' else 'NA'}"
                f" In={row[f'DP{rank}_lb_in'] if row[f'DP{rank}_lb_in'] != '' else 'NA'}"
                f" Freeze={row[f'DP{rank}_lb_freeze'] if row[f'DP{rank}_lb_freeze'] != '' else 'NA'}"
                for rank in ranks)
            dispatches = row["dispatches"] or "日志中无关联分发记录"
            metrics = " ".join(f"{name}={row[name] if row[name] != '' else 'NA'}" for name in IMBALANCE_FIELDS)
            handle.write(f"run={row['run']} wave={row['wave']} step={row['step']} | {totals} | {dispatches} | {metrics}\n")
        if summary["unmatched_routes"]:
            handle.write(f"另有 {summary['unmatched_routes']} 条分发未关联 step，仍完整保存在 routes.csv。\n")
    return summary


def metric_columns(prefix):
    return [prefix + suffix for suffix in (
        "_min", "_max", "_mean", "_cv", "_l1", "_l1_normalized", "_max_avg_excess")]


def metrics(values, prefix):
    result = dict.fromkeys(metric_columns(prefix), "")
    if values is None:
        return result
    dispersion = load_imbalance(values)
    if dispersion["load_avg"] == "":
        return result
    return dict(zip(metric_columns(prefix), [
        min(values), max(values), dispersion["load_avg"], dispersion["imbalance_cv"],
        dispersion["imbalance_l1"], dispersion["imbalance_l1_normalized"],
        dispersion["imbalance_max_avg_excess"],
    ]))


def build_analysis(extractor):
    """Only compare complete, validated, same-block-size rank snapshots.

    A step is a logical sample, never an elapsed-time or throughput sample.
    No missing value is replaced by zero or a neighbouring snapshot.
    """
    rank_ids = list(range(extractor.rank_count))
    grouped = defaultdict(dict)
    for (run, wave, step, rank), state in extractor.steps.items():
        grouped[(run, wave, step)][rank] = state
    step_rows, comparable, request_rows = [], [], []
    for (run, wave, step), states in sorted(grouped.items()):
        missing = [rank for rank in rank_ids if rank not in states]
        invalid = [rank for rank, state in states.items() if not state.valid]
        changed = [rank for rank in states if (run, wave, step, rank) in extractor.conflicts]
        sizes = sorted({state.block_size for state in states.values()})
        usable = not missing and not invalid and not changed and len(sizes) == 1
        row = dict(run=run, wave=wave, step=step, observed_ranks=len(states),
                   expected_ranks=len(rank_ids), complete=int(not missing), comparable=int(usable),
                   missing_ranks=";".join(f"DP{rank}" for rank in missing),
                   invalid_ranks=";".join(f"DP{rank}" for rank in invalid),
                   changed_ranks=";".join(f"DP{rank}" for rank in changed),
                   block_sizes=";".join(map(str, sizes)),
                   first_source_line=min(state.source_line for state in states.values()),
                   last_source_line=max(state.source_line for state in states.values()))
        for attribute, prefix in (("total", "total"), ("running_total", "run"),
                                  ("waiting_total", "wait"), ("request_count", "request_count"),
                                  ("running_count", "run_count"), ("waiting_count", "wait_count")):
            values = [getattr(states[rank], attribute) for rank in rank_ids] if usable else None
            row.update(metrics(values, prefix))
            row[prefix + "_sum"] = sum(values) if values is not None else ""
        for rank in rank_ids:
            state = states.get(rank)
            cell_key = (run, wave, step, rank)
            row.update(rank_step_values(state, rank, extractor.lb_index.get(cell_key, ()), extractor.samples_for_step(*cell_key)))
            request_rows.append(dict(
                run=run, wave=wave, step=step, rank=rank, observed=int(state is not None),
                request_count=state.request_count if state is not None else "",
                running_count=state.running_count if state is not None else "",
                waiting_count=state.waiting_count if state is not None else "",
                total_blocks=state.total if state is not None else "",
                running_blocks=state.running_total if state is not None else "",
                waiting_blocks=state.waiting_total if state is not None else "",
                valid=int(state.valid) if state is not None else "",
                changed_state=int((run, wave, step, rank) in extractor.conflicts),
                source_line=state.source_line if state is not None else ""))
        step_rows.append(row)
        if usable:
            comparable.append((row, states))

    previous, changes = {}, []
    for key, state in sorted(extractor.steps.items()):
        run, wave, step, rank = key
        prior = previous.get((run, wave, rank))
        clean = state.valid and key not in extractor.conflicts
        row = dict(run=run, wave=wave, step=step, rank=rank, total=state.total,
                   running_total=state.running_total, waiting_total=state.waiting_total,
                   request_count=state.request_count, running_count=state.running_count, waiting_count=state.waiting_count,
                   valid=int(state.valid), changed_state=int(key in extractor.conflicts),
                   block_size=state.block_size, source_line=state.source_line,
                   timestamp=state.timestamp, running_blocks=json.dumps(state.running_blocks),
                   waiting_blocks=json.dumps(state.waiting_blocks),
                   max_running_request_blocks=max(state.running_blocks, default=0),
                   max_running_request_share=round(max(state.running_blocks, default=0) / state.running_total, 8)
                   if state.running_total else 0,
                   previous_observed_step=prior.step if prior else "",
                   step_gap=step - prior.step if prior else "")
        delta_valid = (prior is not None and clean and prior.valid
                       and (run, wave, prior.step, rank) not in extractor.conflicts
                       and prior.block_size == state.block_size)
        for attribute in ("total", "running_total", "waiting_total", "request_count", "running_count", "waiting_count"):
            row["delta_" + attribute] = getattr(state, attribute) - getattr(prior, attribute) if delta_valid else ""
        row.update(percentage_values(extractor.samples_for_step(run, wave, step, rank)))
        changes.append(row)
        previous[(run, wave, rank)] = state

    rank_rows = []
    # Use exactly the same comparable steps for all ranks within a run.
    for run in sorted({key[0] for key in grouped}):
        shared = [states for row, states in comparable if row["run"] == run]
        for rank in rank_ids:
            states = [sample[rank] for sample in shared]
            row = dict(run=run, rank=rank, comparable_step_count=len(states))
            for attribute in ("total", "running_total", "waiting_total", "request_count", "running_count", "waiting_count"):
                values = [getattr(state, attribute) for state in states]
                row["mean_" + attribute] = round(sum(values) / len(values), 8) if values else ""
                row["peak_" + attribute] = max(values) if values else ""
            row["max_total_rank_steps"] = sum(
                sample[rank].total == max(state.total for state in sample.values()) for sample in shared)
            row["steps_with_waiting"] = sum(state.waiting_count > 0 for state in states)
            rank_rows.append(row)

    return dict(
        input_step_count=len(step_rows), comparable_step_count=len(comparable),
        incomplete_step_count=sum(not row["complete"] for row in step_rows),
        excluded_step_count=len(step_rows) - len(comparable),
        step_metrics=step_rows, rank_summary=rank_rows, rank_changes=changes, request_counts=request_rows,
        dyntralb_actions=extractor.lb_actions, utilization_samples=extractor.util_samples,
        utilization_timeline=utilization_timeline(extractor),
        notes=[
            "仅 kv_blocks_step 进入逐步统计；kv_blocks_route 单独保留，不重复计数。",
            "request_count=running_count+waiting_count；Waiting 使用 kv_blocks_step 的完整等待队列口径，包括尚在等待远端 KV 的请求。",
            "requests_by_rank、schedule() 不并入逐步负载；modifications 只作为独立的 Out/In/Freeze 调度计划附列。",
            "Out/In 数组是计划操作的请求 blocks，无法据此确定 request_id、跨 DP 迁移路径或计划全部执行成功。",
            "Freeze=True 表示冻结换入，不表示现有 Running 全部停止；两种 Freeze 状态都保留。",
            "无显式 wave/step 的计划优先关联同一打印进程在本次计划区间内的后续 step；否则使用前序 rank step 一致或最新步严格多数的上下文。关联不确定时留空，不自动加一。",
            "同一 DP/step 有多条计划时保留有序嵌套数组和 Freeze 列表；lb_action_count 标明条数。",
            "kv_pct/cube_pct/vector_pct/npu_util_pct 保留 0～100 的百分数数值；unavailable/缺失留空，合法的 0 保留；npu_util_pct 直接读取日志，不由 Cube/Vector 重算。",
            "worker_call 是 worker 的执行序号，不等于 EngineCore step。缺显式 wave/step 的利用率只按前序同 DP 日志上下文关联，pct_association 和 utilization_samples.csv 保留依据；严格模式只接受显式标签。",
            "多 worker 的 Cube/Vector 分别保存为带 worker 标识的 JSON，不相加或平均；利用率来自驱动统计窗口，不是逐 step MFU。",
            "没有直接利用率记录的 step，默认在同 run、同 DP、同 worker 内查找时间相差不超过 2 秒的采样，标记 time_nearest_sample 并保留采样时间、worker_call 和有符号时间差；不跨 run 取值。--util-max-age-seconds 可调整窗口，0 或严格模式关闭补充。KV 不做时间补充。",
            "所有 run 的采样独立保存在 utilization_timeline.csv，无需 step 标签，也不因 Running/调度请求数为 0 被丢弃。",
            "某 DP 缺少该 step 的快照时，可用同 run/wave/step 其他 DP 的时间作为参考关联利用率；负载快照仍留空。",
            "同一 step 的 KV 优先 before_step 样本；Cube/Vector/NPU 按 worker 优先 before_execute 样本；同优先级取最后观察，所有原始样本仍保留。",
            "只有 rank 齐全、数组校验通过、同一步无状态冲突且 block_size 一致的 step 才进入分析指标和 rank 汇总。",
            "steps.csv 保留提取器按打印 total 计算的原始指标；质量筛选后的分析请看 step_metrics.csv。",
            "缺 rank 留空；不按秒合并 step，不从其他日志或相邻 step 补值。",
            "rank 汇总按 run 分开，对共同有效 step 等权统计；平均 blocks 不是吞吐量或时间加权负载。",
            "CV 使用总体标准差/均值；L1=sum(abs(Li-mean))；归一化 L1=L1/sum(Li)；全零时相对指标约定为 0。",
            "blocks 是日志中的请求块数口径，不等于实际显存分配量；blocks*block_size 也不是精确 token 数。",
            "请求列表没有 request_id，列表下标不能跨 step 追踪请求；delta 表示两次观察间的净变化。",
            "step_gap>1 的 delta 跨越缺失 step；秒级时间戳不足以计算精确 step 延迟。",
            "route 缺显式 wave/step 时只做上下文关联，association 字段标明依据；不代表精确 ADD 生效 step。",
            "若未指定 --ranks，按观察到的最大 rank+1 推断，无法发现从头到尾都没出现的尾部 rank。",
        ],
    )


def analysis_text(extractor, analysis):
    lines = [
        "DP 每步负载分析", "",
        f"提取到 {analysis['input_step_count']} 个 step、{len(extractor.observations)} 条 rank-step 记录、{len(extractor.routes)} 次分发。",
        f"可用于跨 DP 比较的完整有效 step：{analysis['comparable_step_count']}；不完整 step：{analysis['incomplete_step_count']}。",
        "", "逐步负载（单位 blocks）：",
    ]
    for row in analysis["step_metrics"]:
        loads = " ".join(f"DP{rank}={row[f'DP{rank}_total'] if row[f'DP{rank}_total'] != '' else 'NA'}"
                         for rank in range(extractor.rank_count))
        lines.append(f"run={row['run']} wave={row['wave']} step={row['step']} | {loads}")
        if row["comparable"]:
            lines.append(
                f"  总 blocks={row['total_sum']}，Run={row['run_sum']}，Wait={row['wait_sum']}；"
                f"均值={row['total_mean']}，最小/最大={row['total_min']}/{row['total_max']}。")
            lines.append(f"  总请求数={row['request_count_sum']}，Running={row['run_count_sum']}，Waiting={row['wait_count_sum']}。")
            lines.append(
                f"  total CV={row['total_cv']:.2%}，归一化 L1={row['total_l1_normalized']:.2%}，"
                f"L1={row['total_l1']}，最大值超出均值={row['total_max_avg_excess']:.2%}。")
            lines.append(f"  Run blocks CV={row['run_cv']:.2%}；运行请求数 CV={row['run_count_cv']:.2%}。")
        else:
            lines.append(f"  未计算跨 DP 指标：缺失={row['missing_ranks'] or '无'}；"
                         f"无效={row['invalid_ranks'] or '无'}；冲突={row['changed_ranks'] or '无'}；"
                         f"block_size={row['block_sizes']}。")
    lines.extend(["", "每个 DP 的请求数与 blocks（总请求数 = Running + Waiting；缺失记录显示 NA）：",
                  "run wave step rank | 总请求数 | Running请求数 | Waiting请求数 | 总blocks | Running blocks | Waiting blocks"])
    for row in analysis["request_counts"]:
        values = " | ".join(str(row[key]) if row[key] != "" else "NA" for key in
                            ("request_count", "running_count", "waiting_count", "total_blocks", "running_blocks", "waiting_blocks"))
        lines.append(f"{row['run']} {row['wave']} {row['step']} DP{row['rank']} | "
                     f"{values}")
    lines.extend(["", "相邻观察的净变化："])
    for row in analysis["rank_changes"]:
        if row["delta_total"] == "":
            continue
        lines.append(f"run={row['run']} wave={row['wave']} DP{row['rank']} "
                     f"step {row['previous_observed_step']}->{row['step']} (gap={row['step_gap']}) | "
                     f"total {row['delta_total']:+d}，Run blocks {row['delta_running_total']:+d}，"
                     f"Wait blocks {row['delta_waiting_total']:+d}，"
                     f"总请求 {row['delta_request_count']:+d}，"
                     f"Run请求 {row['delta_running_count']:+d}，Wait请求 {row['delta_waiting_count']:+d}")
    lines.extend(["", "分发记录："])
    for route in extractor.routes:
        selected = route.totals[route.selected] if route.selected < len(route.totals) else "NA"
        minimum = min(route.totals) if route.totals else "NA"
        lines.append(f"run={route.run} seq={route.seq} -> DP{route.selected}，policy={route.policy}，"
                     f"pinned={route.pinned}，目标total={selected}，最小total={minimum}；"
                     f"关联wave/step={route.wave}/{route.step} ({route.association})。")
    lines.extend(["", dyntralb_action_text(extractor)])
    lines.extend(["", utilization_text(extractor)])
    if extractor.issues:
        lines.append(f"解析/一致性提示 {len(extractor.issues)} 条，见 issues.csv。")
    lines.extend(["", "指标和解释边界：", *[f"- {note}" for note in analysis["notes"]]])
    return "\n".join(lines) + "\n"


def export_analysis(extractor, directory):
    analysis = build_analysis(extractor)
    for name in ("step_metrics", "rank_summary", "rank_changes", "request_counts"):
        rows = analysis[name]
        fields = list(rows[0]) if rows else ["run", "wave", "step", "rank"]
        write_csv(directory / f"{name}.csv", fields, rows)
    (directory / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "analysis.txt").write_text(analysis_text(extractor, analysis), encoding="utf-8")
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("log", type=Path, help="Decode log file")
    parser.add_argument("-o", "--outdir", type=Path, help="output directory; default: LOGNAME_extracted")
    parser.add_argument("--ranks", type=int, help="expected DP rank count; e.g. 8 (otherwise inferred)")
    parser.add_argument("--max-context-lines", type=int, default=1000, help="maximum line distance for contextual route-step association; 0 means unlimited")
    parser.add_argument("--overwrite", action="store_true", help="replace this script's generated output files")
    parser.add_argument("--print-actions", action="store_true", help="print every DyntraLB Out/In/Freeze plan to the terminal")
    parser.add_argument("--changes-only", action="store_true", help="print only plans with non-empty Out/In (output files still retain all plans)")
    parser.add_argument("--strict-metric-steps", action="store_true", help="only attach percentage samples with explicit wave/step; keep unmatched worker samples in utilization_samples.csv")
    parser.add_argument("--util-max-age-seconds", type=float, default=2.0, help="maximum time difference for nearby worker-utilization samples within one run/DP; default 2 seconds, 0 disables")
    args = parser.parse_args()
    if args.ranks is not None and args.ranks < 1:
        parser.error("--ranks must be positive")
    if args.max_context_lines < 0:
        parser.error("--max-context-lines must be non-negative")
    if not math.isfinite(args.util_max_age_seconds) or args.util_max_age_seconds < 0:
        parser.error("--util-max-age-seconds must be finite and non-negative")
    directory = args.outdir or args.log.with_name(args.log.stem + "_extracted")
    names = ("steps.csv", "steps_matrix.csv", "routes.csv", "rank_steps.csv", "issues.csv", "summary.json", "steps.txt",
             "step_metrics.csv", "rank_summary.csv", "rank_changes.csv", "request_counts.csv", "analysis.json", "analysis.txt",
             "dyntralb_actions.csv", "dyntralb_actions.txt", "dyntralb_changes.txt", "utilization_samples.csv", "utilization_timeline.csv", "utilization.txt")
    if args.log.resolve() in {directory.resolve() / name for name in names}:
        parser.error("Input log cannot be one of the output files")
    if not args.overwrite and any((directory / name).exists() for name in names):
        parser.error("Output files already exist; select another -o directory or use --overwrite")
    extractor = Extractor(args.ranks, args.max_context_lines, args.strict_metric_steps, args.util_max_age_seconds)
    with args.log.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line, raw in enumerate(handle, 1):
            extractor.feed(raw, line)
    extractor.finish()
    if not extractor.observations and not extractor.routes and not extractor.lb_actions and not extractor.util_samples:
        parser.error("No complete KV-block, DyntraLB modifications or percentage records found")
    directory.mkdir(parents=True, exist_ok=True)
    summary = export(extractor, directory, args.log)
    analysis = export_analysis(extractor, directory)
    print(f"输出目录: {directory.resolve()}")
    print(f"step: {summary['step_rows']}；rank-step观察: {summary['step_observations']}；分发: {summary['route_decisions']}")
    print(f"已关联step的分发: {summary['associated_routes']}；未关联: {summary['unmatched_routes']}；不完整step: {summary['incomplete_steps']}")
    print(f"完整有效分析样本: {analysis['comparable_step_count']} step")
    print(f"DyntraLB计划: {summary['dyntralb_blocks']} 组 / {summary['dyntralb_operations']} 条DP操作；"
          f"Out/In非空: {summary['dyntralb_changed_operations']} 条；未关联step: {summary['dyntralb_unmatched_operations']} 条")
    print("逐步横向表见 steps_matrix.csv（含完整负载数组），带指标版本见 steps.csv；请求数见 request_counts.csv；分析见 analysis.txt。")
    print("DyntraLB操作见 dyntralb_actions.txt / .csv；仅换入换出计划见 dyntralb_changes.txt。")
    print(f"KV/Cube/Vector/NPU采样: {summary['utilization_samples']} 条；未直接关联step: {summary['utilization_unmatched_samples']} 条；时间补充: {summary['utilization_time_matched_step_cells']} 个step/DP。")
    print("有效数值: " + "，".join(f"{key}={count}" for key, count in summary["percentage_value_counts"].items()))
    print("利用率优先看 utilization_timeline.csv（所有run，无需step）；逐条明细见 utilization_samples.csv。")
    if args.print_actions or args.changes_only:
        print(dyntralb_action_text(extractor, args.changes_only))
    if summary["issues"]:
        print(f"有 {summary['issues']} 条解析/一致性提示，见 issues.csv。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
