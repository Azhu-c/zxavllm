"""Summarize all collected evidence. Missing waiting evidence stays unavailable."""
from __future__ import annotations
from bisect import bisect_right
from collections import defaultdict
from collections import Counter
import argparse
import contextlib
import csv
import gzip
import json
import math
from pathlib import Path
import re
import statistics


def rows(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A concurrently written final line can be incomplete.
    return result


def percentile(values, q):
    if not values:
        return None
    data = sorted(values)
    p = (len(data) - 1) * q
    low = int(p)
    return data[low] + (data[min(low + 1, len(data) - 1)] - data[low]) * (p - low)


def cv(values):
    mean = statistics.mean(values)
    return statistics.pstdev(values) / mean if mean else None


def csv_file(path, data):
    if not data:
        path.write_text("", encoding="utf-8")
        return
    columns = list(dict.fromkeys(k for row in data for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data)


def latency_statistics(requests):
    """Arithmetic means and quantiles over successful requests, not tokens.

    Also retain a separately named token-weighted TPOT for auditing mixed
    output lengths. It must not be substituted for the request mean.
    """
    ttft, tpot, gaps, queue = [], [], [], []
    decode_ms = 0.0
    decode_intervals = 0
    one_token = 0
    for r in requests:
        if r["error"] or not r["content_chunk_s"]:
            continue
        content = r["content_chunk_s"]
        ttft.append((content[0] - r["scheduled_s"]) * 1000)
        queue.append((r["dispatch_s"] - r["scheduled_s"]) * 1000)
        if r["output_tokens"] > 1:
            elapsed_ms = (content[-1] - content[0]) * 1000
            intervals = r["output_tokens"] - 1
            tpot.append(elapsed_ms / intervals)
            decode_ms += elapsed_ms
            decode_intervals += intervals
        elif r["output_tokens"] == 1:
            one_token += 1
        gaps.extend((b - a) * 1000 for a, b in zip(content, content[1:]))
    result = {"ttft_request_count": len(ttft), "tpot_request_count": len(tpot),
              "tpot_excluded_one_token_count": one_token,
              "tpot_token_weighted_mean_ms": decode_ms / decode_intervals if decode_intervals else None,
              "chunk_gap_p95_ms": percentile(gaps, .95),
              "client_queue_p95_ms": percentile(queue, .95)}
    for name, values in (("ttft", ttft), ("tpot", tpot)):
        result[name + "_mean_ms"] = statistics.mean(values) if values else None
        result[name + "_p50_ms"] = percentile(values, .5)
        result[name + "_p95_ms"] = percentile(values, .95)
    return result


def performance(run):
    requests = rows(run / "requests.jsonl")
    meta = json.loads((run / "measurement.json").read_text())
    latency = latency_statistics(requests)
    by_class = defaultdict(list)
    for request in requests:
        by_class[request.get("class", "unclassified")].append(request)
    order = {name: index for index, name in enumerate(("SS", "SL", "LS", "LL"))}
    csv_file(run / "latency-by-class.csv", [
        {"class": name, "requests": len(by_class[name]), **latency_statistics(by_class[name])}
        for name in sorted(by_class, key=lambda name: (order.get(name, 99), name))])
    valid = (meta["errors"] == 0 and len(requests) == meta["count"] and
             not meta["profile_errors"])
    return {"run": run.name, "policy": run.name.split("-r")[0],
            "measurement": meta["measurement"], "valid": valid, "requests_ok": valid,
            "requests": len(requests), "expected_requests": meta["count"],
            "errors": meta["errors"], "seconds": meta["seconds"],
            "output_tokens": sum(r["output_tokens"] for r in requests if not r["error"]),
            "output_tokens_s": (sum(r["output_tokens"] for r in requests) / meta["seconds"]
                                if valid else None),
            **latency}, meta


def load_metrics(run, meta):
    observations = []
    for file in (run / "observations").glob("state-*.jsonl"):
        observations.extend(row for row in rows(file)
                            if meta["window_start_wall_ns"] <= row["wall_ns"] <= meta["window_end_wall_ns"])
    observations.sort(key=lambda r: r["wall_ns"])
    metrics = []
    series = []
    for row in observations:
        active = [r["running_blocks"] for r in row["ranks"]]
        owned = row["owned_blocks_with_pending"]
        counts = [r["running_count"] + r["waiting_count"] for r in row["ranks"]]
        point = {"seconds": (row["wall_ns"] - meta["window_start_wall_ns"]) / 1e9,
                 "active_blocks_cv": cv(active), "owned_blocks_cv": cv(owned),
                 "owned_count_cv": cv(counts),
                 "active_ranks": sum(r["running_count"] > 0 for r in row["ranks"]),
                 "rank_count": len(row["ranks"]),
                 "running_count": sum(r["running_count"] for r in row["ranks"]),
                 "waiting_count": sum(r["waiting_count"] for r in row["ranks"])}
        metrics.append(point)
        for rank in row["ranks"]:
            series.append({"seconds": point["seconds"], **rank,
                           "owned_blocks_with_pending": owned[rank["rank"]]})
    csv_file(run / "load-timeseries.csv", series)
    # Time weights account for slightly irregular RPC/poll intervals.
    weights = [max(0, min((metrics[i + 1]["seconds"] if i + 1 < len(metrics)
                          else meta["seconds"]) - point["seconds"], 1.0))
               for i, point in enumerate(metrics)]
    result = {"state_samples": len(metrics),
              "block_sizes_by_rank": {rank["rank"]: rank["block_size"]
                                      for point in observations for rank in point["ranks"]
                                      if rank.get("block_size")}}
    for key in ("active_blocks_cv", "owned_blocks_cv", "owned_count_cv"):
        pairs = [(r[key], w) for r, w in zip(metrics, weights) if r[key] is not None]
        result[key + "_mean"] = (sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
                                 if pairs and sum(w for _, w in pairs) else None)
        result[key + "_p95"] = percentile([v for v, _ in pairs], .95)
    requests = rows(run / "requests.jsonl")
    last_dispatch = max((r["dispatch_s"] for r in requests), default=None)
    result["last_dispatch_s"] = last_dispatch
    result["state_coverage_fraction"] = sum(weights) / meta["seconds"] if meta["seconds"] else None
    result["max_running_requests"] = max((p["running_count"] for p in metrics), default=None)
    result["max_waiting_requests"] = max((p["waiting_count"] for p in metrics), default=None)
    # Whole-run CV mixes the arrival ramp, active service and the final drain.
    # Report these observed subsets without treating WAITING as KV-ready.
    phases = {
        "all_active": lambda p: p["active_ranks"] == p["rank_count"],
        "all_active_with_waiting": lambda p: p["active_ranks"] == p["rank_count"] and p["waiting_count"] > 0,
        "all_active_without_waiting": lambda p: p["active_ranks"] == p["rank_count"] and p["waiting_count"] == 0,
    }
    for name, condition in phases.items():
        pairs = [(p, w) for p, w in zip(metrics, weights) if condition(p)]
        result[name + "_seconds"] = sum(w for _, w in pairs)
        for metric in ("active_blocks_cv", "owned_blocks_cv"):
            values = [(p[metric], w) for p, w in pairs if p[metric] is not None]
            total = sum(w for _, w in values)
            result[name + "_" + metric] = sum(v * w for v, w in values) / total if total else None
    result["partial_rank_tail_seconds"] = (sum(
        max(0, p["seconds"] + w - max(p["seconds"], last_dispatch))
        for p, w in zip(metrics, weights) if 0 < p["active_ranks"] < p["rank_count"])
        if last_dispatch is not None else None)
    return result


def input_kind(label):
    return label[0] if label in ("SS", "SL", "LS", "LL") else None


def routing_request_details(run, selected, block_sizes):
    """Recover input classes from IDs or unambiguous block bins, never arrival order.

    Older logs need not identify the original client row. Their server request
    IDs and routed blocks remain exact; class labels are filled only when the
    recorded block size and input metadata leave no ambiguity.
    """
    inputs = rows(run.parent / "requests-input.jsonl") or rows(run / "requests.jsonl")
    completed = rows(run / "requests.jsonl")
    client_ids = defaultdict(list)
    for request in completed:
        for key in ("response_request_id", "response_id", "proxy_request_id"):
            identifier = request.get(key)
            if identifier:
                client_ids[str(identifier)].append(request)
    sizes = dict(block_sizes or {})
    args_file = run / "decoder-effective-args.json"
    configured_size = None
    if args_file.exists():
        args = json.loads(args_file.read_text())
        for index, arg in enumerate(args):
            if arg == "--block-size" and index + 1 < len(args):
                configured_size = int(args[index + 1])
            elif arg.startswith("--block-size="):
                configured_size = int(arg.split("=", 1)[1])
    bins = {}
    def candidates(size, blocks):
        if size not in bins:
            mapping = defaultdict(list)
            for request in inputs:
                tokens = request.get("input_tokens", request.get("target_input_tokens"))
                if isinstance(tokens, int) and tokens > 0:
                    mapping[math.ceil(tokens / size)].append(request)
            bins[size] = mapping
        return bins[size].get(blocks, [])
    details = []
    for index, route in enumerate(selected, 1):
        identifier = str(route.get("request_id", ""))
        matches = {str(request.get("id")): request for key, requests in client_ids.items()
                   if identifier == key or (len(key) >= 8 and identifier.startswith(key + "-"))
                   for request in requests}
        request = next(iter(matches.values())) if len(matches) == 1 else None
        size = route.get("block_size") or sizes.get(route["rank"]) or configured_size
        label = request.get("class") if request else route.get("class")
        kind = input_kind(label)
        source = "request_id" if request and kind else "route" if kind else "unavailable"
        if kind is None and size:
            possible = candidates(size, route["incoming_blocks"])
            kinds = {input_kind(r.get("class")) for r in possible}
            labels = {r.get("class") for r in possible}
            if len(kinds) == 1 and None not in kinds:
                kind = next(iter(kinds))
                label = next(iter(labels)) if len(labels) == 1 else None
                source = "unambiguous input-block bin"
        details.append({"route_index": index, "rank": route["rank"],
                        "request_id": route.get("request_id"),
                        "client_id": request.get("id") if request else None,
                        "input_kind": kind or "unknown", "class": label,
                        "input_tokens": request.get("input_tokens") if request else route.get("input_tokens"),
                        "requested_output_tokens": request.get("requested_output_tokens") if request else None,
                        "incoming_blocks": route["incoming_blocks"], "block_size": size,
                        "classification_source": source})
    return details


def route_audit(run, meta, block_sizes=None):
    selected = []
    for path in (run / "observations").glob("route-*.jsonl"):
        selected.extend(row for row in rows(path) if
                        meta["window_start_wall_ns"] <= row["wall_ns"] <= meta["window_end_wall_ns"])
    selected.sort(key=lambda r: r["wall_ns"])
    counts, blocks, policies = Counter(), Counter(), Counter()
    invalid_scores = 0
    for row in selected:
        rank = row["rank"]
        counts[rank] += 1
        blocks[rank] += row["incoming_blocks"]
        policies[row["policy"]] += 1
        scores = row.get("scores")
        if row["policy"] in ("kv", "jsq") and (not scores or not 0 <= rank < len(scores)
                                                 or scores[rank] != min(scores)):
            invalid_scores += 1
    details = routing_request_details(run, selected, block_sizes)
    csv_file(run / "rank-requests.csv", details)
    distribution = []
    for rank in sorted(set(counts) | set(block_sizes or {})):
        assigned = [row for row in details if row["rank"] == rank]
        distribution.append({"rank": rank, "requests": len(assigned),
                             "short_input": sum(r["input_kind"] == "S" for r in assigned),
                             "long_input": sum(r["input_kind"] == "L" for r in assigned),
                             "unknown_input": sum(r["input_kind"] == "unknown" for r in assigned),
                             "incoming_blocks": blocks[rank],
                             "matched_client_ids": sum(r["client_id"] is not None for r in assigned)})
    return {"routes_recorded": len(selected), "route_policies": dict(policies),
            "routes_by_rank": dict(sorted(counts.items())),
            "incoming_blocks_by_rank": dict(sorted(blocks.items())),
            "rank_distribution": distribution,
            "route_input_class_unknown": sum(r["input_kind"] == "unknown" for r in details),
            "route_score_violations": invalid_scores,
            "route_state_age_p95_ms": percentile([r["state_age_ms"] for r in selected], .95)}


def correlation_ids(event):
    args = event.get("args") or {}
    return {(re.sub(r"[^a-z]", "", key.lower()), str(value))
            for key, value in args.items()
            if re.sub(r"[^a-z]", "", key.lower()) in
            ("externalid", "correlation", "correlationid")}


def attention_trace(path, with_diagnostics=False):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        document = json.load(handle)
    events = document.get("traceEvents", []) if isinstance(document, dict) else document
    markers = []
    for event in events:
        if str(event.get("name", "")).startswith("MOT_ATTN|") and event.get("ph") == "X":
            try:
                markers.append((event, json.loads(event["name"].split("|", 1)[1])))
            except (ValueError, KeyError):
                pass
    ranks = {marker["rank"] for _, marker in markers}
    if len(ranks) == 1:
        rank = next(iter(ranks))
    else:
        rank = None
        # Torch-NPU writes the explicit distributed rank in profiler_info*.json.
        # The experiment checks TP=1, so global distributed rank equals DP rank.
        for parent in (path.parent, path.parent.parent):
            candidates = set()
            for info in parent.glob("profiler_info*.json"):
                try:
                    value = json.loads(info.read_text()).get("rank_id")
                    if value is not None:
                        candidates.add(int(value))
                except (OSError, ValueError, TypeError):
                    pass
            if len(candidates) == 1:
                rank = next(iter(candidates))
                break
        if rank is None:
            match = re.search(r"(?:^|[/_.-])(?:dp(?:_rank)?|rank)[_-]?(\d+)(?:[/_.-]|$)", str(path))
            rank = int(match.group(1)) if match else None
    process_names = {e["pid"]: str((e.get("args") or {}).get("name", ""))
                     for e in events if e.get("ph") == "M" and e.get("name") == "process_name"}
    ranges = defaultdict(list)
    for event, marker in markers:
        ranges[(event.get("pid"), event.get("tid"))].append((float(event["ts"]),
            float(event["ts"]) + float(event.get("dur", 0)), marker))
    starts = {}
    for thread, spans in ranges.items():
        spans.sort(key=lambda x: x[0])
        starts[thread] = [s[0] for s in spans]
    def owner(event):
        thread = (event.get("pid"), event.get("tid"))
        if thread not in ranges:
            return None
        ts = float(event.get("ts", 0))
        i = bisect_right(starts[thread], ts) - 1
        if i >= 0 and ts + float(event.get("dur", 0)) <= ranges[thread][i][1] + .01:
            return ranges[thread][i][2]
        return None
    correlations = {}
    conflicting_ids = set()
    for event in events:
        if event.get("ph") == "X":
            marker = owner(event)
            if marker:
                for key in correlation_ids(event):
                    if key in correlations and correlations[key] != marker:
                        conflicting_ids.add(key)
                    correlations[key] = marker
    for key in conflicting_ids:
        correlations.pop(key, None)
    # Ascend exports can encode CPU->device links as Chrome flow events,
    # without an External id on both the CPU op and the device kernel.
    flows = defaultdict(list)
    for event in events:
        if event.get("ph") in ("s", "t", "f") and ("id" in event or "id2" in event):
            identity = json.dumps(event.get("id", event.get("id2")), sort_keys=True)
            flows[(event.get("cat"), event.get("name"), identity)].append(event)
    destinations = defaultdict(list)
    for chain in flows.values():
        origins = [owner(e) for e in chain if e.get("ph") == "s"]
        origins = [o for o in origins if o is not None]
        if len(origins) != 1:
            continue
        for endpoint in chain:
            if endpoint.get("ph") in ("t", "f"):
                destinations[(endpoint.get("pid"), endpoint.get("tid"))].append(
                    (float(endpoint["ts"]), origins[0]))
    destination_times = {}
    for thread, points in destinations.items():
        points.sort(key=lambda p: p[0])
        destination_times[thread] = [p[0] for p in points]
    kernels, matched = [], []
    flow_matches = 0
    kernel_ids = 0
    base_ns = document.get("baseTimeNanoseconds", 0) if isinstance(document, dict) else 0
    for event in events:
        if event.get("ph") != "X":
            continue
        name = str(event.get("name", ""))
        simple = name.lower().replace("_", "")
        category = str(event.get("cat", "")).lower()
        hardware = process_names.get(event.get("pid"), "").lower()
        # Exact device kernel names avoid counting framework/enqueue/tiling aliases.
        is_attention = simple in ("fusedinferattentionscore", "pagedattention", "flashattention")
        is_device = ("cpu_op" not in category and "python" not in category and
                     "enqueue" not in category and "dequeue" not in category and
                     (is_attention or any(s in hardware for s in ("hardware", "device", "npu"))))
        if not is_attention or not is_device:
            continue
        dur = float(event.get("dur", 0))
        if dur <= 0:
            continue
        end = float(event["ts"]) + dur
        if end < 1e14 and base_ns:
            end += float(base_ns) / 1000
        identifiers = correlation_ids(event)
        kernel_ids += bool(identifiers)
        candidates = [correlations[k] for k in identifiers if k in correlations]
        marker = candidates[0] if candidates and all(c == candidates[0] for c in candidates) else None
        if marker is None:
            thread = (event.get("pid"), event.get("tid"))
            if thread in destinations:
                start = float(event["ts"])
                # A flow endpoint must land inside this exact device interval.
                lower = bisect_right(destination_times[thread], start - .001)
                upper = bisect_right(destination_times[thread], start + dur - .001)
                options = [p[1] for p in destinations[thread][lower:upper]]
                if options and all(o == options[0] for o in options):
                    marker = options[0]
                    flow_matches += 1
        kernels.append({"rank": rank, "duration_us": dur, "name": name})
        if marker is not None:
            matched.append({**marker, "end_us": end})
    diagnostics = {"step_markers": sum(str(e.get("name", "")).startswith("MOT_STEP|") for e in events),
                   "attention_markers": len(markers), "flow_chains": len(flows),
                   "device_attention_with_ids": kernel_ids, "flow_matched_kernels": flow_matches,
                   "ambiguous_correlation_ids": len(conflicting_ids)}
    return (rank, kernels, matched, diagnostics) if with_diagnostics else (rank, kernels, matched)


def profiler_metrics(run):
    root = run / "profiler"
    # Examine both exports for markers, but count kernels from one file per rank.
    # This experiment captures one window per worker, so these are alternative
    # exports of the same sample, not independent profile repetitions.
    paths = (sorted(root.rglob("trace_view.json")) + sorted(root.rglob("*.pt.trace.json")) +
             sorted(root.rglob("*.pt.trace.json.gz")))
    by_rank, grouped = defaultdict(list), defaultdict(dict)
    files, candidates = [], []
    for path in paths:
        try:
            rank, kernels, matched, diagnostics = attention_trace(path, True)
            row = {"path": str(path.relative_to(run)), "rank": rank, **diagnostics,
                   "device_attention_kernels": len(kernels), "correlated_kernels": len(matched),
                   "selected": False}
            files.append(row)
            if rank is not None and kernels:
                candidates.append((rank, kernels, matched, row))
        except Exception as error:
            files.append({"path": str(path.relative_to(run)), "error": repr(error)})
    for rank in sorted({candidate[0] for candidate in candidates}):
        _, kernels, matched, row = max((c for c in candidates if c[0] == rank),
                                      key=lambda c: (len(c[2]), c[3]["attention_markers"],
                                                     c[3]["path"].endswith("trace_view.json")))
        row["selected"] = True
        by_rank[rank].extend(k["duration_us"] for k in kernels)
        for marker in matched:
            if marker.get("wave") is None or marker.get("step") is None or marker["layer"] == "unknown":
                continue
            key = (marker["wave"], marker["step"], marker["layer"], marker.get("occurrence", 0))
            grouped[key][marker["rank"]] = max(grouped[key].get(marker["rank"], 0), marker["end_us"])
    rank_rows = [{"rank": rank, "calls": len(values), "mean_us": statistics.mean(values),
                  "p50_us": percentile(values, .5), "p95_us": percentile(values, .95)}
                 for rank, values in sorted(by_rank.items()) if values]
    csv_file(run / "attention-kernels.csv", rank_rows)
    csv_file(run / "trace-coverage.csv", files)
    args_file = run / "decoder-effective-args.json"
    expected = 8
    if args_file.exists():
        args = json.loads(args_file.read_text())
        if "--data-parallel-size" in args:
            expected = int(args[args.index("--data-parallel-size") + 1])
    complete = len(rank_rows) == expected
    selected_files = [f for f in files if f.get("selected")]
    attention_markers = sum(f["attention_markers"] for f in selected_files)
    matched_kernels = sum(f["correlated_kernels"] for f in selected_files)
    worker_marker_missing = sum(row.get("event") == "worker_marker_missing"
                                for file in (run / "observations").glob("runtime-*.jsonl")
                                for row in rows(file))
    # This proxy describes attention *duration imbalance*. It is not measured idle time.
    means = [row["mean_us"] for row in rank_rows]
    duration_imbalance = (1 - statistics.mean(means) / max(means)) if complete and max(means) > 0 else None
    completion_rows = []
    complete_groups = 0
    for key, ranks in grouped.items():
        if set(ranks) != set(range(expected)):
            continue
        complete_groups += 1
        if min(ranks.values()) < 1e14:
            continue
        # Same-host epoch timestamps are a clock-alignment assumption, recorded here.
        latest = max(ranks.values())
        completion_rows.append({"wave": key[0], "step": key[1], "layer": key[2],
                                "occurrence": key[3], "completion_spread_us": latest - min(ranks.values()),
                                "mean_completion_gap_us": statistics.mean(latest - t for t in ranks.values()),
                                "clock_basis": "same-host epoch timestamps; cross-device offset not independently calibrated"})
    csv_file(run / "attention-completion-spread.csv", completion_rows)
    # Retain explicit HCCL wait fields without conflating groups/steps or double counting totals.
    comm_rows = []
    def walk(value, path, filename):
        if isinstance(value, dict):
            for k, v in value.items():
                if k.lower().replace(" ", "") in ("waittime(ms)", "wait_time(ms)") and isinstance(v, (int, float)):
                    comm_rows.append({"file": filename, "path": "/".join(path), "field": k, "wait_ms": v})
                walk(v, path + [str(k)], filename)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, path + [str(i)], filename)
    for path in root.rglob("communication.json"):
        try:
            walk(json.loads(path.read_text()), [], str(path.relative_to(run)))
        except (OSError, ValueError):
            pass
    csv_file(run / "communication-wait-fields.csv", comm_rows)
    if not attention_markers:
        alignment_status = "no_attention_markers_in_selected_exports"
    elif not matched_kernels:
        alignment_status = "attention_markers_present_but_no_CPU_device_join"
    elif not complete_groups:
        alignment_status = "some_CPU_device_joins_but_no_complete_cross_rank_step_layer_group"
    elif not completion_rows:
        alignment_status = "complete_groups_present_but_no_epoch_clock_basis"
    else:
        alignment_status = "completion_spread_available_with_clock_assumption"
    result = {"profile_trace_files": len(paths), "attention_ranks_found": len(rank_rows),
              "attention_duration_imbalance_proxy": duration_imbalance,
              "correlated_attention_groups": len(completion_rows),
              "attention_completion_spread_p50_us": percentile([r["completion_spread_us"] for r in completion_rows], .5),
              "attention_completion_spread_p95_us": percentile([r["completion_spread_us"] for r in completion_rows], .95),
              "hccl_wait_fields_found": len(comm_rows),
              "attention_markers_found": attention_markers,
              "matched_attention_kernels": matched_kernels,
              "complete_step_layer_groups": complete_groups,
              "worker_marker_missing_events": worker_marker_missing,
              "alignment_status": alignment_status,
              "bubble_estimator_implemented": False,
              "attention_bubble_wait_ms": None,
              "bubble_status": "unavailable: completion skew and collective wait alone do not isolate attention-induced idle time"}
    (run / "profile-summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def policy_aggregates(summaries):
    aggregates = []
    for policy in ("rr", "jsq", "kv"):
        eligible = [s for s in summaries if s["policy"] == policy and s["measurement"] == "performance"
                    and s["valid"] and s["requests"] == 96]
        if eligible:
            aggregate = {"policy": policy, "n": len(eligible)}
            for key in ("seconds", "output_tokens_s", "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms",
                        "tpot_mean_ms", "tpot_p50_ms", "tpot_p95_ms", "tpot_token_weighted_mean_ms",
                        "active_blocks_cv_mean", "active_blocks_cv_p95", "all_active_active_blocks_cv"):
                values = [s[key] for s in eligible if s[key] is not None]
                aggregate[key] = statistics.median(values) if values else None
            aggregates.append(aggregate)
    return aggregates


def print_rank_distribution(group):
    selected = []
    for policy in sorted({s["policy"] for s in group}, key=lambda p: ({"rr": 0, "jsq": 1, "kv": 2}.get(p, 99), p)):
        eligible = [s for s in group if s["policy"] == policy and s["valid"] and s["routes_recorded"]]
        if eligible:
            def repeat_order(summary):
                match = re.search(r"-r(\d+)$", summary["run"])
                return (int(match.group(1)) if match else math.inf, summary["run"])
            selected.append(min(eligible, key=repeat_order))
    if not selected:
        print("分发表：没有可用的有效轮次分发记录。")
        return
    print("\n分发表：各策略首个有记录的有效轮次；S/L 为短/长输入数量，括号为入队 blocks 总量。")
    print(f"{'Rank':6}" + "".join(f"{s['run']:>22}" for s in selected))
    ranks = sorted({row["rank"] for s in selected for row in s["rank_distribution"]})
    for rank in ranks:
        cells = []
        for summary in selected:
            entry = next((r for r in summary["rank_distribution"] if r["rank"] == rank), None)
            if entry is None:
                cells.append("N/A")
                continue
            text = f"{entry['short_input']}S/{entry['long_input']}L"
            if entry["unknown_input"]:
                text += f"/{entry['unknown_input']}?"
            cells.append(text + f" ({entry['incoming_blocks']})")
        print(f"{'R' + str(rank):6}" + "".join(f"{cell:>22}" for cell in cells))
    partial = [s for s in selected if s["routes_recorded"] != s["expected_requests"]]
    if partial:
        print("记录覆盖：" + "; ".join(f"{s['run']}={s['routes_recorded']}/{s['expected_requests']}" for s in partial))
    if any(s["route_input_class_unknown"] for s in selected):
        print("? 表示日志不足以确定输入类别，未按分发顺序猜测。")
    print("全部轮次分布：rank-distribution.csv；逐条请求 ID：各轮 rank-requests.csv。")


def print_compact(summaries):
    groups = defaultdict(list)
    for summary in summaries:
        groups[(summary["measurement"], summary["expected_requests"])].append(summary)
    if not groups:
        print("没有可汇总的完整运行记录。")
        return
    for (kind, count), group in sorted(groups.items()):
        if kind == "profile":
            print("\nProfiler 诊断（与正式性能分开）")
        elif count != 96:
            print(f"\n{count} 条请求的运行（非 96 条正式实验）")
        else:
            print("\n正式性能汇总")
        print(f"{'Policy':10} {'valid/runs':>10} {'Output(tok/s)':>15} {'Mean TPOT(ms)':>15} {'active-KV-CV':>14}")
        for policy in sorted({s["policy"] for s in group}, key=lambda p: ({"rr": 0, "jsq": 1, "kv": 2}.get(p, 99), p)):
            selected = [s for s in group if s["policy"] == policy]
            valid = [s for s in selected if s["valid"] and kind in ("performance", "profile")]
            values = []
            for key in ("output_tokens_s", "tpot_mean_ms", "active_blocks_cv_mean"):
                samples = [s[key] for s in valid if s[key] is not None]
                values.append(f"{statistics.median(samples):.3f}" if samples else "N/A")
            label = "KV-aware" if policy == "kv" else policy.upper()
            print(f"{label:10} {str(len(valid)) + '/' + str(len(selected)):>10} {values[0]:>15} {values[1]:>15} {values[2]:>14}")
        excluded = [s["run"] for s in group if not s["valid"] or kind not in ("performance", "profile")]
        if excluded:
            print("INCOMPLETE / 未计入汇总：" + ", ".join(excluded))
        print_rank_distribution(group)
    print("吞吐越高越好，TPOT 越低越好；TPOT 先对请求求均值，跨轮取中位数。")
    print("active-KV-CV：各轮采样 CV 的时间加权均值，再跨轮取中位数。")


def report(session, audit=False, details=False):
    summaries = []
    for run in sorted(session.glob("*-r*")):
        if not (run / "measurement.json").exists():
            continue
        summary, meta = performance(run)
        summary.update(load_metrics(run, meta))
        summary.update(route_audit(run, meta, summary["block_sizes_by_rank"]))
        if meta["measurement"] == "profile":
            summary.update(profiler_metrics(run))
        summaries.append(summary)
    prefix = "audit-" if audit else ""
    csv_file(session / (prefix + "summary.csv"), summaries)
    (session / (prefix + "report.json")).write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    aggregates = policy_aggregates(summaries)
    csv_file(session / (prefix + "policy-medians.csv"), aggregates)
    csv_file(session / "rank-distribution.csv", [
        {"run": summary["run"], "policy": summary["policy"],
         "measurement": summary["measurement"], "requests_ok": summary["valid"], **rank}
        for summary in summaries for rank in summary["rank_distribution"]])
    if not details:
        print_compact(summaries)
        print(f"详细统计已保存在：{session / (prefix + 'summary.csv')}")
        return summaries
    def fmt(value):
        return "N/A" if value is None else f"{value:.3f}"
    if any(s["measurement"] == "profile" for s in summaries):
        print("\nPROFILE diagnostic results; keep separate from performance runs.")
    print("\nrun           req_ok  completion(s)  output(tok/s)  active-CV(TWmean)")
    for s in summaries:
        print(f"{s['run']:13} {str(s['valid']):7} {s['seconds']:14.3f} {fmt(s['output_tokens_s']):>14} "
              f"{fmt(s['active_blocks_cv_mean']):>18}")
    print("\nRequest latency (ms; arithmetic request means and request percentiles):")
    print("run             TTFT-mean    TTFT-P50    TTFT-P95    TPOT-mean    TPOT-P50    TPOT-P95")
    for s in summaries:
        print(f"{s['run']:13} " + " ".join(f"{fmt(s[key]):>11}" for key in (
            "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "tpot_mean_ms", "tpot_p50_ms", "tpot_p95_ms")))
    if any(s["measurement"] == "performance" and s["requests"] == 96 for s in summaries):
        print("\nPerformance repetitions: median of each per-run statistic; no pooling across repeats.")
    for aggregate in aggregates:
        print(f"{aggregate['policy'].upper()}: n={aggregate['n']}, completion={fmt(aggregate['seconds'])}s, "
              f"output={fmt(aggregate['output_tokens_s'])} tok/s, "
              f"median of run TWmean CV={fmt(aggregate['active_blocks_cv_mean'])}")
        print("  TTFT mean/P50/P95=" + "/".join(fmt(aggregate[k]) for k in (
            "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms")) + " ms; TPOT mean/P50/P95=" +
            "/".join(fmt(aggregate[k]) for k in ("tpot_mean_ms", "tpot_p50_ms", "tpot_p95_ms")) + " ms")
    print("\nLoad audit: CV for all-ranks-active phase; WAITING includes remote-KV waits.")
    for s in summaries:
        print(f"{s['run']}: all-active CV={fmt(s['all_active_active_blocks_cv'])} "
              f"({fmt(s['all_active_seconds'])}s), with-WAITING CV={fmt(s['all_active_with_waiting_active_blocks_cv'])} "
              f"({fmt(s['all_active_with_waiting_seconds'])}s), partial-rank tail={fmt(s['partial_rank_tail_seconds'])}s, "
              f"max-waiting={s['max_waiting_requests']}, sample-coverage={fmt(s['state_coverage_fraction'])}")
        print(f"  routing={s['route_policies']}, records={s['routes_recorded']}, "
              f"score-violations={s['route_score_violations']}, per-rank={s['routes_by_rank']}")
    for s in summaries:
        if s["measurement"] == "profile":
            print(f"{s['run']}: attention ranks={s['attention_ranks_found']}, "
                  f"duration imbalance proxy={fmt(s['attention_duration_imbalance_proxy'])}; "
                  f"matched layer/step groups={s['correlated_attention_groups']}; "
                  "attention-induced bubble wait=N/A")
            print(f"  markers={s['attention_markers_found']}, joined-kernels={s['matched_attention_kernels']}, "
                  f"complete-groups={s['complete_step_layer_groups']}, "
                  f"worker-marker-missing={s['worker_marker_missing_events']}, status={s['alignment_status']}")
            args_file = session / s["run"] / "decoder-effective-args.json"
            if args_file.exists():
                args = json.loads(args_file.read_text())
                print(f"  effective --enforce-eager={'--enforce-eager' in args}; "
                      "bubble estimator is not implemented; N/A never means zero waiting.")
    print("req_ok only checks request completion, counts and profiler-control errors; it does not validate bubble measurement.")
    print("TWmean CV = time-weighted mean of snapshot CVs in one run, including arrival and draining phases.")
    print("TTFT/TPOT means weight requests equally. One-token requests are excluded from TPOT; sample counts are in CSV/JSON.")
    print("Per-class latency statistics: each run's latency-by-class.csv (SS/SL/LS/LL).")
    print("SSE chunk gaps are retained as chunk gaps; with MTP they are not per-token ITL.")
    print(f"Saved: {session / (prefix + 'summary.csv')}")
    return summaries


if __name__ == "__main__":
    import io
    parser = argparse.ArgumentParser(description="Offline audit of existing routing experiments; no serving or NPU calls.")
    parser.add_argument("sessions", nargs="*", type=Path)
    parser.add_argument("--details", action="store_true", help="Print latency percentiles, load audits and profiler diagnostics")
    options = parser.parse_args()
    targets = options.sessions or [Path("results/r1"), Path("results/p1")]
    for session in targets:
        if not session.is_dir():
            parser.error(f"Result directory does not exist: {session}")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            print(f"SESSION: {session}")
            report(session, audit=True, details=options.details)
        output = buffer.getvalue()
        (session / "audit-console.txt").write_text(output, encoding="utf-8")
        print(output)
