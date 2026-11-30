#!/usr/bin/env python3
"""Read existing routing-motivation requests.jsonl files and print latency means.

Python standard library only. Read-only: no model, NPU, profiler, extra module,
or output-file writes. Run in routing-motivation: python3 mean_report.py
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

IGNORE_DIRS = {"warmup", "profiler", "observations", "service-logs", "prepared",
               "cache", ".git", "__pycache__"}
METRICS = ("ttft_mean", "ttft_p50", "ttft_p95", "tpot_mean", "tpot_p50", "tpot_p95")


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (position - lo)


def summarize(samples):
    """One sample per successful request; TPOT excludes one-token outputs."""
    answer = {"n": len(samples), "tpot_n": sum(s["tpot"] is not None for s in samples)}
    for name in ("ttft", "tpot"):
        values = [s[name] for s in samples if s[name] is not None]
        answer[name + "_mean"] = statistics.mean(values) if values else None
        answer[name + "_p50"] = percentile(values, .5)
        answer[name + "_p95"] = percentile(values, .95)
    return answer


def discover(roots):
    found = set()
    for root in roots:
        if root.is_file():
            if root.name != "requests.jsonl":
                raise ValueError("Please pass requests.jsonl or its result directory; summary.csv cannot recover means.")
            if not any(part in IGNORE_DIRS for part in root.parts):
                found.add(root.resolve())
        elif root.is_dir():
            for directory, subdirs, files in os.walk(str(root)):
                subdirs[:] = sorted(d for d in subdirs if d not in IGNORE_DIRS and not d.startswith("."))
                if "requests.jsonl" in files:
                    found.add((Path(directory) / "requests.jsonl").resolve())
        else:
            raise ValueError("Path does not exist: " + str(root))
    return sorted(found)


def number(value):
    if isinstance(value, bool):
        raise ValueError("boolean timestamp")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite number")
    return result


def read_run(path):
    meta_file = path.parent / "measurement.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    samples = []
    total = failed = invalid = single_chunk = 0
    seen = set()
    output_tokens = 0
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
                if row.get("error"):
                    failed += 1
                    continue
                request_id = row.get("id")
                if request_id is not None and str(request_id) in seen:
                    raise ValueError("duplicate request id")
                if request_id is not None:
                    seen.add(str(request_id))
                chunks = [number(t) for t in row["content_chunk_s"]]
                scheduled = number(row["scheduled_s"])
                dispatch = number(row["dispatch_s"])
                tokens = row["output_tokens"]
                if type(tokens) is not int or tokens < 1:
                    raise ValueError("invalid output token count")
                requested = row.get("requested_output_tokens")
                if requested is not None and requested != tokens:
                    raise ValueError("output length mismatch")
                if (not chunks or chunks[0] < max(scheduled, dispatch) - 1e-6 or
                        any(b < a for a, b in zip(chunks, chunks[1:]))):
                    raise ValueError("missing or inconsistent timestamps")
                samples.append({"ttft": (chunks[0] - scheduled) * 1000,
                                "tpot": ((chunks[-1] - chunks[0]) * 1000 / (tokens - 1)
                                         if tokens > 1 else None),
                                "class": str(row.get("class", "unclassified"))})
                single_chunk += int(tokens > 1 and len(chunks) == 1)
                output_tokens += tokens
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                invalid += 1
    expected = meta.get("count")
    complete = (bool(samples) and not failed and not invalid and
                (expected is None or total == expected) and
                not meta.get("errors", 0) and not meta.get("profile_errors", []))
    match = re.match(r"^(.*)-r(\d+)$", path.parent.name)
    policy = match.group(1) if match else path.parent.name
    seconds = meta.get("seconds")
    seconds = number(seconds) if seconds is not None else None
    kind = meta.get("measurement", "unknown")
    return {"path": path, "session": path.parent.parent, "run": path.parent.name,
            "policy": policy, "kind": kind, "meta_present": meta_file.exists(),
            "complete": complete, "total": total, "failed": failed, "invalid": invalid,
            "expected": expected, "samples": samples, "stats": summarize(samples),
            "seconds": seconds, "tokens_s": (output_tokens / seconds if complete and seconds and seconds > 0 else None),
            "single_chunk": single_chunk}


def fmt(value):
    return "N/A" if value is None else "%.3f" % value


def stat_line(name, count, stats):
    return "%-15s %-9s " % (name, count) + " ".join("%10s" % fmt(stats[k]) for k in METRICS)


def median_stats(items):
    return {key: statistics.median([s[key] for s in items if s[key] is not None])
            if any(s[key] is not None for s in items) else None for key in METRICS}


def print_report(runs):
    print("=== BEGIN LATENCY MEAN REPORT ===")
    print("Unit: ms. Mean = arithmetic mean over successful requests, not token-weighted.")
    print("TTFT: scheduled arrival -> first content. TPOT: (last-first content)/(output_tokens-1).")
    print("P50/P95 are request percentiles. Failed/invalid rows are excluded and counted.")
    sessions = defaultdict(list)
    for run in runs:
        sessions[(run["session"], run["kind"])].append(run)
    header = "%-15s %-9s " % ("run", "ok/total") + " ".join("%10s" % key for key in METRICS)
    for (session, kind), group in sorted(sessions.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        print("\nSESSION: %s | measurement=%s" % (session.name, kind))
        print(header)
        for run in sorted(group, key=lambda r: r["run"]):
            print(stat_line(run["run"], "%d/%d" % (len(run["samples"]), run["total"]), run["stats"]))
            notes = []
            if not run["complete"]:
                notes.append("INCOMPLETE: excluded from repeat summary")
            if not run["meta_present"]:
                notes.append("measurement.json missing: experiment type and completeness unverified")
            if run["expected"] is not None and run["expected"] != run["total"]:
                notes.append("expected=%s, found=%s" % (run["expected"], run["total"]))
            if run["failed"] or run["invalid"]:
                notes.append("failed=%d, invalid=%d" % (run["failed"], run["invalid"]))
            if run["stats"]["tpot_n"] != len(run["samples"]):
                notes.append("TPOT samples=%d; one-token outputs excluded" % run["stats"]["tpot_n"])
            if run["single_chunk"]:
                notes.append("multi-token outputs in one content chunk=%d; TPOT reflects delivery chunks" % run["single_chunk"])
            if notes:
                print("  " + "; ".join(notes))
        # Unknown experiment types and damaged/partial runs never enter a policy summary.
        valid = [r for r in group if r["complete"] and r["kind"] in ("performance", "profile")]
        policies = sorted({r["policy"] for r in valid}, key=lambda p: ({"rr": 0, "jsq": 1, "kv": 2}.get(p, 99), p))
        print("\nPOLICY SUMMARY: median of per-run statistics, not pooled request percentiles.")
        print(header.replace("run            ", "policy         ", 1).replace("ok/total ", "runs     ", 1))
        for policy in policies:
            selected = [r for r in valid if r["policy"] == policy]
            print(stat_line(policy, "n=%d" % len(selected), median_stats([r["stats"] for r in selected])))
            values = [r["tokens_s"] for r in selected if r["tokens_s"] is not None]
            if values:
                print("  median output_tokens/s=%s" % fmt(statistics.median(values)))
        classes = sorted({s["class"] for r in valid for s in r["samples"] if s["class"] != "unclassified"},
                         key=lambda c: ({"SS": 0, "SL": 1, "LS": 2, "LL": 3}.get(c, 99), c))
        if classes:
            print("\nPER-CLASS: median of per-run class statistics. S/L = short/long input, then output.")
            print(header.replace("run            ", "policy/class   ", 1).replace("ok/total ", "runs     ", 1))
            for policy in policies:
                for cls in classes:
                    stats = [summarize([s for s in r["samples"] if s["class"] == cls])
                             for r in valid if r["policy"] == policy and any(s["class"] == cls for s in r["samples"])]
                    if stats:
                        print(stat_line(policy + "/" + cls, "n=%d" % len(stats), median_stats(stats)))
    print("\nNo inference about means was made from summary.csv. Original result files were not changed.")
    print("=== END LATENCY MEAN REPORT ===")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="results directory, session, run, or requests.jsonl")
    parser.add_argument("--include-profile", action="store_true", help="Also print profiler runs in separate groups")
    args = parser.parse_args(argv)
    roots = args.paths
    if not roots:
        roots = [Path.cwd() / "results"]
        if not roots[0].is_dir():
            roots = [Path(__file__).resolve().parent / "results"]
    try:
        paths = discover(roots)
        if not paths:
            raise ValueError("No requests.jsonl found. Run in routing-motivation or pass its results directory. summary.csv alone is insufficient.")
        runs, skipped = [], 0
        for path in paths:
            meta = path.parent / "measurement.json"
            kind = json.loads(meta.read_text(encoding="utf-8")).get("measurement") if meta.exists() else "unknown"
            if kind == "profile" and not args.include_profile:
                skipped += 1
                continue
            runs.append(read_run(path))
        if not runs:
            raise ValueError("Only profiler runs were found. Pass --include-profile to inspect them separately.")
        print_report(runs)
        print("Skipped profiler runs: %d. Warmup/profiler raw-data directories are not scanned." % skipped)
        return 0
    except (OSError, ValueError, TypeError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
