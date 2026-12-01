#!/usr/bin/env python3
"""Read one existing run and check for a late-started request / rank drain tail.

Standard library only; does not start services, load a model, or write files.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys


def records(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def inspect(run):
    meta = json.loads((run / "measurement.json").read_text(encoding="utf-8"))
    start, end = meta["window_start_wall_ns"], meta["window_end_wall_ns"]
    snapshots = sorted((row for path in (run / "observations").glob("state-*.jsonl")
                        for row in records(path) if start <= row["wall_ns"] <= end),
                       key=lambda row: row["wall_ns"])
    assigned = Counter(row["rank"] for path in (run / "observations").glob("route-*.jsonl")
                       for row in records(path) if start <= row["wall_ns"] <= end)
    last_running = {}
    last_full_interval_end = None
    for index, snapshot in enumerate(snapshots):
        for rank in snapshot["ranks"]:
            if rank["running_count"] > 0:
                last_running[rank["rank"]] = (snapshot["wall_ns"] - start) / 1e9
        if snapshot["ranks"] and all(rank["running_count"] > 0 for rank in snapshot["ranks"]):
            last_full_interval_end = snapshots[index + 1]["wall_ns"] if index + 1 < len(snapshots) else end
    requests = [row for row in records(run / "requests.jsonl")
                if not row.get("error") and row.get("content_chunk_s")]
    requests.sort(key=lambda row: row["finish_s"], reverse=True)
    print(f"RUN {run.name}: completion={meta['seconds']:.3f}s; successful requests={len(requests)}/{meta['count']}")
    if last_running:
        print("Last observed RUNNING time per rank (s from measurement start):")
        print("  " + " | ".join(f"R{rank}: n={assigned[rank]}, last~{time:.2f}s"
                                  for rank, time in sorted(last_running.items())))
        earliest = min(last_running, key=last_running.get)
        latest = max(last_running, key=last_running.get)
        print(f"Earliest observed drain: R{earliest}; latest: R{latest}; "
              f"last-RUNNING gap~{last_running[latest] - last_running[earliest]:.2f}s")
    else:
        print("Rank state samples unavailable; rank drain order is unknown.")
    if last_full_interval_end is not None:
        print(f"Suffix after the last all-ranks-active sample interval~{(end - last_full_interval_end) / 1e9:.2f}s")
    print("Last three completed requests (first/last content times are seconds from start):")
    print("request_id                   first(s)   last(s)  output   TPOT(ms)")
    for row in requests[:3]:
        chunks = row["content_chunk_s"]
        tokens = row["output_tokens"]
        tpot = f"{(chunks[-1] - chunks[0]) * 1000 / (tokens - 1):.3f}" if tokens > 1 else "N/A"
        print(f"{str(row['id']):28} {chunks[0]:8.3f} {chunks[-1]:9.3f} {tokens:7} {tpot:10}")
    print("Rank times are sampled observations; this report does not measure attention bubbles.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing run directory, e.g. results/azure8/kv-r3")
    args = parser.parse_args()
    try:
        inspect(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
