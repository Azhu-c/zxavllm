#!/usr/bin/env python3
"""Export selected saved ranks as trace-only data, without rerunning inference.

Uses the installed Torch-NPU trace export branch after checking its parser list.
Fixes only the known finalize signal-handler signature, in this process/forked
workers. Does not edit installed packages or delete recorded FRAMEWORK/device
raw data. Native CANN export may recreate its own derived summary/timeline dirs.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
import time


def rank_of(directory):
    ranks = set()
    for file in directory.glob("profiler_info*.json"):
        value = json.loads(file.read_text(encoding="utf-8")).get("rank_id")
        if value is not None:
            ranks.add(int(value))
    if len(ranks) != 1:
        raise RuntimeError(f"Cannot identify one explicit rank_id in {directory}")
    return next(iter(ranks))


def verify_trace_branch(parser_config, constant):
    branch = constant.EXPORT_CHROME_TRACE
    parsers = parser_config.COMMON_CONFIG.get(constant.Text, {}).get(branch, [])
    db_parsers = parser_config.COMMON_CONFIG.get(constant.Db, {}).get(branch, [])
    names = [parser.__name__ for parser in parsers]
    if not names or db_parsers or any("db" in name.lower() for name in names):
        raise RuntimeError("Installed Torch-NPU does not expose the expected DB-free trace branch; stopped before export")
    if not any("TraceView" in name for name in names):
        raise RuntimeError("Installed parser list has no TraceView parser")
    return names


def patch_finalize(manager):
    original = manager.finalize
    parameters = list(inspect.signature(original).parameters.values())
    if len(parameters) != 1:
        return False  # A different/fixed signature: do not replace it speculatively.

    def signal_compatible(self, *signal_arguments):
        # SIGINT handlers receive (signum, frame); normal cleanup passes neither.
        return original(self)

    manager.finalize = signal_compatible
    return True


def export_one(directory, rank, exporter, constant, parser_names):
    framework = directory / "FRAMEWORK"
    devices = list(directory.glob("PROF*/device_*/data"))
    if not framework.is_dir() or not any(p.is_dir() and any(p.iterdir()) for p in devices):
        raise RuntimeError(f"R{rank}: recorded FRAMEWORK/device raw data not found; cannot recover a device trace from this directory")
    output = directory / "recovered.pt.trace.json"
    partial = directory / "recovered.partial.json"
    status_path = directory / "recovered-trace-status.json"
    if output.exists():
        raise RuntimeError(f"Refusing to replace existing recovered trace: {output}")
    if partial.exists():
        raise RuntimeError(f"Previous partial output exists: {partial}; inspect it before retrying")
    started = time.monotonic()
    status = {"rank": rank, "mode": "trace_only", "parsers": parser_names,
              "status": "running", "note": "No inference; CANN-derived exports may be recreated"}
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        futures = exporter.analyse(str(directory), analysis_type=constant.EXPORT_CHROME_TRACE,
                                  output_path=str(partial), max_process_number=1,
                                  export_type=[constant.Text])
        if not isinstance(futures, (list, tuple)) or len(futures) != 1:
            raise RuntimeError("Installed exporter did not return one verifiable parsing result")
        if futures[0].result() is not True:
            raise RuntimeError("Trace export did not finish successfully; partial output retained")
        if not partial.is_file() or not partial.stat().st_size:
            raise RuntimeError("Exporter reported success but no nonempty trace file was produced")
        partial.replace(output)
        status.update(status="success", elapsed_seconds=time.monotonic() - started,
                      output=output.name, output_bytes=output.stat().st_size)
    except BaseException as error:
        status.update(status="failed", error=repr(error), elapsed_seconds=time.monotonic() - started)
        raise
    finally:
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"R{rank} 时间线导出成功：{output} ({output.stat().st_size / 1024**2:.1f} MiB)", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, nargs="?", default=Path("results/p_full"))
    parser.add_argument("--run", default="jsq-r1")
    parser.add_argument("--ranks", default="0", help="One rank, comma-separated ranks, or all; default 0")
    args = parser.parse_args()
    run = args.session.resolve() / args.run
    directories = sorted(p for p in (run / "profiler").glob("*ascend_pt") if p.is_dir())
    if not directories:
        parser.error("No recorded profiler worker directories in " + str(run))
    by_rank = {}
    for directory in directories:
        rank = rank_of(directory)
        if rank in by_rank:
            parser.error(f"More than one recorded collection for rank {rank}; select one manually")
        by_rank[rank] = directory
    wanted = sorted(by_rank) if args.ranks == "all" else list(dict.fromkeys(int(v) for v in args.ranks.split(",")))
    if any(rank not in by_rank for rank in wanted):
        parser.error(f"Requested ranks not present; available: {sorted(by_rank)}")
    print(f"只恢复 {args.run} 的 rank {wanted}；不会启动模型。请先确认原 report 进程已经退出。", flush=True)
    print("加载服务器已安装的 Torch-NPU；只导出时间线，设备原始数据转换仍可能耗时。", flush=True)
    from torch_npu.profiler.analysis._npu_profiler import NpuProfiler
    from torch_npu.profiler.analysis.prof_common_func._constant import Constant
    from torch_npu.profiler.analysis.prof_common_func._task_manager import ConcurrentTasksManager
    from torch_npu.profiler.analysis.prof_config._parser_config import ParserConfig
    names = verify_trace_branch(ParserConfig, Constant)
    if "analysis_type" not in inspect.signature(NpuProfiler.analyse).parameters:
        raise RuntimeError("Installed exporter has a different interface; stopped before export")
    patched = patch_finalize(ConcurrentTasksManager)
    print("实际解析分支：" + ", ".join(names), flush=True)
    print(f"中断回调参数兼容修正：{patched}（仅当前进程及其 fork 子进程；不改安装文件）", flush=True)
    for index, rank in enumerate(wanted, 1):
        print(f"[{index}/{len(wanted)}] 开始 R{rank}: {by_rank[rank]}", flush=True)
        export_one(by_rank[rank], rank, NpuProfiler, Constant, names)
    print("可在公司环境的 MindStudio Insight 中导入上面的 recovered.pt.trace.json。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("解析已中断；记录的原始数据保留，不将 partial 文件标为成功。", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
