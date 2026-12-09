#!/usr/bin/env python3
"""Parse Ascend rank profiles and report folders to import in MindStudio Insight."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def rank_folders(root: Path):
    if not root.is_dir():
        raise ValueError("采集目录不存在: %s" % root)
    if root.name.endswith("ascend_pt"):
        return [root]
    folders = sorted(path for path in root.rglob("*ascend_pt") if path.is_dir())
    if not folders:
        raise ValueError("没有找到 *_ascend_pt 数据目录: %s" % root)
    return folders


def import_files(folder: Path):
    output = folder / "ASCEND_PROFILER_OUTPUT"
    found = []
    trace = output / "trace_view.json"
    if trace.is_file() and trace.stat().st_size:
        found.append(trace)
    # analysis.db alone is not the primary Profiler DB used for import detection.
    for path in sorted(output.glob("ascend_pytorch_profiler*.db")):
        if path.is_file():
            with path.open("rb") as handle:
                if handle.read(16) == b"SQLite format 3\x00":
                    found.append(path)
    return found


def latest_run(profile_root: Path):
    candidates = [path for path in profile_root.glob("run_*") if path.is_dir()]
    if not candidates:
        raise ValueError("没有找到 run_* 目录: %s" % profile_root)
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def parse_profiles(root: Path, force=False, list_only=False, analyse=None):
    folders = rank_folders(root)
    print("采集目录:", root, flush=True)
    print("发现 %d 个 rank 采集目录。" % len(folders), flush=True)
    if not list_only and analyse is None and any(force or not import_files(folder) for folder in folders):
        try:
            from torch_npu.profiler.profiler import analyse as npu_analyse
        except ImportError as exc:
            raise ValueError(
                "当前 Python (%s) 无法导入 torch_npu.profiler。"
                "请在采集时使用的同一 Ascend Python/CANN 环境解析。" % sys.executable
            ) from exc
        analyse = npu_analyse
    failures = 0
    ready = 0
    for folder in folders:
        existing = import_files(folder)
        if list_only:
            print("%s %s" % ("[已有交付件]" if existing else "[待解析]", folder), flush=True)
            continue
        try:
            if force or not existing:
                print("正在解析:", folder, flush=True)
                analyse(str(folder))
            else:
                print("已有交付件，跳过解析:", folder, flush=True)
            outputs = import_files(folder)
            if not outputs:
                failures += 1
                print("未检测到 trace_view.json 或主 Profiler DB，请检查解析日志: %s/logs" % folder,
                      file=sys.stderr, flush=True)
                continue
            ready += 1
            for path in outputs:
                print("  交付件:", path, flush=True)
            print("  单 rank 导入目录:", folder, flush=True)
        except Exception as exc:
            failures += 1
            print("解析异常 %s: %s" % (folder, exc), file=sys.stderr, flush=True)
    if not list_only:
        print("\n检测到交付件 %d/%d 个 rank。" % (ready, len(folders)), flush=True)
        print("多 rank 查看：将同一模式的完整 rank 目录保留在一个父目录，导入该父目录。")
        print("例如 BL 导入 run_.../bl；不要把不同模式或不同运行混在一起。")
        print("交付件存在不等于数据内容完整；导入后仍应核对 rank 数和 NPU 时间线。")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("path", nargs="?", type=Path, help="本次 run、模式或 *_ascend_pt 目录")
    group.add_argument("--latest", action="store_true", help="解析 profile-root 下最近的 run_*")
    parser.add_argument("--profile-root", type=Path, default=Path("./profiling"))
    parser.add_argument("--force", action="store_true", help="已有 trace/主 DB 时也重新解析")
    parser.add_argument("--list-only", action="store_true", help="仅列出 rank 目录，不解析")
    args = parser.parse_args()
    root = latest_run(args.profile_root) if args.latest else args.path
    return parse_profiles(root.resolve(), force=args.force, list_only=args.list_only)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        raise SystemExit(2)
