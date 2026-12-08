#!/usr/bin/env python3
"""输出 Out 非空且 Freeze=False 的所有原始日志行；无匹配打印“没有”，不写结果文件。"""

import argparse
import json
import re
import sys


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ACTION = re.compile(
    r"\bOut\s*[:=]\s*(?P<out>\[[^\]\r\n]*\])"
    r"(?:(?!\bOut\s*[:=]|\bDP\d+\s*\||\bFreeze\s*[:=])[^\r\n])*?"
    r"\bFreeze\s*[:=]\s*(?P<freeze>True|False)\b",
    re.IGNORECASE,
)


def iter_dyntralb_out(lines):
    for line in lines:
        for match in ACTION.finditer(ANSI.sub("", line)):
            if match["freeze"].lower() != "false":
                continue
            try:
                out = json.loads(match["out"])
            except ValueError:
                continue
            if isinstance(out, list) and out:
                yield line
                break  # 同一物理行即使有多条匹配记录，也只输出一次。


def has_dyntralb_out(lines):
    return next(iter_dyntralb_out(lines), None) is not None


def print_dyntralb_out(lines):
    found = False
    for line in iter_dyntralb_out(lines):
        if not found:
            print("有")
            found = True
        sys.stdout.write(line)
        if not line.endswith("\n"):
            sys.stdout.write("\n")
    if not found:
        print("没有")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="日志文件路径；使用 - 从标准输入读取")
    args = parser.parse_args()
    try:
        if args.log == "-":
            print_dyntralb_out(sys.stdin)
        else:
            with open(args.log, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                print_dyntralb_out(handle)
    except OSError as error:
        print(f"读取日志失败：{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
