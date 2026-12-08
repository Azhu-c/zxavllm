#!/usr/bin/env python3
"""检查同一条记录的 Out 非空且 Freeze=False；只打印“有”或“没有”，不写结果文件。"""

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


def has_dyntralb_out(lines):
    for line in lines:
        for match in ACTION.finditer(ANSI.sub("", line)):
            if match["freeze"].lower() != "false":
                continue
            try:
                out = json.loads(match["out"])
            except ValueError:
                continue
            if isinstance(out, list) and out:
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="日志文件路径；使用 - 从标准输入读取")
    args = parser.parse_args()
    try:
        if args.log == "-":
            found = has_dyntralb_out(sys.stdin)
        else:
            with open(args.log, "r", encoding="utf-8-sig", errors="replace") as handle:
                found = has_dyntralb_out(handle)
    except OSError as error:
        print(f"读取日志失败：{error}", file=sys.stderr)
        return 2
    print("有" if found else "没有")
    return 0


if __name__ == "__main__":
    sys.exit(main())
