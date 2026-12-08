#!/usr/bin/env python3
"""输出 Out 非空且 Freeze=False 的日志内容与行号；无匹配打印“没有”，不写结果文件。"""

import argparse
import json
import re
import sys


ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
VERSION = "check_dyntralb_out 2.0"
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
    count = 0
    for line_number, line in enumerate(lines, 1):
        if not has_dyntralb_out((line,)):
            continue
        # 保留日志文字；清除颜色、隐藏、清屏指令，转义回车等控制字符，避免终端吞掉内容。
        text = ANSI.sub("", line).rstrip("\r\n")
        visible = "".join(char if char == "\t" or ord(char) >= 32 and ord(char) != 127
                          else f"\\x{ord(char):02x}" for char in text)
        prefix = "有\n" if count == 0 else ""
        # 首次判定与对应日志在同一次 print 中输出，并立即刷新。
        print(f"{prefix}[行 {line_number}] {visible}", flush=True)
        count += 1
    if count:
        print(f"共匹配 {count} 行", flush=True)
    else:
        print("没有", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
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
