#!/usr/bin/env python3
"""按 DP 统计日志中 kv_pct >=85/90/95% 的 step 个数，仅输出终端。

Python 3.9+，仅标准库，无需 analyze_dp_load.py 或第三方库。
用法：python -u count_kv_pct_steps.py decoder.log [--ranks 8]

按 DP + 显式 run（否则日志进程 PID）+ wave（缺省0）+ step 去重。
同一步优先 phase=before_step；同优先级取日志中最后一条，包含无效值。
unavailable/无效值不计入有效 step；无显式 step 的记录不推测关联。
阈值累计计数：95% 同时计入 >=85%、>=90%、>=95%。
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sys

THRESHOLDS = (Decimal(85), Decimal(90), Decimal(95))
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RECORD_START = re.compile(
    r"\([^\r\n()]*\bpid\s*=\s*\d+\)\s+(?:INFO|DEBUG|WARNING|WARN|ERROR|CRITICAL)\b"
)
KV = re.compile(r"\bkv_pct\s*[:=]\s*([^\s,|;\\]+)", re.I)
ATTR = re.compile(r"\b(run|wave|step|phase)\s*=\s*([^\s,|;\\]+)", re.I)
DP = re.compile(r"\bDP(\d+)\b", re.I)
PREFIX_DP = re.compile(r"\b(?:EngineCore|Worker)_DP(\d+)(?:_EP\d+)?\b", re.I)
PID = re.compile(r"\bpid\s*=\s*(\d+)\b", re.I)


def percentage(raw):
    try:
        value = Decimal(raw.rstrip("%"))
        return value if value.is_finite() and 0 <= value <= 100 else None
    except InvalidOperation:
        return None


def records(raw):
    """支持 ANSI 颜色及同一物理行中拼接的多条进程日志。"""
    text = ANSI.sub("", raw)
    starts = list(RECORD_START.finditer(text))
    if len(starts) < 2:
        yield text
    else:
        for index, start in enumerate(starts):
            end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
            yield text[start.start():end]


@dataclass
class Statistics:
    values: dict = field(default_factory=dict)
    ranks: set = field(default_factory=set)
    diagnostics: Counter = field(default_factory=Counter)

    def feed(self, raw):
        for text in records(raw):
            matches = list(KV.finditer(text))
            if not matches:
                continue
            self.diagnostics["kv_records"] += 1
            # DP 标记取自消息正文，避免把打印进程的 EngineCore_DP0 当作业务 DP。
            body = text.split("[step_kv_memory]", 1)[-1]
            dp = DP.search(body)
            if dp is None:
                dp = PREFIX_DP.search(text)
            if dp is None:
                self.diagnostics["missing_rank"] += 1
                continue
            rank = int(dp[1])
            self.ranks.add(rank)
            attrs = {name.lower(): value for name, value in ATTR.findall(body)}
            if not attrs.get("step", "").isdigit():
                self.diagnostics["missing_step"] += 1
                continue
            if "wave" in attrs and not attrs["wave"].isdigit():
                self.diagnostics["invalid_wave"] += 1
                continue
            pid = PID.search(text)
            scope = ("run", attrs["run"]) if "run" in attrs else ("pid", pid[1] if pid else "unknown")
            key = (rank, scope, int(attrs.get("wave", 0)), int(attrs["step"]))
            priority = int(attrs.get("phase", "").lower() == "before_step")
            value = percentage(matches[-1][1])
            old = self.values.get(key)
            if old is not None:
                self.diagnostics["duplicates"] += 1
            if old is None or priority >= old[0]:
                self.values[key] = (priority, value)

    def summary(self, expected_ranks=None):
        ranks = self.ranks | (set(range(expected_ranks)) if expected_ranks is not None else set())
        result = {rank: dict(steps=0, valid_steps=0, missing_steps=0, counts=[0, 0, 0])
                  for rank in sorted(ranks)}
        for (rank, _scope, _wave, _step), (_priority, value) in self.values.items():
            row = result[rank]
            row["steps"] += 1
            if value is None:
                row["missing_steps"] += 1
                continue
            row["valid_steps"] += 1
            for index, threshold in enumerate(THRESHOLDS):
                row["counts"][index] += value >= threshold
        return result


def positive_int(raw):
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="待统计日志")
    parser.add_argument("--ranks", type=positive_int, help="例如8，确保 DP0..DP7 无数据时也显示")
    args = parser.parse_args(argv)
    stats = Statistics()
    try:
        with args.log.open(encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                stats.feed(line)
    except OSError as error:
        parser.exit(2, f"无法读取日志：{error}\n")
    print(f"日志：{args.log}")
    print("按 DP + run/PID + wave + step 去重；优先 before_step，同优先级取最后一条。")
    print("三个阈值累计计数；无效/缺失值不当作0，无显式step的记录不计入。")
    print()
    print(f"{'Rank':<8}{'steps':>12}{'valid_kv':>12}{'missing_kv':>12}{'>=85%':>12}{'>=90%':>12}{'>=95%':>12}")
    for rank, row in stats.summary(args.ranks).items():
        print(f"{'DP' + str(rank):<8}{row['steps']:>12}{row['valid_steps']:>12}{row['missing_steps']:>12}"
              + "".join(f"{count:>12}" for count in row["counts"]))
    print("\nsteps=出现kv_pct字段的去重step数；valid_kv=有效数值step数；missing_kv=无效值step数。")
    details = stats.diagnostics
    print(f"kv_pct记录={details['kv_records']}，重复step记录={details['duplicates']}，"
          f"跳过无DP={details['missing_rank']}，无step={details['missing_step']}，无效wave={details['invalid_wave']}。")
    if not details["kv_records"]:
        print("未找到 kv_pct 字段。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
