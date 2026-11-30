#!/usr/bin/env python3
"""Check vLLM --save-detailed lengths against the frozen Azure request order."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare import lengths

ROOT = Path(__file__).resolve().parent


def verify(result, rows):
    expected_input = [r['prompt_len'] for r in rows]
    expected_output = [r['output_len'] for r in rows]
    n = len(rows)
    actual_input = result.get('input_lens', [])
    actual_output = result.get('output_lens', [])
    errors = result.get('errors', [])
    failed_requests = [(i + 1, str(e)[:200]) for i, e in enumerate(errors) if e]
    input_bad = [i + 1 for i, (a, b) in enumerate(zip(actual_input, expected_input)) if a != b]
    output_bad = [i + 1 for i, (a, b) in enumerate(zip(actual_output, expected_output)) if a != b]
    input_delta = Counter(a - b for a, b in zip(actual_input, expected_input)
                          if isinstance(a, (int, float)))
    passed = (result.get('completed') == n and result.get('failed', 0) == 0
              and len(actual_input) == n and len(actual_output) == n and len(errors) == n
              and not failed_requests and not input_bad and not output_bad)
    report = dict(passed=passed, expected_requests=n, completed=result.get('completed'),
                  failed=result.get('failed'), input_length_entries=len(actual_input),
                  output_length_entries=len(actual_output), error_entries=len(errors),
                  input_mismatch_count=len(input_bad), output_mismatch_count=len(output_bad),
                  input_mismatch_first_rows=input_bad[:10], output_mismatch_first_rows=output_bad[:10],
                  request_errors=failed_requests[:10],
                  input_actual_minus_expected_most_common=input_delta.most_common(5),
                  expected_input_tokens=sum(expected_input), expected_output_tokens=sum(expected_output))
    if not passed:
        report['hint'] = ('Keep --disable-shuffle, --custom-output-len -1, --ignore-eos and '
                          '--save-detailed. Verify the model/tokenizer/chat-template settings; '
                          'the proxy must forward SSE usage.prompt_tokens and completion_tokens. '
                          'A constant input deficit equal to template overhead can indicate missing usage.')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    p.add_argument('--lengths', type=Path, default=ROOT / 'lengths.jsonl')
    p.add_argument('--num-prompts', type=int, default=10000)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if not 1 <= args.num_prompts <= 10000:
        p.error('--num-prompts must be between 1 and 10000')
    rows = lengths(args.lengths)[:args.num_prompts]
    result = json.loads(args.result.read_text(encoding='utf-8'))
    report = verify(result, rows)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    print(encoded, end='')
    if args.output:
        args.output.write_text(encoded, encoding='utf-8')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
