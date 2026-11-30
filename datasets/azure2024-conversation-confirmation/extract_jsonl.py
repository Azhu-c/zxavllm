#!/usr/bin/env python3
"""Extract the first N JSONL records, preserving their exact bytes and order."""
import argparse
from itertools import islice
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(
        'data/azure2024_conversation_confirmation_10000_qwen3_chat.jsonl'))
    parser.add_argument('--output', type=Path, default=Path(
        'data/azure2024_conversation_confirmation_2000_qwen3_chat.jsonl'))
    parser.add_argument('--num', type=int, default=2000)
    args = parser.parse_args()
    if args.num < 1:
        parser.error('--num must be positive')
    if args.input.resolve() == args.output.resolve():
        parser.error('Input and output must be different files')

    with args.input.open('rb') as source:
        rows = list(islice(source, args.num))
    if len(rows) != args.num:
        parser.error(f'Input has only {len(rows)} records; expected {args.num}')
    for number, line in enumerate(rows, 1):
        try:
            json.loads(line)
        except (ValueError, UnicodeError) as error:
            parser.error(f'Invalid JSON at input line {number}: {error}')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as destination:
        destination.writelines(rows)
    print(f'Extracted {len(rows)} records to {args.output}')


if __name__ == '__main__':
    main()
