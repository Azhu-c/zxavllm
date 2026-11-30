#!/usr/bin/env python3
"""Materialize the frozen Azure confirmation lengths for a local Qwen tokenizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import struct

ROOT = Path(__file__).resolve().parent
EXPECTED = 'a56448cdc821ed601c37b8369c2d2d713101e98edaa0de00c450dcfd916fc2d5'
FILENAME = 'azure2024_conversation_confirmation_10000_qwen3_chat.jsonl'
WORDS = ('red blue green sky sun moon tree leaf road path lake river stone sand '
         'book page pen desk chair room door wall floor light day night time '
         'data model token cache queue input output value state step load').split()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def lengths(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 10000, 'Expected the frozen 10000-request confirmation cohort'
    h = hashlib.sha256()
    for field in ['prompt_len', 'output_len']:
        for r in rows:
            assert type(r[field]) is int and r[field] > 0
            h.update(struct.pack('<q', r[field]))
    assert h.hexdigest() == EXPECTED, 'Ordered prompt/output lengths differ from the CPU cohort'
    assert rows[0]['source_row'] == 3363567 and rows[-1]['source_row'] == 8605900
    assert all(r['output_len'] > 1000 for r in rows)
    assert len({r['source_row'] for r in rows}) == 10000
    return rows


def fingerprint(directory):
    files = ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json']
    result = {name: sha(directory / name) for name in files if (directory / name).is_file()}
    if not {'tokenizer.json', 'tokenizer_config.json'} <= result.keys():
        raise ValueError('TOKENIZER_PATH must contain tokenizer.json and tokenizer_config.json')
    return result


def tokenizer_functions(directory, kwargs, renderer):
    if renderer in ['auto', 'transformers']:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            if renderer == 'transformers':
                raise
        else:
            tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
            def render(text):
                return tok.apply_chat_template([{'role': 'user', 'content': text}],
                                               add_generation_prompt=True, tokenize=False, **kwargs)
            def ids(text):
                return tok.encode(text, add_special_tokens=False)
            return render, ids, 'transformers.AutoTokenizer'
    from tokenizers import Tokenizer
    from jinja2 import StrictUndefined
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    tok = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    config = json.loads((directory / 'tokenizer_config.json').read_text(encoding='utf-8'))
    path = directory / 'chat_template.jinja'
    source = path.read_text(encoding='utf-8') if path.is_file() else config['chat_template']
    if isinstance(source, list):
        source = {x['name']: x['template'] for x in source}
    if isinstance(source, dict):
        source = source['default']
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, undefined=StrictUndefined)
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    template = env.from_string(source)
    def render(text):
        return template.render(messages=[{'role': 'user', 'content': text}], tools=None,
                               add_generation_prompt=True, **kwargs)
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids
    return render, ids, 'tokenizers + Jinja2 (Qwen text template)'


def make_prompt(row, target, ids, words):
    identifier = hashlib.sha256(('azure2024-conv-confirmation-source-row-' + str(row['source_row'])).encode()).hexdigest()[:32]
    prefix = identifier + '. Continue writing in English using these reference words:'
    rng = random.Random(202611300000 + row['source_row'])
    budget = target - len(ids(prefix))
    if budget < 0:
        raise ValueError('Prompt target is shorter than the unique-prefix text')
    body = [' ' + rng.choice(words) for _ in range(budget)]
    prompt = prefix + ''.join(body)
    actual = len(ids(prompt))
    while actual > target and body:
        del body[-max(1, actual-target):]
        prompt = prefix + ''.join(body)
        actual = len(ids(prompt))
    if actual < target:
        prompt += ' x' * (target-actual)
    if len(ids(prompt)) != target:
        raise ValueError('Cannot synthesize the exact raw prompt length')
    return prompt


def metadata_path(output):
    return output.with_name(output.name + '.metadata.json')


def check(args, rows):
    m = json.loads(metadata_path(args.output).read_text(encoding='utf-8'))
    assert m['ordered_lengths_sha256'] == EXPECTED
    assert m['lengths_file_sha256'] == sha(args.lengths)
    assert m['jsonl_sha256'] == sha(args.output), 'JSONL checksum mismatch'
    assert m['tokenizer_files'] == fingerprint(args.tokenizer_dir), (
        'The server tokenizer differs. Regenerate with prepare.py --tokenizer-dir "$TOKENIZER_PATH" first.')
    assert m['records'] == len(rows)
    print(json.dumps({'passed': True, 'records': len(rows), 'jsonl_sha256': m['jsonl_sha256'],
                      'chat_template_kwargs': m['chat_template_kwargs']}))


def convert(args, rows):
    kwargs = json.loads(args.chat_template_kwargs)
    assert isinstance(kwargs, dict)
    before = fingerprint(args.tokenizer_dir)
    render, ids, renderer = tokenizer_functions(args.tokenizer_dir, kwargs, args.renderer)
    overheads = {len(ids(render(s)))-len(ids(s)) for s in ['hello', ' x', 'red blue', '']}
    if len(overheads) != 1:
        raise ValueError('Template overhead is content dependent; this converter requires a Qwen single-user text template')
    overhead = overheads.pop()
    words = [w for w in WORDS if len(ids(' '+w)) == 1]
    assert len(words) >= 16 and len(ids(' x')) == 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.part')
    first_blocks = set()
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as f:
            for i, r in enumerate(rows, 1):
                prompt = make_prompt(r, r['prompt_len']-overhead, ids, words)
                wrapped = ids(render(prompt))
                assert len(wrapped) == r['prompt_len'], ('Chat length mismatch', i)
                first = tuple(wrapped[:16])
                assert first not in first_blocks, ('Duplicate first prefix block', i)
                first_blocks.add(first)
                f.write(json.dumps({'prompt': prompt, 'output_tokens': r['output_len']},
                                   ensure_ascii=False, separators=(',', ':')) + '\n')
                if i % 1000 == 0:
                    print(f'Built and token-checked {i}/10000', flush=True)
        with temporary.open(encoding='utf-8') as f:
            count = 0
            for count, line in enumerate(f, 1):
                d = json.loads(line)
                assert set(d) == {'prompt', 'output_tokens'}
                assert isinstance(d['prompt'], str) and '\ufffd' not in d['prompt']
                assert '<|im_start|>' not in d['prompt']
                assert type(d['output_tokens']) is int and d['output_tokens'] == rows[count-1]['output_len']
        assert count == 10000
        assert before == fingerprint(args.tokenizer_dir), 'Tokenizer changed during conversion'
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    meta = dict(name='Azure2024 Conversation-long confirmation; Qwen chat adaptation',
        records=10000, source_cohort='eligible requests 10001-20000, source order',
        source_url='https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv',
        source_first_row=rows[0]['source_row'], source_last_row=rows[-1]['source_row'],
        ordered_lengths_sha256=EXPECTED, lengths_file_sha256=sha(args.lengths),
        prompt_text='New deterministic synthetic English text; Azure publishes lengths, not original prompts',
        input_length_policy='original prompt_len equals complete single-user chat input including generation prefix',
        arrival_policy='source timestamps retained in lengths.jsonl; benchmark controls saturated replay',
        tokenizer_files=before, renderer=renderer, chat_template_kwargs=kwargs,
        chat_template_overhead_tokens=overhead,
        prompt_tokens=dict(mean=sum(r['prompt_len'] for r in rows)/10000,
                           min=min(r['prompt_len'] for r in rows), max=max(r['prompt_len'] for r in rows)),
        output_tokens=dict(mean=sum(r['output_len'] for r in rows)/10000,
                           min=min(r['output_len'] for r in rows), max=max(r['output_len'] for r in rows)),
        max_input_plus_output_tokens=max(r['prompt_len']+r['output_len'] for r in rows),
        validation=dict(all_10000_chat_token_counts_checked=True, all_10000_schema_and_order_checked=True,
                        distinct_first_16_token_blocks=len(first_blocks), hardware_serving_executed=False),
        jsonl_file=args.output.name, jsonl_bytes=args.output.stat().st_size, jsonl_sha256=sha(args.output))
    metadata_path(args.output).write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lengths', type=Path, default=ROOT/'lengths.jsonl')
    p.add_argument('--tokenizer-dir', type=Path, default=ROOT/'tokenizer')
    p.add_argument('--output', type=Path, default=ROOT/'data'/FILENAME)
    p.add_argument('--renderer', choices=['auto','transformers','jinja'], default='auto')
    p.add_argument('--chat-template-kwargs', default='{}')
    p.add_argument('--check', action='store_true', help='Verify frozen lengths, dataset hash and server tokenizer fingerprint')
    args = p.parse_args()
    args.tokenizer_dir = args.tokenizer_dir.resolve()
    frozen = lengths(args.lengths)
    check(args, frozen) if args.check else convert(args, frozen)
