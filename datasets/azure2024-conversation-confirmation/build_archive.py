#!/usr/bin/env python3
"""Build the offline server payload; scripts and length provenance stay outside."""
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'azure2024_conversation_confirmation_10000.tar.gz'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    payload = sorted(f for directory in ['data', 'tokenizer']
                     for f in (ROOT / directory).rglob('*') if f.is_file())
    assert len(payload) == 7, [f.name for f in payload]
    with ARCHIVE.open('wb') as raw:
        with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=9) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for f in payload:
                    info = archive.gettarinfo(str(f), arcname=str(f.relative_to(ROOT)))
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ''
                    info.mode = 0o644
                    with f.open('rb') as handle:
                        archive.addfile(info, handle)
    included = sorted([ARCHIVE, *payload, ROOT/'lengths.jsonl', ROOT/'source.json'])
    (ROOT/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(ROOT)}\n' for f in included), encoding='utf-8')
    with tarfile.open(ARCHIVE, mode='r:gz') as archive:
        assert len(archive.getmembers()) == len(payload)
        for member in archive:
            expected = sha(ROOT / member.name)
            h = hashlib.sha256()
            with archive.extractfile(member) as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            assert h.hexdigest() == expected, member.name
    print(json.dumps(dict(archive=ARCHIVE.name, archive_bytes=ARCHIVE.stat().st_size,
                          archive_sha256=sha(ARCHIVE), entries=len(payload),
                          all_archive_member_hashes_verified=True)))


if __name__ == '__main__':
    main()
