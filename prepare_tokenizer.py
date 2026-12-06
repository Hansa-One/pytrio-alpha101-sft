"""Download only the four frozen Qwen tokenizer files, not the 27B weights."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = '6e218df9c23850fe143662112737b1fcb62ee880'
MODEL = 'Qwen/Qwen3.8-27B'
TARGET = Path('work/qwen38-27b-tokenizer')


def fingerprints(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def main():
    config = json.loads(Path('examples/alpha-sft-27b-e1-run/config.json').read_text())
    expected = config['tokenizer']
    if config['model'] != MODEL or set(expected) != {'config.json', 'tokenizer_config.json', 'tokenizer.json', 'chat_template.jinja'}:
        raise ValueError('unexpected reference tokenizer')
    TARGET.parent.mkdir(exist_ok=True)
    if not TARGET.exists():
        with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
            stage = Path(tmp) / 'tokenizer'
            stage.mkdir()
            for name in expected:
                with urlopen(f'https://modelscope.cn/models/{MODEL}/resolve/{REVISION}/{name}', timeout=90) as src, (stage/name).open('xb') as dst:
                    shutil.copyfileobj(src, dst)
            if fingerprints(stage) != expected:
                raise ValueError('download fingerprint mismatch')
            stage.rename(TARGET)
    if fingerprints(TARGET) != expected:
        raise ValueError(f'existing tokenizer at {TARGET} differs; it was not overwritten')
    print(f'Verified {len(expected)} tokenizer files: {TARGET}')


if __name__ == '__main__':
    main()
