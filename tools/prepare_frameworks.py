"""Restore the exact BiomedCoOp runtime sources and apply the CMSR Dassl changes."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d'
URL = f'https://codeload.github.com/HealthX-Lab/BiomedCoOp/zip/{COMMIT}'
FOLDERS = ('Dassl.pytorch', 'open_clip')
EXPECTED = 'dde6b97a82d3bfc1f3f03766aa99917601d62039a73efb86aefcb66cb00657ad'


def runtime(name):
    return (name in ('Dassl.pytorch/LICENSE', 'open_clip/LICENSE', 'open_clip/__init__.py',
                     'open_clip/src/__init__.py') or
            (name.startswith('Dassl.pytorch/dassl/') and name.endswith('.py')) or
            (name.startswith('open_clip/src/open_clip/') and name.endswith(('.py', '.json', '.gz'))))


def digest(root):
    h = hashlib.sha256()
    for folder in FOLDERS:
        for path in sorted((root / folder).rglob('*'), key=lambda p: p.as_posix()):
            name = path.relative_to(root).as_posix()
            if path.is_file() and runtime(name):
                data = path.read_bytes()
                if not name.endswith('.gz'):
                    data = data.replace(b'\r\n', b'\n')
                h.update(name.encode() + b'\0' + hashlib.sha256(data).digest())
    return h.hexdigest()


def main():
    if digest(ROOT) == EXPECTED:
        print('CMSR frameworks already verified.')
        return
    if any((ROOT / name).exists() for name in FOLDERS):
        raise SystemExit('Existing frameworks differ. Move both folders aside and retry.')
    if not shutil.which('git'):
        raise SystemExit('Install Git and reopen your terminal before running this script.')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        archive = stage / 'upstream.zip'
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open('wb') as f:
            shutil.copyfileobj(response, f)
        with zipfile.ZipFile(archive) as source:
            for entry in source.namelist():
                name = entry.removeprefix(f'BiomedCoOp-{COMMIT}/')
                if not runtime(name):
                    continue
                target = (stage / name).resolve()
                if not target.is_relative_to(stage) or '\\' in name or '..' in name.split('/'):
                    raise ValueError('Invalid upstream path')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(entry))
        patch = (ROOT / 'tools/dassl.patch').read_bytes().replace(b'\r\n', b'\n')
        subprocess.run(['git', 'apply', '--no-index', '--whitespace=nowarn', '-'],
                       input=patch, cwd=stage, check=True)
        if digest(stage) != EXPECTED:
            raise SystemExit('Framework verification failed; nothing installed.')
        for name in FOLDERS:
            (stage / name).rename(ROOT / name)
    print('CMSR frameworks installed and verified.')


if __name__ == '__main__':
    main()
