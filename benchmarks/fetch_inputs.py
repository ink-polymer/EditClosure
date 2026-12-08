"""Fetch or verify the exact public input subset used by the comparisons."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MANIFEST = Path(__file__).with_name('inputs.json')


def verify_inputs(directory, download=False):
    entries = json.loads(MANIFEST.read_text())
    for relative, spec in entries.items():
        path = directory / relative
        if path.is_file():
            payload = path.read_bytes()
        elif download:
            with urlopen(spec['url'], timeout=90) as response:
                payload = response.read()
        else:
            raise FileNotFoundError(path)
        if sha256(payload).hexdigest() != spec['sha256']:
            raise ValueError(f'Public input differs from the pinned bytes: {relative}')
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
                temporary.write(payload)
            Path(temporary.name).replace(path)
    for name in ('statebench', 'statebench-rendered', 'reviseqa'):
        expected = {relative for relative in entries if relative.startswith(name + '/')}
        observed = {str(path.relative_to(directory)) for path in (directory/name).iterdir() if path.is_file()}
        if observed != expected:
            raise ValueError(f'Unexpected file set in {name}: {sorted(expected ^ observed)}')
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    entries = verify_inputs(args.data_dir, download=True)
    print(f'Verified {len(entries)} public source files')


if __name__ == '__main__':
    main()
