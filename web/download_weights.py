"""Download the original upstream checkpoints and verify their SHA-256."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
SOURCES = {
    'grounding-dino-tiny': 'https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/',
    'dinov2-small': 'https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/',
    'sam2.1_t.pt': 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt',
    'mobilenet_v3_large-5c1a4163.pth': 'https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth',
}
HEADS = {'tksh_state.pt', 'rq_state.pt'}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(weights, include_dinov2):
    for line in (ROOT / 'CHECKSUMS.sha256').read_text(encoding='ascii').splitlines():
        expected, filename = line.split()
        relative = Path(filename).relative_to('weights')
        if relative.parts[0] == 'dinov2-small' and not include_dinov2:
            continue
        target = weights / relative
        if target.is_file() and sha256(target) == expected:
            print(f'OK {relative.as_posix()}')
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        if relative.name in HEADS:
            content = (ROOT / filename).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'Некорректная контрольная сумма: {filename}')
            target.write_bytes(content)
            print(f'OK {relative.as_posix()}')
            continue

        first = relative.parts[0]
        url = SOURCES[first] + (relative.name if len(relative.parts) > 1 else '')
        print(f'Загрузка {relative.as_posix()}', flush=True)
        with NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as staged:
            staged_path = Path(staged.name)
            try:
                with urlopen(url, timeout=60) as response:
                    while chunk := response.read(1024 * 1024):
                        staged.write(chunk)
                staged.close()
                if sha256(staged_path) != expected:
                    raise ValueError(f'Некорректная контрольная сумма: {filename}')
                os.replace(staged_path, target)
            finally:
                staged.close()
                staged_path.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    parser.add_argument('--with-dinov2', action='store_true')
    args = parser.parse_args()
    prepare(args.weights, args.with_dinov2)
