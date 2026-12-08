"""Validate the production receipt's identity and complete file inventory."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate(root, clip_id, attempt, manifest_sha256, dependencies_sha256):
    root = Path(root)
    receipt = json.loads((root / 'receipt.json').read_text())
    expected = {'clip_id': clip_id, 'attempt': attempt,
                'manifest_sha256': manifest_sha256,
                'dependencies_sha256': dependencies_sha256}
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f'receipt identity mismatch: {key}')
    if type(receipt.get('exit_status')) is not int:
        raise ValueError('invalid exit status')
    actual = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('symlink in result')
        if path.is_file() and path.name != 'receipt.json':
            actual[str(path.relative_to(root))] = sha256(path)
    if actual != receipt.get('files_sha256'):
        raise ValueError('receipt file hash mismatch')
    return receipt
