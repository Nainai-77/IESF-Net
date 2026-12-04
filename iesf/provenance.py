"""Fail-closed provenance for derived artifacts. No research data are embedded."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from functools import lru_cache
from importlib.metadata import version, PackageNotFoundError

from .utils import load_json, save_json


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@lru_cache(maxsize=1)
def implementation():
    root = Path(__file__).resolve().parent
    files = {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob('*.py'))}
    deps = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'EMD-signal', 'torch', 'transformers', 'optuna', 'statsmodels', 'xgboost'):
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            deps[name] = None
    return digest({'code': files, 'dependencies': deps})


def signature(settings, inputs=()):
    return digest({'implementation': implementation(), 'settings': settings,
                   'inputs': [file_hash(p) for p in inputs]})


def write_manifest(path, key, outputs):
    save_json({'fingerprint': key, 'outputs': {Path(p).name: file_hash(p) for p in outputs}}, path)


def valid_manifest(path, key, outputs):
    try:
        m = load_json(path)
        return m['fingerprint'] == key and m['outputs'] == {Path(p).name: file_hash(p) for p in outputs}
    except (OSError, ValueError, KeyError, TypeError):
        return False


def require_manifest(path, key, outputs, stage):
    if not valid_manifest(path, key, outputs):
        raise RuntimeError(f'{stage}: stale, missing or altered derived artifacts. Re-run the stage in a fresh revision directory.')


def corpus_key(cfg):
    return signature(cfg['alignment'], [Path(cfg['paths']['raw_dir']) / 'documents.jsonl'])


def processed_key(cfg, market):
    from .data.prices import price_file
    raw = Path(cfg['paths']['raw_dir'])
    sections = {k: cfg[k] for k in ('alignment', 'text', 'pii', 'decomposition', 'reserve')}
    sections['market'] = {market: cfg['markets'][market]}
    interim = Path(cfg['paths']['interim_dir'])
    stages = [interim / 'corpus_manifest.json', interim / 'encoded' / 'verified_manifest.json',
              interim / 'pii' / 'actions_manifest.json', interim / 'pii' / 'action_source.json',
              interim / 'alignment' / f'{market}_document_alignment.manifest.json',
              interim / 'decomposition' / f'{market}_components.manifest.json']
    return signature(sections, [raw / 'documents.jsonl', price_file(raw, market), *stages])


def require_processed(cfg, market):
    p = Path(cfg['paths']['processed_dir']) / f'{market}.npz'
    require_manifest(p.with_suffix('.manifest.json'), processed_key(cfg, market), [p], 'build')
    return p


def ensure_run_context(cfg, market):
    """Prevent mixing tuning, forecast and checkpoint files from different inputs/configurations."""
    p = require_processed(cfg, market)
    root = Path(cfg['paths']['output_dir'])
    manifest = root / 'run_context' / f'{market}.json'
    key = signature({k: v for k, v in cfg.items() if k != 'paths'}, [p])
    if manifest.exists():
        if load_json(manifest).get('fingerprint') != key:
            raise RuntimeError(f'{market}: run context changed; use a new output_dir (do not mix old runs).')
    else:
        if any((root / kind / market).exists() for kind in ('tuning', 'forecasts', 'checkpoints')):
            raise RuntimeError(f'{market}: unverified old run artifacts; use a new output_dir.')
        save_json({'fingerprint': key}, manifest)
    return p
