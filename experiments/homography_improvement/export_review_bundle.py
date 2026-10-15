"""Export small measured evidence, without videos, models or rejected runs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def main():
    base = ROOT / 'outputs/issue-20/paulista'
    sources = {
        'geometry': base / 'metrics/geometry_holdout.json',
        'identities_development': base / 'tracking_v2/metrics_audit_all.json',
        'identities_corrected': base / 'tracking_v2/metrics_original_corrected.json',
        'identities_second_clip': base / 'holdout_20min/metrics/tracking_holdout.json',
        'selection': base / 'tracking_v2/selection.json',
    }
    evidence = {}
    for name, path in sources.items():
        data = json.loads(path.read_text())
        if name in {'identities_development', 'identities_corrected'}:
            data = {k: v for k, v in data.items() if k in {'final', 'selected'}}
            if set(data) != {'final', 'selected'}:
                raise ValueError(f'Missing selected comparison in {path}')
        evidence[name] = {'source': str(path.relative_to(ROOT)),
                          'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'results': data}
    destination = Path(__file__).with_name('results')
    destination.mkdir(exist_ok=True)
    (destination / 'review_evidence.json').write_text(json.dumps({
        'scope': 'Sparse manual development references and a second interval of the same game; not a dense blind benchmark.',
        'evidence': evidence}, indent=2) + '\n')
    print(destination / 'review_evidence.json')

if __name__ == '__main__':
    main()
