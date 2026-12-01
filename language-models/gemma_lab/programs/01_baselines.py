"""Run only development data; inspect outcomes before proposing any edit."""
import json
from pathlib import Path
from lab import generate, write

if __name__ == '__main__':
    rows = json.loads(Path('fit.json').read_text())
    ids = []
    for task in sorted({r['task'] for r in rows}):
        ids += [i for i, r in enumerate(rows) if r['task'] == task][:16]
    fit = generate('baseline_fit48_8k', ids=ids, max_tokens=8192)
    val = generate('baseline_validation128_8k', split='validation', max_tokens=8192)
    write('native_evidence/baselines.json', {'fit': fit, 'validation': val})
