"""Synthetic candidate sets for pipeline testing: TMR-VAE decoded motions + injected artefacts."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, '.')
from rbon.prompts import build_prompt_set
from rbon.tmr import TMRScorer
out = sys.argv[1]; n_p = int(sys.argv[2]); os.makedirs(out, exist_ok=True)
ps = build_prompt_set('/tmp/h3d/texts', '/home/claude/ext/HumanML3D/HumanML3D/test.txt')[:n_p]
json.dump(ps, open(f'{out}/prompts.json', 'w'))
tm = TMRScorer('/home/claude/ext/evals/motius-evaluator-universal-smplh-joints66')
rng = np.random.default_rng(0); torch.manual_seed(0)
for p in ps:
    for v in ['clean', 'typo', 'dropout', 'conflict']:
        z = tm.encode_text([p['texts'][v]])
        z = z + 0.6 * torch.randn(8, z.shape[1]) * z.std()
        J = tm.decode(z, 120)
        for c in range(8):
            if rng.random() < 0.35:   # foot sliding artefact
                J[c][:, [7, 8, 10, 11], 0] += np.linspace(0, rng.uniform(0.3, 1.0), 120)[:, None]
            if rng.random() < 0.25:   # jitter artefact
                J[c] += rng.normal(0, 0.015, J[c].shape)
        np.savez_compressed(f"{out}/p{p['pid']:03d}_{v}.npz", joints=J.astype(np.float32))
print('ok', len(ps))
