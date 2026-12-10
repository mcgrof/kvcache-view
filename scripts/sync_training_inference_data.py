#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render the browser's data object from the downloadable source JSON.

Run from any directory, then format training-inference-data.js with Prettier.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
payload = json.loads((ROOT / 'data/training-inference/observations.json').read_text())
(ROOT / 'training-inference-data.js').write_text(
    '// SPDX-License-Identifier: MIT\n'
    '// Generated from data/training-inference/observations.json; run scripts/sync_training_inference_data.py.\n'
    'const trainingInferenceData = ' + json.dumps(payload, indent=4) + '\n'
    "if (typeof module !== 'undefined') module.exports = trainingInferenceData\n"
)
