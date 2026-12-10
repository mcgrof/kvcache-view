# Training for cheaper inference

`observations.json` is the source dataset for
`training-inference-efficiency.html`. Reviewed December 9, 2026. This is a
curated snapshot, not a live feed or a representative sample of all releases.
The page deliberately separates published training choices, calculated
historical cost optima, and the precision paper's fitted penalty curve.

Ratios describe training intensity. They do not measure efficiency at matched
quality. The dated plots have no regression or causal claim about model lifetime.
No private experimental results, unpublished data, or employer information are used.

## Evidence rules

- Use primary model cards, reports or author release notes for token and parameter
  counts. Store the specific section and date source when separate.
- Count pretraining tokens, not context length, dataset bytes or lifetime inference
  traffic. Mark lower bounds and corpus-size proxies explicitly. Corpus proxies
  are hidden from the MoE chart by default.
- Do not apply dense Chinchilla ratios to MoE as an optimum. Record both total and
  active counts. Retain phase-dependent active counts and conditional-memory
  parameters in the notes; those are not interchangeable with training FLOPs.
- Do not treat post-training updates as independent pretraining runs or silently
  transfer an older generation's token count to a new base.
- Training counts and sizes are nominal/rounded disclosures. The Llama 3.1 point
  is a 15T+ lower bound; Qwen3 is an approximately 36T family disclosure.
- The Beyond Chinchilla examples are Table 3's 7B, 30B and 70B reference-quality
  rows. They are dollar-cost optima under historical utilization assumptions,
  not observed savings or today's optimal ratios. The blue reference ratios are
  taken from that same table, not forced to equal the ~20 heuristic.
- Precision curves normalize Equation 2 at fixed parameter count to its 4-bit,
  D/N=20 value. The normalization cancels the model-size factor. They show extra
  loss, not total loss, and do not establish a KV-cache PTQ law.

## Updating

Edit `observations.json`, adding primary source URLs and a scope note with every
new point. Keep missing disclosures out of numerical plots. Update `reviewed_on`
and the page's review labels only after reviewing the dataset.

Run:

```sh
python scripts/sync_training_inference_data.py
npx --no-install prettier --write training-inference-data.js data/training-inference/observations.json
node --test training-inference-efficiency.test.js
```

The test checks unit conversions, the normalization against the original penalty
formula, Engram/active accounting, and equality between the download and chart data.
The page's selectors, checkbox, slider, source links, keyboard controls and mobile
layout also need browser verification after visual changes.
