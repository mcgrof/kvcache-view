// Node tests for the Cartridge Economics calculation model.
// Run with: npm test  (node --test cartridge-economics.test.js)

const test = require('node:test')
const assert = require('node:assert')
const fs = require('node:fs')
const path = require('node:path')

const E = require('./cartridge-economics.js')
const PRICING = require('./cartridge-pricing.js')

const MIB = 1024 * 1024

function closeTo(actual, expected, relTol = 1e-9) {
    assert.ok(
        Math.abs(actual - expected) <= Math.abs(expected) * relTol + 1e-12,
        `expected ${actual} to be close to ${expected}`,
    )
}

test('Qwen3-8B, 1B source tokens, 20x compression, BF16 corpus is 7,050,000 MiB', () => {
    const bytes = E.corpusBytes(1e9, 20, 141, 1.0, 1)
    assert.strictEqual(bytes / MIB, 7050000)
    assert.strictEqual(E.formatBytesBinary(bytes), '6.72 TiB')
})

test('sub-BF16 formats are labeled experimental projections unless measured', () => {
    for (const f of E.KV_FORMATS) {
        if (f.id === 'bf16') {
            assert.ok(!f.label.includes('experimental'), 'BF16 is paper-validated')
        } else if (f.measured) {
            assert.match(f.label, /measured coder size/, `${f.id} must say it is a measured coder size`)
            assert.ok(!f.label.includes('experimental'), `${f.id} is measured, not a projection`)
        } else {
            assert.match(f.label, /experimental projection/, `${f.id} must be marked experimental`)
        }
    }
    // The one measured coder: 34,955,140 of 90,685,440 bytes on the knlp panel
    const coder = E.KV_FORMATS.find((f) => f.id === 'k8v4r')
    assert.ok(coder && coder.measured)
    closeTo(coder.multiplier, 0.385)
    closeTo(34955140 / 90685440, 0.385, 2e-3)
})

test('model table: Qwen3-8B row is 147,456 bytes and Qwen3-14B is derived from config', () => {
    assert.strictEqual(E.kvRowBytes(36, 8, 128, 2), 147456)
    assert.strictEqual(E.kvRowBytes(40, 8, 128, 2), 163840)
    assert.strictEqual(E.mibPer1KFromRowBytes(147456), 140.625)
    assert.strictEqual(E.mibPer1KFromRowBytes(163840), 156.25)
    const q8 = E.CART_MODELS.find((m) => m.id === 'qwen3-8b')
    assert.strictEqual(q8.rowBytes, 147456)
    assert.strictEqual(q8.mibPer1K, 140.625)
    const q14 = E.CART_MODELS.find((m) => m.id === 'qwen3-14b')
    assert.ok(q14, 'Qwen3-14B row exists')
    assert.strictEqual(q14.source, 'config')
    assert.strictEqual(q14.mibPer1K, 156.25)
    // 615 cartridge rows at 147,456 bytes is the measured 16-bit cartridge
    assert.strictEqual(615 * 147456, 90685440)
    // the whole patient 01 record: 12,274 rows, 1.81 GB
    closeTo((12274 * 147456) / 1e9, 1.81, 1e-2)
})

test('BF16-K/FP8-V ideal payload is 75% of BF16', () => {
    const bf16 = E.corpusBytes(1e9, 20, 141, 1.0, 1)
    const k16v8 = E.corpusBytes(1e9, 20, 141, 0.75, 1)
    assert.strictEqual(k16v8, bf16 * 0.75)
    assert.strictEqual(k16v8 / MIB, 5287500)
})

test('R2 monthly cost bills decimal GB, not GiB', () => {
    const bytes = E.corpusBytes(1e9, 20, 141, 1.0, 1)
    closeTo(E.bytesToDecimalGB(bytes), 7392.4608)
    const r2 = PRICING.storage.find((s) => s.id === 'r2-standard')
    closeTo(E.storageCostMonth(bytes, r2.usdPerGBMonth), 110.886912)
    // The binary-GiB reading would be ~$115.9/month; make sure we are not doing that
    const wrongGiB = (bytes / (1024 * 1024 * 1024)) * r2.usdPerGBMonth
    assert.notStrictEqual(E.storageCostMonth(bytes, r2.usdPerGBMonth).toFixed(2), wrongGiB.toFixed(2))
    // K16/V8 ideal payload of the same corpus
    closeTo(E.storageCostMonth(bytes * 0.75, r2.usdPerGBMonth), 83.165184)
})

test('LongHealth 236K-token corpus at 20x is 11,800 Cartridge tokens and ~1,663.8 MiB', () => {
    assert.strictEqual(E.cartridgeTokens(236000, 20), 11800)
    const bytes = E.corpusBytes(236000, 20, 141, 1.0, 1)
    closeTo(bytes / MIB, 1663.8)
    const r2 = PRICING.storage.find((s) => s.id === 'r2-standard')
    closeTo(E.storageCostMonth(bytes, r2.usdPerGBMonth), 0.026169311232, 1e-6)
})

test('GPU-dollar conversion uses 3,600,000 ms per GPU-hour', () => {
    assert.strictEqual(E.MS_PER_GPU_HOUR, 3600000)
    // 100 GPU-ms saved at $2.69/GPU-hour
    closeTo(E.gpuTimeValueSavedQuery(100, 0, 2.69), (100 / 3600000) * 2.69)
    closeTo(E.gpuTimeValueSavedQuery(100, 0, 2.69), 0.0000747222222, 1e-6)
})

test('cache-hit rate reduces reads but not persistent storage', () => {
    const bytesDoc = E.cartridgeBytesPerDocument(11800, 20, 141, 1.0)
    const cold0 = E.coldCartridgesPerQuery(4.4, 0)
    const cold90 = E.coldCartridgesPerQuery(4.4, 0.9)
    assert.strictEqual(cold0, 4.4)
    closeTo(cold90, 0.44)
    const load0 = E.loadCostQuery(bytesDoc, 4.4, 0, 0.36 / 1e6, 0, 0)
    const load90 = E.loadCostQuery(bytesDoc, 4.4, 0.9, 0.36 / 1e6, 0, 0)
    closeTo(load90, load0 * 0.1)
    // Persistent corpus bytes are independent of the hit rate
    const corpus = E.corpusBytes(236000, 20, 141, 1.0, 1)
    assert.strictEqual(corpus, E.corpusBytes(236000, 20, 141, 1.0, 1))
})

test('non-positive per-query net saving never breaks even', () => {
    assert.strictEqual(E.breakEvenQueriesMonth(1000, 6, 10, 0), Infinity)
    assert.strictEqual(E.breakEvenQueriesMonth(1000, 6, 10, -0.001), Infinity)
    assert.strictEqual(E.paybackMonths(1000, 0), Infinity)
    assert.strictEqual(E.paybackMonths(1000, -5), Infinity)
    assert.strictEqual(E.breakEvenDocumentHitsMonth(50, 6, 0.1, 0), Infinity)
})

test('break-even, payback and ROI match hand-computed fixtures', () => {
    // buildCost $1000, lifetime 10 months, storage $50/month, net $0.01/query
    closeTo(E.breakEvenQueriesMonth(1000, 10, 50, 0.01), 15000)
    // At 20,000 queries/month
    closeTo(E.monthlyNetSaving(20000, 0.01, 50), 150)
    closeTo(E.paybackMonths(1000, 150), 1000 / 150)
    closeTo(E.lifetimeRoi(10, 20000, 0.01, 1000, 50), (2000 - 1500) / 1500)
    // Per-document: $50/doc build, $0.10/doc-month storage, $0.002 net/load
    closeTo(E.breakEvenDocumentHitsMonth(50, 10, 0.1, 0.002), (50 / 10 + 0.1) / 0.002)
})

test('Backblaze egress overage bills the monthly aggregate past 3x stored volume', () => {
    const b2 = PRICING.storage.find((s) => s.id === 'backblaze-b2')
    assert.strictEqual(b2.egressFreeMonthlyStorageMultiple, 3)
    assert.strictEqual(b2.egressOverageUsdPerGB, 0.01)
    // 100 GB stored: 300 GB free egress; 500 GB egress pays 200 GB overage
    closeTo(E.monthlyEgressOverage(500, 100, 3, 0.01), 2)
    // Under the allowance: zero, not negative
    assert.strictEqual(E.monthlyEgressOverage(200, 100, 3, 0.01), 0)
    // Unknown egress volume propagates as null, never zero
    assert.strictEqual(E.monthlyEgressOverage(null, 100, 3, 0.01), null)
})

test('break-even solve turns piecewise when the egress allowance binds', () => {
    // Without overage: (1000/10 + 50) / 0.01 = 15,000 queries/month
    closeTo(E.breakEvenQueriesMonth(1000, 10, 50, 0.01), 15000)
    // Allowance so large it never binds: unchanged
    closeTo(
        E.breakEvenQueriesMonth(1000, 10, 50, 0.01, { egressGBPerQuery: 0.001, allowanceGB: 100, usdPerGB: 0.01 }),
        15000,
    )
    // Allowance of 10 GB binds at 10,000 queries: marginal net drops to
    // 0.01 - 0.001*0.01 past it, so break-even moves later, not earlier
    const be = E.breakEvenQueriesMonth(1000, 10, 50, 0.01, {
        egressGBPerQuery: 0.001,
        allowanceGB: 10,
        usdPerGB: 0.01,
    })
    closeTo(be, (100 + 50 - 0.1) / (0.01 - 0.00001))
    assert.ok(be > 15000)
    // Overage larger than the net saving: never breaks even
    assert.strictEqual(
        E.breakEvenQueriesMonth(1000, 10, 50, 0.01, { egressGBPerQuery: 2, allowanceGB: 10, usdPerGB: 0.01 }),
        Infinity,
    )
    // Monthly net subtracts the aggregate overage in full
    closeTo(E.monthlyNetSaving(20000, 0.01, 50, 2), 148)
})

test('RunPod network storage tier boundary at 1 TB', () => {
    const preset = PRICING.storage.find((s) => s.id === 'runpod-network-standard')
    assert.strictEqual(E.storageRateForGB(preset, 999), 0.07)
    assert.strictEqual(E.storageRateForGB(preset, 1000), 0.05)
    assert.strictEqual(E.storageRateForGB(preset, 5000), 0.05)
    // Flat-rate presets ignore volume
    const r2 = PRICING.storage.find((s) => s.id === 'r2-standard')
    assert.strictEqual(E.storageRateForGB(r2, 1), 0.015)
    assert.strictEqual(E.storageRateForGB(r2, 1e6), 0.015)
})

test('every pricing preset carries a checked date and source URL', () => {
    const all = PRICING.gpu.concat(PRICING.storage)
    assert.ok(all.length >= 10)
    for (const p of all) {
        assert.match(p.checkedDate, /^\d{4}-\d{2}-\d{2}$/, `${p.id} checkedDate`)
        assert.match(p.sourceUrl, /^https:\/\//, `${p.id} sourceUrl`)
        assert.ok(p.id && p.provider && p.unit, `${p.id} identity fields`)
    }
})

test('RunPod GPU rows were re-checked on 2026-12-04; storage and other providers keep 2026-07-17', () => {
    assert.strictEqual(PRICING.gpuSnapshotDate, '2026-12-07')
    assert.strictEqual(PRICING.storageSnapshotDate, '2026-07-17')
    // The stale warning is driven by the oldest check in the file
    assert.strictEqual(PRICING.snapshotDate, '2026-07-17')
    const runpodGpu = PRICING.gpu.filter((g) => g.provider === 'RunPod')
    assert.ok(runpodGpu.length >= 8)
    for (const g of runpodGpu) assert.strictEqual(g.checkedDate, '2026-12-07', g.id)
    const byId = (id) => PRICING.gpu.find((g) => g.id === id)
    // Secure rows carry securePrice (the billed rate of the measured records),
    // community rows carry communityPrice; the 2026-12-04 check had mislabelled
    // the community prices as secure rows
    assert.strictEqual(byId('runpod-h100-sxm-secure').price, 4.39)
    assert.strictEqual(byId('runpod-a100-sxm-80gb-secure').price, 2.19)
    assert.strictEqual(byId('runpod-h200-secure').price, 5.29)
    assert.strictEqual(byId('runpod-b200-secure').price, 8.99)
    assert.strictEqual(byId('runpod-h100-sxm-community').price, 2.69)
    assert.strictEqual(byId('runpod-a100-sxm-80gb-community').price, 1.39)
    assert.strictEqual(byId('runpod-h200-community').price, 3.59)
    assert.strictEqual(byId('runpod-b200-community').price, 5.98)
    for (const tier of ['h100-sxm', 'a100-sxm-80gb', 'h200', 'b200']) {
        assert.ok(byId(`runpod-${tier}-secure`).price > byId(`runpod-${tier}-community`).price, tier)
    }
    for (const g of PRICING.gpu.filter((g) => ['Lambda', 'Crusoe'].includes(g.provider))) {
        assert.strictEqual(g.checkedDate, '2026-07-17', g.id)
    }
    for (const s of PRICING.storage) assert.strictEqual(s.checkedDate, '2026-07-17', s.id)
    // Every published preset id resolves directly; the alias map stays for later
    assert.deepStrictEqual(PRICING.gpuAliases, {})
    for (const [from, to] of Object.entries(PRICING.gpuAliases)) assert.ok(byId(to), from)
})

test('benchmark records carry validity, and invalid runs never become presets', () => {
    const B = require('./cartridge-benchmarks.js')
    assert.ok(B.schemaVersion >= 1)
    assert.ok(Array.isArray(B.records))
    for (const rec of B.records) {
        assert.ok(rec.id, 'record id')
        assert.ok(['valid', 'exploratory', 'invalid'].includes(rec.validity), `${rec.id} validity`)
        assert.ok(typeof rec.notes === 'string' && rec.notes.length > 0, `${rec.id} notes`)
    }
    // The known 0.6B run with the train/eval frozen-sink mismatch is recorded
    // as invalid and its 0% score must never seed the calculator
    const bad = B.records.find((r) => r.id.includes('qwen3-0.6b'))
    assert.ok(bad, '0.6B run is recorded rather than silently dropped')
    assert.strictEqual(bad.validity, 'invalid')
    const econ = fs.readFileSync(path.join(__dirname, 'cartridge-economics.js'), 'utf8')
    for (const rec of B.records.filter((r) => r.validity !== 'valid')) {
        assert.ok(!econ.includes(rec.id), `non-valid record ${rec.id} must not be referenced by the calculator`)
    }
})

test('superseded patient_02 record keeps its measured evidence but no longer seeds the calculator', () => {
    const B = require('./cartridge-benchmarks.js')
    const record = B.records.find((r) => r.id === 'qwen3-8b-patient02-cas-seed42-20260920')

    assert.ok(record, 'measured patient_02 record exists')
    assert.strictEqual(record.validity, 'valid')
    assert.strictEqual(record.supersededBy, 'qwen3-8b-longhealth-four-record-20261204')
    assert.ok(
        B.records.find((r) => r.id === record.supersededBy),
        'the superseding record exists',
    )
    assert.match(record.notes, /SUPERSEDED/)
    assert.strictEqual(record.constructionGpuHours, 8.25)
    assert.strictEqual(record.serializedBytesDoc, 93242105)
    assert.strictEqual(record.qualityBaseline, 0.9833)
    assert.strictEqual(record.qualityCartridge, 0.7833)
    assert.strictEqual(record.trainingVariation.distinctSeeds, 7)
    assert.strictEqual(record.trainingVariation.accepted, 5)
    assert.strictEqual(record.trainingVariation.failed, 2)
    assert.strictEqual(record.screenedRetryOverheadPct, 40)
    closeTo(record.quantization.rawPayloadMiB.k16v8 / record.quantization.rawPayloadMiB.bf16, 0.75)
    assert.deepStrictEqual(record.quantization.relativeLossIncreasePct, {
        k16v8Min: 0.029,
        k16v8Max: 0.038,
        k8v8Min: 0.873,
        k8v8Max: 1.303,
    })

    assert.strictEqual(record.selfStudyCostUsd, null)
    assert.strictEqual(record.baselineRun, null)
    assert.strictEqual(record.cartridgeRun, null)
    assert.strictEqual(record.loadPath, null)

    const econ = fs.readFileSync(path.join(__dirname, 'cartridge-economics.js'), 'utf8')
    assert.ok(!econ.includes(record.id), 'the superseded record is not the calculator preset')
    assert.ok(econ.includes(record.supersededBy), 'the calculator preset is the superseding record')
})

test('measured four-record panel preset keeps evidence and missing inputs distinct', () => {
    const B = require('./cartridge-benchmarks.js')
    const record = B.records.find((r) => r.id === 'qwen3-8b-longhealth-four-record-20261204')

    assert.ok(record, 'four-record panel record exists')
    assert.strictEqual(record.validity, 'valid')
    assert.strictEqual(record.supersededBy, undefined)
    assert.match(record.provenance, /knlp\.io\/cartridges\.html/)
    // Geometry: 615 rows at 147,456 bytes, coded to 0.385 of that
    assert.strictEqual(record.bytesPerKvRow, 147456)
    assert.strictEqual(record.cartridgeTokens, 615)
    assert.strictEqual(record.serializedBytesDoc, 615 * 147456)
    assert.strictEqual(record.serializedBytesDoc, 90685440)
    assert.strictEqual(record.codedBytesDoc, 34955140)
    closeTo(record.codedBytesDoc / record.serializedBytesDoc, record.codedByteShare, 2e-3)
    assert.strictEqual(record.docTokens, 12274)
    closeTo(record.compression, 12274 / 615)
    // Training: measured on an A100-40GB; the H100 number is an estimate
    assert.strictEqual(record.constructionGpuHours, 7.4)
    assert.deepStrictEqual(record.constructionGpuHoursRange, [7.3, 7.5])
    assert.strictEqual(record.constructionGpu, 'A100-40GB')
    assert.strictEqual(record.constructionH100HoursEstimate, 2.8)
    assert.match(record.constructionH100EstimateBasis, /not measured/)
    closeTo((record.constructionSecondsPerUpdate * record.recipe.updates) / 3600, 7.48, 1e-2)
    assert.strictEqual(record.recipe.sequencesPerUpdate, 32)
    assert.strictEqual(record.recipe.updates, 1440)
    assert.strictEqual(record.recipe.learningRate, 0.035)
    // Scores
    assert.strictEqual(record.qualityNoRecord, 0.417)
    assert.strictEqual(record.qualityBaseline, 0.875)
    assert.strictEqual(record.qualityCartridge, 0.719)
    const arm = (id) => record.arms.find((a) => a.id === id)
    assert.strictEqual(arm('cartridge-16bit-fitted-seed43').score, 0.733)
    assert.strictEqual(arm('cartridge-coded-seed42').score, 0.71)
    assert.strictEqual(arm('store-kvzipplus-0.77').score, 0.819)
    assert.strictEqual(arm('store-kvzipplus-0.77').bytesDoc, 68754044)
    assert.strictEqual(arm('store-repeat-0.385').bytesDoc, 34546476)
    for (const a of record.arms) {
        assert.ok(a.id && a.label && typeof a.score === 'number', `${a.id} arm fields`)
        assert.ok(a.score >= 0 && a.score <= 1, `${a.id} score is a fraction`)
    }
    // Store build is seconds, not hours, and needs no synthesis
    assert.deepStrictEqual(record.storeBuild.repeatScorerSecondsPerRecordH100, [9, 14])
    assert.deepStrictEqual(record.storeBuild.kvzipPlusSecondsPerRecordH100, [10, 17])
    assert.strictEqual(record.storeBuild.defaultSecondsPerRecordH100, 15)
    // Retry: observed none in six runs, so 0 and explicitly unmeasured
    assert.strictEqual(record.screenedRetryOverheadPct, 0)
    assert.strictEqual(record.trainingVariation.failed, 0)
    assert.match(record.trainingVariation.note, /unmeasured/)
    // Unknowns stay null, never zero
    assert.strictEqual(record.selfStudyCostUsd, null)
    assert.strictEqual(record.selfStudy.wallTimeHours, null)
    assert.strictEqual(record.baselineRun, null)
    assert.strictEqual(record.cartridgeRun, null)
    assert.strictEqual(record.loadPath, null)
    assert.strictEqual(record.throughputQps, null)

    const html = fs.readFileSync(path.join(__dirname, 'cartridge-economics.html'), 'utf8')
    const econ = fs.readFileSync(path.join(__dirname, 'cartridge-economics.js'), 'utf8')
    assert.ok(html.includes('id="load-measured"'))
    assert.ok(econ.includes(record.id), 'calculator references the measurement record')
    for (const id of [
        'in-store-share',
        'in-store-share-custom',
        'in-store-build-sec',
        'in-store-gpu-preset',
        'in-store-rate-custom',
        'in-q-store',
        'store-compare',
        'store-verdict',
    ]) {
        assert.ok(html.includes(`id="${id}"`), `html has ${id}`)
    }
    assert.ok(html.includes('https://knlp.io/cartridges.html'), 'page links the study')
})

test('measured Qwen3-14B four-record record: every build stage timed, store dominates', () => {
    const B = require('./cartridge-benchmarks.js')
    const record = B.records.find((r) => r.id === 'qwen3-14b-longhealth-four-record-20261206')

    assert.ok(record, 'Qwen3-14B record exists')
    assert.strictEqual(record.validity, 'valid')
    assert.match(record.provenance, /knlp\.io\/cartridges-vs-stores\.html/)
    // Geometry: 40 layers, 163,840 bytes per row; 614 token rows is the store byte reference
    assert.strictEqual(record.bytesPerKvRow, 163840)
    assert.strictEqual(record.serializedBytesDoc, 614 * 163840)
    closeTo(record.codedBytesDoc / record.serializedBytesDoc, record.codedByteShare, 2e-3)
    // Training measured on the H100: 1,440 updates at 10.3 to 10.6 s is 4.1 to 4.2 h
    assert.strictEqual(record.constructionGpu, 'H100 SXM 80GB')
    assert.strictEqual(record.constructionH100HoursEstimate, null)
    closeTo((record.constructionSecondsPerUpdate * record.recipe.updates) / 3600, record.constructionGpuHours, 0.05)
    assert.ok(record.constructionGpuHoursRange[0] >= 4.1 && record.constructionGpuHoursRange[1] <= 4.3)
    // Build per record: cartridge hours against store seconds, about 1/700
    const [cartLo, cartHi] = record.buildSecondsPerRecordH100.fitted
    const [storeLo, storeHi] = record.storeBuild.secondsPerRecordH100
    assert.ok(cartLo > 17000 && cartHi < 18500)
    assert.ok(storeLo >= 20 && storeHi <= 40)
    const ratio = E.buildComputeRatio((cartLo + cartHi) / 2, (storeLo + storeHi) / 2)
    assert.ok(ratio > 500 && ratio < 900, `ratio ${ratio} is roughly 1/700`)
    // Synthesis is measured on this reader, in GPU-seconds, not hours of guess
    assert.strictEqual(record.selfStudy.gpuSeconds, 9066)
    assert.ok(record.selfStudy.wallTimeHours > 0.6 && record.selfStudy.wallTimeHours < 0.7)
    assert.strictEqual(record.selfStudyCostUsd, null)
    // Scores
    assert.strictEqual(record.qualityNoRecord, 0.469)
    assert.strictEqual(record.qualityBaseline, 0.873)
    assert.strictEqual(record.qualityCartridge, 0.752)
    const arm = (id) => record.arms.find((a) => a.id === id)
    assert.strictEqual(arm('cartridge-coded-seed42').score, 0.74)
    assert.strictEqual(arm('store-kvzipplus-0.385').score, 0.8)
    assert.strictEqual(arm('store-kvzipplus-0.77').score, 0.871)
    assert.strictEqual(arm('store-kvzipplus-1.0').score, 0.877)
    assert.strictEqual(arm('store-gate-0.385').score, 0.44)
    for (const a of record.arms) {
        assert.ok(a.id && a.label && typeof a.score === 'number', `${a.id} arm fields`)
        assert.ok(a.score >= 0 && a.score <= 1, `${a.id} score is a fraction`)
    }
    // Store quality lookup: 0.2 and 1.0 are measured here, repeat only at 0.385 and 0.77
    assert.strictEqual(E.storeQualityAtShare(record, 0.2).kvzipPlus, 0.5)
    assert.strictEqual(E.storeQualityAtShare(record, 1.0).kvzipPlus, 0.877)
    assert.strictEqual(E.storeQualityAtShare(record, 0.5).repeat, null)
    assert.strictEqual(E.storeQualityAtShare(record, 0.77).repeat, 0.842)
    assert.strictEqual(E.storeQualityAtShare(record, 0.77).gate, 0.827)
    // The store at 0.77 is level with the whole record and above the cartridge
    const at77 = E.storeQualityAtShare(record, 0.77)
    assert.ok(Math.abs(at77.kvzipPlus - record.qualityBaseline) < 0.005)
    assert.ok(at77.kvzipPlus > record.qualityCartridge + 0.1)
    // Unknowns stay null
    assert.strictEqual(record.baselineRun, null)
    assert.strictEqual(record.throughputQps, null)

    const html = fs.readFileSync(path.join(__dirname, 'cartridge-economics.html'), 'utf8')
    const econ = fs.readFileSync(path.join(__dirname, 'cartridge-economics.js'), 'utf8')
    assert.ok(html.includes('id="load-measured-14b"'))
    assert.ok(econ.includes(record.id), 'calculator references the 14B record')
    assert.ok(html.includes('https://knlp.io/cartridges-vs-stores.html'), 'page links the two-reader study')
})

test('scored-store path: bytes, build cost, compute ratio and measured quality lookup', () => {
    const B = require('./cartridge-benchmarks.js')
    const record = B.records.find((r) => r.id === 'qwen3-8b-longhealth-four-record-20261204')
    // Bytes are a share of the 16-bit cartridge bytes
    closeTo(E.storeBytesPerDocument(90685440, 0.77), 69827788.8)
    assert.strictEqual(E.storeBytesPerDocument(null, 0.77), null)
    assert.strictEqual(E.storeBytesPerDocument(90685440, null), null)
    // 15 s at $2.69/GPU-hour
    closeTo(E.storeBuildCostPerDocument(15, 2.69), (15 / 3600) * 2.69)
    assert.strictEqual(E.storeBuildCostPerDocument(null, 2.69), null)
    assert.strictEqual(E.storeBuildCostPerDocument(15, null), null)
    // 2.8 estimated H100 hours of training against 15 s of prefill + scoring
    const ratio = E.buildComputeRatio(2.8 * 3600, 15)
    closeTo(ratio, 672)
    assert.ok(ratio > 600 && ratio < 800, 'roughly 1/700')
    assert.strictEqual(E.buildComputeRatio(2.8 * 3600, 0), Infinity)
    assert.strictEqual(E.buildComputeRatio(null, 15), null)
    // Measured shares resolve; unmeasured shares (including 1.0) stay null
    const at77 = E.storeQualityAtShare(record, 0.77)
    assert.strictEqual(at77.kvzipPlus, 0.819)
    assert.strictEqual(at77.repeat, 0.773)
    assert.strictEqual(at77.bytesDoc, 68754044)
    assert.strictEqual(E.storeQualityAtShare(record, 0.5).kvzipPlus, 0.752)
    assert.strictEqual(E.storeQualityAtShare(record, 0.385).repeat, 0.698)
    assert.strictEqual(E.storeQualityAtShare(record, 1.0), null)
    assert.strictEqual(E.storeQualityAtShare(record, 0.6), null)
    assert.strictEqual(E.storeQualityAtShare(null, 0.77), null)
    // Presets and defaults
    assert.deepStrictEqual(E.STORE_SHARE_PRESETS, [0.2, 0.385, 0.5, 0.77, 1.0])
    assert.strictEqual(E.STORE_DEFAULT_SHARE, 0.77)
    assert.strictEqual(E.STORE_DEFAULT_BUILD_SECONDS, 15)
    // The store beats the 16-bit cartridge at 0.77 but not at equal bytes
    assert.ok(at77.kvzipPlus > record.qualityCartridge + 0.09)
    const atEqual = E.storeQualityAtShare(record, record.codedByteShare)
    const coded = record.arms.find((a) => a.id === 'cartridge-coded-seed42').score
    assert.ok(Math.abs(atEqual.repeat - coded) < 0.02, 'tie at equal bytes')
})

test('service worker caches the cartridge assets', () => {
    const sw = fs.readFileSync(path.join(__dirname, 'sw.js'), 'utf8')
    for (const asset of [
        './cartridge-economics.html',
        './cartridge-economics.js',
        './cartridge-pricing.js',
        './cartridge-benchmarks.js',
    ]) {
        assert.ok(sw.includes(`'${asset}'`), `sw.js caches ${asset}`)
    }
})

test('index.html links the new page and its thumbnail exists', () => {
    const index = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8')
    assert.ok(index.includes('cartridge-economics.html'), 'index.html links cartridge-economics.html')
    assert.ok(index.includes('thumbnails/cartridge-economics.png'), 'index.html references the thumbnail')
    const thumb = path.join(__dirname, 'thumbnails', 'cartridge-economics.png')
    assert.ok(fs.existsSync(thumb), 'thumbnail file exists')
    assert.ok(fs.statSync(thumb).size > 0, 'thumbnail is not empty')
})

test('cartridge-economics.html has no duplicate element IDs', () => {
    const html = fs.readFileSync(path.join(__dirname, 'cartridge-economics.html'), 'utf8')
    const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1])
    const seen = new Set()
    for (const id of ids) {
        assert.ok(!seen.has(id), `duplicate element id: ${id}`)
        seen.add(id)
    }
    assert.ok(ids.length > 30, 'expected a substantial set of element ids')
})

test('blank self-study cost blocks construction cost instead of becoming $0', () => {
    assert.strictEqual(E.buildCostFromGpuHours(100, 2.69, null, 0), null)
    assert.strictEqual(E.buildCostFromMeasuredRun(8, 10, 2.69, null, 0), null)
    // Explicit zero (user-entered or "included in measured total") is allowed
    closeTo(E.buildCostFromGpuHours(100, 2.69, 0, 0), 269)
    closeTo(E.buildCostFromGpuHours(100, 2.69, 40, null), 309)
    closeTo(E.buildCostFromGpuHours(100, 2.69, 40, 11), 320)
})

test('missing measured values propagate as null (benchmark required), never zero', () => {
    assert.strictEqual(E.buildCostFromMeasuredRun(null, 10, 2.69, 0, 0), null)
    assert.strictEqual(E.buildCostFromGpuHours(null, 2.69, 0, 0), null)
    assert.strictEqual(E.prefillGpuMsSaved(null, 100, 1), null)
    assert.strictEqual(E.loadCostQuery(1e6, 4.4, 0, null, 0, 0), null)
    assert.strictEqual(E.netSavingQuery(null, 0.001), null)
    assert.strictEqual(E.netSavingPerLoad(0.01, 4.4, null), null)
})

test('retry overhead and monthly corpus churn feed recurring costs', () => {
    closeTo(E.effectiveBuildCost(1000, 0.2), 1200)
    closeTo(E.effectiveBuildCost(1000, 0), 1000)
    assert.strictEqual(E.effectiveBuildCost(null, 0.2), null)
    // 10% of the corpus retrained monthly recurs 10% of the build cost
    closeTo(E.recurringRebuildCostMonth(1200, 0.1), 120)
    closeTo(E.recurringRebuildCostMonth(1200, 0), 0)
    assert.strictEqual(E.recurringRebuildCostMonth(null, 0.1), null)
})

test('measured production cost is billed GPU-hours over completed requests', () => {
    // 10 billed GPU-hours at $2.69 over 20,000 completed requests
    closeTo(E.gpuCostPerQuery(10, 2.69, 20000), 26.9 / 20000)
    assert.strictEqual(E.gpuCostPerQuery(null, 2.69, 20000), null)
    assert.strictEqual(E.gpuCostPerQuery(10, 2.69, 0), null)
    assert.strictEqual(E.gpuCostPerQuery(10, null, 20000), null)
    closeTo(E.costPer1kToPerQuery(1.5), 0.0015)
    assert.strictEqual(E.costPer1kToPerQuery(null), null)
})

test('path cost delta is signed and null-propagating', () => {
    closeTo(E.pathCostDelta(0.002, 0.0005), 0.0015)
    // A more expensive Cartridge path is a negative delta, not zero
    closeTo(E.pathCostDelta(0.0005, 0.002), -0.0015)
    assert.strictEqual(E.pathCostDelta(null, 0.002), null)
    assert.strictEqual(E.pathCostDelta(0.002, null), null)
})

test('cold-load bytes, latency and minimum bandwidth', () => {
    // 90% hit rate on 4.4 unique 83.19-MiB Cartridges: ~36.6 MiB cold/query
    const bytesDoc = E.cartridgeBytesPerDocument(11800, 20, 141, 1.0)
    const cold = E.coldBytesPerQuery(bytesDoc, 4.4, 0.9)
    closeTo(cold / MIB, 36.6036, 1e-4)
    assert.strictEqual(E.coldBytesPerQuery(null, 4.4, 0.9), null)
    // 1 GB/s, 5 ms/object fixed, 0.44 cold objects: fixed + transfer time
    const ms = E.coldLoadMsPerQuery(cold, 0.44, 1, 5, false)
    closeTo(ms, 0.44 * 5 + (cold / 1e9) * 1000, 1e-6)
    // Overlapped loading hides the latency entirely
    assert.strictEqual(E.coldLoadMsPerQuery(cold, 0.44, 1, 5, true), 0)
    // Missing bandwidth blocks the estimate rather than guessing
    assert.strictEqual(E.coldLoadMsPerQuery(cold, 0.44, null, 5, false), null)
    // Minimum bandwidth for loading not to erase a 100 ms wall-time benefit
    const bw = E.minBandwidthGBps(cold, 0.44, 5, 100)
    closeTo(bw, cold / 1e9 / ((100 - 2.2) / 1000), 1e-6)
    // Fixed latency alone eating the whole benefit makes it unreachable
    assert.strictEqual(E.minBandwidthGBps(cold, 4.4, 30, 100), Infinity)
})

test('quality gate distinguishes unknown, pass and fail', () => {
    assert.strictEqual(E.qualityGate(null, null, 1), 'unknown')
    assert.strictEqual(E.qualityGate(60, null, 1), 'unknown')
    assert.strictEqual(E.qualityGate(60, 59.5, 1), 'pass')
    assert.strictEqual(E.qualityGate(60, 58.9, 1), 'fail')
    assert.strictEqual(E.qualityGate(60, 60, 0), 'pass')
})

test('prefill saving is signed: a slower Cartridge path is a loss, not zero', () => {
    // Text 100 ms, Cartridge 150 ms: -50 GPU-ms per GPU
    assert.strictEqual(E.prefillGpuMsSaved(100, 150, 1), -50)
    assert.strictEqual(E.prefillGpuMsSaved(100, 150, 2), -100)
    assert.strictEqual(E.prefillGpuMsSaved(150, 100, 2), 100)
})

test('negative per-query savings never break even and hit the monthly net in full', () => {
    const msSaved = E.prefillGpuMsSaved(100, 150, 1)
    const gpuValue = E.gpuTimeValueSavedQuery(msSaved, 0, 3.6)
    closeTo(gpuValue, (-50 / 3600000) * 3.6)
    const net = E.netSavingQuery(E.realizedComputeSavingQuery(gpuValue, 1), 0)
    assert.ok(net < 0)
    assert.strictEqual(E.breakEvenQueriesMonth(1000, 6, 10, net), Infinity)
    // Monthly net reflects the full negative delta, not a floor at zero
    closeTo(E.monthlyNetSaving(100000, net, 10), 100000 * net - 10)
    assert.ok(E.monthlyNetSaving(100000, net, 10) < 0)
})

test('decode delta is signed too', () => {
    // +100 prefill ms saved, -200 decode ms lost: net negative GPU-time value
    const v = E.gpuTimeValueSavedQuery(100, -200, 3.6)
    closeTo(v, (-100 / 3600000) * 3.6)
    assert.ok(v < 0)
})
