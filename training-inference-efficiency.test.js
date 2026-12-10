// SPDX-License-Identifier: MIT
const test = require('node:test')
const assert = require('node:assert/strict')
const { tokenRatio, relativePTQ } = require('./training-inference-efficiency.js')
const data = require('./training-inference-data.js')
const download = require('./data/training-inference/observations.json')

test('paper examples retain units and matched-quality reference counts', () => {
    assert.equal(tokenRatio(1.4, 70), 20)
    assert.ok(Math.abs(tokenRatio(0.929, 2.9) - 320.3448275862) < 1e-8)
    assert.ok(Math.abs(tokenRatio(12.1, 8.58) - 1410.2564102564) < 1e-8)
    for (const r of data.cost_examples) {
        assert.ok(r.optimal_parameters_b < r.baseline_parameters_b)
        assert.ok(r.optimal_tokens_t > r.baseline_tokens_t)
    }
})
test('MoE accounting includes Engram and preserves prefill/decode distinction', () => {
    const m = data.models.find((m) => m.id === 'dsv41')
    assert.equal(m.parameters_b, m.backbone_parameters_b + 196)
    assert.equal(tokenRatio(m.training_tokens_t, m.active_parameters_b), 2812.5)
    assert.equal(tokenRatio(m.training_tokens_t, m.active_parameters_b_prefill), 5625)
    assert.equal(data.models.filter((m) => m.id.includes('1017')).length, 0)
})
test('precision normalization cancels fixed model size without becoming total loss', () => {
    assert.equal(relativePTQ(20, 4), 1)
    const raw = (n, r, bits) => ((0.0598 * Math.pow(n * r, 0.5068)) / Math.pow(n, 0.3439)) * Math.exp(-bits / 0.5907)
    for (const n of [30e6, 150e6, 1e9]) {
        for (const bits of [4, 6, 8]) {
            assert.ok(Math.abs(raw(n, 1000, bits) / raw(n, 20, 4) - relativePTQ(1000, bits)) < 1e-10)
            assert.ok(relativePTQ(1000, bits) > relativePTQ(20, bits))
        }
    }
    assert.ok(relativePTQ(200, 8) < relativePTQ(200, 6))
    assert.ok(relativePTQ(200, 6) < relativePTQ(200, 4))
})
test('download is identical to chart data and observations retain disclosure status', () => {
    assert.deepEqual(data, download)
    assert.equal(new Set(data.models.map((m) => m.id)).size, data.models.length)
    for (const m of data.models) {
        assert.ok(data.sources[m.source]?.url.startsWith('https://'))
        assert.ok(m.parameters_b >= m.active_parameters_b)
        assert.ok(Number.isFinite(Date.parse(m.date)))
        assert.ok(m.date <= data.reviewed_on)
    }
    assert.equal(data.models.find((m) => m.id === 'glm').token_disclosure, 'corpus-proxy')
    assert.equal(data.models.find((m) => m.id === 'llama31-8').token_disclosure, 'lower-bound')
})
