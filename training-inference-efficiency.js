// SPDX-License-Identifier: MIT
// Ratios are training intensity, not an estimate of realized serving efficiency.
function tokenRatio(tokensT, parametersB) {
    if (!(tokensT > 0) || !(parametersB > 0)) throw new RangeError('Counts must be positive')
    return (tokensT * 1000) / parametersB
}
function relativePTQ(ratio, bits) {
    if (!(ratio > 0) || !(bits > 0)) throw new RangeError('Ratio and precision must be positive')
    return Math.pow(ratio / 20, 0.5068) * Math.exp(-(bits - 4) / 0.5907)
}
if (typeof module !== 'undefined') module.exports = { tokenRatio, relativePTQ }

if (typeof document !== 'undefined') {
    const data = trainingInferenceData
    const colors = {
        blue: '#7eb9ff',
        orange: '#ffb268',
        green: '#b7d38b',
        purple: '#c6a0f6',
        teal: '#69d7ca',
        grid: '#304452',
    }
    const $ = (id) => document.getElementById(id)
    const fmt = (n) => n.toLocaleString('en-US', { maximumFractionDigits: n < 100 ? 1 : 0 })
    const logMap = (n, lo, hi, start, end) =>
        start + ((Math.log10(n) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (end - start)
    const el = (tag, attrs, text) => {
        const node = document.createElementNS('http://www.w3.org/2000/svg', tag)
        Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value))
        if (text !== undefined) node.textContent = text
        return node
    }
    const add = (svg, tag, attrs, text) => {
        const node = el(tag, attrs, text)
        svg.append(node)
        return node
    }
    const clear = (svg) =>
        [...svg.children].filter((node) => !['title', 'desc'].includes(node.tagName)).forEach((node) => node.remove())
    const line = (svg, x1, y1, x2, y2, color = colors.grid, dash = '') =>
        add(svg, 'line', { x1, y1, x2, y2, stroke: color, 'stroke-width': 1, 'stroke-dasharray': dash })
    const label = (svg, x, y, text, attrs = {}) => add(svg, 'text', { x, y, ...attrs }, text)
    function point(svg, x, y, color, title, handler, hollow = false) {
        const circle = add(svg, 'circle', {
            cx: x,
            cy: y,
            r: 7,
            fill: hollow ? '#16222d' : color,
            class: 'point',
            tabindex: '0',
            role: 'button',
            'aria-label': title,
        })
        if (hollow) {
            circle.style.stroke = color
            circle.style.strokeWidth = '3'
        }
        circle.append(el('title', {}, title))
        circle.addEventListener('click', handler)
        circle.addEventListener('focus', handler)
        circle.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault()
                handler()
            }
        })
    }
    function showModel(target, model) {
        const source = data.sources[model.source]
        const total = tokenRatio(model.training_tokens_t, model.parameters_b)
        const active = tokenRatio(model.training_tokens_t, model.active_parameters_b)
        $(target).replaceChildren()
        const title = document.createElement('strong')
        title.textContent = `${model.name} · ${model.date}`
        const text = document.createElement('p')
        text.textContent = `${model.training_tokens_t}${model.token_disclosure === 'lower-bound' ? '+' : ''}T training tokens ÷ ${model.parameters_b}B parameters = ${model.token_disclosure === 'lower-bound' ? '≥' : '≈'}${fmt(total)} tokens per total parameter${model.architecture === 'moe' ? `; ≈${fmt(active)} per active parameter` : ''}.`
        const note = document.createElement('p')
        note.className = 'small'
        note.textContent = model.note
        const link = document.createElement('a')
        link.href = source.url
        link.textContent = 'Primary source ↗'
        $(target).append(title, text, note, link)
    }
    function costChart() {
        const svg = $('cost-chart')
        clear(svg)
        const x = (v) => logMap(v, 10, 2000, 215, 910)
        const bottom = 253
        for (const tick of [10, 20, 50, 100, 200, 500, 1000, 2000]) {
            line(svg, x(tick), 30, x(tick), bottom)
            label(svg, x(tick), bottom + 25, fmt(tick), { 'text-anchor': 'middle' })
        }
        label(svg, 560, 304, 'Training tokens per parameter · logarithmic scale', {
            'text-anchor': 'middle',
            class: 'axis-title',
        })
        data.cost_examples.forEach((row, i) => {
            const y = 68 + i * 76
            const before = tokenRatio(row.baseline_tokens_t, row.baseline_parameters_b)
            const after = tokenRatio(row.optimal_tokens_t, row.optimal_parameters_b)
            label(svg, 10, y - 3, row.quality, { class: 'plot-label' })
            label(svg, 10, y + 18, `${fmt(row.requests_b * 1000)}M requests`)
            line(svg, x(before), y, x(after), y, '#78919d')
            point(
                svg,
                x(before),
                y,
                colors.blue,
                `${row.quality}, training-only ${fmt(before)} tokens per parameter`,
                () => setCost(i),
            )
            point(
                svg,
                x(after),
                y,
                colors.orange,
                `${row.quality}, lifetime-cost optimum ${fmt(after)} tokens per parameter`,
                () => setCost(i),
            )
            label(svg, x(before), y - 16, fmt(before), { 'text-anchor': 'middle', style: `fill:${colors.blue}` })
            label(svg, x(after), y - 16, fmt(after), { 'text-anchor': 'middle', style: `fill:${colors.orange}` })
        })
        setCost(Number($('cost-case').value))
    }
    function setCost(index) {
        $('cost-case').value = index
        const r = data.cost_examples[index]
        $('cost-detail').innerHTML =
            `<strong>${r.baseline_parameters_b}B → ${r.optimal_parameters_b}B parameters. ${r.savings_percent}% lower modeled total dollar cost.</strong><p>Train on ${r.optimal_tokens_t}T instead of ${r.baseline_tokens_t}T tokens to match the reference’s predicted loss, then serve ${fmt(r.requests_b * 1000)} million requests. The cost-optimal ratio is ${fmt(tokenRatio(r.optimal_tokens_t, r.optimal_parameters_b))}.</p>`
    }
    function timeAxes(svg, startDate, endDate, ymax, years, height, baseline = false) {
        const left = 90,
            right = 830,
            top = 40,
            bottom = height - 65
        const start = Date.parse(startDate),
            end = Date.parse(endDate)
        const x = (date) => left + ((Date.parse(date) - start) / (end - start)) * (right - left)
        const y = (ratio) => logMap(ratio, 10, ymax, bottom, top)
        for (const tick of [10, 20, 100, 1000, 10000]) {
            if (tick > ymax) continue
            line(
                svg,
                left,
                y(tick),
                940,
                y(tick),
                baseline && tick === 20 ? colors.blue : colors.grid,
                baseline && tick === 20 ? '6 5' : '',
            )
            label(svg, left - 14, y(tick) + 4, fmt(tick), { 'text-anchor': 'end' })
        }
        for (const date of years) {
            line(svg, x(date), top, x(date), bottom)
            label(svg, x(date), bottom + 28, date.slice(0, 4), { 'text-anchor': 'middle' })
        }
        label(svg, left, 18, 'Training tokens / parameter · logarithmic scale', { class: 'axis-title' })
        label(svg, 510, height - 6, 'Release / disclosure date', { 'text-anchor': 'middle', class: 'axis-title' })
        if (baseline)
            label(svg, 934, y(20) - 9, 'Chinchilla ≈20', { 'text-anchor': 'end', style: `fill:${colors.blue}` })
        return { x, y }
    }
    function denseChart() {
        const svg = $('dense-chart')
        clear(svg)
        const { x, y } = timeAxes(
            svg,
            '2022-01-01',
            '2025-07-01',
            10000,
            ['2022-01-01', '2023-01-01', '2024-01-01', '2025-01-01'],
            420,
            true,
        )
        const mode = $('dense-size').value
        const rows = data.models.filter(
            (m) =>
                m.architecture === 'dense' &&
                (mode === 'all' ||
                    (mode === 'large' ? m.parameters_b >= 32 : m.parameters_b <= 8 || m.id === 'chinchilla')),
        )
        rows.forEach((m) => {
            const ratio = tokenRatio(m.training_tokens_t, m.parameters_b)
            const color = m.id === 'chinchilla' ? colors.blue : colors.green
            const title = `${m.name}: ${m.token_disclosure === 'lower-bound' ? 'at least ' : ''}${fmt(ratio)} training tokens per parameter`
            point(svg, x(m.date), y(ratio), color, title, () => showModel('dense-detail', m))
            label(svg, x(m.date) + 12, y(ratio) - 11, `${m.name}${m.token_disclosure === 'lower-bound' ? ' ↑' : ''}`, {
                class: 'plot-label',
            })
        })
        showModel('dense-detail', rows[rows.length - 1])
    }
    function moeChart() {
        const svg = $('moe-chart')
        clear(svg)
        const { x, y } = timeAxes(svg, '2024-11-01', '2026-12-01', 20000, ['2025-01-01', '2026-01-01'], 440)
        const mode = $('moe-denominator').value
        const rows = data.models.filter(
            (m) => m.architecture === 'moe' && ($('include-proxy').checked || m.token_disclosure !== 'corpus-proxy'),
        )
        rows.forEach((m) => {
            const total = tokenRatio(m.training_tokens_t, m.parameters_b),
                active = tokenRatio(m.training_tokens_t, m.active_parameters_b)
            const px = x(m.date)
            if (mode === 'both') line(svg, px, y(total), px, y(active), '#70828f', '3 4')
            const values =
                mode === 'both'
                    ? [
                          ['total', total, colors.purple],
                          ['active', active, colors.teal],
                      ]
                    : mode === 'total'
                      ? [['total', total, colors.purple]]
                      : [['active', active, colors.teal]]
            values.forEach(([denom, ratio, color]) => {
                point(
                    svg,
                    px,
                    y(ratio),
                    color,
                    `${m.name}, ${denom}: ${fmt(ratio)} tokens per parameter`,
                    () => showModel('moe-detail', m),
                    m.token_disclosure === 'corpus-proxy',
                )
                if (m.active_parameters_b_prefill && denom === 'active') {
                    const prefill = tokenRatio(m.training_tokens_t, m.active_parameters_b_prefill)
                    line(svg, px, y(active), px, y(prefill), colors.teal)
                    point(
                        svg,
                        px,
                        y(prefill),
                        colors.teal,
                        `${m.name}, prefill active: ${fmt(prefill)} tokens per parameter`,
                        () => showModel('moe-detail', m),
                        true,
                    )
                }
            })
            const ratio = mode === 'active' ? active : total
            const anchor = m.id === 'glm' || m.id === 'ultra' ? 'end' : 'start'
            const dx = anchor === 'end' ? -12 : 12
            label(svg, px + dx, y(ratio) - 12, m.name, { class: 'plot-label', 'text-anchor': anchor })
        })
        showModel('moe-detail', rows[rows.length - 1])
    }
    function precisionChart() {
        const svg = $('precision-chart')
        clear(svg)
        const x = (r) => logMap(r, 20, 1000, 100, 850)
        const y = (p) => logMap(p, 0.0001, 10, 330, 35)
        for (const v of [0.0001, 0.001, 0.01, 0.1, 1, 10]) {
            line(svg, 100, y(v), 925, y(v))
            label(svg, 88, y(v) + 4, `${v}×`, { 'text-anchor': 'end' })
        }
        for (const r of [20, 50, 100, 200, 500, 1000]) {
            line(svg, x(r), 35, x(r), 330)
            label(svg, x(r), 356, fmt(r), { 'text-anchor': 'middle' })
        }
        label(svg, 100, 18, 'Extra loss ÷ reference extra loss · logarithmic scale', { class: 'axis-title' })
        label(svg, 510, 391, 'Training tokens per parameter · fixed model size · logarithmic scale', {
            'text-anchor': 'middle',
            class: 'axis-title',
        })
        for (const [bits, color] of [
            [4, colors.orange],
            [6, colors.purple],
            [8, colors.blue],
        ]) {
            const coords = Array.from({ length: 121 }, (_, i) => {
                const r = 20 * Math.pow(50, i / 120)
                return `${x(r)},${y(relativePTQ(r, bits))}`
            }).join(' ')
            add(svg, 'polyline', { points: coords, fill: 'none', stroke: color, 'stroke-width': 3 })
            label(svg, 868, y(relativePTQ(1000, bits)) + 5, `${bits}-bit`, { style: `fill:${color}` })
        }
        const ratio = Number($('training-ratio').value)
        line(svg, x(ratio), 35, x(ratio), 330, '#d3dfe5', '4 5')
        for (const [bits, color] of [
            [4, colors.orange],
            [6, colors.purple],
            [8, colors.blue],
        ])
            add(svg, 'circle', { cx: x(ratio), cy: y(relativePTQ(ratio, bits)), r: 5, fill: color })
        $('ratio-output').textContent = fmt(ratio)
        $('precision-detail').innerHTML =
            `<strong>${fmt(ratio)} tokens per parameter: ${relativePTQ(ratio, 4).toFixed(2)}× the quantization damage of the same model at 20, holding weight bits fixed.</strong><p>More bits lower the fitted damage. This chart does not show total model quality; a larger penalty can coexist with better final quality after more training.</p><p class="small">Reference = 4-bit weight-PTQ penalty at 20 tokens per parameter. No KV-cache prediction is implied.</p>`
    }
    function evidence() {
        for (const m of data.models) {
            const tr = document.createElement('tr')
            const cell = (text) => {
                const td = document.createElement('td')
                td.textContent = text
                tr.append(td)
                return td
            }
            const td = cell('')
            const link = document.createElement('a')
            link.href = data.sources[m.source].url
            link.textContent = m.name
            td.append(link)
            const small = document.createElement('small')
            small.textContent = m.date
            td.append(small)
            cell(
                `${m.token_disclosure === 'lower-bound' ? '≥' : '≈'}${m.training_tokens_t}T${m.token_disclosure === 'corpus-proxy' ? ' corpus' : ''}`,
            )
            cell(
                `${m.parameters_b}B / ${m.active_parameters_b_prefill ? m.active_parameters_b_prefill + '–' : ''}${m.active_parameters_b}B`,
            )
            cell(
                `${m.token_disclosure === 'lower-bound' ? '≥' : '≈'}${fmt(tokenRatio(m.training_tokens_t, m.parameters_b))}`,
            )
            cell(
                `${m.token_disclosure === 'lower-bound' ? '≥' : '≈'}${fmt(tokenRatio(m.training_tokens_t, m.active_parameters_b))}${m.active_parameters_b_prefill ? '–' + fmt(tokenRatio(m.training_tokens_t, m.active_parameters_b_prefill)) : ''}`,
            )
            cell(m.note || 'Published pretraining count; excludes post-training.')
            $('evidence-rows').append(tr)
        }
        data.excluded_current_models.forEach((m) => {
            const li = document.createElement('li')
            li.textContent = `${m.name}: ${m.reason}`
            $('missing-models').append(li)
        })
    }
    $('cost-case').addEventListener('change', () => setCost(Number($('cost-case').value)))
    $('dense-size').addEventListener('change', denseChart)
    $('moe-denominator').addEventListener('change', moeChart)
    $('include-proxy').addEventListener('change', moeChart)
    $('training-ratio').addEventListener('input', precisionChart)
    costChart()
    denseChart()
    moeChart()
    precisionChart()
    evidence()
}
