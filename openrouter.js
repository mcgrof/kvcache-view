// SPDX-License-Identifier: MIT
// Progressive enhancement only: all chart and model data is rendered as HTML.
document.querySelectorAll('[data-model-table]').forEach((table) => {
    const section = table.closest('section')
    const search = section.querySelector('[data-model-search]')
    const category = section.querySelector('[data-category-filter]')
    const status = section.querySelector('[data-result-count]')
    const rows = Array.from(table.tBodies[0].rows)
    const haystacks = rows.map((row) => row.textContent.toLowerCase())
    const filter = () => {
        const query = search.value.trim().toLowerCase()
        const selected = category.value
        let count = 0
        rows.forEach((row, index) => {
            const match =
                (!selected || row.dataset.category === selected) && (!query || haystacks[index].includes(query))
            row.hidden = !match
            if (match) count++
        })
        status.textContent = `${count} of ${rows.length} model variants shown.`
    }
    search.addEventListener('input', filter)
    category.addEventListener('change', filter)
})

// Read the same monthly values as the accessible table. A tap anywhere in
// the plot selects a month, including months with no visible markers.
document.querySelectorAll('.trends-page figure').forEach((figure) => {
    const svg = figure.querySelector('svg')
    const table = figure.nextElementSibling?.querySelector('table')
    const grid = svg?.querySelector('.gridline')
    if (!grid || !table) return
    const rows = table.tBodies[0].rows
    const labels = figure.querySelectorAll('.legend li')
    if (!rows.length || rows[0].cells.length !== labels.length + 2) return

    const left = grid.x1.baseVal.value
    const right = grid.x2.baseVal.value
    const step = (right - left) / Math.max(1, rows.length - 1)
    const cursor = document.createElementNS(svg.namespaceURI, 'line')
    cursor.setAttribute('y1', 24)
    cursor.setAttribute('y2', grid.y1.baseVal.value)
    cursor.setAttribute('stroke', '#a8bce2')
    cursor.setAttribute('stroke-dasharray', '4 5')
    svg.insertBefore(cursor, svg.firstChild)
    const picker = document.createElement('input')
    picker.type = 'range'
    picker.min = 0
    picker.max = rows.length - 1
    picker.setAttribute('aria-label', 'Month for ' + svg.querySelector('title').textContent.trim())
    const stamp = document.createElement('strong')
    const names = Array.from(labels, (label) => label.textContent.trim())
    const values = Array.from(labels, (label) => label.appendChild(document.createElement('strong')))
    const controls = document.createElement('div')
    controls.className = 'month-picker'
    controls.append(stamp, picker)
    figure.querySelector('figcaption').prepend(controls)
    const select = (index) => {
        picker.value = index
        const cells = Array.from(rows[Number(picker.value)].cells, (cell) => cell.textContent.trim())
        if (stamp.textContent === cells[0]) return
        stamp.textContent = cells[0]
        cursor.setAttribute('x1', left + picker.value * step)
        cursor.setAttribute('x2', left + picker.value * step)
        values.forEach((value, i) => (value.textContent = cells[i + 2]))
        picker.setAttribute(
            'aria-valuetext',
            [cells[0], ...names.map((name, i) => name + ' ' + cells[i + 2])].join(', '),
        )
    }
    picker.addEventListener('input', () => select(picker.value))
    const point = (event) => {
        const bounds = svg.getBoundingClientRect()
        const x = ((event.clientX - bounds.left) * svg.viewBox.baseVal.width) / bounds.width
        select(Math.round((x - left) / step))
    }
    svg.addEventListener('click', point)
    svg.addEventListener('pointermove', (event) => {
        if (event.pointerType === 'mouse') point(event)
    })
    select(rows.length - 1)
})
