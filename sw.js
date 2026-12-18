const CACHE_NAME = 'kvcache-view-v14'
const urlsToCache = [
    './',
    './index.html',
    './training-inference-efficiency.html',
    './training-inference-efficiency.css',
    './training-inference-efficiency.js',
    './training-inference-data.js',
    './data/training-inference/observations.json',
    './thumbnails/training-inference-efficiency.webp',
    './thumbnails/architecture-comparison.webp',
    './model-lifetime.html',
    './model-lifetime.js',
    './model-lifetime.css',
    './model-lifetime-math.js',
    './model-lifetime-huggingface.js',
    './data/openrouter/model-lifetime.json',
    './data/openrouter/huggingface-comparison.json',
    './thumbnails/model-lifetime.svg',
    './agentic-kv-economics.html',
    './cache-reuse-projections.html',
    './kv-offload.css',
    './kv-offload-math.js',
    './kv-offload-data.js',
    './agentic-kv-economics.js',
    './cache-reuse-projections.js',
    './thumbnails/agentic-kv-economics.svg',
    './thumbnails/cache-reuse-projections.svg',
    './hybrid-trends.html',
    './attention-trends.html',
    './context-demand.html',
    './cache-telemetry.html',
    './openrouter.css',
    './openrouter.js',
    './thumbnails/hybrid-trends.svg?v=849c6ad8965e',
    './thumbnails/attention-trends.svg?v=08b9354a1d29',
    './thumbnails/context-demand.svg',
    './thumbnails/cache-telemetry.svg',
    './inference.html',
    './train.html',
    './visualization.js',
    './cartridge-economics.html',
    './cartridge-report.css',
    './cartridge-economics.js',
    './cartridge-pricing.js',
    './cartridge-benchmarks.js',
    './thumbnails/cartridge-economics.webp',
    './manifest.json',
    './icon-192.png',
    './icon-512.png',
]

self.addEventListener('install', (event) => {
    self.skipWaiting()
    event.waitUntil(
        caches.open(CACHE_NAME).then((cache) => {
            return cache.addAll(urlsToCache)
        }),
    )
})

// Network-first for navigations/HTML so renamed or replaced pages don't get
// shadowed by a stale cache entry. Interactive analysis pages also need fresh
// shared styles/scripts when their charts change. Cache-first for other assets.
self.addEventListener('fetch', (event) => {
    const req = event.request
    const isHTML = req.mode === 'navigate' || (req.headers.get('accept') || '').includes('text/html')
    const url = new URL(req.url)
    const isAnalysisAsset =
        url.origin === self.location.origin &&
        (/\/(openrouter|kv-offload(?:-math|-data)?|agentic-kv-economics|cache-reuse-projections|model-lifetime(?:-math|-huggingface)?|cartridge-report|training-inference-(?:efficiency|data))\.(css|js)$/.test(
            url.pathname,
        ) ||
            /\/thumbnails\/(hybrid|attention)-trends\.svg$/.test(url.pathname) ||
            /\/data\/openrouter\/((hybrid|attention)-trends(-provenance)?|(architecture|attention)-registry|model-lifetime|huggingface-comparison)\.json$/.test(
                url.pathname,
            ) ||
            /\/data\/training-inference\/observations\.json$/.test(url.pathname))

    if (isHTML || isAnalysisAsset) {
        event.respondWith(
            fetch(req)
                .then((response) => {
                    const copy = response.clone()
                    caches.open(CACHE_NAME).then((cache) => cache.put(req, copy))
                    return response
                })
                .catch(() =>
                    caches.match(req).then((r) => r || caches.match(isAnalysisAsset ? url.pathname : './index.html')),
                ),
        )
        return
    }

    event.respondWith(
        caches.match(req).then((response) => {
            if (response) {
                return response
            }
            return fetch(req)
        }),
    )
})

self.addEventListener('activate', (event) => {
    const cacheWhitelist = [CACHE_NAME]
    event.waitUntil(
        caches
            .keys()
            .then((cacheNames) => {
                return Promise.all(
                    cacheNames.map((cacheName) => {
                        if (cacheWhitelist.indexOf(cacheName) === -1) {
                            return caches.delete(cacheName)
                        }
                    }),
                )
            })
            .then(() => self.clients.claim()),
    )
})
