// Benchmark records for the Cartridge Economics calculator.
//
// Static, PWA-compatible data: every measurement that feeds (or is refused
// entry into) the calculator is recorded here with its provenance, validity
// and known defects, so numbers never circulate detached from how they were
// produced. Records marked validity 'invalid' or 'exploratory' MUST NOT be
// surfaced as presets; only measurement-valid records may seed calculator
// fields. A valid record can still fail the calculator's quality gate or lack
// enough cost inputs for an economic verdict.
//
// Field reference (one record):
//   id                    unique slug
//   validity              'valid' | 'exploratory' | 'invalid'
//   provenance            who ran it, where
//   date                  ISO date of the run, null if unknown
//   model                 exact model/checkpoint
//   dataset               dataset / corpus identity
//   corpusTokens          source corpus tokens
//   docTokens             avg source tokens per document
//   cartridgeTokens       trained Cartridge tokens per document
//   compression           source-to-Cartridge token ratio
//   serializedFormat      on-disk KV format actually written
//   serializedBytesDoc    measured serialized bytes per Cartridge
//   harness               training/eval harness and commit
//   engine                inference engine and commit
//   hardware              GPUs used
//   constructionGpuHours  measured GPU-hours for the whole corpus build
//   selfStudyCostUsd      measured self-study generation + inference cost
//   otherBuildCostUsd     other one-time construction cost
//   requestShape          input/query/output token counts
//   concurrency           concurrency and batching policy
//   baselineRun           {gpuHours, completedRequests} for the baseline path
//   cartridgeRun          {gpuHours, completedRequests} for the Cartridge path
//   loadPath              storage tier and staging path, hit rate
//   ttftMs                {baselineP50, baselineP95, cartridgeP50, cartridgeP95}
//   throughputQps         steady-state completed requests per second
//   qualityMetric         metric name
//   qualityBaseline       baseline score
//   qualityCartridge      Cartridge score
//   screenedRetryOverheadPct
//                         failed work / accepted work after quality screening
//   trainingVariation     seed-count and quality-spread summary
//   quantization          post-training payload and loss measurements
//   servingComparisons    scoped latency and throughput comparisons
//   notes                 free text: methodology, known defects
//
// Optional fields used by the newer records:
//   supersededBy          id of the record that replaced this one as the
//                         calculator preset; the numbers stay valid for
//                         the recipe they were measured on
//   arms                  every evaluated arm: {id, label, bytesDoc,
//                         byteShare, score}; bytesDoc is decimal bytes on
//                         the reference document, byteShare is the fraction
//                         of the 16-bit cartridge bytes
//   codedBytesDoc         bytes of the cartridge through the measured coder
//   storeQualityByShare   scored-store scores by share of the 16-bit
//                         cartridge bytes, one entry per scorer
//   storeBuild            prefill + scoring seconds per record by GPU
//
// Unknown values are null, never zero — the same discipline as the
// calculator itself.

const CARTRIDGE_BENCHMARKS = {
    schemaVersion: 1,
    records: [
        {
            id: 'local-qwen3-0.6b-frozen-sink-mismatch',
            validity: 'invalid',
            provenance: 'Local exploratory run (kvcache-view author)',
            date: null,
            model: 'Qwen3-0.6B',
            dataset: null,
            corpusTokens: null,
            docTokens: null,
            cartridgeTokens: null,
            compression: null,
            serializedFormat: 'bf16',
            serializedBytesDoc: null,
            harness: null,
            engine: null,
            hardware: null,
            constructionGpuHours: null,
            selfStudyCostUsd: null,
            otherBuildCostUsd: null,
            requestShape: null,
            concurrency: null,
            baselineRun: null,
            cartridgeRun: null,
            loadPath: null,
            ttftMs: null,
            throughputQps: null,
            qualityMetric: 'accuracy',
            qualityBaseline: null,
            qualityCartridge: 0,
            notes:
                'INVALID: the Cartridge was trained with a frozen attention-sink prefix that was missing at ' +
                'evaluation, so the 0% accuracy measures the harness defect, not Cartridge quality. Neither its ' +
                'quality nor its timing may be used as economic evidence or as a calculator preset. Supersede ' +
                'this record with a corrected rerun (frozen sink present at eval) before citing any 0.6B number; ' +
                'a corrected 0.6B run validates instrumentation and cost accounting only — it does not estimate ' +
                '8B economics.',
        },
        {
            id: 'qwen3-8b-longhealth-cas-build',
            validity: 'exploratory',
            provenance: 'knlp CAS reproduction harness, 8x H100 80GB',
            date: '2026-07-30',
            model: 'Qwen3-8B',
            dataset: 'LongHealth patient records (patient_01, DLBCL)',
            corpusTokens: null,
            docTokens: 12221,
            cartridgeTokens: 611,
            compression: 20.0,
            serializedFormat: 'bf16',
            serializedBytesDoc: 90735203,
            harness: 'knlp research/cartridges_cas (HazyResearch cartridges @ 8cb6823)',
            engine: 'vLLM Qwen3-8B teacher (self-study synth) + FlexQwen3 train/serve path',
            hardware: '8x H100 80GB',
            constructionGpuHours: null,
            selfStudyCostUsd: null,
            otherBuildCostUsd: null,
            requestShape:
                'baseline prefills ~12221 document + ~131 query tokens; cartridge is a ~611-token ' +
                'KV prefix + ~131 query tokens; 32 output tokens',
            concurrency: 'single stream (latency microbenchmark; not a concurrent load test)',
            baselineRun: null,
            cartridgeRun: null,
            loadPath: null,
            ttftMs: {
                baselineP50: 757.0,
                baselineP95: 773.4,
                cartridgeP50: 80.6,
                cartridgeP95: 94.8,
            },
            throughputQps: null,
            qualityMetric: 'LongHealth option-match accuracy (thinking-on, temp 0.6, mean of >=3 runs)',
            qualityBaseline: 0.855,
            qualityCartridge: 0.5,
            notes:
                'CAS (arXiv:2606.04557) reproduction on Qwen3-8B over LongHealth. Baselines reproduce: ' +
                'no-context 0.39 (paper 0.375), full document in context 0.855 (paper 0.874). Cartridge-path ' +
                'ceiling: an untrained cartridge holding the full document KV, loaded through the cartridge ' +
                'path, scores 0.86 -- so that path has no positional/serialization loss and a perfect ' +
                'cartridge tops out at 0.86. A trained single isolated cartridge reaches 0.50 (best 0.58) ' +
                'against the paper 0.736; the collapse/rescue effect reproduces at 5 cartridges (isolated ' +
                '0.58 alone -> 0.38 co-loaded; mixed-visibility 0.44 -> 0.46). qualityCartridge here is the ' +
                'trained single-cartridge accuracy (0.50); qualityBaseline is the full document in context ' +
                '(0.855). Geometry/bytes are the trained ~611-token cartridge on disk (bf16); the serving ' +
                'A/B timing was collected with an earlier 512-token cartridge -- the prefill saving is a ' +
                'memcpy of the KV prefix and is insensitive to the small token-count difference, dropping ' +
                'TTFT from 757 ms to 81 ms median (677 ms/query) at ~35 tok/s decode both paths. Still null ' +
                '(measured, never estimated): constructionGpuHours/selfStudyCostUsd (no clean end-to-end ' +
                'build-cost measurement yet); throughputQps/loadPath (no concurrent load test yet). Stays ' +
                'exploratory: the trained-cartridge quality is below the paper and below the 0.86 path ' +
                'ceiling, so it is not a deployable preset. Method, deltas against the public Cartridges ' +
                'implementation, and where the remaining gap lives are documented at ' +
                'https://mcgrof.github.io/knlp/cas.html',
        },
        {
            id: 'qwen3-8b-patient02-cas-seed42-20260920',
            validity: 'valid',
            supersededBy: 'qwen3-8b-longhealth-four-record-20261204',
            provenance: 'knlp CAS reproduction, one H100 80GB per training job (older batch-128 recipe)',
            date: '2026-09-20',
            model: 'Qwen3-8B',
            dataset: 'LongHealth patient_02',
            corpusTokens: 12628,
            docTokens: 12628,
            cartridgeTokens: 632,
            compression: 12628 / 632,
            serializedFormat: 'bf16',
            serializedBytesDoc: 93242105,
            harness: 'knlp d562cde; research/cartridges_cas; HazyResearch cartridges 8cb6823; Table-15 protocol',
            engine: 'Qwen3-8B teacher and FlexQwen3 Cartridge train/evaluation path',
            hardware: '1x NVIDIA H100 80GB per training job',
            constructionGpuHours: 8.25,
            selfStudyCostUsd: null,
            otherBuildCostUsd: null,
            requestShape: null,
            concurrency: null,
            baselineRun: null,
            cartridgeRun: null,
            loadPath: null,
            ttftMs: null,
            throughputQps: null,
            qualityMetric: 'LongHealth option-match accuracy (60 questions, temperature 0.6)',
            qualityBaseline: 0.9833,
            qualityCartridge: 0.7833,
            screenedRetryOverheadPct: 40,
            trainingVariation: {
                distinctSeeds: 7,
                accepted: 5,
                failed: 2,
                meanAccuracy: 0.6667,
                sampleStdDev: 0.1828,
                acceptedMinAccuracy: 0.75,
                acceptedMaxAccuracy: 0.8,
            },
            quantization: {
                rawPayloadMiB: {
                    bf16: 88.875,
                    k16v8: 66.65625,
                    k8v8: 44.4375,
                },
                relativeLossIncreasePct: {
                    k16v8Min: 0.029,
                    k16v8Max: 0.038,
                    k8v8Min: 0.873,
                    k8v8Max: 1.303,
                },
                nativePatient01DecisionMatch: '20/20',
            },
            servingComparisons: {
                fullTextToCartridge: {
                    baselineP50Ms: 757,
                    cartridgeP50Ms: 80.6,
                    scope: 'Older patient_01 single-stream run with a 512-token Cartridge',
                },
                fusedK16V8VsBf16: [
                    {
                        batch: 1,
                        throughputDeltaPct: 0.42,
                        ttftDeltaPct: -2.92,
                    },
                    {
                        batch: 16,
                        throughputDeltaPct: 0.52,
                        ttftDeltaPct: -3.96,
                    },
                ],
            },
            notes:
                'Measurement-valid patient_02 seed-42 reproduction. Four clean one-job-per-GPU runs took ' +
                "8.21-8.29 H100 hours; 8.25 GPU-hours is this preset's rounded training-only measurement. " +
                'The self-study generation cost was not captured, so total construction cost remains unknown. ' +
                'Across seven distinct seeds, five scored 0.75-0.80 and two scored 0.40. Screening the two failed ' +
                'artifacts and replacing them would add two failed runs per five accepted runs, or 40% retry work ' +
                'if this small-sample rate held. The selected deterministic seed-42 artifact scored 0.7833 versus ' +
                'the patient_02 full-document reference at 0.9833, so it fails a one-point parity gate. The BF16 ' +
                'file is 93,242,105 bytes; raw payload is 88.875 MiB because serialization adds framing and ' +
                'metadata. Post-training fake quantization over three trained patient_02 artifacts raises ' +
                'evaluation loss by 0.029-0.038% for K16/V8 and 0.873-1.303% for symmetric K8/V8. Lower loss is ' +
                'better. Corrected native K16/V8 serving matches BF16 decisions on all 20 patient_01 questions; ' +
                'that small check is not a broad quality result. The fused H100 comparison uses patient_01 and ' +
                'shows +0.42%/+0.52% throughput and -2.92%/-3.96% TTFT at batches 1/16 versus the ordinary BF16 ' +
                'Cartridge. The older 757 ms to 80.6 ms full-text/Cartridge TTFT result is single-stream and is ' +
                'not a matched production-cost measurement. Self-study, matched all-in inference, concurrent load, ' +
                'and storage-load measurements remain null. See https://knlp.io/cas.html and ' +
                'https://knlp.io/cartridge-asymmetric-quantization.html. SUPERSEDED as the calculator preset by ' +
                'the four-record panel below (batch-32 recipe); the numbers here were measured and stay valid for ' +
                'the older batch-128 recipe only. Its 40% retry allowance does not carry over to the new recipe.',
        },
        {
            // Measured preset. Numbers are from the knlp cartridge study,
            // https://knlp.io/cartridges.html. Bytes are decimal bytes on
            // patient 01 (12,274 key-value rows). A Qwen3-8B key-value row is
            // 147,456 bytes in bf16: 36 layers x 8 KV heads x 128 dims x 2
            // (K and V) x 2 bytes.
            id: 'qwen3-8b-longhealth-four-record-20261204',
            validity: 'valid',
            provenance: 'knlp cartridge study (https://knlp.io/cartridges.html)',
            date: '2026-12-04',
            model: 'Qwen3-8B (reader)',
            dataset: 'LongHealth, four patient records, 20 questions each (80 questions)',
            corpusTokens: null,
            docTokens: 12274,
            docTokensRange: [10034, 12760],
            bytesPerKvRow: 147456,
            cartridgeTokens: 615,
            compression: 12274 / 615,
            serializedFormat: 'bf16',
            serializedBytesDoc: 90685440,
            codedFormat: 'k8v4r (8-bit keys, 4-bit values with a range per row)',
            codedBytesDoc: 34955140,
            codedByteShare: 0.385,
            harness: 'knlp cartridge study, Qwen3-8B reader; fitted-start recipe',
            engine: 'Qwen3-8B reader; thinking on, temperature 0.6, top-k 20, top-p 0.95, answers up to 4,096 tokens',
            hardware:
                'one A100-40GB per cartridge for training; one H100 SXM for the fitted start, the store builds and ' +
                'the panel evaluation; one RTX 4090 for a second store-build timing',
            constructionGpuHours: 7.4,
            constructionGpuHoursRange: [7.3, 7.5],
            constructionGpu: 'A100-40GB',
            constructionSecondsPerUpdate: 18.7,
            constructionH100HoursEstimate: 2.8,
            constructionH100EstimateBasis:
                'the H100 ran 2.67x faster than the A100 at batch 128 (28 s vs 74.7 s per update); ' +
                'not measured at batch 32',
            recipe: {
                start: 'fitted (teacher capture then fit)',
                sequencesPerUpdate: 32,
                packedSeqLen: 2048,
                learningRate: 0.035,
                updates: 1440,
                beta2: 0.999,
                seeds: [42, 43],
            },
            fittedStartMinutesH100: { captureMin: 5, captureMax: 14, fitMin: 5, fitMax: 6 },
            selfStudy: {
                answeredQuestionsPerRecordMin: 3250,
                answeredQuestionsPerRecordMax: 4420,
                questionWriter: '70B-class model',
                answers: 'reader answers with top-20 log-probabilities',
                wallTimeHours: null,
                status:
                    'wall time not measured on this reader; measured on the Qwen3-14B record below ' +
                    '(15,500 answers in 2.5 GPU-hours on four H100)',
            },
            selfStudyCostUsd: null,
            otherBuildCostUsd: null,
            requestShape: null,
            concurrency: null,
            baselineRun: null,
            cartridgeRun: null,
            loadPath: null,
            ttftMs: null,
            throughputQps: null,
            qualityMetric:
                'LongHealth mean fraction of correct runs: 80 questions x 6 sampled runs per arm (480 answers), ' +
                'thinking on',
            qualityNoRecord: 0.417,
            qualityBaseline: 0.875,
            qualityCartridge: 0.719,
            arms: [
                { id: 'no-record', label: 'No record', bytesDoc: 0, byteShare: 0, score: 0.417 },
                {
                    id: 'whole-record',
                    label: 'Whole record in context (12,274 rows)',
                    bytesDoc: 12274 * 147456,
                    byteShare: null,
                    score: 0.875,
                },
                {
                    id: 'cartridge-16bit-fitted-seed42',
                    label: 'Trained 16-bit cartridge, fitted start, seed 42',
                    bytesDoc: 90685440,
                    byteShare: 1.0,
                    score: 0.719,
                },
                {
                    id: 'cartridge-16bit-fitted-seed43',
                    label: 'Trained 16-bit cartridge, fitted start, seed 43',
                    bytesDoc: 90685440,
                    byteShare: 1.0,
                    score: 0.733,
                },
                {
                    id: 'cartridge-16bit-native',
                    label: 'Trained 16-bit cartridge, native start',
                    bytesDoc: 90685440,
                    byteShare: 1.0,
                    score: 0.7,
                },
                {
                    id: 'cartridge-coded-seed42',
                    label: 'Fitted cartridge through the k8v4r coder, seed 42',
                    bytesDoc: 34955140,
                    byteShare: 0.385,
                    score: 0.71,
                },
                {
                    id: 'cartridge-coded-seed43',
                    label: 'Fitted cartridge through the k8v4r coder, seed 43',
                    bytesDoc: 34955140,
                    byteShare: 0.385,
                    score: 0.721,
                },
                {
                    id: 'store-repeat-0.385',
                    label: 'Scored store, repeat-pass scorer (KVzip), coded, 0.385 of the bytes',
                    bytesDoc: 34546476,
                    byteShare: 0.385,
                    score: 0.698,
                },
                {
                    id: 'store-kvzipplus-0.385',
                    label: 'Scored store, KVzip+ scorer, coded, 0.385 of the bytes',
                    bytesDoc: 34546476,
                    byteShare: 0.385,
                    score: 0.69,
                },
                {
                    id: 'store-repeat-0.5',
                    label: 'Scored store, repeat-pass scorer (KVzip), coded, 0.5 of the bytes',
                    bytesDoc: 44707164,
                    byteShare: 0.5,
                    score: 0.723,
                },
                {
                    id: 'store-kvzipplus-0.5',
                    label: 'Scored store, KVzip+ scorer, coded, 0.5 of the bytes',
                    bytesDoc: 44707164,
                    byteShare: 0.5,
                    score: 0.752,
                },
                {
                    id: 'store-repeat-0.77',
                    label: 'Scored store, repeat-pass scorer (KVzip), coded, 0.77 of the bytes',
                    bytesDoc: 68754044,
                    byteShare: 0.77,
                    score: 0.773,
                },
                {
                    id: 'store-kvzipplus-0.77',
                    label: 'Scored store, KVzip+ scorer, coded, 0.77 of the bytes',
                    bytesDoc: 68754044,
                    byteShare: 0.77,
                    score: 0.819,
                },
                {
                    id: 'store-16bit-0.77',
                    label: 'Scored store, 16-bit cells without the coder, 0.77 of the bytes',
                    bytesDoc: null,
                    byteShare: 0.77,
                    score: 0.773,
                },
            ],
            // Scored-store quality by share of the 16-bit cartridge bytes, the
            // table the calculator's store path reads. Stores use the coder.
            storeQualityByShare: [
                { share: 0.385, bytesDoc: 34546476, kvzipPlus: 0.69, repeat: 0.698 },
                { share: 0.5, bytesDoc: 44707164, kvzipPlus: 0.752, repeat: 0.723 },
                { share: 0.77, bytesDoc: 68754044, kvzipPlus: 0.819, repeat: 0.773 },
            ],
            storeGeometry: {
                cellsTotal: 3534912,
                keptCellsAt0385: 134784,
                templateRows16bit: 54,
                templateBytes: 7962624,
                coderCellGainAtEqualBytes: 2.6,
            },
            storeBuild: {
                method: 'one prefill plus one scoring pass; no training, no synthesis',
                repeatScorerSecondsPerRecordH100: [9, 14],
                kvzipPlusSecondsPerRecordH100: [10, 17],
                fourRecordCutWithModelLoadSecondsH100: [62, 68],
                secondsPerRecordRtx4090: [15, 23],
                defaultSecondsPerRecordH100: 15,
            },
            statistics: {
                method: 'exact sign test over questions, 95% bootstrap interval',
                equalBytes: 'store and coded cartridge tie; no decision',
                share0_5: 'store +0.033 over the 16-bit cartridge; no decision',
                share0_77: 'KVzip+ store +0.10 over the seed-42 16-bit cartridge; no decision, p 0.099',
            },
            evaluationH100Hours: { noRecord: 0.7, cartridges: 1.5, stores: 3, wholeRecord: 4.9 },
            screenedRetryOverheadPct: 0,
            trainingVariation: {
                runs: 6,
                failed: 0,
                note: 'no failed seed in twelve batch-32 runs (eight fitted-start, four native-start) across four patients; the retry rate is unmeasured, not zero',
            },
            notes:
                'Measurement-valid four-record LongHealth panel with a Qwen3-8B reader: 20 questions per record, ' +
                'six sampled runs per question, 480 answers per arm, thinking on, answers up to 4,096 tokens, ' +
                'temperature 0.6, top-k 20, top-p 0.95; score is the mean fraction of runs correct. Record lengths ' +
                'run 10,034 to 12,760 key-value rows; patient 01 is 12,274 rows, 1.81 GB as a whole-record cache. ' +
                'The cartridge is 615 rows (one frozen sink row plus a first-tokens start, ceil(rows/20)), ' +
                '90,685,440 bytes at 16 bits and 34,955,140 bytes through the k8v4r coder (0.385 of the 16-bit ' +
                'bytes). Training: fitted start, 32 packed 2,048-token sequences per update, learning rate 0.035, ' +
                '1,440 updates, beta2 0.999; 7.3 to 7.5 hours per cartridge on one A100-40GB (18.7 s per update). ' +
                'The 2.8 H100-hour figure is an ESTIMATE from the 2.67x A100-to-H100 speedup measured at batch 128 ' +
                '(74.7 s vs 28 s per update), not a batch-32 measurement. The fitted start adds 5 to 14 minutes of ' +
                'teacher capture and 5 to 6 minutes of fitting on an H100. Self-study synthesis (about 3,250 to ' +
                '4,420 answered questions per record, questions written by a 70B-class model, answers and top-20 ' +
                'log-probabilities from the reader) has no measured wall time yet, so selfStudyCostUsd stays null ' +
                'and the preset cannot state a total construction cost. The scored store is built from one prefill ' +
                'plus one scoring pass: 9 to 14 s per record (repeat scorer) or 10 to 17 s (KVzip+) on an H100 SXM, ' +
                '62 to 68 s for all four records including model load, 15 to 23 s per record on an RTX 4090. ' +
                'Every store keeps 54 template rows at 16 bits (7,962,624 bytes); at 0.385 of the cartridge bytes ' +
                'it keeps 134,784 of 3,534,912 cells (3.8%). Statistics (exact sign test over questions, 95% ' +
                'bootstrap): at equal bytes the store and the coded cartridge tie; at 0.5 of the bytes the store ' +
                'is +0.033 over the 16-bit cartridge with no decision; at 0.77 the KVzip+ store is +0.10 over the ' +
                'seed-42 16-bit cartridge, no decision at p 0.099. A 16-bit-cell store without the coder scores 0.773 at ' +
                '0.77 of the bytes, so the coder buys about 2.6x the cells at equal bytes. Evaluation cost, for ' +
                'context only: one 480-answer panel on one H100 took 0.7 h (no record), 1.5 h (cartridges), 3 h ' +
                '(stores, longer thinking) and 4.9 h (whole record). No failed seed was observed in twelve batch-32 ' +
                'runs across four patients, so the retry allowance is 0 with the rate unmeasured rather than zero. ' +
                'Matched production cost per request, concurrent load and storage-load behaviour remain null; the ' +
                'panel supports a build-compute and bytes comparison, not a per-query serving verdict. All of this ' +
                'holds for this panel and this reader; it is not a general result.',
        },
        {
            // Second measured reader. Numbers are from the knlp cartridge
            // study, https://knlp.io/cartridges-vs-stores.html, section 8.
            // Bytes are decimal bytes on patient 01 (12,274 key-value rows). A
            // Qwen3-14B key-value row is 163,840 bytes in bf16: 40 layers x 8
            // KV heads x 128 dims x 2 (K and V) x 2 bytes. Every build stage
            // was timed on one H100 SXM, synthesis included.
            id: 'qwen3-14b-longhealth-four-record-20261206',
            validity: 'valid',
            provenance: 'knlp cartridge study (https://knlp.io/cartridges-vs-stores.html)',
            date: '2026-12-06',
            model: 'Qwen3-14B (reader)',
            dataset: 'LongHealth, four patient records, 20 questions each (80 questions)',
            corpusTokens: null,
            docTokens: 12274,
            docTokensRange: [10034, 12760],
            bytesPerKvRow: 163840,
            cartridgeTokens: 615,
            compression: 12274 / 615,
            serializedFormat: 'bf16',
            // The byte reference the store cuts used: 614 token rows at
            // 163,840 bytes; with the frozen sink row the file holds
            // 100,761,600 bytes of keys and values.
            serializedBytesDoc: 100597760,
            codedFormat: 'k8v4r (8-bit keys, 4-bit values with a range per row)',
            codedBytesDoc: 38839044,
            codedByteShare: 0.386,
            harness: 'knlp cartridge study, Qwen3-14B reader; fitted-start recipe',
            engine: 'Qwen3-14B reader; thinking on, temperature 0.6, top-k 20, top-p 0.95, answers up to 4,096 tokens',
            hardware: 'one 8x H100 SXM 80GB pod for every stage: synthesis, starts, training, store builds, panels',
            constructionGpuHours: 4.15,
            constructionGpuHoursRange: [4.11, 4.23],
            constructionGpu: 'H100 SXM 80GB',
            constructionSecondsPerUpdate: 10.45,
            constructionSecondsPerUpdateRange: [10.3, 10.6],
            constructionH100HoursEstimate: null,
            constructionH100EstimateBasis: 'measured on the H100 (twelve trainings), no estimate needed',
            // Build compute per record on one H100, in seconds: the record's
            // share of the synthesis (by its row count), its start and its
            // training. Fitted start against native start.
            buildSecondsPerRecordH100: { fitted: [17265, 18239], native: [16774, 17684] },
            recipe: {
                start: 'fitted (teacher capture then fit)',
                sequencesPerUpdate: 32,
                packedSeqLen: 2048,
                learningRate: 0.035,
                updates: 1440,
                beta2: 0.999,
                seeds: [42, 43],
            },
            nativeStartSecondsH100: 16,
            fittedStartSecondsH100: { min: 449, max: 538, solveMin: 371, solveMax: 466, captureBytes: 9.5e9 },
            selfStudy: {
                answeredQuestionsPerRecordMin: 3326,
                answeredQuestionsPerRecordMax: 4224,
                answeredQuestionsTotal: 15500,
                questionWriter: '70B-class model; the question set was written for the 8B study and reused',
                answers: 'reader answers with top-20 log-probabilities, vLLM, four servers',
                gpuSeconds: 9066,
                gpuSecondsPerRecordMean: 2266,
                wallTimeHours: 0.64,
                gpus: 4,
                status: 'measured: 2,169 to 2,321 s per server of 3,875 answers; question writing not included',
            },
            selfStudyCostUsd: null,
            otherBuildCostUsd: null,
            requestShape: null,
            concurrency: null,
            baselineRun: null,
            cartridgeRun: null,
            loadPath: null,
            ttftMs: null,
            throughputQps: null,
            qualityMetric:
                'LongHealth mean fraction of correct runs: 80 questions x 6 sampled runs per arm (480 answers), ' +
                'thinking on',
            qualityNoRecord: 0.469,
            qualityBaseline: 0.873,
            qualityCartridge: 0.752,
            arms: [
                { id: 'no-record', label: 'No record', bytesDoc: 0, byteShare: 0, score: 0.469 },
                {
                    id: 'whole-record',
                    label: 'Whole record in context (12,274 rows)',
                    bytesDoc: 12274 * 163840,
                    byteShare: null,
                    score: 0.873,
                },
                {
                    id: 'cartridge-16bit-fitted-seed42',
                    label: 'Trained 16-bit cartridge, fitted start, seed 42',
                    bytesDoc: 100597760,
                    byteShare: 1.0,
                    score: 0.752,
                },
                {
                    id: 'cartridge-16bit-fitted-seed43',
                    label: 'Trained 16-bit cartridge, fitted start, seed 43',
                    bytesDoc: 100597760,
                    byteShare: 1.0,
                    score: 0.748,
                },
                {
                    id: 'cartridge-16bit-native',
                    label: 'Trained 16-bit cartridge, native start',
                    bytesDoc: 100597760,
                    byteShare: 1.0,
                    score: 0.69,
                },
                {
                    id: 'cartridge-coded-seed42',
                    label: 'Fitted cartridge through the k8v4r coder, seed 42',
                    bytesDoc: 38839044,
                    byteShare: 0.386,
                    score: 0.74,
                },
                {
                    id: 'cartridge-coded-seed43',
                    label: 'Fitted cartridge through the k8v4r coder, seed 43',
                    bytesDoc: 38839044,
                    byteShare: 0.386,
                    score: 0.738,
                },
                {
                    id: 'store-kvzipplus-0.2',
                    label: 'Scored store, KVzip+ scorer, coded, 0.2 of the bytes',
                    bytesDoc: 20119552,
                    byteShare: 0.2,
                    score: 0.5,
                },
                {
                    id: 'store-kvzipplus-0.385',
                    label: 'Scored store, KVzip+ scorer, coded, 0.385 of the bytes',
                    bytesDoc: 38730137,
                    byteShare: 0.385,
                    score: 0.8,
                },
                {
                    id: 'store-kvzipplus-0.5',
                    label: 'Scored store, KVzip+ scorer, coded, 0.5 of the bytes',
                    bytesDoc: 50298880,
                    byteShare: 0.5,
                    score: 0.852,
                },
                {
                    id: 'store-kvzipplus-0.77',
                    label: 'Scored store, KVzip+ scorer, coded, 0.77 of the bytes',
                    bytesDoc: 77460275,
                    byteShare: 0.77,
                    score: 0.871,
                },
                {
                    id: 'store-kvzipplus-1.0',
                    label: 'Scored store, KVzip+ scorer, coded, 1.0 of the bytes',
                    bytesDoc: 100597760,
                    byteShare: 1.0,
                    score: 0.877,
                },
                {
                    id: 'store-repeat-0.385',
                    label: 'Scored store, repeat-pass scorer (KVzip), coded, 0.385 of the bytes',
                    bytesDoc: 38730137,
                    byteShare: 0.385,
                    score: 0.696,
                },
                {
                    id: 'store-repeat-0.77',
                    label: 'Scored store, repeat-pass scorer (KVzip), coded, 0.77 of the bytes',
                    bytesDoc: 77460275,
                    byteShare: 0.77,
                    score: 0.842,
                },
                {
                    id: 'store-gate-0.385',
                    label: 'Scored store, Fast KVzip gate released for Qwen3-14B with its 2% window, coded, 0.385',
                    bytesDoc: 38730137,
                    byteShare: 0.385,
                    score: 0.44,
                },
                {
                    id: 'store-gate-0.77',
                    label: 'Scored store, Fast KVzip gate released for Qwen3-14B with its 2% window, coded, 0.77',
                    bytesDoc: 77460275,
                    byteShare: 0.77,
                    score: 0.827,
                },
            ],
            // Scored-store quality by share of the 16-bit cartridge bytes.
            // Shares without a measured scorer hold null for that scorer.
            storeQualityByShare: [
                { share: 0.2, bytesDoc: 20119552, kvzipPlus: 0.5, repeat: null, gate: null },
                { share: 0.385, bytesDoc: 38730137, kvzipPlus: 0.8, repeat: 0.696, gate: 0.44 },
                { share: 0.5, bytesDoc: 50298880, kvzipPlus: 0.852, repeat: null, gate: null },
                { share: 0.77, bytesDoc: 77460275, kvzipPlus: 0.871, repeat: 0.842, gate: 0.827 },
                { share: 1.0, bytesDoc: 100597760, kvzipPlus: 0.877, repeat: null, gate: null },
            ],
            storeGeometry: {
                cellsTotal: 12274 * 40 * 8,
                templateRows16bit: 54,
                templateBytes: 54 * 163840,
            },
            storeBuild: {
                method: 'one prefill plus one scoring pass; no training, no synthesis',
                fourRecordCutWithModelLoadSecondsH100: [81, 140],
                fourRecordCutGateSecondsH100: [24, 27],
                secondsPerRecordH100: [22, 35],
                defaultSecondsPerRecordH100: 25,
            },
            statistics: {
                method: 'exact sign test over questions, 95% bootstrap interval',
                equalBytes:
                    'KVzip+ store +0.060 over the coded cartridge (interval -0.017 to +0.140, p 0.28); no decision',
                share0_5: 'KVzip+ store +0.100 over the 16-bit cartridge (interval +0.033 to +0.169, p 0.041); above',
                share0_77: 'KVzip+ store +0.119 over the 16-bit cartridge (interval +0.050 to +0.190, p 0.007); above',
                share0_77_vs_whole: 'KVzip+ store -0.002 against the whole record (9 up, 9 down, p 1); no decision',
                share0_2: 'KVzip+ store -0.252 under the 16-bit cartridge (p 3e-6); below',
                crossing: '0.385 of the 16-bit cartridge bytes, as on Qwen3-8B',
                fittedVsNative: '+0.062 (interval +0.000 to +0.125, p 0.017); no decision by the rule',
            },
            evaluationH100Hours: { noRecord: 0.65, cartridges: [1.6, 1.8], stores: [2.3, 3.6], wholeRecord: 4.4 },
            screenedRetryOverheadPct: 0,
            trainingVariation: {
                runs: 12,
                failed: 0,
                note: 'no failed seed in twelve batch-32 runs (eight fitted-start, four native-start) across four patients; the retry rate is unmeasured, not zero',
            },
            podRun: { hours: 24.2, gpuHours: 193, workGpuHours: 92.7, usd: 849, usdPerGpuHour: 4.39 },
            notes:
                'Measurement-valid four-record LongHealth panel with a Qwen3-14B reader, the same questions, runs, ' +
                'sampler and readout rule as the Qwen3-8B record. Patient 01 is 12,274 rows, 2.01 GB as a ' +
                'whole-record cache; the cartridge is 615 rows, 100.6 MB at 16 bits (the store byte reference) ' +
                'and 38.8 MB through the k8v4r coder. Every build stage was timed on one H100 SXM: synthesis of ' +
                '15,500 answers took 2,169 to 2,321 s per server on four servers (9,066 GPU-seconds, 38.5 min of ' +
                'wall); the native start 16 s; the fitted start 449 to 538 s; training 10.3 to 10.6 s per update, ' +
                '4.1 to 4.2 h per cartridge over twelve cartridges. A fitted cartridge therefore costs 17,265 to ' +
                '18,239 GPU-seconds per record (4.8 to 5.1 h) before its first answer; a store costs 22 to 35 ' +
                'GPU-seconds (one quarter of a four-record cut of 81 to 140 s with the model load; the gate cut ' +
                'takes 24 to 27 s). The self-study questions were written once for the 8B study and reused, so ' +
                'question writing is not in the cartridge cost. Scores: no record 0.469, whole record 0.873; ' +
                '16-bit fitted cartridge 0.752 and 0.748 (seeds 42, 43), coded 0.740 and 0.738, native start ' +
                '0.690; KVzip+ store 0.500, 0.800, 0.852, 0.871, 0.877 at 0.2, 0.385, 0.5, 0.77, 1.0 of the ' +
                'cartridge bytes; repeat store 0.696 and 0.842 at 0.385 and 0.77; the Fast KVzip gate released ' +
                'for Qwen3-14B with its 2% window 0.440 and 0.827. Statistics: at equal coded bytes the store is ' +
                '+0.060 over the coded cartridge, no decision (p 0.28); at 0.5 of the bytes +0.100 over the ' +
                '16-bit cartridge, above (p 0.041); at 0.77 +0.119, above (p 0.007), and level with the whole ' +
                'record (-0.002, p 1); at 0.2 the store is below the cartridge by 0.252. KVzip+ leads the repeat ' +
                'pass by +0.104 at 0.385 (p 0.0003). The fitted start reads +0.062 over the native start (p ' +
                '0.017) with an interval whose low end is +0.000, so the rule gives no decision. Evaluation cost, ' +
                'for context only: one 480-answer panel took 0.65 h (no record), 1.6 to 1.8 h (cartridges), 2.3 ' +
                "to 3.6 h (stores) and 4.4 h (whole record); the differences follow the answers' thinking " +
                'length. The pod ran 24.2 h (193 GPU-hours, 849 USD at 4.39 USD per GPU-hour), of which about ' +
                '92.7 GPU-hours were work; the rest was idle time from operator errors and queue slack. Matched ' +
                'production cost per request, concurrent load and storage-load behaviour remain null. The result ' +
                'holds for this panel and two readers of one family; it is not a general result.',
        },
    ],
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = CARTRIDGE_BENCHMARKS
}
