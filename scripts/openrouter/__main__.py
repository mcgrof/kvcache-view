# SPDX-License-Identifier: MIT
"""Run with python3 -m scripts.openrouter; make targets wrap this entry point."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from .client import (BUCKETS, Client, DataError, FLOOR, atomic_write, completed_day,
                     fetch_catalog, load_rankings, read_json, update_rankings,
                     write_json)

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["all", "trends", "attention", "context", "comparison", "cache", "lifetime"], default="all", nargs="?")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=FLOOR)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=completed_day())
    parser.add_argument("--offline", action="store_true", help="Render saved snapshots; never access the network")
    parser.add_argument("--full-refresh", action="store_true", help="Refetch each requested year, including historical corrections")
    args = parser.parse_args(argv)
    if args.start < FLOOR or args.start > args.end or args.end > completed_day():
        parser.error("Use 2025-01-01 <= start <= end <= yesterday in UTC")
    data_dir = ROOT / "data" / "openrouter"
    lock_id = hashlib.sha256(str(ROOT).encode()).hexdigest()[:20]
    with open(Path(tempfile.gettempdir()) / ("kvcache-openrouter-" + lock_id + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, data_dir)


def version_thumbnails(outputs):
    """Keep homepage and offline URLs in sync with the SVGs in this refresh."""
    for path, svg in list(outputs.items()):
        if path.parent != ROOT / "thumbnails":
            continue
        asset = path.relative_to(ROOT).as_posix()
        version = hashlib.sha256(svg.encode()).hexdigest()[:12]
        pattern = re.escape(asset) + r"""(?:\?v=[0-9a-f]+)?(?=['"])"""
        for target in (ROOT / "index.html", ROOT / "sw.js"):
            source = outputs[target] if target in outputs else target.read_text(encoding="utf-8")
            updated, count = re.subn(pattern, f"{asset}?v={version}", source)
            if not count:
                raise DataError(f"Missing {asset} reference in {target.name}")
            if source != updated:
                outputs[target] = updated


def run(args, data_dir):
    client = Client(None if args.offline else os.environ.get("OPEN_ROUTER_API"))
    buckets = BUCKETS if args.target in ("all", "context", "comparison") else (("text",) if args.target in ("trends", "attention", "lifetime") else ())
    catalog_path = data_dir / ("lifetime-catalog.json" if args.target == "lifetime" else "catalog.json")
    # Fail before modifying anything when an authenticated refresh has no key.
    if not args.offline and buckets and not client.key:
        raise DataError("Set OPEN_ROUTER_API, or rebuild existing data with OPENROUTER_OFFLINE=1")
    if not args.offline:
        print("Refreshing public OpenRouter catalog")
        catalog = fetch_catalog(client)
        write_json(catalog_path, catalog)
        if args.target == "all":
            write_json(data_dir / "lifetime-catalog.json", catalog)
        for bucket in buckets:
            print(f"Refreshing {bucket} rankings through {args.end}")
            update_rankings(client, data_dir, bucket, args.start, args.end, args.full_refresh)
    elif not catalog_path.exists():
        raise DataError("No saved catalog; run an online update first")
    catalog = read_json(catalog_path)
    provenance = {"source_url": "https://openrouter.ai/rankings", "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "generated_for_end_date": str(args.end), "catalog": catalog["meta"], "snapshots": []}
    datasets = {}
    for bucket in buckets:
        datasets[bucket], snapshots = load_rankings(data_dir, bucket, args.start, args.end)
        for snap in snapshots:
            snap["dataset"] = bucket
            snap["path"] = str(Path(snap["path"]).relative_to(ROOT))
            provenance["snapshots"].append(snap)
    stamps = [s["meta"]["as_of"] for s in provenance["snapshots"]]
    provenance["as_of"] = max(stamps) if stamps else catalog["meta"]["as_of"]
    # Prepare all outputs before publishing any generated page.
    outputs = {}
    if buckets and args.target != "lifetime":
        from .analysis import analyze
        from .render import COLORS, render_context, render_trends
        from .trend_views import ATTENTION, HYBRIDS, thumbnail
        registry = read_json(data_dir / "architecture-registry.json")
        analysis = analyze(datasets, registry, catalog["data"], str(args.end))
        analysis["provenance"] = provenance
        if args.target in ("all", "context"):
            from .context_study import analyze_context_study
            analysis["context_study"] = analyze_context_study(analysis)
        serialized = json.dumps(analysis, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if args.target in ("all", "trends"):
            page_provenance = dict(provenance, analysis_url="data/openrouter/hybrid-trends.json", provenance_url="data/openrouter/hybrid-trends-provenance.json")
            outputs[data_dir / "hybrid-trends.json"] = serialized
            outputs[data_dir / "hybrid-trends-provenance.json"] = json.dumps(page_provenance, sort_keys=True, indent=2) + "\n"
            outputs[ROOT / "hybrid-trends.html"] = render_trends(analysis, page_provenance)
            outputs[ROOT / "thumbnails/hybrid-trends.svg"] = thumbnail(analysis, "Hybrid Trends", HYBRIDS, COLORS)
        if args.target in ("all", "context"):
            page_provenance = dict(provenance, analysis_url="data/openrouter/context-demand.json", provenance_url="data/openrouter/context-demand-provenance.json")
            outputs[data_dir / "context-demand.json"] = serialized
            outputs[data_dir / "context-demand-provenance.json"] = json.dumps(page_provenance, sort_keys=True, indent=2) + "\n"
            outputs[ROOT / "context-demand.html"] = render_context(analysis, page_provenance)
        if args.target in ("all", "attention", "comparison"):
            from .attention import COLORS as STYLE_COLORS, analyze_attention, render_attention
            attention_registry = read_json(data_dir / "attention-registry.json")
            attention = analyze_attention(datasets, registry, catalog["data"], str(args.end), attention_registry)
            if args.target in ("all", "attention"):
                page_provenance = dict(provenance, analysis_url="data/openrouter/attention-trends.json", provenance_url="data/openrouter/attention-trends-provenance.json")
                attention["provenance"] = page_provenance
                outputs[data_dir / "attention-trends.json"] = json.dumps(attention, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                outputs[data_dir / "attention-trends-provenance.json"] = json.dumps(page_provenance, sort_keys=True, indent=2) + "\n"
                outputs[ROOT / "attention-trends.html"] = render_attention(attention, page_provenance)
                outputs[ROOT / "thumbnails/attention-trends.svg"] = thumbnail(attention, "Attention Trends", ATTENTION, STYLE_COLORS)
            if args.target in ("all", "comparison"):
                from .architecture_study import analyze_architecture_study
                from .architecture_page import render_architecture_page
                study = analyze_architecture_study(attention, datasets)
                page_provenance = dict(provenance, analysis_url="data/openrouter/architecture-comparison.json", provenance_url="data/openrouter/architecture-comparison-provenance.json")
                study["provenance"] = page_provenance
                outputs[data_dir / "architecture-comparison.json"] = json.dumps(study, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                outputs[data_dir / "architecture-comparison-provenance.json"] = json.dumps(page_provenance, sort_keys=True, indent=2) + "\n"
                outputs[ROOT / "architecture-comparison.html"] = render_architecture_page(study, page_provenance)
    if args.target in ("all", "lifetime"):
        from .lifetime import analyze_lifetime
        registry_path = data_dir / "lifetime-registry.json"
        lifetime = analyze_lifetime(datasets["text"], read_json(registry_path), catalog, str(args.end))
        lifetime_provenance = dict(provenance,
            analysis_url="data/openrouter/model-lifetime.json",
            provenance_url="data/openrouter/model-lifetime-provenance.json",
            snapshots=[s for s in provenance["snapshots"] if s["dataset"] == "text"],
            requested_start_date=str(args.start),
            modifications="Exact-ID open-weight classification, rank episodes, censored survival estimates, and token-demand scenarios.")
        lifetime_provenance["as_of"] = max(s["meta"]["as_of"] for s in lifetime_provenance["snapshots"])
        source_paths = [ROOT / s["path"] for s in lifetime_provenance["snapshots"]] + [registry_path, catalog_path]
        lifetime_provenance["sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
        lifetime["provenance"] = lifetime_provenance
        outputs[data_dir / "model-lifetime.json"] = json.dumps(lifetime, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        outputs[data_dir / "model-lifetime-provenance.json"] = json.dumps(lifetime_provenance, sort_keys=True, indent=2) + "\n"
    if args.target in ("all", "cache"):
        from .cache import analyze_cache, render_cache
        cache = analyze_cache(catalog)
        outputs[data_dir / "cache-analysis.json"] = json.dumps(cache, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        cache_provenance = {"kind": "catalog", "source_url": catalog["meta"]["source_url"], "as_of": catalog["meta"]["as_of"], "catalog": catalog["meta"], "analysis_url": "data/openrouter/cache-analysis.json", "provenance_url": "data/openrouter/cache-provenance.json"}
        outputs[data_dir / "cache-provenance.json"] = json.dumps(cache_provenance, sort_keys=True, indent=2) + "\n"
        outputs[ROOT / "cache-telemetry.html"] = render_cache(cache, cache_provenance)
    version_thumbnails(outputs)
    for path, value in outputs.items():
        atomic_write(path, value)
        print("Wrote " + str(path.relative_to(ROOT)))


if __name__ == "__main__":
    try:
        main()
    except (DataError, OSError, ValueError, KeyError) as error:
        print("OpenRouter update failed: " + str(error), file=sys.stderr)
        sys.exit(1)
