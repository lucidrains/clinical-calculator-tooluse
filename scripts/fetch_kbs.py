#!/usr/bin/env python3
"""Standardized CLI to inspect, download/compile, audit, and DB-load registered clinical KBs.

Powered directly by `clinical_calculator_tooluse.kb_registry`, so any custom KB registered via
`@register_kb` / `BaseClinicalKB` automatically works with `--list`, `--only`, `--exclude`,
`--audit`, and `--load-db`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clinical_calculator_tooluse.kb_registry import (
    KB_REGISTRY,
    build_kbs,
    list_kbs,
    load_kbs_into_db,
    resolve_kb_slugs,
)


def main(argv: list[str] | None = None) -> int:
    presets = ', '.join(sorted(KB_REGISTRY.presets().keys()))
    parser = argparse.ArgumentParser(
        description = 'Download, parse, compile, audit, and DB-load registered clinical KBs.',
    )
    parser.add_argument(
        '--only', default = 'public',
        help = f'Comma-separated slugs, aliases, or presets to target (default: public). Presets: {presets}',
    )
    parser.add_argument(
        '--exclude', default = '',
        help = 'Comma-separated KB slugs, aliases, or presets to exclude.',
    )
    parser.add_argument(
        '--category', default = '',
        help = 'Filter `--list` by category (safety, specialty, diagnostic, builtin_yaml, custom).',
    )
    parser.add_argument(
        '--cache-dir', default = os.environ.get('KB_CACHE_DIR', '/tmp/clinical-kb-cache'),
        help = 'Directory to cache downloaded raw upstream datasets (default: /tmp/clinical-kb-cache).',
    )
    parser.add_argument(
        '--out-dir', default = '',
        help = 'Optional output directory for compiled .json.gz KBs (default: clinical_calculator_tooluse/kbs).',
    )
    parser.add_argument('--force', action = 'store_true', help = 'Force re-download and recompile even if cached.')
    parser.add_argument('--skip-existing', action = 'store_true', help = 'Skip KBs whose compiled .json.gz already exists.')
    parser.add_argument('--audit', action = 'store_true', help = 'Run `audit_expert_kb` after compiling each KB.')
    parser.add_argument(
        '--load-db', default = '',
        help = 'Ingest selected KBs into PostgreSQL (`postgresql` for ephemeral or `postgresql://user:pass@host/db`) and populate `kb_registry`.',
    )
    parser.add_argument('--list', action = 'store_true', help = 'List all registered KB slugs, status, aliases, and paths.')
    args = parser.parse_args(argv)

    if args.list:
        rows = list_kbs(category = args.category or None)
        print(f"{'SLUG':<19} {'CATEGORY':<13} {'READY':<6} {'SIZE':>7}  {'ALIASES':<22}  PATH")
        print('-' * 102)
        for r in rows:
            ready = 'yes' if r['compiled_exists'] else 'no'
            sz = f"{r['size_kb']} KB" if r['compiled_exists'] else '-'
            al = ','.join(r['aliases'][:3])
            p = Path(r['default_path']).name if r['default_path'] else '-'
            print(f"{r['slug']:<19} {r['category']:<13} {ready:<6} {sz:>7}  {al:<22}  {p}")
        print('-' * 102)
        print(f'Total: {len(rows)} KB(s) | Presets: {presets}')
        return 0

    exclude = [x.strip() for x in args.exclude.split(',') if x.strip()]
    try:
        selected = resolve_kb_slugs(args.only, exclude = exclude)
    except KeyError as err:
        parser.error(str(err))

    if args.load_db:
        rdbms, records = load_kbs_into_db(
            selected,
            backend = args.load_db,
            auto_build = True,
            cache_dir = Path(args.cache_dir),
            force_rebuild = args.force,
        )
        try:
            print(f'Loaded {len(records)} KB(s) into {args.load_db} (`kb_registry` catalog):')
            for rec in records:
                print(
                    f"  {rec['slug']:<19} [{rec['category']:<12}] "
                    f"R={rec['num_r_rules']:<5} facts={rec['num_r_facts']:<6} "
                    f"H={rec['num_h_hyps']:<4} B={rec['num_b_rules']:<3} "
                    f"(r_kb_id={rec['r_kb_id']}, h_kb_id={rec['h_kb_id']}, b_kb_id={rec['b_kb_id']})"
                )
        finally:
            rdbms.close()
        return 0

    build_kbs(
        selected,
        cache_dir = Path(args.cache_dir),
        out_dir = Path(args.out_dir) if args.out_dir.strip() else None,
        force = args.force,
        skip_existing = args.skip_existing,
        audit = args.audit,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
