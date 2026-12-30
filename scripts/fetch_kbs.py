#!/usr/bin/env python3
"""Download upstream public clinical databases into cache and compile all 13 .json.gz KBs."""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clinical_calculator_tooluse import (
    DEFAULT_ADES_KB_PATH,
    DEFAULT_AMR_KB_PATH,
    DEFAULT_CONTRAINDICATIONS_KB_PATH,
    DEFAULT_DERM_KB_PATH,
    DEFAULT_ID_KB_PATH,
    DEFAULT_NEPHRO_KB_PATH,
    DEFAULT_NEURO_KB_PATH,
    DEFAULT_ORGAN_DOSING_KB_PATH,
    DEFAULT_PEDS_KB_PATH,
    DEFAULT_PGX_KB_PATH,
    DEFAULT_PK_DDI_KB_PATH,
    DEFAULT_PULM_KB_PATH,
    DEFAULT_RARE_DX_KB_PATH,
    build_and_save_amr_kb,
    build_and_save_cpic_kb,
    build_and_save_derm_kb,
    build_and_save_id_kb,
    build_and_save_medrt_kb,
    build_and_save_nephro_kb,
    build_and_save_neuro_kb,
    build_and_save_onsides_kb,
    build_and_save_organ_dosing_kb,
    build_and_save_peds_kb,
    build_and_save_pk_ddi_kb,
    build_and_save_pulm_kb,
    build_and_save_rare_dx_kb,
    download_cpic_sql_dump,
    download_ddinter_csvs,
    download_fda_cyp_html,
    download_fda_dilirank,
    download_hpo_json,
    download_loinc2hpo_tsv,
    download_medrt_xml,
    download_mesh_trees,
    download_ncbi_amr_hierarchy,
    download_onsides_zip,
    download_openfda_ndc,
    download_orphadata_product4,
)

ALL_KB_ORDER: tuple[str, ...] = (
    'contraindications',
    'ades',
    'pharmacogenomics',
    'organ_dosing',
    'pk_ddi',
    'amr',
    'rare_dx',
    'neuro',
    'peds',
    'nephro',
    'pulm',
    'derm',
    'id',
)

DEFAULT_OUTPUT_NAMES: dict[str, Path] = {
    'contraindications': DEFAULT_CONTRAINDICATIONS_KB_PATH,
    'ades': DEFAULT_ADES_KB_PATH,
    'pharmacogenomics': DEFAULT_PGX_KB_PATH,
    'organ_dosing': DEFAULT_ORGAN_DOSING_KB_PATH,
    'pk_ddi': DEFAULT_PK_DDI_KB_PATH,
    'amr': DEFAULT_AMR_KB_PATH,
    'rare_dx': DEFAULT_RARE_DX_KB_PATH,
    'neuro': DEFAULT_NEURO_KB_PATH,
    'peds': DEFAULT_PEDS_KB_PATH,
    'nephro': DEFAULT_NEPHRO_KB_PATH,
    'pulm': DEFAULT_PULM_KB_PATH,
    'derm': DEFAULT_DERM_KB_PATH,
    'id': DEFAULT_ID_KB_PATH,
}


def _ensure_file(dest: Path, download_fn, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if force or not dest.exists() or dest.stat().st_size == 0:
        download_fn(dest)
    return dest


def _summary_count(kb: dict[str, Any]) -> str:
    parts = []
    if 'reactive' in kb:
        r = kb['reactive']
        parts.append(f"{len(r.get('rules') or ())} R-rules")
        if r.get('facts'):
            parts.append(f"{len(r['facts'])} facts")
    if 'hypotheses' in kb:
        parts.append(f"{len(kb['hypotheses'].get('hypotheses') or ())} hyps")
    if 'backward' in kb:
        parts.append(f"{len(kb['backward'].get('rules') or ())} B-rules")
    return ', '.join(parts)


def build_selected_kbs(
    selected: list[str],
    *,
    cache_dir: Path,
    out_dir: Path | None = None,
    force: bool = False,
    skip_existing: bool = False,
) -> dict[str, Path]:
    cache_dir.mkdir(parents = True, exist_ok = True)
    ndc_needed = set(selected) - {'rare_dx', 'neuro'}
    ndc_path = cache_dir / 'drug-ndc-0001-of-0001.json.zip'
    if ndc_needed:
        _ensure_file(ndc_path, download_openfda_ndc, force = force)

    built: dict[str, Path] = {}
    t_total = time.perf_counter()

    for name in selected:
        default_p = DEFAULT_OUTPUT_NAMES[name]
        out_path = (out_dir / default_p.name) if out_dir is not None else default_p
        if skip_existing and not force and out_path.exists() and out_path.stat().st_size > 0:
            print(f'  cached   {name:<18} -> {out_path.name} ({out_path.stat().st_size // 1024} KB)')
            built[name] = out_path
            continue

        t0 = time.perf_counter()
        if name == 'contraindications':
            medrt = _ensure_file(cache_dir / 'Core_MEDRT_XML.zip', download_medrt_xml, force = force)
            mesh = _ensure_file(cache_dir / 'mtrees2025.bin', download_mesh_trees, force = force)
            ddinter_dir = cache_dir / 'ddinter'
            if force or not ddinter_dir.exists() or len(list(ddinter_dir.glob('*.csv'))) < 14:
                download_ddinter_csvs(ddinter_dir)
            kb = build_and_save_medrt_kb(out_path, source_path = medrt, mesh_trees_path = mesh, ddinter_dir = ddinter_dir, ndc_path = ndc_path)
        elif name == 'ades':
            onsides = _ensure_file(cache_dir / 'onsides-v3.1.1.zip', download_onsides_zip, force = force)
            kb = build_and_save_onsides_kb(out_path, onsides_path = onsides, ndc_path = ndc_path)
        elif name == 'pharmacogenomics':
            cpic = _ensure_file(cache_dir / 'cpic_db_dump-v1.62.0.sql.gz', download_cpic_sql_dump, force = force)
            kb = build_and_save_cpic_kb(out_path, cpic_path = cpic, ndc_path = ndc_path)
        elif name == 'organ_dosing':
            dilirank = _ensure_file(cache_dir / 'fda_dilirank.bin', download_fda_dilirank, force = force)
            kb = build_and_save_organ_dosing_kb(out_path, dilirank_path = dilirank, ndc_path = ndc_path)
        elif name == 'pk_ddi':
            cyp = _ensure_file(cache_dir / 'fda_cyp_clinical.html', download_fda_cyp_html, force = force)
            kb = build_and_save_pk_ddi_kb(out_path, fda_html_path = cyp, ndc_path = ndc_path)
        elif name == 'amr':
            ncbi = _ensure_file(cache_dir / 'ReferenceGeneHierarchy.txt', download_ncbi_amr_hierarchy, force = force)
            kb = build_and_save_amr_kb(out_path, ncbi_hierarchy_path = ncbi, ndc_path = ndc_path)
        elif name == 'rare_dx':
            orpha = _ensure_file(cache_dir / 'en_product4.xml', download_orphadata_product4, force = force)
            hpo = _ensure_file(cache_dir / 'hp.json', download_hpo_json, force = force)
            l2h = _ensure_file(cache_dir / 'loinc2hpo-annotations.tsv', download_loinc2hpo_tsv, force = force)
            kb = build_and_save_rare_dx_kb(out_path, orphadata_path = orpha, hpo_json_path = hpo, loinc2hpo_path = l2h)
        elif name == 'neuro':
            kb = build_and_save_neuro_kb(out_path, cache_dir = cache_dir / 'neuro', force_download = force)
        elif name == 'peds':
            kb = build_and_save_peds_kb(out_path, cache_dir = cache_dir / 'peds', ndc_zip_path = ndc_path, force_download = force)
        elif name == 'nephro':
            kb = build_and_save_nephro_kb(out_path, cache_dir = cache_dir / 'nephro', ndc_path = ndc_path)
        elif name == 'pulm':
            kb = build_and_save_pulm_kb(out_path, cache_dir = cache_dir / 'pulm', ndc_path = ndc_path)
        elif name == 'derm':
            kb = build_and_save_derm_kb(out_path, cache_dir = cache_dir / 'derm', ndc_path = ndc_path)
        elif name == 'id':
            kb = build_and_save_id_kb(out_path, cache_dir = cache_dir / 'id', ndc_path = ndc_path)
        else:
            raise ValueError(f'Unknown KB name: {name!r}')

        dt_ms = (time.perf_counter() - t0) * 1000.0
        size_kb = out_path.stat().st_size // 1024
        print(f'  compiled {name:<18} -> {out_path.name:<32} {size_kb:>5} KB  ({_summary_count(kb)})  [{dt_ms:.0f} ms]')
        built[name] = out_path

    print(f'Done: {len(built)} KB(s) ready in {(time.perf_counter() - t_total):.1f}s (cache={cache_dir})')
    return built


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = 'Download upstream public clinical datasets and compile .json.gz KBs.')
    parser.add_argument(
        '--only', default = '',
        help = f'Comma-separated subset of KBs to build (default: all). Choices: {", ".join(ALL_KB_ORDER)}',
    )
    parser.add_argument(
        '--cache-dir', default = os.environ.get('KB_CACHE_DIR', '/tmp/clinical-kb-cache'),
        help = 'Directory to cache downloaded raw upstream databases (default: /tmp/clinical-kb-cache).',
    )
    parser.add_argument(
        '--out-dir', default = '',
        help = 'Optional output directory for compiled .json.gz KBs (default: clinical_calculator_tooluse/kbs).',
    )
    parser.add_argument('--force', action = 'store_true', help = 'Force re-download and recompile even if cached.')
    parser.add_argument('--skip-existing', action = 'store_true', help = 'Skip KBs whose compiled .json.gz already exists.')
    parser.add_argument('--list', action = 'store_true', help = 'List available public KB names and exit.')
    args = parser.parse_args(argv)

    if args.list:
        for name in ALL_KB_ORDER:
            print(f'{name:<18} -> {DEFAULT_OUTPUT_NAMES[name]}')
        return 0

    if args.only.strip():
        selected = [x.strip() for x in args.only.split(',') if x.strip()]
        bad = [x for x in selected if x not in DEFAULT_OUTPUT_NAMES]
        if bad:
            parser.error(f'Unknown KB name(s): {", ".join(bad)}. Valid: {", ".join(ALL_KB_ORDER)}')
    else:
        selected = list(ALL_KB_ORDER)

    build_selected_kbs(
        selected,
        cache_dir = Path(args.cache_dir),
        out_dir = Path(args.out_dir) if args.out_dir.strip() else None,
        force = args.force,
        skip_existing = args.skip_existing,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
