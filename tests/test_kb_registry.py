"""Tests for standardized KB registry, BaseClinicalKB researcher extension, RDBMS kb_registry
catalog ingestion (SQLite & PostgreSQL), slug-based ExpertEngine toggling, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from clinical_calculator_tooluse import (
    BaseClinicalKB,
    ExpertEngine,
    KB_REGISTRY,
    SourceAsset,
    attach_clinical_safety,
    compose_expert_kbs,
    filter_composed_kb,
    get_kb,
    list_kbs,
    load_gastro_kb,
    load_kb_by_slug,
    load_kbs,
    load_kbs_into_db,
    load_ophthy_kb,
    register_kb,
    resolve_kb_slug,
    resolve_kb_slugs,
    screen_clinical_medications,
    unregister_kb,
)
from clinical_calculator_tooluse.rdbms_engine import PostgreSQLAdapter, RDBMSCore


REPO_ROOT = Path(__file__).resolve().parent.parent


def _pg_available() -> bool:
    try:
        ad = PostgreSQLAdapter(ephemeral = True)
        ad.close()
        return True
    except Exception:
        return False


def _backends() -> list[str]:
    return ['nim', 'postgresql'] if _pg_available() else ['nim']


def test_registry_catalog_presets_and_aliases():
    all_rows = list_kbs()
    slugs = {r['slug'] for r in all_rows}
    # All 16 public compiled KBs + 7 built-in YAML KBs are registered
    assert len(all_rows) >= 23
    assert {
        'contraindications', 'ades', 'pharmacogenomics', 'organ_dosing', 'pk_ddi', 'amr',
        'rare_dx', 'neuro', 'peds', 'nephro', 'pulm', 'derm', 'id', 'gastro', 'ophthy', 'head_and_neck',
        'antimicrobial', 'icu_multiorgan',
    } <= slugs

    # Alias resolution
    assert resolve_kb_slug('hnc') == 'head_and_neck'
    assert resolve_kb_slug('ENT') == 'head_and_neck'
    assert resolve_kb_slug('gi') == 'gastro'
    assert resolve_kb_slug('eye') == 'ophthy'
    assert resolve_kb_slug('pgx') == 'pharmacogenomics'
    assert resolve_kb_slug('ci') == 'contraindications'

    # Preset expansion + exclude
    spec = resolve_kb_slugs('specialty')
    assert spec == ['nephro', 'pulm', 'derm', 'id', 'gastro', 'ophthy', 'head_and_neck']
    spec_minus = resolve_kb_slugs('specialty', exclude = ['hnc', 'eye'])
    assert spec_minus == ['nephro', 'pulm', 'derm', 'id', 'gastro']

    # Category filtering
    safety = [r['slug'] for r in list_kbs(category = 'safety')]
    assert safety == ['contraindications', 'ades', 'pharmacogenomics', 'organ_dosing', 'pk_ddi', 'amr']

    # Unknown slug fails loudly
    with pytest.raises(KeyError):
        resolve_kb_slug('nonexistent_specialty_xyz')


def test_custom_researcher_kb_extension_pipeline_and_toggling(tmp_path):
    """End-to-end researcher workflow: subclass BaseClinicalKB, register with @register_kb,
    fetch -> parse -> compile -> save -> audit -> DB load -> compose & toggle."""
    out_file = tmp_path / 'cardio_demo_clinical.json.gz'
    cache_dir = tmp_path / 'cache'

    def _mock_fetch(dest: Path) -> None:
        dest.write_text('drug,hazard\nflecainide,proarrhythmia_structural_hd\n', encoding = 'utf-8')

    @register_kb
    class CardioDemoKB(BaseClinicalKB):
        slug = 'cardio_demo'
        name = 'Cardiology Demo Extension KB'
        category = 'custom'
        version = '0.1.0'
        description = 'Minimal researcher KB demonstrating the standardized 3-stage pipeline.'
        tags = ('cardiology', 'demo')
        aliases = ('cardio_test',)
        default_path = out_file
        assets = (SourceAsset(name = 'cardio_csv', filename = 'cardio_hazards.csv', fetcher = _mock_fetch, shared = False),)

        def parse(self, asset_paths: dict[str, Path], *, cache_dir: Path, force: bool = False):
            lines = asset_paths['cardio_csv'].read_text(encoding = 'utf-8').strip().splitlines()[1:]
            return [tuple(line.split(',', 1)) for line in lines]

        def compile(self, parsed):
            rules = []
            for idx, (drug, hazard) in enumerate(parsed):
                rules.append(dict(
                    id = f'CARDIO_AVOID_{idx}_{drug.upper()}',
                    salience = 90,
                    conditions = [
                        dict(key = f'drug:{drug}', op = 'present'),
                        dict(key = 'condition:structural_heart_disease', op = 'present'),
                    ],
                    alerts = [f'cardio_avoid:{drug}:{hazard}:structural_hd'],
                    citation = 'CAST Trial (NEJM 1989)',
                    quote = 'Class IC antiarrhythmics increase mortality in structural heart disease.',
                ))
            return dict(
                name = self.name,
                version = self.version,
                reactive = dict(rules = rules),
            )

    try:
        entry = get_kb('cardio_test')
        assert entry.slug == 'cardio_demo'

        # Standardized fetch -> parse -> compile -> audit -> save
        built_kb = entry.build_and_save(cache_dir = cache_dir, audit = True, require_provenance = True)
        assert built_kb['slug'] == 'cardio_demo'
        assert out_file.exists()

        # Load into PostgreSQL DB via standardized load_into_db (when PostgreSQL is available)
        if _pg_available():
            rdbms = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
            try:
                rec = entry.load_into_db(rdbms)
                assert rec['slug'] == 'cardio_demo'
                assert rec['num_r_rules'] == 1
                assert rdbms.get_registered_kb('cardio_demo')['category'] == 'custom'
            finally:
                rdbms.close()

        # Compose custom KB directly with built-in gastro KB via ExpertEngine.from_kbs
        eng = ExpertEngine.from_kbs(['gastro', 'cardio_demo'], backend = 'nim')
        assert eng.kb_slugs == ('gastro', 'cardio_demo')

        rf = ['drug:flecainide', 'condition:structural_heart_disease', 'drug:apixaban', 'condition:upper_gi_bleed']
        res_both = eng.run(reactive_facts = rf)
        assert 'cardio_avoid:flecainide:proarrhythmia_structural_hd:structural_hd' in res_both['reactive']['alerts']
        assert 'gastro_avoid:apixaban:fatal_gi_hemorrhage:active_gi_bleeding' in res_both['reactive']['alerts']
        assert res_both['active_kbs'] == ['gastro', 'cardio_demo']

        # Turn off custom KB at invocation time -> gastro stays active, cardio vanishes
        res_no_cardio = eng.run(reactive_facts = rf, disable_kbs = ['cardio_test'])
        assert not any(a.startswith('cardio_') for a in res_no_cardio['reactive']['alerts'])
        assert 'gastro_avoid:apixaban:fatal_gi_hemorrhage:active_gi_bleeding' in res_no_cardio['reactive']['alerts']
        assert res_no_cardio['active_kbs'] == ['gastro']
        assert res_no_cardio['disabled_kbs'] == ['cardio_demo']
    finally:
        assert unregister_kb('cardio_demo') is True
        assert 'cardio_demo' not in KB_REGISTRY


def test_expert_engine_runtime_kb_toggling_and_nim_pg_parity():
    """Verify per-call disable_kbs/enable_kbs, stateful toggles, context views, deadlock resolution
    when disabling a conflicting specialty KB, and Nim == PostgreSQL parity."""
    results_by_backend = {}
    for bname in _backends():
        eng = ExpertEngine.from_kbs(
            ['nephro', 'gastro', 'ophthy', 'head_and_neck'],
            backend = bname,
        )
        try:
            assert eng.kb_slugs == ('nephro', 'gastro', 'ophthy', 'head_and_neck')
            assert eng.active_kbs == ('nephro', 'gastro', 'ophthy', 'head_and_neck')
            assert len(eng.kb_info()) == 4

            profile = dict(age_years = 64, sex = 'male', weight_kg = 65.0)
            meas = dict(
                potassium = 5.9, serum_creatinine = 2.8,
                air_500_hz = 70.0, air_1000_hz = 70.0, air_2000_hz = 75.0, air_4000_hz = 80.0,
            )
            rf = [
                'condition:prior_acei_angioedema',
                'condition:upper_gi_bleed',
                'gene:mt_rnr1', 'gene:abca4',
                'drug:gentamicin', 'drug:apixaban', 'drug:vitamin_a',
            ]

            # 1. All 4 KBs active: HTN airway-safe ladder DEADLOCKS (H&N vetoes lisinopril, Nephro vetoes losartan)
            res_all = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.htn_airway_safe_tx': True},
            )
            alerts_all = set(res_all['reactive']['alerts'])
            assert any(a.startswith('hnc_avoid:gentamicin:') for a in alerts_all)
            assert any(a.startswith('ophthy_avoid:vitamin_a:') for a in alerts_all)
            assert any(a.startswith('gastro_avoid:apixaban:') for a in alerts_all)
            assert res_all['safety_backtrack']['selected_regimen'] is None
            assert res_all['active_kbs'] == ['nephro', 'gastro', 'ophthy', 'head_and_neck']
            assert res_all['disabled_kbs'] == []

            # 2. Per-call disable_kbs=['hnc'] (alias!) — non-mutating!
            res_no_hnc = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                disable_kbs = ['hnc'],
            )
            alerts_no_hnc = set(res_no_hnc['reactive']['alerts'])
            assert not any(a.startswith('hnc_') for a in alerts_no_hnc)
            assert 'hnc_pta_db' not in res_no_hnc['reactive']['derived_measurements']
            assert any(a.startswith('ophthy_avoid:vitamin_a:') for a in alerts_no_hnc)
            assert any(a.startswith('gastro_avoid:apixaban:') for a in alerts_no_hnc)
            assert res_no_hnc['disabled_kbs'] == ['head_and_neck']
            assert eng.active_kbs == ('nephro', 'gastro', 'ophthy', 'head_and_neck')  # self NOT mutated

            # 3. Disable nephro -> K+5.9 ARB veto turns off -> losartan unblocks & resolves HTN deadlock!
            res_no_nephro = eng.run(
                patient_profile = profile, measurements = meas, reactive_facts = rf,
                backward_goals = ('therapy.regimen',), backward_facts = {'patient.htn_airway_safe_tx': True},
                disable_kbs = ['nephro'],
            )
            assert res_no_nephro['safety_backtrack']['selected_regimen'] == 'losartan'

            # 4. Stateful disable / enable / with_kbs / without_kbs / empty subset
            eng.disable_kb('ophthy')
            assert eng.disabled_kbs == ('ophthy',)
            res_stateful = eng.run(patient_profile = profile, measurements = meas, reactive_facts = rf)
            assert not any(a.startswith('ophthy_') for a in res_stateful['reactive']['alerts'])
            assert res_stateful['disabled_kbs'] == ['ophthy']
            eng.reset_kbs()
            assert eng.disabled_kbs == ()

            with eng.without_kbs('gastro', 'ophthy') as sub:
                r_sub = sub.run(patient_profile = profile, measurements = meas, reactive_facts = rf)
                assert not any(a.startswith(('gastro_', 'ophthy_')) for a in r_sub['reactive']['alerts'])
                assert any(a.startswith('hnc_avoid:gentamicin:') for a in r_sub['reactive']['alerts'])

            # Disabling every KB cleanly returns an empty result
            res_empty = eng.run(reactive_facts = rf, disable_kbs = eng.kb_slugs)
            assert res_empty['reactive']['alerts'] == []
            assert res_empty['active_kbs'] == []

            # Unknown slug raises clear ValueError
            with pytest.raises(ValueError, match = 'Unknown KB slug'):
                eng.run(reactive_facts = rf, disable_kbs = ['unknown_kb'])

            # UX triage header surfaces active & disabled KBs
            tr = eng.summarize(res_no_hnc)
            assert tr['disabled_kbs'] == ['head_and_neck']
            assert 'Disabled: head_and_neck' in eng.render(tr, color = False)

            results_by_backend[bname] = dict(
                all_alerts = sorted(alerts_all),
                no_hnc_alerts = sorted(alerts_no_hnc),
                no_nephro_sel = res_no_nephro['safety_backtrack']['selected_regimen'],
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results_by_backend:
        assert results_by_backend['nim'] == results_by_backend['postgresql']


def test_flat_composed_bundle_filtering_fallback():
    """Even a flat bundle created by compose_expert_kbs(...) without _kb_bundles can filter/toggle by slug."""
    composed = compose_expert_kbs(load_gastro_kb(), load_ophthy_kb())
    assert len(composed['kb_slugs']) == 2
    g_slug, o_slug = composed['kb_slugs']

    filtered = filter_composed_kb(composed, [g_slug])
    assert filtered['kb_slugs'] == [g_slug]

    eng = ExpertEngine.from_dict(composed, backend = 'nim')
    rf = ['condition:upper_gi_bleed', 'drug:apixaban', 'gene:abca4', 'drug:vitamin_a']
    r_both = eng.run(reactive_facts = rf)
    assert any(a.startswith('gastro_avoid:apixaban:') for a in r_both['reactive']['alerts'])
    assert any(a.startswith('ophthy_avoid:vitamin_a:') for a in r_both['reactive']['alerts'])

    r_only_g = eng.run(reactive_facts = rf, disable_kbs = [o_slug])
    assert any(a.startswith('gastro_avoid:apixaban:') for a in r_only_g['reactive']['alerts'])
    assert not any(a.startswith('ophthy_') for a in r_only_g['reactive']['alerts'])


def test_standardized_rdbms_kb_catalog_postgresql():
    """Standardized load_kbs_into_db populates kb_registry, v_kb_catalog, and kb_bundle_members in PostgreSQL."""
    if not _pg_available():
        pytest.skip('PostgreSQL not available')

    rdbms, recs = load_kbs_into_db(['gastro', 'ophthy', 'hnc'], backend = PostgreSQLAdapter(ephemeral = True))
    try:
        assert [r['slug'] for r in recs] == ['gastro', 'ophthy', 'head_and_neck']
        assert all(r['r_kb_id'] is not None and r['num_r_rules'] > 50 for r in recs)

        # Query standardized catalog API & SQL view v_kb_catalog
        listed = rdbms.list_registered_kbs(category = 'specialty')
        assert {r['slug'] for r in listed} == {'gastro', 'ophthy', 'head_and_neck'}

        view_rows = rdbms.adapter.fetchall(
            'SELECT slug, category, num_r_rules, num_r_facts, num_h_hyps, num_b_rules FROM v_kb_catalog ORDER BY slug ASC'
        )
        assert [r[0] for r in view_rows] == ['gastro', 'head_and_neck', 'ophthy']

        # Constructing an ExpertEngine on this shared RDBMS auto-registers the composed bundle + members
        eng = ExpertEngine.from_kbs(['gastro', 'ophthy'], backend = rdbms)
        bundle_slug = 'gastro+ophthy'
        reg = rdbms.get_registered_kb(bundle_slug)
        assert reg is not None and reg['r_kb_id'] is not None
        members = rdbms.adapter.fetchall(
            'SELECT member_slug FROM kb_bundle_members WHERE bundle_slug = ? ORDER BY member_order ASC',
            (bundle_slug,),
        )
        assert [m[0] for m in members] == ['gastro', 'ophthy']

        # Delete catalog entry cleanly
        assert rdbms.delete_registered_kb('ophthy') is True
        assert rdbms.get_registered_kb('ophthy') is None
        assert eng.kb_slugs == ('gastro', 'ophthy')
    finally:
        rdbms.close()


def test_screen_and_attach_clinical_safety_slug_controls():
    scr_all = screen_clinical_medications(
        drugs = ['omeprazole', 'gentamicin', 'vitamin_a'],
        home_medications = ['clopidogrel'],
        genes = ['ABCA4', 'MT_RNR1'],
        kbs = ['gastro', 'ophthy', 'hnc'],
    )
    assert any(a.startswith('gastro_avoid:omeprazole:') for a in scr_all['alerts'])
    assert any(a.startswith('ophthy_avoid:vitamin_a:') for a in scr_all['alerts'])
    assert any(a.startswith('hnc_avoid:gentamicin:') for a in scr_all['alerts'])

    # Turn off head_and_neck cleanly via disable_kbs
    scr_no_hnc = screen_clinical_medications(
        drugs = ['omeprazole', 'gentamicin', 'vitamin_a'],
        home_medications = ['clopidogrel'],
        genes = ['ABCA4', 'MT_RNR1'],
        kbs = ['gastro', 'ophthy', 'hnc'],
        disable_kbs = ['head_and_neck'],
    )
    assert any(a.startswith('gastro_avoid:omeprazole:') for a in scr_no_hnc['alerts'])
    assert any(a.startswith('ophthy_avoid:vitamin_a:') for a in scr_no_hnc['alerts'])
    assert not any(a.startswith('hnc_') for a in scr_no_hnc['alerts'])

    # attach_clinical_safety accepts kbs + disable_kbs
    att = attach_clinical_safety(
        dict(name = 'custom_base', reactive = dict(binds = [], rules = [])),
        kbs = ['gastro', 'ophthy', 'hnc'],
        disable_kbs = ['ophthy'],
    )
    att_out = att.run(reactive_facts = ['drug:omeprazole', 'home_med:clopidogrel', 'drug:vitamin_a', 'gene:abca4', 'drug:gentamicin', 'gene:mt_rnr1'])
    assert any(a.startswith('gastro_avoid:omeprazole:') for a in att_out['reactive']['alerts'])
    assert any(a.startswith('hnc_avoid:gentamicin:') for a in att_out['reactive']['alerts'])
    assert not any(a.startswith('ophthy_') for a in att_out['reactive']['alerts'])


def test_cli_list_db_load_and_nim_slug_resolution():
    # 1. scripts/fetch_kbs.py --list
    p_list = subprocess.run(
        ['python3', str(REPO_ROOT / 'scripts' / 'fetch_kbs.py'), '--list'],
        capture_output = True, text = True, check = True,
    )
    assert 'head_and_neck' in p_list.stdout and 'gastro' in p_list.stdout and 'Presets:' in p_list.stdout

    # 2. scripts/fetch_kbs.py --only=gastro,ophthy --load-db=postgresql
    if _pg_available():
        p_db = subprocess.run(
            ['python3', str(REPO_ROOT / 'scripts' / 'fetch_kbs.py'), '--only=gastro,ophthy', '--load-db=postgresql'],
            capture_output = True, text = True, check = True,
        )
        assert 'Loaded 2 KB(s)' in p_db.stdout and 'gastro' in p_db.stdout and 'ophthy' in p_db.stdout

    # 3. Pure-Nim kb_cli list & slug-resolved consult
    kb_cli = REPO_ROOT / 'build' / 'kb_cli'
    if not kb_cli.exists():
        pytest.skip('build/kb_cli not built')

    p_nim_list = subprocess.run([str(kb_cli), 'list'], capture_output = True, text = True, check = True)
    assert 'head_and_neck' in p_nim_list.stdout and 'gastro' in p_nim_list.stdout

    case_json = json.dumps(dict(reactive_facts = ['condition:upper_gi_bleed', 'drug:apixaban']))
    p_nim_slug = subprocess.run(
        [str(kb_cli), 'consult', 'gi', f'--case={case_json}', '--summary'],
        capture_output = True, text = True, check = True,
    )
    assert 'APIXABAN' in p_nim_slug.stdout
