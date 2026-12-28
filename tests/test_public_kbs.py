import copy
import gzip
import io
import json
import time
import zipfile

import pytest

from clinical_calculator_tooluse import (
    CLINICAL_CALCULATOR_FNS,
    CLINICAL_LABEL_ATTRS,
    CLINICAL_TOOL_REGISTRY,
    DEFAULT_ADES_KB_PATH,
    DEFAULT_AMR_KB_PATH,
    DEFAULT_CONTRAINDICATIONS_KB_PATH,
    DEFAULT_ORGAN_DOSING_KB_PATH,
    DEFAULT_PGX_KB_PATH,
    DEFAULT_PK_DDI_KB_PATH,
    DEFAULT_RARE_DX_KB_PATH,
    ChildPughClass,
    CKDStage,
    ClinicalSimulator,
    ExpertEngine,
    RenalFunctionTier,
    attach_ades,
    attach_amr,
    attach_clinical_safety,
    attach_organ_dosing,
    attach_pharmacogenomics,
    attach_pk_ddi,
    audit_expert_kb,
    build_ades_engine,
    build_amr_engine,
    build_contraindications_engine,
    build_organ_dosing_engine,
    build_pe_obese_ckd_hit_bundle,
    build_pharmacogenomics_engine,
    build_pk_ddi_engine,
    build_rare_dx_engine,
    check_antimicrobial_resistance,
    check_contraindications,
    check_drug_induced_ades,
    check_organ_dosing,
    check_pharmacogenomics,
    check_pk_ddi,
    child_pugh,
    ckd_epi_egfr,
    cockcroft_gault,
    compile_amr_kb,
    compile_brand_bridge_rules,
    compile_cpic_pgx_kb,
    compile_onsides_ades_kb,
    compile_organ_dosing_kb,
    compile_pk_ddi_kb,
    compile_rare_dx_kb,
    compose_with_clinical_safety,
    compose_with_pharmacogenomics,
    compose_with_pk_ddi,
    derive_patient_profile_metrics,
    diagnose_rare_disease,
    get_engine,
    load_ades_kb,
    load_amr_kb,
    load_contraindications_kb,
    load_organ_dosing_kb,
    load_pharmacogenomics_kb,
    load_pk_ddi_kb,
    load_rare_dx_kb,
    parse_cpic_sql_dump,
    parse_fda_cyp_html,
    parse_fda_dilirank_xlsx,
    parse_hpo_json,
    parse_loinc2hpo_tsv,
    parse_ncbi_amr_tsv,
    parse_onsides_zip,
    parse_openfda_ndc_json,
    parse_orphadata_product4_xml,
    run_sim_policy,
    screen_clinical_medications,
)
from clinical_calculator_tooluse.expert_clinical import KB_DIR

SYNTHETIC_NDC_PAYLOAD = dict(
    meta = dict(last_updated = '2026-12-25'),
    results = [
        dict(
            product_type = 'HUMAN PRESCRIPTION DRUG',
            marketing_category = 'NDA',
            route = ['ORAL'],
            brand_name = 'ENTRESTO',
            brand_name_base = 'ENTRESTO',
            active_ingredients = [dict(name = 'SACUBITRIL'), dict(name = 'VALSARTAN')],
        ),
        dict(
            product_type = 'HUMAN PRESCRIPTION DRUG',
            marketing_category = 'NDA',
            route = ['ORAL'],
            brand_name = 'PRADAXA',
            brand_name_base = 'PRADAXA',
            active_ingredients = [dict(name = 'DABIGATRAN ETEXILATE MESYLATE')],
        ),
        dict(
            product_type = 'HUMAN PRESCRIPTION DRUG',
            marketing_category = 'NDA',
            route = ['INTRAVENOUS'],
            brand_name = 'Zosyn',
            brand_name_base = 'Zosyn',
            active_ingredients = [dict(name = 'PIPERACILLIN SODIUM'), dict(name = 'TAZOBACTAM SODIUM')],
        ),
        # Topical / store-brand / PK-booster noise that must be filtered out
        dict(
            product_type = 'HUMAN OTC DRUG',
            marketing_category = 'OTC MONOGRAPH DRUG',
            route = ['TOPICAL'],
            brand_name = 'CVS TRIPLE ANTIBIOTIC',
            brand_name_base = 'CVS TRIPLE ANTIBIOTIC',
            active_ingredients = [dict(name = 'BACITRACIN'), dict(name = 'NEOMYCIN')],
        ),
        dict(
            product_type = 'HUMAN PRESCRIPTION DRUG',
            marketing_category = 'NDA',
            route = ['ORAL'],
            brand_name = 'NUEDEXTA',
            brand_name_base = 'NUEDEXTA',
            active_ingredients = [dict(name = 'DEXTROMETHORPHAN'), dict(name = 'QUINIDINE')],
        ),
    ],
)

SYNTHETIC_CPIC_SQL = r"""
COPY cpic.drug (drugid, name, clinpgxid, rxnormid, drugbankid, atcid, umlscui, flowchart, version, guidelineid) FROM stdin;
RxNorm:32968	clopidogrel	PA449053	32968	DB00758	B01AC04	C0070166	\N	1	100
RxNorm:1191	aspirin	PA448497	1191	DB00945	B01AC06	C0004057	\N	1	101
RxNorm:190521	abacavir	PA448004	190521	DB01048	J05AF06	C0376118	\N	1	102
\.
COPY cpic.guideline (id, version, name, url, genes, notesonusage, clinpgxid) FROM stdin;
100	1	CYP2C19 and Clopidogrel	https://cpicpgx.org/guidelines/guideline-for-clopidogrel-and-cyp2c19/	{CYP2C19}	\N	PA166104948
101	1	G6PD Guideline	https://cpicpgx.org/guidelines/cpic-guideline-for-g6pd/	{G6PD}	\N	PA166261421
102	1	HLA-B and Abacavir	https://cpicpgx.org/guidelines/guideline-for-abacavir-and-hla-b/	{HLA-B}	\N	PA166104991
\.
COPY cpic.recommendation (id, guidelineid, drugid, implications, drugrecommendation, classification, phenotypes, activityscore, allelestatus, lookupkey, population, comments, version, dosinginformation, alternatedrugavailable, otherprescribingguidance) FROM stdin;
1	100	RxNorm:32968	{}	Avoid clopidogrel if possible. Use prasugrel or ticagrelor at standard dose if no contraindication.	Strong	{"CYP2C19": "Poor Metabolizer"}	{}	{}	{"CYP2C19": "Poor Metabolizer"}	CVI ACS PCI	\N	1	f	f	f
2	100	RxNorm:32968	{}	If considering clopidogrel, use at standard dose (75 mg/day)	Strong	{"CYP2C19": "Normal Metabolizer"}	{}	{}	{"CYP2C19": "Normal Metabolizer"}	CVI ACS PCI	\N	1	f	f	f
3	101	RxNorm:1191	{}	No reason to avoid based on G6PD status at standard doses	Moderate	{"G6PD": "Deficient"}	{}	{}	{"G6PD": "Deficient"}	general	\N	1	f	f	f
4	102	RxNorm:190521	{}	Abacavir is not recommended	Strong	{}	{}	{"HLA-B": "HLA-B*57:01 positive"}	{"HLA-B": "*57:01 positive"}	general	\N	1	f	f	f
\.
COPY cpic.test_alert (id, population, cdscontext, genes, phenotype, activityscore, allelestatus, lookupkey, drugid, alerttext, version) FROM stdin;
1	CVI ACS PCI	Post-test	{CYP2C19}	{}	{}	{}	{"CYP2C19": "Poor Metabolizer"}	RxNorm:32968	{}	1
2	CVI ACS PCI	No CDS	{CYP2C19}	{}	{}	{}	{"CYP2C19": "Normal Metabolizer"}	RxNorm:32968	{}	1
3	general	Post-test	{HLA-B}	{}	{}	{}	{"HLA-B": "*57:01 positive"}	RxNorm:190521	{}	1
\.
"""

def _make_synthetic_onsides_zip(dest):
    files = {
        'csv/product_label.csv': (
            'label_id,source,source_product_name,source_product_id,source_label_url\n'
            '1,US,Metformin Rx,s1,u1\n'
            '2,US,Metformin OTC NoBW,s2,u2\n'
            '3,US,Ibuprofen Rx 1,s3,u3\n'
            '4,US,Ibuprofen Rx 2,s4,u4\n'
            '5,US,Ibuprofen OTC 1,s5,u5\n'
            '6,US,Ibuprofen OTC 2,s6,u6\n'
            '7,US,Combo Metformin+Ibuprofen,s7,u7\n'
        ),
        'csv/vocab_rxnorm_ingredient.csv': (
            'rxnorm_id,rxnorm_name,rxnorm_term_type\n'
            '6809,metformin,Ingredient\n'
            '5640,ibuprofen,Ingredient\n'
        ),
        'csv/vocab_rxnorm_ingredient_to_product.csv': (
            'product_id,ingredient_id\n'
            'p1,6809\n'
            'p2,5640\n'
            'p3,6809\n'
            'p3,5640\n'
        ),
        'csv/product_to_rxnorm.csv': (
            'label_id,rxnorm_product_id\n'
            '1,p1\n2,p1\n3,p2\n4,p2\n5,p2\n6,p2\n7,p3\n'
        ),
        'csv/vocab_meddra_adverse_effect.csv': (
            'meddra_id,meddra_name,meddra_term_type\n'
            'm1,Lactic acidosis,PT\n'
            'm2,GI bleed,LLT\n'
            'm3,P,LLT\n'
            'm4,Myocarditis,PT\n'
        ),
        'csv/product_adverse_effect.csv': (
            'product_label_id,effect_id,label_section,effect_meddra_id,match_method,pred0,pred1\n'
            '1,e1,BW,m1,bert,-4.0,5.2\n'
            '1,e2,WP,m1,bert,-3.0,4.8\n'
            '1,e3,BW,m3,bert,-3.0,5.5\n'
            '3,e4,WP,m2,bert,-4.0,5.0\n'
            '4,e5,WP,m2,bert,-4.0,4.9\n'
            '7,e6,BW,m4,bert,-4.0,5.8\n'
        ),
    }
    with zipfile.ZipFile(dest, 'w') as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return dest

def test_synthetic_openfda_onsides_cpic_parsers_and_compilers(tmp_path):
    # 1. openFDA NDC parser & brand bridges
    ndc_zip = tmp_path / 'ndc.json.zip'
    with zipfile.ZipFile(ndc_zip, 'w') as zf:
        zf.writestr('drug-ndc.json', json.dumps(SYNTHETIC_NDC_PAYLOAD))

    known = {'sacubitril', 'valsartan', 'dabigatran', 'piperacillin', 'tazobactam', 'dextromethorphan', 'quinidine'}
    ndc = parse_openfda_ndc_json(ndc_zip, known_drugs = known, include_supplemental = False)
    assert ndc.brand_to_ingredients['entresto'] == ['sacubitril', 'valsartan']
    assert ndc.brand_to_ingredients['pradaxa'] == ['dabigatran']
    assert ndc.brand_to_ingredients['zosyn'] == ['piperacillin', 'tazobactam']
    assert 'cvs_triple_antibiotic' not in ndc.brand_to_ingredients
    assert 'nuedexta' not in ndc.brand_to_ingredients

    brand_rules, kept = compile_brand_bridge_rules(ndc.brand_to_ingredients, known, version = ndc.version)
    assert set(kept) == {'entresto', 'pradaxa', 'zosyn'}
    assert len(brand_rules) == 6

    # 2. OnSIDES parser & compiler: per-section denominator, BW>WP precedence, combo isolation, causal exposure only
    ons_zip = _make_synthetic_onsides_zip(tmp_path / 'onsides-v3.1.1.zip')
    ons_data = parse_onsides_zip(ons_zip)
    assert ('metformin', 'lactic_acidosis') in ons_data.edges
    assert ons_data.edges[('metformin', 'lactic_acidosis')].section == 'BW'
    # Ibuprofen had 2 Rx WP labels + 2 OTC no-WP labels -> per-section denominator gives 2/2=100% consensus!
    assert ('ibuprofen', 'hemorrhage') in ons_data.edges
    # Combo label 7 (myocarditis) must NOT cross-contaminate single ingredients; garbage LLT 'P' dropped
    assert ('metformin', 'myocarditis_cardiomyopathy') not in ons_data.edges

    ade_kb = compile_onsides_ades_kb(ons_data, include_brand_bridges = True)
    aud_ade = audit_expert_kb(ade_kb, require_provenance = True)
    assert aud_ade.ok and len(aud_ade.errors) == 0 and len(aud_ade.warnings) == 0
    assert aud_ade.stats['provenance']['citation_pct'] == 100.0
    assert aud_ade.stats['provenance']['quote_pct'] == 100.0

    ade_eng = ExpertEngine.from_dict(ade_kb)
    assert check_drug_induced_ades('glucophage', measurements = dict(lactate = 5.2), engine = ade_eng)['alerts'] == [
        'iatrogenic_ade:metformin:bw:lactic_acidosis'
    ]
    assert check_drug_induced_ades('advil', findings = ['gi_bleed'], engine = ade_eng)['alerts'] == [
        'iatrogenic_ade:ibuprofen:wp:hemorrhage'
    ]
    # Causal exposure invariant: unstarted proposed drug must NOT fire an iatrogenic ADE alert
    raw_proposed = ade_eng.run(reactive_facts = ['proposed_drug:metformin'], measurements = dict(lactate = 5.2))
    assert raw_proposed['reactive']['alerts'] == []

    # 3. CPIC parser & compiler: routine / 'no reason to avoid' filtered cleanly, 100% provenance
    cpic_gz = tmp_path / 'cpic_db_dump-v1.62.0.sql.gz'
    with gzip.open(cpic_gz, 'wt', encoding = 'utf-8') as f:
        f.write(SYNTHETIC_CPIC_SQL)

    cpic_data = parse_cpic_sql_dump(cpic_gz)
    drugs_compiled = {r.drug for r in cpic_data.recommendations}
    assert drugs_compiled == {'abacavir', 'clopidogrel'}
    assert 'aspirin' not in drugs_compiled

    pgx_kb = compile_cpic_pgx_kb(cpic_data, include_brand_bridges = True)
    aud_pgx = audit_expert_kb(pgx_kb, require_provenance = True)
    assert aud_pgx.ok and len(aud_pgx.errors) == 0 and len(aud_pgx.warnings) == 0
    assert aud_pgx.stats['provenance']['citation_pct'] == 100.0

    pgx_eng = ExpertEngine.from_dict(pgx_kb)
    assert check_pharmacogenomics('plavix', pgx = {'CYP2C19': 'Poor Metabolizer'}, engine = pgx_eng)['alerts'] == [
        'pgx_avoid:clopidogrel:cyp2c19:strong'
    ]
    assert not check_pharmacogenomics('plavix', pgx = {'CYP2C19': 'Normal Metabolizer'}, engine = pgx_eng)['actionable']
    assert check_pharmacogenomics('ziagen', pgx = ['HLA-B*57:01 positive'], engine = pgx_eng)['alerts'] == [
        'pgx_avoid:abacavir:hla_b:strong'
    ]

def test_bundled_public_kbs_audit_and_scale():
    for path in (
        DEFAULT_CONTRAINDICATIONS_KB_PATH, DEFAULT_ADES_KB_PATH, DEFAULT_PGX_KB_PATH,
        DEFAULT_ORGAN_DOSING_KB_PATH, DEFAULT_PK_DDI_KB_PATH, DEFAULT_AMR_KB_PATH, DEFAULT_RARE_DX_KB_PATH,
    ):
        assert path.exists()

    ci_kb = load_contraindications_kb()
    ade_kb = load_ades_kb()
    pgx_kb = load_pharmacogenomics_kb()
    pk_kb = load_pk_ddi_kb()
    amr_kb = load_amr_kb()
    rdx_kb = load_rare_dx_kb()

    assert ci_kb['provenance']['stats']['openfda_brand_mappings'] >= 2000
    assert ade_kb['provenance']['stats']['drugs'] >= 400
    assert ade_kb['provenance']['stats']['bw_rules'] >= 100
    assert ade_kb['provenance']['stats']['wp_rules'] >= 500
    assert pgx_kb['provenance']['stats']['drugs'] >= 50
    assert pgx_kb['provenance']['stats']['genes'] >= 15
    assert pk_kb['provenance']['stats']['total_rules'] >= 7000
    assert amr_kb['provenance']['stats']['ncbi_gene_families'] >= 1500
    assert rdx_kb['provenance']['stats']['disorders'] >= 4000
    assert rdx_kb['provenance']['stats']['findings'] >= 8000
    assert rdx_kb['provenance']['stats']['loinc2hpo_mappings'] >= 2000

    # Zero CPIC false-positive 'no reason/need to avoid' rules
    for rule in pgx_kb['reactive']['rules']:
        low_q = rule.get('quote', '').lower()
        assert 'no reason to avoid' not in low_q
        assert 'no need to avoid' not in low_q

    for eng, check_cal in (
        (build_contraindications_engine(), True),
        (build_ades_engine(), True),
        (build_pharmacogenomics_engine(), True),
        (build_organ_dosing_engine(), True),
        (build_pk_ddi_engine(), True),
        (build_amr_engine(), True),
        (build_rare_dx_engine(), False),
    ):
        aud = audit_expert_kb(eng, check_calibration = check_cal, require_provenance = True)
        assert aud.ok and len(aud.errors) == 0 and len(aud.warnings) == 0
        assert aud.stats['provenance']['citation_pct'] == 100.0
        assert aud.stats['provenance']['quote_pct'] == 100.0

    assert get_engine('ades').metadata['version'] == ade_kb['version']
    assert get_engine('pharmacogenomics').metadata['version'] == pgx_kb['version']
    assert get_engine('organ_dosing').metadata['version'] == load_organ_dosing_kb()['version']
    assert get_engine('pk_ddi').metadata['version'] == pk_kb['version']
    assert get_engine('amr').metadata['version'] == amr_kb['version']
    assert get_engine('rare_dx').metadata['version'] == rdx_kb['version']

def test_openfda_brand_combo_resolution_and_falsification():
    ci_eng = build_contraindications_engine()

    # Solo hospital brands & combos must never self-loop
    for solo in ('entresto', 'zosyn', 'augmentin', 'bactrim', 'eliquis', 'lovenox', 'pradaxa', 'percocet', 'plavix', 'lipitor', 'zyvox'):
        assert not check_contraindications(solo, engine = ci_eng)['contraindicated'], f'self-loop on {solo}'

    # Same drug passed as brand + generic must not self-trigger
    for pair in (('eliquis', 'apixaban'), ('entresto', 'sacubitril'), ('coumadin', 'warfarin'), ('bactrim', 'sulfamethoxazole')):
        assert not check_contraindications(pair, engine = ci_eng)['contraindicated'], f'dup false positive on {pair}'

    # Must-catch brand & combo alerts
    assert 'boxed_warning:lisinopril:ddi:sacubitril' in check_contraindications(['entresto', 'lisinopril'], engine = ci_eng)['alerts']
    bactrim_mtx = check_contraindications(['bactrim', 'methotrexate'], engine = ci_eng)['alerts']
    assert {'boxed_warning:methotrexate:ddi:sulfamethoxazole', 'boxed_warning:methotrexate:ddi:trimethoprim'} <= set(bactrim_mtx)
    assert 'contraindication:piperacillin:class_allergy:penicillins' in check_contraindications('zosyn', allergies = ['penicillin'], engine = ci_eng)['alerts']
    assert 'lab_contraindication:apixaban:lab:severe_thrombocytopenia_plt_lt_50k' in check_contraindications('eliquis', measurements = dict(platelets_k = 35.0), engine = ci_eng)['alerts']
    assert 'lab_contraindication:enoxaparin:lab:severe_renal_impairment_egfr_lt_30' in check_contraindications('lovenox', measurements = dict(egfr = 22.0), engine = ci_eng)['alerts']
    assert 'lab_contraindication:dabigatran:lab:severe_renal_impairment_egfr_lt_30' in check_contraindications('pradaxa', measurements = dict(egfr = 22.0), engine = ci_eng)['alerts']
    assert 'major_ddi:lorazepam:ddi:oxycodone' in check_contraindications(['percocet', 'ativan'], engine = ci_eng)['alerts']
    assert 'contraindication:sildenafil:ci_chemclass:nitrates' in check_contraindications('sildenafil', home_medications = ['nitrostat'], engine = ci_eng)['alerts']

def test_bundled_cpic_pgx_and_onsides_ades():
    pgx_eng = build_pharmacogenomics_engine()
    ade_eng = build_ades_engine()

    # CPIC must-catch & negative controls
    assert 'pgx_avoid:clopidogrel:cyp2c19:strong' in check_pharmacogenomics('plavix', pgx = {'CYP2C19': 'Poor Metabolizer'}, engine = pgx_eng)['alerts']
    assert not check_pharmacogenomics('plavix', pgx = {'CYP2C19': 'Normal Metabolizer'}, engine = pgx_eng)['actionable']
    assert not check_pharmacogenomics('plavix', pgx = {'CYP2C19': 'Ultrarapid Metabolizer'}, engine = pgx_eng)['actionable']
    assert 'pgx_avoid:abacavir:hla_b:strong' in check_pharmacogenomics('ziagen', pgx = {'HLA-B': '*57:01 positive'}, engine = pgx_eng)['alerts']
    assert not check_pharmacogenomics('ziagen', pgx = {'HLA-B': '*57:01 negative'}, engine = pgx_eng)['actionable']
    assert 'pgx_avoid:carbamazepine:hla_b:strong' in check_pharmacogenomics('tegretol', pgx = ['HLA-B*15:02 positive'], engine = pgx_eng)['alerts']
    assert 'pgx_avoid:allopurinol:hla_b:strong' in check_pharmacogenomics('zyloprim', pgx = {'HLA-B': '*58:01 positive'}, engine = pgx_eng)['alerts']
    assert 'pgx_avoid:capecitabine:dpyd:strong' in check_pharmacogenomics('xeloda', pgx = {'DPYD': 'PM'}, engine = pgx_eng)['alerts']
    assert 'pgx_dose_adjust:capecitabine:dpyd:strong' in check_pharmacogenomics('xeloda', pgx = {'DPYD': 'IM'}, engine = pgx_eng)['alerts']
    assert 'pgx_avoid:codeine:cyp2d6:strong' in check_pharmacogenomics('codeine', pgx = {'CYP2D6': 'UM'}, engine = pgx_eng)['alerts']
    assert 'pgx_avoid:simvastatin:slco1b1:strong' in check_pharmacogenomics('zocor', pgx = {'SLCO1B1': 'Decreased Function'}, engine = pgx_eng)['alerts']
    assert 'pgx_avoid:rasburicase:g6pd:strong' in check_pharmacogenomics('rasburicase', conditions = ['g6pd_deficiency'], engine = pgx_eng)['alerts']
    assert not check_pharmacogenomics('aspirin', conditions = ['g6pd_deficiency'], engine = pgx_eng)['actionable']
    assert 'pgx_avoid:amikacin:mt_rnr1:strong' in check_pharmacogenomics('amikacin', pgx = {'MT-RNR1': 'high_risk'}, engine = pgx_eng)['alerts']
    assert 'pgx_avoid:succinylcholine:ryr1:strong' in check_pharmacogenomics('succinylcholine', conditions = ['malignant_hyperthermia'], engine = pgx_eng)['alerts']

    # OnSIDES must-catch & negative controls (including lab gates, baseline platelet drop, and OTC/Rx ibuprofen)
    assert 'iatrogenic_ade:metformin:bw:lactic_acidosis' in check_drug_induced_ades('glucophage', measurements = dict(lactate = 5.4), engine = ade_eng)['alerts']
    assert not check_drug_induced_ades('glucophage', measurements = dict(lactate = 1.2), engine = ade_eng)['suspected_ade']
    assert 'iatrogenic_ade:atorvastatin:wp:rhabdomyolysis' in check_drug_induced_ades('lipitor', measurements = dict(ck = 4200.0), engine = ade_eng)['alerts']
    assert 'iatrogenic_ade:lisinopril:wp:hyperkalemia' in check_drug_induced_ades('lisinopril', measurements = dict(potassium = 6.0), engine = ade_eng)['alerts']
    assert not check_drug_induced_ades('lisinopril', measurements = dict(potassium = 4.2), engine = ade_eng)['suspected_ade']
    assert 'iatrogenic_ade:clozapine:bw:neutropenia_myelosuppression' in check_drug_induced_ades('clozaril', measurements = dict(anc = 0.5), engine = ade_eng)['alerts']
    assert 'iatrogenic_ade:amiodarone:bw:pulmonary_toxicity' in check_drug_induced_ades('cordarone', findings = ['pulmonary_toxicity'], engine = ade_eng)['alerts']
    assert 'iatrogenic_ade:empagliflozin:wp:ketoacidosis' in check_drug_induced_ades('jardiance', findings = ['ketoacidosis'], engine = ade_eng)['alerts']
    assert 'iatrogenic_ade:ibuprofen:wp:hemorrhage' in check_drug_induced_ades('advil', findings = ['gi_bleed'], engine = ade_eng)['alerts']
    assert 'iatrogenic_ade:heparin:wp:thrombocytopenia' in check_drug_induced_ades(
        'heparin', measurements = dict(platelets = 88.0),
        patient_profile = dict(baselines = dict(platelets = 240.0)), engine = ade_eng,
    )['alerts']

    # Unified screening causal split: unstarted candidate linezolid is NOT blamed for admission CK/lactate, while home lipitor IS
    scr = screen_clinical_medications(
        drugs = ['zyvox'],
        home_medications = ['lipitor', 'fluoxetine'],
        measurements = dict(ck = 3800.0, lactate = 4.8),
        ci_engine = build_contraindications_engine(), ade_engine = ade_eng, pgx_engine = pgx_eng,
    )
    assert 'major_ddi:fluoxetine:ddi:linezolid' in scr['contraindications']['alerts']
    assert 'iatrogenic_ade:atorvastatin:wp:rhabdomyolysis' in scr['drug_induced_ades']['alerts']
    assert not any('linezolid' in a for a in scr['drug_induced_ades']['alerts'])

def test_closed_loop_safety_backtracking_and_brand_hit_simulation():
    # 1. Pregnant Bacteroides: metronidazole vetoed by MED-RT -> backtracks to meropenem (cleared)
    abx_safe = attach_clinical_safety(
        KB_DIR / 'antimicrobial_sepsis.yml',
        drug_filter = ['metronidazole', 'meropenem', 'piperacillin', 'tazobactam', 'aztreonam', 'ceftriaxone', 'levofloxacin'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    bact_facts = {
        'patient.age': 29, 'patient.immunosuppressed': False, 'patient.icu_stay': False,
        'patient.indwelling_catheter': False, 'patient.penicillin_allergy': False,
        'patient.vancomycin_allergy': False, 'patient.metronidazole_contraindicated': False,
        'culture.site': 'blood', 'culture.source': 'intra_abdominal',
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'anaerobic',
        'organism.growth_conformation': 'none',
    }
    out_preg = abx_safe.run(
        backward_facts = bact_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(age_years = 29, sex = 'female', pregnant = True),
    )
    bt = out_preg['safety_backtrack']
    assert bt['triggered'] is True
    assert bt['status'] == 'backtracked_to_safe_alternative'
    assert bt['initial_regimen'] == 'metronidazole'
    assert bt['selected_regimen'] == 'meropenem'
    assert bt['selected_regimen_alerts'] == []

    # 2. Pseudomonas VAP with profile penicillin allergy -> piptazo vetoed -> backtracks to aztreonam
    pseudo_facts = {
        'patient.age': 72, 'patient.immunosuppressed': True, 'patient.icu_stay': True,
        'patient.indwelling_catheter': False, 'patient.penicillin_allergy': False,
        'patient.vancomycin_allergy': False, 'patient.metronidazole_contraindicated': False,
        'culture.site': 'blood', 'culture.source': 'ventilator_pneumonia',
        'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
        'organism.growth_conformation': 'none',
    }
    out_pseudo = abx_safe.run(
        backward_facts = pseudo_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(age_years = 72, sex = 'male', allergies = ['penicillin']),
    )
    assert out_pseudo['safety_backtrack']['selected_regimen'] == 'aztreonam'
    assert out_pseudo['safety_backtrack']['status'] == 'backtracked_to_safe_alternative'

    # 3. 2-hop exhaustion: Strep CAP + cephalosporin allergy + myasthenia gravis -> ceftriaxone & levofloxacin both vetoed
    strep_facts = {
        'patient.age': 54, 'patient.immunosuppressed': False, 'patient.icu_stay': False,
        'patient.indwelling_catheter': False, 'patient.penicillin_allergy': False,
        'patient.vancomycin_allergy': False, 'patient.metronidazole_contraindicated': False,
        'culture.site': 'blood', 'culture.source': 'community_pneumonia',
        'organism.gram': 'pos', 'organism.morphology': 'coccus', 'organism.aerobicity': 'aerobic',
        'organism.growth_conformation': 'pairs',
    }
    out_2hop = abx_safe.run(
        backward_facts = strep_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(allergies = ['cephalosporin'], comorbidities = ['myasthenia_gravis']),
    )
    assert out_2hop['safety_backtrack']['status'] == 'all_candidates_vetoed'
    assert out_2hop['safety_backtrack']['selected_regimen'] is None
    assert [v['regimen'] for v in out_2hop['safety_backtrack']['vetoed_candidates']] == ['ceftriaxone', 'levofloxacin']

    # 4. ICU MRSA exhaustion: pruned premises accurately coerced + home Lipitor blamed (not unstarted linezolid)
    icu_safe = attach_clinical_safety(
        KB_DIR / 'icu_multiorgan.yml',
        drug_filter = ['linezolid', 'vancomycin', 'daptomycin', 'atorvastatin', 'phenelzine', 'fluoxetine'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    mrsa_facts = {
        'patient.severe_betalactam_allergy': False, 'patient.icu_stay': True,
        'patient.prior_carbapenem': False, 'patient.indwelling_cvc': True,
        'culture.source': 'line_bacteremia', 'organism.gram': 'pos',
        'organism.morphology': 'coccus', 'organism.clusters': True,
        'labs.egfr': 24.0, 'labs.ck_elevated': True, 'culture.meca_pos': True,
    }
    out_mrsa = icu_safe.run(
        backward_facts = mrsa_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(home_medications = ['phenelzine', 'fluoxetine', 'lipitor']),
        measurements = dict(egfr = 24.0, ck = 3800.0, lactate = 4.8),
    )
    assert out_mrsa['safety_backtrack']['status'] == 'all_candidates_vetoed'
    pruned_by_id = {r['rule_id']: r['failed_premises'] for r in out_mrsa['safety_backtrack']['pruned_backward_rules']}
    assert [p['param'] for p in pruned_by_id['M_TX_MRSA_VANC']] == ['toxicity.avoid_nephrotoxins']
    assert [p['param'] for p in pruned_by_id['M_TX_MRSA_DAPTO']] == ['labs.ck_elevated']
    assert 'iatrogenic_ade:atorvastatin:wp:rhabdomyolysis' in out_mrsa['reactive']['alerts']
    assert not any(a.startswith('iatrogenic_ade:linezolid:') for a in out_mrsa['reactive']['alerts'])

    # 5. CPIC PGx multi-candidate backtrack: clopidogrel vetoed by CYP2C19 PM -> backtracks to ticagrelor
    pci_kb = dict(
        name = 'ACS PCI Antiplatelet Therapy',
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'acs_pci', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(
                    id = 'PCI_CLOPIDOGREL', name = 'Standard P2Y12 clopidogrel', cf = 0.92,
                    premises = [dict(context = 'patient', param = 'acs_pci', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'clopidogrel')],
                ),
                dict(
                    id = 'PCI_TICAGRELOR', name = 'Alternative P2Y12 ticagrelor', cf = 0.85,
                    premises = [dict(context = 'patient', param = 'acs_pci', op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ticagrelor')],
                ),
            ],
        ),
    )
    pci_safe = attach_clinical_safety(pci_kb, drug_filter = ['clopidogrel', 'ticagrelor'])
    out_pgx = pci_safe.run(
        backward_facts = {'patient.acs_pci': True},
        backward_goals = ('therapy.regimen',),
        patient_profile = dict(pgx = {'CYP2C19': 'Poor Metabolizer'}),
    )
    assert out_pgx['safety_backtrack']['status'] == 'backtracked_to_safe_alternative'
    assert out_pgx['safety_backtrack']['selected_regimen'] == 'ticagrelor'
    assert out_pgx['safety_backtrack']['vetoed_candidates'][0]['veto_details'][0]['citation'].startswith('CPIC ')

    # 6. Longitudinal ExpertSession TMS across openFDA brands + CPIC PGx + OnSIDES ADEs + retraction
    sess_eng = attach_clinical_safety(
        dict(name = 'longitudinal_safety', reactive = dict(binds = [], rules = [])),
        drug_filter = ['clopidogrel', 'metformin', 'sacubitril', 'valsartan', 'lisinopril', 'atorvastatin'],
    )
    sess = sess_eng.start_session(
        session_id = 'public_kbs_tms',
        patient_profile = dict(
            age_years = 68, sex = 'male',
            home_medications = ['glucophage', 'lipitor', 'entresto'],
            pgx = {'CYP2C19': 'Poor Metabolizer'},
        ),
    )
    assert sess.update(measurements = dict(lactate = 1.4, ck = 140.0, egfr = 62.0))['reactive']['alerts'] == []
    s2 = sess.update(
        interventions = [dict(name = 'plavix', action = 'start'), dict(name = 'lisinopril', action = 'start')],
        measurements = dict(lactate = 5.2, ck = 3200.0, egfr = 24.0),
    )
    assert {
        'boxed_warning:lisinopril:ddi:sacubitril',
        'iatrogenic_ade:atorvastatin:wp:rhabdomyolysis',
        'iatrogenic_ade:metformin:bw:lactic_acidosis',
        'pgx_avoid:clopidogrel:cyp2c19:strong',
    } <= set(s2['reactive']['alerts'])
    s3 = sess.update(
        interventions = [dict(name = 'plavix', action = 'stop'), dict(name = 'lisinopril', action = 'stop')],
        measurements = dict(lactate = 1.5, ck = 220.0, egfr = 55.0),
    )
    assert s3['reactive']['alerts'] == []

    # 7. Real ClinicalSimulator rollout on pe_obese_ckd_hit with brand formulary + zero manual condition tags
    bundle = build_pe_obese_ckd_hit_bundle()
    ci_eng = build_contraindications_engine()
    ade_eng = build_ades_engine()
    formulary = (
        ('enoxaparin_therapeutic', 'Lovenox', dict(action = 'give_bolus', name = 'enoxaparin_therapeutic', dose = 100.0, unit = 'mg')),
        ('heparin_iv', 'Heparin', dict(action = 'start_intervention', name = 'heparin_iv', rate = 1200.0, unit = 'units/h')),
        ('argatroban', 'Argatroban', dict(action = 'start_intervention', name = 'argatroban', rate = 2.0, unit = 'mcg/kg/min')),
    )
    trace = []

    def brand_hit_policy(obs, _step):
        active = obs.get('active_interventions', {})
        given = set(obs.get('given_interventions', ()))
        present = set(obs.get('present_findings', ()))
        latest = obs.get('latest_observations', {})
        pending = {p['order_key'] for p in obs.get('pending_orders', ())}
        monitors = obs.get('monitors', {})
        profile = copy.deepcopy(obs.get('patient_profile') or {})
        if (
            'acute_pe_on_ctpa' in present and 'argatroban' in active
            and float(active['argatroban'].get('total_active_hours', 0.0)) >= 3.0
            and float(monitors['spo2']['value']) >= 94.0 and float(monitors['hr']['value']) <= 92.0
        ):
            return dict(action = 'admit_or_transfer', level = 'icu') if obs.get('disposition') != 'icu' else None
        if 'supplemental_o2' not in active:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')
        if 'platelets' not in latest and 'renal_and_cbc' not in pending:
            return dict(action = 'order_lab', key = 'renal_and_cbc')
        if 'acute_pe_on_ctpa' not in present and 'ctpa' not in pending:
            return dict(action = 'order_imaging', key = 'ctpa')
        if 'platelets' not in latest or 'acute_pe_on_ctpa' not in present:
            return dict(action = 'advance_time', dt_hours = 0.5)
        if not any(iv in active or iv in given for iv, _, _ in formulary):
            plt = float(latest['platelets']['value'])
            cr = float(latest['serum_creatinine']['value'])
            egfr = round(142.0 * (min(cr / 0.7, 1.0) ** -0.241) * (max(cr / 0.7, 1.0) ** -1.2) * (0.9938 ** 70.0) * 1.012, 1)
            meas = dict(egfr = egfr, platelets = plt)
            profile['baselines'] = dict(platelets = 240.0)
            ade = check_drug_induced_ades(['heparin'], measurements = meas, patient_profile = profile, engine = ade_eng)
            trace.append(('ade', ade['alerts']))
            for _, brand, cmd in formulary:
                scr = check_contraindications([brand], measurements = meas, patient_profile = profile, engine = ci_eng)
                trace.append((brand, scr['alerts']))
                if not scr['contraindicated']:
                    return dict(cmd)
        return dict(action = 'advance_time', dt_hours = 0.5)

    sim = ClinicalSimulator(bundle.scenario, expert_engine = ExpertEngine(hypothesis_kb = copy.deepcopy(bundle.kb['hypotheses'])), seed = 42)
    outcome = run_sim_policy(sim, brand_hit_policy, max_steps = 40)['outcome']
    assert outcome['status'] == 'resolved' and outcome['survived'] is True and outcome['adverse_events'] == []
    trace_map = dict(trace)
    assert 'iatrogenic_ade:heparin:wp:thrombocytopenia' in trace_map['ade']
    assert 'lab_contraindication:enoxaparin:lab:severe_renal_impairment_egfr_lt_30' in trace_map['Lovenox']
    assert 'contraindication:heparin:ci_with:thrombocytopenia' in trace_map['Heparin']
    assert trace_map['Argatroban'] == []


def _make_synthetic_dilirank_xlsx(rows: list[list[str]]) -> bytes:
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    strings: list[str] = []
    str_idx: dict[str, int] = {}

    def _sid(text: str) -> int:
        if text not in str_idx:
            str_idx[text] = len(strings)
            strings.append(text)
        return str_idx[text]

    row_xml: list[str] = []
    cols = 'ABCDEF'
    for r_idx, row in enumerate(rows, start = 1):
        cells = []
        for c_idx, val in enumerate(row):
            ref = f'{cols[c_idx]}{r_idx}'
            cells.append(f'<c r="{ref}" t="s"><v>{_sid(str(val))}</v></c>')
        row_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    ss_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="{ns}" count="{len(strings)}" uniqueCount="{len(strings)}">'
        + ''.join(f'<si><t>{s.replace("&", "&amp;")}</t></si>' for s in strings)
        + '</sst>'
    )
    sheet_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{ns}"><sheetData>{"".join(row_xml)}</sheetData></worksheet>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('xl/sharedStrings.xml', ss_xml)
        zf.writestr('xl/worksheets/sheet1.xml', sheet_xml)
    return buf.getvalue()

def test_organ_function_calculators_and_profile_derivation():
    # CKD-EPI 2021 eGFR (US + SI unit conversion)
    g_us = ckd_epi_egfr(age = 82, serum_creatinine = 1.4, female_sex = True)
    g_si = ckd_epi_egfr(age = 82, serum_creatinine = 1.4 * 88.4, female_sex = True, serum_creatinine_unit = 'umol/L')
    assert g_us.score == pytest.approx(37.56, abs = 0.1)
    assert g_us.score == pytest.approx(g_si.score, abs = 1e-4)
    assert g_us.interpretation == CKDStage.G3B

    # Cockcroft-Gault (TBW vs AdjBW when height provided)
    cg_thin = cockcroft_gault(age = 82, weight_kg = 46.0, serum_creatinine = 1.4, female_sex = True, height_cm = 158.0)
    assert cg_thin.score == pytest.approx(22.5, abs = 0.1)
    assert cg_thin.interpretation == RenalFunctionTier.SEVERE

    # Child-Pugh A / B / C + SI units
    cp_a = child_pugh(bilirubin = 1.2, albumin = 3.8, inr = 1.1, ascites = 'none', encephalopathy = 'none')
    cp_b = child_pugh(bilirubin = 2.4, albumin = 3.1, inr = 1.8, ascites = 'moderate', encephalopathy = 'none')
    cp_c = child_pugh(bilirubin = 4.5 * 17.1, albumin = 23.0, inr = 2.5, ascites = 'severe', encephalopathy = 'grade_2', bilirubin_unit = 'umol/L', albumin_unit = 'g/L')
    assert (cp_a.score, cp_a.interpretation) == (5, ChildPughClass.A)
    assert (cp_b.score, cp_b.interpretation) == (9, ChildPughClass.B)
    assert (cp_c.score, cp_c.interpretation) == (14, ChildPughClass.C)

    # All 3 calculators registered in CLINICAL_TOOL_REGISTRY and CLINICAL_CALCULATOR_FNS
    for name in ('ckd_epi_egfr', 'cockcroft_gault', 'child_pugh'):
        assert name in CLINICAL_TOOL_REGISTRY and name in CLINICAL_CALCULATOR_FNS

    # Healthy patient with normal labs must NOT auto-derive Child-Pugh A
    dm_ok, df_ok = derive_patient_profile_metrics(
        dict(age_years = 40, sex = 'male'),
        current_meas = dict(bilirubin = 0.8, albumin = 4.2, inr = 1.0, serum_creatinine = 0.9),
    )
    assert 'child_pugh_score' not in dm_ok
    assert not any(k.startswith('hepatic:child_pugh_') for k in df_ok)
    assert dm_ok['ckd_epi_egfr'] > 90.0 and dm_ok['egfr'] == dm_ok['ckd_epi_egfr']

    # Cirrhotic patient auto-derives Child-Pugh B + dialysis normalization
    dm_cirr, df_cirr = derive_patient_profile_metrics(
        dict(comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none', dialysis = 'hemodialysis'),
        current_meas = dict(bilirubin = 2.4, albumin = 3.1, inr = 1.8),
    )
    assert dm_cirr['child_pugh_score'] == 9.0
    assert df_cirr['hepatic:child_pugh_b'] == 'true'
    assert df_cirr['patient_state:hemodialysis'] == 'true'

def test_synthetic_dilirank_parser_and_organ_dosing_compiler():
    raw_xlsx = _make_synthetic_dilirank_xlsx([
        ['Drug Induced Liver Injury Rank (DILIrank) Dataset Ver 2.0 | FDA'],
        ['LTKBID', 'CompoundName', 'SeverityClass', 'LabelSection', 'vDILI-Concern', 'Comment'],
        ['LT00001', 'Isoniazid', '8', 'Box warning', 'vMost-DILI-concern', 'Unchanged'],
        ['LT00002', 'Abacavir sulfate', '8', 'Warnings & precautions', 'vMOST-DILI-concern', 'Unchanged'],
        ['LT00003', 'Troglitazone', '8', 'Withdrawn', 'vMost-DILI-concern', 'Unchanged'],
        ['LT00004', 'LowSevDrug', '3', 'Warnings & precautions', 'vMost-DILI-concern', 'Unchanged'],
        ['LT00005', 'SafeDrug', '0', 'No match', 'vNo-DILI-concern', 'Unchanged'],
    ])
    dili = parse_fda_dilirank_xlsx(raw_xlsx)
    assert set(dili.records) == {'isoniazid', 'abacavir'}
    assert dili.records['isoniazid'].label_section == 'Boxed Warning'
    assert dili.records['abacavir'].severity_class == 8

    kb = compile_organ_dosing_kb(dilirank = dili, drug_filter = ['isoniazid', 'cefepime', 'metformin'])
    aud = audit_expert_kb(kb, require_provenance = True)
    assert aud.ok and len(aud.errors) == 0 and len(aud.warnings) == 0
    assert aud.stats['provenance']['citation_pct'] == 100.0

def test_bundled_organ_dosing_boundaries_discordance_and_backtracking():
    assert DEFAULT_ORGAN_DOSING_KB_PATH.exists()
    org_eng = build_organ_dosing_engine()

    # 1. Dual-metric discordance: 82yo 46kg female, SCr 1.4 -> CrCl=22.5 (<30) vs eGFR=37.6 (30-44)
    r_disc = check_organ_dosing(
        ['fondaparinux', 'enoxaparin', 'cefepime', 'gabapentin', 'metformin', 'sitagliptin'],
        measurements = dict(serum_creatinine = 1.4),
        patient_profile = dict(age_years = 82, sex = 'female', weight_kg = 46.0, height_cm = 158.0),
        engine = org_eng,
    )
    assert {
        'renal_avoid:fondaparinux:crcl_lt_30:avoid',
        'renal_dose_adjust:enoxaparin:crcl_15_29:dose_reduce',
        'renal_dose_adjust:cefepime:crcl_10_29:dose_reduce',
        'renal_dose_adjust:gabapentin:crcl_15_29:max_dose_cap',
        'renal_dose_adjust:metformin:egfr_30_44:max_dose_cap',
        'renal_dose_adjust:sitagliptin:egfr_30_44:dose_reduce',
    } == set(r_disc['alerts'])

    # 2. Edoxaban strict >95 mL/min hyperfiltration boundary (95.0 safe, 95.1 avoided)
    assert check_organ_dosing('savaysa', crcl = 95.0, engine = org_eng)['alerts'] == []
    assert check_organ_dosing('savaysa', crcl = 95.1, engine = org_eng)['alerts'] == ['renal_avoid:edoxaban:crcl_gt_95_nvaf:avoid']

    # 3. Hemodialysis precedence (no duplicate numeric <10 + HD firing; linezolid negative control)
    r_hd = check_organ_dosing(
        ['cefepime', 'zosyn', 'keppra', 'neurontin', 'vancomycin', 'lovenox', 'glucophage', 'linezolid'],
        egfr = 7.0, dialysis = 'hemodialysis', engine = org_eng,
    )
    assert set(r_hd['alerts']) == {
        'renal_avoid:enoxaparin:crcl_lt_15_or_hd:avoid',
        'renal_avoid:metformin:egfr_lt_30_or_hd:avoid',
        'renal_dose_adjust:cefepime:hemodialysis:dose_reduce',
        'renal_dose_adjust:gabapentin:hemodialysis:max_dose_cap',
        'renal_dose_adjust:levetiracetam:hemodialysis:dose_reduce',
        'renal_dose_adjust:piperacillin:hemodialysis:dose_reduce',
        'renal_dose_adjust:vancomycin:hemodialysis:dose_reduce',
    }

    # 4. Hepatic Child-Pugh B vs C + DILIrank suppression when FDA SPL hepatic rule fires + healthy neg control
    r_healthy = check_organ_dosing(
        ['vfend', 'losartan', 'tylenol', 'cymbalta', 'ranolazine', 'depakote', 'isoniazid'],
        measurements = dict(bilirubin = 0.8, albumin = 4.2, inr = 1.0, alt = 22.0, ast = 24.0),
        patient_profile = dict(age_years = 40, sex = 'male'),
        engine = org_eng,
    )
    assert r_healthy['alerts'] == []

    r_cpb = check_organ_dosing(
        ['vfend', 'caspofungin', 'xarelto', 'eliquis', 'zofran', 'tylenol', 'coreg', 'isoniazid', 'piperacillin'],
        measurements = dict(bilirubin = 2.4, albumin = 3.1, inr = 1.8),
        patient_profile = dict(comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none'),
        engine = org_eng,
    )
    assert set(r_cpb['alerts']) == {
        'hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid',
        'hepatic_dili_risk:isoniazid:box_warning:sev8',
        'hepatic_dose_adjust:acetaminophen:child_pugh_a_b_cirrhosis:max_dose_cap',
        'hepatic_dose_adjust:apixaban:child_pugh_b:monitor',
        'hepatic_dose_adjust:caspofungin:child_pugh_b:dose_reduce',
        'hepatic_dose_adjust:voriconazole:child_pugh_a_b:dose_reduce',
    }

    r_cpc = check_organ_dosing(
        ['eliquis', 'coreg', 'entresto', 'tylenol', 'lipitor', 'depakote', 'zofran', 'metronidazole', 'isoniazid'],
        child_pugh = 'C', engine = org_eng,
    )
    assert {
        'hepatic_avoid:acetaminophen:child_pugh_c_or_acute:avoid',
        'hepatic_avoid:apixaban:child_pugh_c:avoid',
        'hepatic_avoid:atorvastatin:child_pugh_c_or_acute:avoid',
        'hepatic_avoid:carvedilol:child_pugh_c:avoid',
        'hepatic_avoid:sacubitril:child_pugh_c:avoid',
        'hepatic_avoid:valproic_acid:hepatic_disease:avoid',
        'hepatic_dose_adjust:metronidazole:child_pugh_c:dose_reduce',
        'hepatic_dose_adjust:ondansetron:child_pugh_c:max_dose_cap',
        'hepatic_dili_risk:isoniazid:box_warning:sev8',
    } == set(r_cpc['alerts'])

    # 5. Contiguous boundary partition check (22 CrCl points + 7 Child-Pugh points)
    for c in (9.9, 10.0, 14.9, 15.0, 19.9, 20.0, 24.9, 25.0, 29.9, 30.0, 39.9, 40.0, 44.9, 45.0, 49.9, 50.0, 59.9, 60.0, 79.9, 80.0, 95.0, 95.1):
        out = org_eng.run(measurements = dict(cockcroft_gault_crcl = c), reactive_facts = ['drug:gabapentin'])
        bands = [k for k in out['reactive']['derived_facts'] if k.startswith('crcl_eff_band:')]
        assert len(bands) == 1, f'CrCl boundary failure at {c}: {bands}'
    for cp in (4, 5, 6, 7, 9, 10, 15):
        out = org_eng.run(measurements = dict(child_pugh_score = float(cp)), reactive_facts = ['drug:apixaban'])
        hbands = [k for k in out['reactive']['derived_facts'] if k.startswith(('hepatic_band:', 'hepatic_state:'))]
        assert len(hbands) == 1, f'Child-Pugh boundary failure at {cp}: {hbands}'

    # 6. Closed-loop MYCIN backtracking on renal_avoid (CrCl 48) and 2-hop hepatic_avoid (Child-Pugh C)
    uti_kb = dict(
        name = 'UTI Renal Consult',
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'uncomplicated_uti', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(id = 'UTI_NITRO', cf = 0.94, premises = [dict(context = 'patient', param = 'uncomplicated_uti', op = '==', value = True)], conclusions = [dict(context = 'therapy', param = 'regimen', value = 'nitrofurantoin')]),
                dict(id = 'UTI_AMOX', cf = 0.85, premises = [dict(context = 'patient', param = 'uncomplicated_uti', op = '==', value = True)], conclusions = [dict(context = 'therapy', param = 'regimen', value = 'amoxicillin')]),
            ],
        ),
    )
    out_uti = attach_organ_dosing(uti_kb, drug_filter = ['nitrofurantoin', 'amoxicillin']).run(
        backward_facts = {'patient.uncomplicated_uti': True}, backward_goals = ('therapy.regimen',),
        measurements = dict(cockcroft_gault_crcl = 48.0),
    )
    assert out_uti['safety_backtrack']['status'] == 'backtracked_to_safe_alternative'
    assert out_uti['safety_backtrack']['selected_regimen'] == 'amoxicillin'

    afib_kb = dict(
        name = 'AFib Hepatic Consult',
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = 'nvaf', kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(id = 'AF_RIVA', cf = 0.94, premises = [dict(context = 'patient', param = 'nvaf', op = '==', value = True)], conclusions = [dict(context = 'therapy', param = 'regimen', value = 'rivaroxaban')]),
                dict(id = 'AF_APIX', cf = 0.88, premises = [dict(context = 'patient', param = 'nvaf', op = '==', value = True)], conclusions = [dict(context = 'therapy', param = 'regimen', value = 'apixaban')]),
                dict(id = 'AF_WARF', cf = 0.80, premises = [dict(context = 'patient', param = 'nvaf', op = '==', value = True)], conclusions = [dict(context = 'therapy', param = 'regimen', value = 'warfarin')]),
            ],
        ),
    )
    afib_eng = attach_organ_dosing(afib_kb, drug_filter = ['rivaroxaban', 'apixaban', 'warfarin'])
    out_b = afib_eng.run(backward_facts = {'patient.nvaf': True}, backward_goals = ('therapy.regimen',), patient_profile = dict(child_pugh = 'B'))
    out_c = afib_eng.run(backward_facts = {'patient.nvaf': True}, backward_goals = ('therapy.regimen',), patient_profile = dict(child_pugh = 'C'))
    assert out_b['safety_backtrack']['selected_regimen'] == 'apixaban'
    assert out_c['safety_backtrack']['selected_regimen'] == 'warfarin'
    assert [v['regimen'] for v in out_c['safety_backtrack']['vetoed_candidates']] == ['rivaroxaban', 'apixaban']

    # 7. hepato_onco_rheum hypothesis-to-hepatic bridge + longitudinal ExpertSession TMS (Normal -> AKI -> HD -> Recovery)
    hor_org = attach_organ_dosing(
        KB_DIR / 'hepato_onco_rheum.yml',
        drug_filter = ['duloxetine', 'acetaminophen', 'ranolazine'],
        calculators = CLINICAL_CALCULATOR_FNS, label_attrs = CLINICAL_LABEL_ATTRS,
    )
    out_hor = hor_org.run(
        calculators = dict(fib4 = dict(age = 62, ast = 115.0, alt = 58.0, platelets = 78.0, platelets_unit = '10^9/L')),
        present = ['ascites', 'jaundice', 'spider_angiomata'],
        patient_profile = dict(home_medications = ['cymbalta', 'tylenol', 'ranolazine']),
    )
    assert set(out_hor['reactive']['alerts']) == {
        'hepatic_avoid:duloxetine:cirrhosis_any:avoid',
        'hepatic_avoid:ranolazine:cirrhosis_any:avoid',
        'hepatic_dose_adjust:acetaminophen:child_pugh_a_b_cirrhosis:max_dose_cap',
    }

    sess = attach_organ_dosing(
        dict(name = 'renal_tms', reactive = dict(binds = [], rules = [])),
        drug_filter = ['cefepime', 'gabapentin', 'metformin', 'enoxaparin'],
    ).start_session(session_id = 'organ_tms', patient_profile = dict(home_medications = ['glucophage', 'neurontin']))
    assert sess.update(interventions = [dict(name = 'cefepime', action = 'start'), dict(name = 'lovenox', action = 'start')], measurements = dict(cockcroft_gault_crcl = 75.0))['reactive']['alerts'] == []
    s_aki = sess.update(measurements = dict(cockcroft_gault_crcl = 22.0))
    assert 'renal_dose_adjust:cefepime:crcl_10_29:dose_reduce' in s_aki['reactive']['alerts']
    assert 'renal_dose_adjust:enoxaparin:crcl_15_29:dose_reduce' in s_aki['reactive']['alerts']
    s_hd = sess.update(measurements = dict(cockcroft_gault_crcl = 8.0), reactive_facts = ['patient_state:hemodialysis'])
    assert 'renal_dose_adjust:cefepime:hemodialysis:dose_reduce' in s_hd['reactive']['alerts']
    assert 'renal_dose_adjust:cefepime:crcl_10_29:dose_reduce' not in s_hd['reactive']['alerts']
    assert 'renal_avoid:enoxaparin:crcl_lt_15_or_hd:avoid' in s_hd['reactive']['alerts']
    s_rec = sess.update(measurements = dict(cockcroft_gault_crcl = 68.0), retract_reactive_facts = ['patient_state:hemodialysis'])
    assert s_rec['reactive']['alerts'] == []

    # 8. Unified screen_clinical_medications includes organ_dosing
    scr = screen_clinical_medications(
        ['zofran', 'xarelto'],
        child_pugh = 'C',
        organ_engine = org_eng,
    )
    assert scr['contraindicated'] is True
    assert 'hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid' in scr['organ_dosing']['alerts']
    assert 'hepatic_dose_adjust:ondansetron:child_pugh_c:max_dose_cap' in scr['organ_dosing']['alerts']


# extended public KBs: FDA PK/PD + EUCAST/NCBI AMR + Orphadata/HPO/LOINC2HPO Rare Dx

SYNTHETIC_FDA_CYP_HTML = """
<html><body>
<p>Content current as of: 12/01/2026</p>
<table>
  <tr>
    <th>Drug or Other Substance</th><th>CYP Strg INH</th><th>CYP Mod INH</th><th>CYP WK INH</th>
    <th>CYP Strg IND</th><th>CYP Mod IND</th><th>CYP WK IND</th>
    <th>CYP SENS SUB</th><th>CYP Mod SENS SUB</th><th>TRNSP INH</th><th>TRNSP SUB</th>
  </tr>
  <tr><td>clarithromycin 1</td><td>3A strong inhibitor</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>P-gp inhibitor</td><td></td></tr>
  <tr><td>simvastatin</td><td></td><td></td><td></td><td></td><td></td><td></td><td>3A sensitive substrate</td><td></td><td></td><td>OATP1B1 substrate</td></tr>
  <tr><td>rifampin</td><td></td><td></td><td></td><td>3A strong inducer</td><td>2C19 moderate inducer</td><td></td><td></td><td></td><td>OATP1B1; OATP1B3 inhibitor</td><td></td></tr>
  <tr><td>digoxin</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>P-gp substrate</td></tr>
  <tr><td>fluoxetine</td><td>2D6 strong inhibitor</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
</table>
</body></html>
"""

SYNTHETIC_NCBI_AMR_TSV = (
    'node_id\tparent_node_id\tsymbol\tnum_prots\thmm_acc\tprot_acc\tscope\ttype\tsubtype\tclass\tsubclass\tname\tsynonyms\tdisplay_parent\tallele\tdb_version\n'
    'blaNDM\tbla-B1\tblaNDM\t50\t\t\tcore\tAMR\tAMR\tBETA-LACTAM\tCARBAPENEM\tsubclass B1 metallo-beta-lactamase NDM\t\t0\t0\t2026-10-29.1\n'
    'blaKPC\tbla-A\tblaKPC\t80\t\t\tcore\tAMR\tAMR\tBETA-LACTAM\tCARBAPENEM\tcarbapenem-hydrolyzing class A beta-lactamase KPC\t\t0\t0\t2026-10-29.1\n'
    'blaCTX-M\tbla-A\tblaCTX-M\t120\t\t\tcore\tAMR\tAMR\tBETA-LACTAM\tCEPHALOSPORIN\textended-spectrum class A beta-lactamase CTX-M\t\t0\t0\t2026-10-29.1\n'
    'mecA\tmec\tmecA\t30\t\t\tcore\tAMR\tAMR\tBETA-LACTAM\tMETHICILLIN\tPBP2a family beta-lactam-resistant peptidoglycan transpeptidase MecA\t\t0\t0\t2026-10-29.1\n'
    'vanA\tvan\tvanA\t25\t\t\tcore\tAMR\tAMR\tGLYCOPEPTIDE\tVANCOMYCIN\tD-alanine--(R)-lactate ligase VanA\t\t0\t0\t2026-10-29.1\n'
)

SYNTHETIC_ORPHADATA_XML = """<?xml version="1.0" encoding="UTF-8"?>
<NJDBOR version="2026-12">
  <DisorderList count="2">
    <Disorder id=":905">
      <OrphaCode>905</OrphaCode>
      <Name lang="en">Wilson disease</Name>
      <DisorderType><Name lang="en">Disease</Name></DisorderType>
      <HpoDisorderAssociationList count="4">
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0000592</HpoId><HpoTerm>Kayser-Fleischer ring</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Very frequent (99-80%)</Name></HpoFrequency>
          <HpoCriteriaList><HpoCriteria><Name lang="en">Pathognomonic sign</Name></HpoCriteria></HpoCriteriaList>
        </HpoDisorderAssociation>
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0010837</HpoId><HpoTerm>Decreased circulating ceruloplasmin concentration</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Always present (100%)</Name></HpoFrequency>
          <HpoCriteriaList/>
        </HpoDisorderAssociation>
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0001332</HpoId><HpoTerm>Dystonia</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Frequent (79-30%)</Name></HpoFrequency>
          <HpoCriteriaList/>
        </HpoDisorderAssociation>
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0001083</HpoId><HpoTerm>Ectopia lentis</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Excluded (0%)</Name></HpoFrequency>
          <HpoCriteriaList/>
        </HpoDisorderAssociation>
      </HpoDisorderAssociationList>
    </Disorder>
    <Disorder id=":558">
      <OrphaCode>558</OrphaCode>
      <Name lang="en">Marfan syndrome</Name>
      <DisorderType><Name lang="en">Disease</Name></DisorderType>
      <HpoDisorderAssociationList count="3">
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0001083</HpoId><HpoTerm>Ectopia lentis</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Very frequent (99-80%)</Name></HpoFrequency>
          <HpoCriteriaList><HpoCriteria><Name lang="en">Diagnostic criterion</Name></HpoCriteria></HpoCriteriaList>
        </HpoDisorderAssociation>
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0001166</HpoId><HpoTerm>Arachnodactyly</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Very frequent (99-80%)</Name></HpoFrequency>
          <HpoCriteriaList/>
        </HpoDisorderAssociation>
        <HpoDisorderAssociation>
          <Hpo><HpoId>HP:0002616</HpoId><HpoTerm>Aortic root aneurysm</HpoTerm></Hpo>
          <HpoFrequency><Name lang="en">Always present (100%)</Name></HpoFrequency>
          <HpoCriteriaList/>
        </HpoDisorderAssociation>
      </HpoDisorderAssociationList>
    </Disorder>
  </DisorderList>
</NJDBOR>
"""

SYNTHETIC_HPO_JSON = dict(
    graphs = [dict(
        meta = dict(version = 'http://purl.obolibrary.org/obo/hp/releases/2026-12-09/hp.json'),
        nodes = [
            dict(id = 'http://purl.obolibrary.org/obo/HP_0000592', lbl = 'Kayser-Fleischer ring', meta = dict(synonyms = [dict(pred = 'hasExactSynonym', val = 'Corneal copper ring')])),
            dict(id = 'http://purl.obolibrary.org/obo/HP_0010837', lbl = 'Decreased circulating ceruloplasmin concentration'),
            dict(id = 'http://purl.obolibrary.org/obo/HP_0001332', lbl = 'Dystonia'),
            dict(id = 'http://purl.obolibrary.org/obo/HP_0001083', lbl = 'Ectopia lentis'),
            dict(id = 'http://purl.obolibrary.org/obo/HP_0001166', lbl = 'Arachnodactyly'),
            dict(id = 'http://purl.obolibrary.org/obo/HP_0002616', lbl = 'Aortic root aneurysm'),
        ],
        edges = [],
    )],
)

SYNTHETIC_LOINC2HPO_TSV = (
    'loincId\tloincScale\toutcome\thpoTermId\tsupplementalTermId\tcuration\tcomment\n'
    '2064-4\tQn\tL\tHP:0010837\t.\tHPO:test\t.\n'
)


def _regimen_choice_kb(name: str, param: str, candidates: tuple[str, ...]) -> dict:
    return dict(
        name = name,
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = param, kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(
                    id = f'R_{idx}_{cand.upper()}',
                    cf = round(0.96 - 0.03 * idx, 2),
                    premises = [dict(context = 'patient', param = param, op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = cand)],
                )
                for idx, cand in enumerate(candidates)
            ],
        ),
    )


def test_synthetic_pk_amr_rare_dx_parsers_and_compilers():
    # 1. FDA CYP/Transporter dynamic-header HTML parser & compiler
    fda_data = parse_fda_cyp_html(SYNTHETIC_FDA_CYP_HTML, include_supplemental = False)
    assert 'clarithromycin' in fda_data.strong_inhibitors['cyp3a4']
    assert 'simvastatin' in fda_data.sensitive_substrates['cyp3a4']
    assert 'rifampin' in fda_data.strong_inducers['cyp3a4']
    assert 'digoxin' in fda_data.transporter_substrates['p_gp']
    pk_kb = compile_pk_ddi_kb(fda_data, drug_filter = ['clarithromycin', 'simvastatin', 'rifampin', 'digoxin', 'fluoxetine', 'codeine'])
    pk_aud = audit_expert_kb(pk_kb, require_provenance = True)
    assert pk_aud.ok and not pk_aud.errors and not pk_aud.warnings
    assert pk_aud.stats['provenance']['citation_pct'] == 100.0

    # 2. NCBI AMRFinderPlus TSV parser & compiler
    ncbi = parse_ncbi_amr_tsv(SYNTHETIC_NCBI_AMR_TSV)
    assert ncbi.families['blandm'].profile == 'mbl_carbapenemase'
    assert {'bla_ndm', 'ndm', 'blaNDM'} <= set(ncbi.families['blandm'].aliases)
    assert ncbi.families['blakpc'].profile == 'kpc_carbapenemase'
    assert ncbi.families['bla_ctx_m'].profile == 'esbl'
    assert ncbi.families['meca'].profile == 'mrsa_pbp2a' and 'mecA' in ncbi.families['meca'].aliases
    assert ncbi.families['vana'].profile == 'vre_vana'
    amr_kb = compile_amr_kb(ncbi, drug_filter = ['meropenem', 'ceftriaxone', 'ampicillin', 'vancomycin', 'cefiderocol'])
    amr_aud = audit_expert_kb(amr_kb, require_provenance = True)
    assert amr_aud.ok and not amr_aud.errors and not amr_aud.warnings
    assert amr_aud.stats['provenance']['citation_pct'] == 100.0

    # 3. Orphadata + HPO + LOINC2HPO parser & scale-invariant compiler (with full calibration check)
    orpha = parse_orphadata_product4_xml(SYNTHETIC_ORPHADATA_XML)
    hpo = parse_hpo_json(SYNTHETIC_HPO_JSON)
    l2h = parse_loinc2hpo_tsv(SYNTHETIC_LOINC2HPO_TSV, valid_hpo_ids = set(orpha.hpo_terms))
    assert l2h['2064-4:L'] == 'hp_0010837'
    rdx_kb = compile_rare_dx_kb(orpha, hpo_ontology = hpo, loinc2hpo = l2h)
    rdx_aud = audit_expert_kb(rdx_kb, check_calibration = True, require_provenance = True)
    assert rdx_aud.ok and not rdx_aud.errors and not rdx_aud.warnings
    assert rdx_aud.stats['provenance']['citation_pct'] == 100.0

    rdx_eng = ExpertEngine.from_dict(rdx_kb)
    assert diagnose_rare_disease(['Corneal copper ring'], loinc_results = {'2064-4': 'L'}, engine = rdx_eng)['top_diagnoses'][0]['hypothesis_id'] == 'wilson_disease'
    assert diagnose_rare_disease(['Ectopia lentis', 'Arachnodactyly', 'Aortic root aneurysm'], engine = rdx_eng)['concluded_diagnoses'] == ['marfan_syndrome']


def test_bundled_pk_ddi_phenoconversion_pd_burden_and_backtracking():
    eng = build_pk_ddi_engine()

    # Negative controls: single drugs never self-interact or self-phenoconvert; acetaminophen never triggers Triple Whammy
    for solo in ('itraconazole', 'paroxetine', 'fluoxetine', 'rifampin', 'ibuprofen', 'amiodarone', 'diphenhydramine'):
        assert check_pk_ddi(solo, patient_profile = dict(age_years = 40), engine = eng)['alerts'] == []
    assert check_pk_ddi('acetaminophen', home_medications = ['lisinopril', 'lasix'], engine = eng)['alerts'] == []

    # Exact multi-mechanism provenance (CYP3A4 vs OATP1B1 vs OATP1B3) & prodrug bioactivation-loss quote
    cl_sim = {r['alert']: r for r in check_pk_ddi('clarithromycin', home_medications = ['simvastatin'], engine = eng)['interactions']}
    assert cl_sim['pk_avoid:simvastatin:cyp3a4_cyp_inh:clarithromycin']['rule_id'] == 'PK_DDI_AVOID_INH_simvastatin__clarithromycin__cyp3a4'
    assert cl_sim['pk_dose_adjust:simvastatin:oatp1b1_inh:clarithromycin']['rule_id'] == 'PK_DDI_TRNSP_simvastatin__clarithromycin__oatp1b1'
    assert cl_sim['pk_dose_adjust:simvastatin:oatp1b3_inh:clarithromycin']['rule_id'] == 'PK_DDI_TRNSP_simvastatin__clarithromycin__oatp1b3'
    cod_flx = next(r for r in check_pk_ddi('codeine', home_medications = ['fluoxetine'], engine = eng)['interactions'] if r['kind'] == 'pk_avoid')
    assert 'bioactivation' in cod_flx['quote'].lower() and 'prodrug' in cod_flx['quote'].lower()

    # High-severity FDA PK DDIs (CYP, P-gp inducer/inhibitor, dual CYP3A4+P-gp avoid, NTI CYP2C9, non-CYP UGT1A4/XO/APH)
    assert any('pk_avoid:tacrolimus:cyp3a4_cyp_inh:' in a for a in check_pk_ddi('paxlovid', home_medications = ['prograf'], engine = eng)['alerts'])
    assert 'pk_avoid:apixaban:cyp3a4_cyp_ind:rifampin' in check_pk_ddi('eliquis', home_medications = ['rifampin'], engine = eng)['alerts']
    assert 'pk_dose_adjust:digoxin:p_gp_inh:clarithromycin' in check_pk_ddi('digoxin', home_medications = ['clarithromycin'], engine = eng)['alerts']
    assert 'pk_avoid:dabigatran:p_gp_ind:rifampin' in check_pk_ddi('pradaxa', home_medications = ['rifampin'], engine = eng)['alerts']
    assert check_pk_ddi('xarelto', home_medications = ['paxlovid'], engine = eng)['alerts'] == ['pk_avoid:rivaroxaban:cyp3a4_pgp_dual_inh:ritonavir']
    assert 'pk_dose_adjust:warfarin:cyp2c9_cyp_inh:sulfamethoxazole' in check_pk_ddi('warfarin', home_medications = ['bactrim'], engine = eng)['alerts']
    assert 'pk_dose_adjust:warfarin:cyp2c9_cyp_inh:metronidazole' in check_pk_ddi('warfarin', home_medications = ['metronidazole'], engine = eng)['alerts']
    assert 'pk_avoid:valproic_acid:carbapenem_valproate_clearance:meropenem' in check_pk_ddi('meropenem', home_medications = ['depakote'], engine = eng)['alerts']
    assert 'pk_avoid:methadone:cyp3a4_cyp_ind:rifampin' in check_pk_ddi('methadone', home_medications = ['rifampin'], engine = eng)['alerts']
    assert 'pk_dose_adjust:colchicine:p_gp_inh:cyclosporine' in check_pk_ddi('colchicine', home_medications = ['cyclosporine'], engine = eng)['alerts']
    assert 'pk_avoid:fluticasone:cyp3a4_cyp_inh:ritonavir' in check_pk_ddi('paxlovid', home_medications = ['flonase'], engine = eng)['alerts']
    assert 'pk_avoid:bictegravir:cyp3a4_cyp_ind:rifampin' in check_pk_ddi('rifampin', home_medications = ['biktarvy'], engine = eng)['alerts']
    assert 'pk_dose_adjust:lamotrigine:ugt1a4_inhibition:valproic_acid' in check_pk_ddi('lamictal', home_medications = ['depakote'], engine = eng)['alerts']
    assert 'pk_avoid:azathioprine:xanthine_oxidase_inhibition:allopurinol' in check_pk_ddi('allopurinol', home_medications = ['azathioprine'], engine = eng)['alerts']

    # Drug-Drug-Gene Phenoconversion -> CPIC (victim-scoped, overrides genetic UM, clean TMS retraction)
    merged = compose_with_pharmacogenomics(
        compose_with_pk_ddi(dict(name = 'pheno_tms', reactive = dict(binds = [], rules = [])), drug_filter = ['fluoxetine', 'codeine']),
        drug_filter = ['codeine'],
    )
    sess = ExpertEngine.from_dict(merged).start_session(session_id = 'pheno')
    s1 = sess.update(interventions = [dict(name = 'fluoxetine', action = 'start'), dict(name = 'codeine', action = 'start')])
    assert {'pk_phenoconversion:codeine:cyp2d6_poor_metabolizer:fluoxetine', 'pgx_avoid:codeine:cyp2d6:strong'} <= set(s1['reactive']['alerts'])
    assert sess.update(interventions = [dict(name = 'fluoxetine', action = 'stop')])['reactive']['alerts'] == []

    assert screen_clinical_medications('codeine', home_medications = ['paroxetine'], pgx = dict(CYP2D6 = 'normal_metabolizer'))['pharmacogenomics']['alerts'] == ['pgx_avoid:codeine:cyp2d6:strong']
    assert screen_clinical_medications('plavix', home_medications = ['prilosec'], pgx = dict(CYP2C19 = 'normal_metabolizer'))['pharmacogenomics']['alerts'] == ['pgx_avoid:clopidogrel:cyp2c19:strong']
    assert screen_clinical_medications('plavix', home_medications = ['protonix'], pgx = dict(CYP2C19 = 'normal_metabolizer'))['alerts'] == []
    assert 'pgx_avoid:nortriptyline:cyp2d6:strong' in screen_clinical_medications('nortriptyline', home_medications = ['lamisil'], pgx = dict(CYP2D6 = 'normal_metabolizer'))['pharmacogenomics']['alerts']
    scr_um = screen_clinical_medications('codeine', home_medications = ['fluoxetine'], pgx = dict(CYP2D6 = 'ultrarapid_metabolizer'))
    assert [r['rule_id'] for r in scr_um['pharmacogenomics']['recommendations']] == ['CPIC_AVOID_codeine__cyp2d6_poor_metabolizer']

    # Multi-drug PD burden: Triple Whammy, Elderly ACB-3, Vanc+Zosyn nephrotoxin stack, Dual DOAC duplication
    assert check_pk_ddi('lisinopril', home_medications = ['lasix'], engine = eng)['alerts'] == []
    assert 'pd_burden:triple_whammy_aki:renal:avoid' in check_pk_ddi('advil', home_medications = ['lisinopril', 'lasix'], engine = eng)['alerts']
    assert 'pd_burden:diphenhydramine:anticholinergic_acb3:elderly_avoid' in check_pk_ddi('diphenhydramine', patient_profile = dict(age_years = 76), engine = eng)['alerts']
    assert 'pd_burden:piperacillin:nephrotoxin_stack:vancomycin' in check_pk_ddi('vancomycin', home_medications = ['zosyn'], engine = eng)['alerts']
    assert 'pd_burden:apixaban:dup_dual_anticoagulation:rivaroxaban' in check_pk_ddi('eliquis', home_medications = ['xarelto'], engine = eng)['alerts']

    # MYCIN safety_backtrack on CYP3A4 pk_avoid (simvastatin + clarithromycin -> pravastatin)
    out_st = attach_pk_ddi(
        _regimen_choice_kb('Statin Selection', 'hyperlipidemia', ('simvastatin', 'pravastatin')),
        drug_filter = ['simvastatin', 'pravastatin', 'clarithromycin'],
    ).run(
        backward_facts = {'patient.hyperlipidemia': True}, backward_goals = ('therapy.regimen',),
        patient_profile = dict(home_medications = ['clarithromycin']),
    )
    assert out_st['safety_backtrack']['status'] == 'backtracked_to_safe_alternative'
    assert out_st['safety_backtrack']['selected_regimen'] == 'pravastatin'


def test_bundled_amr_eucast_ncbi_and_mycin_backtracking():
    eng = build_amr_engine()

    # EUCAST intrinsic resistance
    r_ent = check_antimicrobial_resistance(['rocephin', 'bactrim', 'ampicillin'], organism = 'Enterococcus faecalis', engine = eng)
    assert set(r_ent['resistant_drugs']) == {'ceftriaxone', 'sulfamethoxazole', 'trimethoprim'}
    assert r_ent['potentially_active_drugs'] == ['ampicillin']

    r_steno = check_antimicrobial_resistance(['meropenem', 'piperacillin_tazobactam', 'levofloxacin', 'minocycline'], organism = 'Stenotrophomonas maltophilia', engine = eng)
    assert set(r_steno['resistant_drugs']) == {'meropenem', 'piperacillin_tazobactam'}
    assert set(r_steno['potentially_active_drugs']) == {'levofloxacin', 'minocycline'}

    # Ambler specificity: MBL vs KPC vs Enterobacterales OXA-48 vs Acinetobacter OXA-23 vs MRSA + BL/BLI brand integrity
    r_ndm = check_antimicrobial_resistance(['avycaz', 'vabomere', 'emblaveo', 'fetroja'], resistance_genes = ['blaNDM-1'], engine = eng)
    assert set(r_ndm['resistant_drugs']) == {'ceftazidime_avibactam', 'meropenem_vaborbactam'}
    assert set(r_ndm['potentially_active_drugs']) == {'aztreonam_avibactam', 'cefiderocol'}

    r_kpc = check_antimicrobial_resistance(['avycaz', 'vabomere', 'meropenem', 'ceftazidime'], resistance_genes = ['blaKPC-3'], engine = eng)
    assert set(r_kpc['resistant_drugs']) == {'ceftazidime', 'meropenem'}
    assert set(r_kpc['potentially_active_drugs']) == {'ceftazidime_avibactam', 'meropenem_vaborbactam'}

    r_oxa48 = check_antimicrobial_resistance(['meropenem', 'meropenem_vaborbactam', 'ceftazidime_avibactam', 'cefiderocol'], resistance_genes = ['blaOXA-48'], engine = eng)
    assert set(r_oxa48['resistant_drugs']) == {'meropenem', 'meropenem_vaborbactam'}
    assert set(r_oxa48['potentially_active_drugs']) == {'ceftazidime_avibactam', 'cefiderocol'}

    r_crab = check_antimicrobial_resistance(
        ['meropenem', 'ceftazidime_avibactam', 'meropenem_vaborbactam', 'ampicillin_sulbactam', 'cefiderocol'],
        organism = 'Acinetobacter baumannii', resistance_genes = ['blaOXA-23'], engine = eng,
    )
    assert set(r_crab['resistant_drugs']) == {'ceftazidime_avibactam', 'meropenem', 'meropenem_vaborbactam'}
    assert set(r_crab['potentially_active_drugs']) == {'ampicillin_sulbactam', 'cefiderocol'}

    # Compositional dual-gene emergence: blaNDM-1 + blaCTX-M-15 knocks out naked aztreonam
    r_dual = check_antimicrobial_resistance(
        ['meropenem', 'ceftazidime_avibactam', 'aztreonam', 'aztreonam_avibactam', 'cefiderocol'],
        resistance_genes = ['blaNDM-1', 'blaCTX-M-15'], engine = eng,
    )
    assert set(r_dual['resistant_drugs']) == {'aztreonam', 'ceftazidime_avibactam', 'meropenem'}
    assert set(r_dual['potentially_active_drugs']) == {'aztreonam_avibactam', 'cefiderocol'}

    r_mrsa = check_antimicrobial_resistance(['cefazolin', 'nafcillin', 'ceftaroline', 'vancomycin'], resistance_genes = ['mecA'], engine = eng)
    assert set(r_mrsa['resistant_drugs']) == {'cefazolin', 'nafcillin'}
    assert set(r_mrsa['potentially_active_drugs']) == {'ceftaroline', 'vancomycin'}

    # FDA site-of-infection inactivation & MERINO ESBL bacteremia context gating
    assert 'amr_resistant:daptomycin:site_inactivation:pneumonia' in screen_clinical_medications('daptomycin', conditions = ['pneumonia'])['antimicrobial_resistance']['alerts']
    assert screen_clinical_medications('daptomycin', conditions = ['bacteremia'])['contraindicated'] is False
    assert screen_clinical_medications('nitrofurantoin', conditions = ['pyelonephritis'])['contraindicated'] is True
    assert screen_clinical_medications('zosyn', resistance_genes = ['blaCTX-M-15'], conditions = ['bacteremia'])['contraindicated'] is True
    assert screen_clinical_medications('zosyn', resistance_genes = ['blaCTX-M-15'], conditions = ['cystitis'])['contraindicated'] is False

    # MYCIN safety_backtrack on Listeria intrinsic & FDA site-of-infection inactivation with provenance
    out_lis = attach_amr(_regimen_choice_kb('Meningitis', 'meningitis', ('ceftriaxone', 'ampicillin')), drug_filter = ['ceftriaxone', 'ampicillin']).run(
        backward_facts = {'patient.meningitis': True}, backward_goals = ('therapy.regimen',),
        reactive_facts = ['organism:listeria_monocytogenes'],
    )
    assert out_lis['safety_backtrack']['selected_regimen'] == 'ampicillin'

    out_pna = attach_amr(_regimen_choice_kb('MRSA Pneumonia', 'mrsa_pna', ('daptomycin', 'vancomycin')), drug_filter = ['daptomycin', 'vancomycin']).run(
        backward_facts = {'patient.mrsa_pna': True}, backward_goals = ('therapy.regimen',),
        reactive_facts = ['condition:pneumonia'],
    )
    assert out_pna['safety_backtrack']['selected_regimen'] == 'vancomycin'
    assert out_pna['safety_backtrack']['vetoed_candidates'][0]['veto_details'][0]['citation']


def test_bundled_rare_dx_orphanet_hpo_loinc_and_latency():
    eng = build_rare_dx_engine()

    # 1. Wilson disease (numeric ceruloplasmin + bilirubin -> HPO forward rules + clinical signs)
    r_wilson = diagnose_rare_disease(
        ['Kayser-Fleischer ring', 'Dystonia', 'Cirrhosis'],
        measurements = dict(ceruloplasmin = 8.0, bilirubin = 3.2),
        engine = eng,
    )
    assert r_wilson['concluded_diagnoses'] == ['wilson_disease']
    assert any(d['hpo_id'] == 'HP:0010837' for d in r_wilson['derived_findings'])

    # 2. Warm query latency + Marfanoid mimic differential (Marfan, Neonatal Marfan, Beals, Arterial Tortuosity, Homocystinuria)
    t0 = time.perf_counter()
    r_marfan = diagnose_rare_disease(['Ectopia lentis', 'Arachnodactyly', 'Aortic root aneurysm'], engine = eng)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert dt_ms < 150.0, f'Rare Dx warm query too slow: {dt_ms:.1f} ms'
    assert r_marfan['top_diagnoses'][0]['hypothesis_id'] == 'marfan_syndrome'
    assert r_marfan['questioning_mode'] in ('DISCRIMINATE', 'RULE_OUT')
    assert len(r_marfan['next_questions']) > 0

    # 3. Fabry disease, Acute intermittent porphyria (numeric Na+ -> asks delta-ALA), HAE + LOINC2HPO direct code
    assert diagnose_rare_disease(['Angiokeratoma corporis diffusum', 'Cornea verticillata', 'Acroparesthesia'], engine = eng)['concluded_diagnoses'] == ['fabry_disease']

    r_aip = diagnose_rare_disease(['Abdominal pain', 'Dark urine', 'Peripheral neuropathy'], measurements = dict(sodium = 122.0), engine = eng)
    assert any('acute_intermittent_porphyria' in d['hypothesis_id'] for d in r_aip['top_diagnoses'][:3])
    assert any('aminolevulinic acid' in q['name'].lower() for q in r_aip['next_questions'][:3])

    assert diagnose_rare_disease(['Angioedema', 'Abdominal pain'], measurements = dict(c1_inhibitor = 6.0), engine = eng)['top_diagnoses'][0]['hypothesis_id'] == 'hereditary_angioedema_with_c1inh_deficiency'
    assert any(m['hpo_id'] == 'HP:0002902' for m in diagnose_rare_disease(['Abdominal pain', 'Dark urine'], loinc_results = {'2951-2': 'L'}, engine = eng)['loinc_mapped_findings'])

    # 4. MELAS numeric lactate derives both Lactic acidosis & Increased lactate (never redundantly asks lactate)
    r_melas = diagnose_rare_disease(['Stroke-like episode', 'Sensorineural hearing impairment', 'Seizure'], measurements = dict(lactate = 5.2), engine = eng)
    assert r_melas['top_diagnoses'][0]['hypothesis_id'] == 'melas'
    assert {'HP:0003128', 'HP:0002151'} <= {d['hpo_id'] for d in r_melas['derived_findings']}
    assert all(q['hpo_id'] != 'HP:0002151' for q in r_melas['next_questions'])

    # 5. Ontology subsumption deduplication prevents HPO ancestor double-scoring (Loeys-Dietz top-2; PCD #1 over Dextrocardia)
    r_lds = diagnose_rare_disease(['Aortic root aneurysm', 'Arachnodactyly', 'Bifid uvula', 'Hypertelorism'], engine = eng, top_k = 3)
    assert 'loeys_dietz_syndrome' in [d['hypothesis_id'] for d in r_lds['top_diagnoses'][:2]]
    r_pcd = diagnose_rare_disease(['Situs inversus totalis', 'Bronchiectasis', 'Chronic sinusitis'], engine = eng, top_k = 3)
    assert r_pcd['top_diagnoses'][0]['hypothesis_id'] == 'primary_ciliary_dyskinesia'


def test_realistic_multikb_chained_icu_transplant_cirrhosis_scenario():
    # Realistic tertiary-ICU transfer exercising all 7 public KBs end-to-end:
    #   69yo female (52kg, 160cm), 3y post-renal transplant with NASH cirrhosis (Child-Pugh B=9),
    #   prior coronary DES stent, AFib, T2DM, depression, and onychomycosis (Lamisil started 3w ago).
    #   Admitted in septic shock with dual-gene K. pneumoniae (blaNDM-1 + blaCTX-M-15) bacteremia
    #   and MRSA (mecA) pneumonia, with raw discordant renal metrics (CKD-EPI eGFR ~33.4 vs CrCl ~26.8),
    #   lactic acidosis (5.4), rhabdomyolysis (CK 4100), hyperkalemia (5.9), and transaminitis (ALT 135).
    def _orders(action: str, *meds: str) -> list[dict[str, str]]:
        return [dict(name = m, action = action) for m in meds]

    profile = dict(
        age_years = 69, sex = 'female', weight_kg = 52.0, height_cm = 160.0,
        comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none',
        home_medications = ['prograf', 'plavix', 'prilosec', 'zocor', 'lamisil', 'glucophage', 'lisinopril', 'lasix', 'zoloft'],
        pgx = dict(CYP2D6 = 'ultrarapid_metabolizer', CYP2C19 = 'normal_metabolizer', SLCO1B1 = 'decreased_function'),
    )
    crisis_meas = dict(
        serum_creatinine = 1.65, lactate = 5.4, ck = 4100.0, potassium = 5.9,
        bilirubin = 2.4, albumin = 3.1, inr = 1.8, alt = 135.0,
    )
    engines = dict(
        ci_engine = build_contraindications_engine(),
        ade_engine = build_ades_engine(),
        pgx_engine = build_pharmacogenomics_engine(),
        organ_engine = build_organ_dosing_engine(),
        pk_engine = build_pk_ddi_engine(),
        amr_engine = build_amr_engine(),
    )

    # Stage 1: Unified 6-KB admission reconciliation & proposed ward orders (zero manual staging tags)
    scr = screen_clinical_medications(
        drugs = ['codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'clarithromycin'],
        home_medications = profile['home_medications'],
        pgx = profile['pgx'],
        patient_profile = profile,
        measurements = crisis_meas,
        **engines,
    )
    assert scr['contraindicated'] is True
    assert {
        # Auto-derived Child-Pugh B=9 + dual-metric renal discordance (eGFR 33.4 vs CrCl 26.8 < 30)
        'hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid',
        'hepatic_avoid:metformin:hepatic_impairment:avoid',
        'renal_avoid:fondaparinux:crcl_lt_30:avoid',
        'renal_dose_adjust:metformin:egfr_30_44:max_dose_cap',
        # Reverse OnSIDES ADE root-cause attribution on exposed home meds
        'iatrogenic_ade:metformin:bw:lactic_acidosis',
        'iatrogenic_ade:simvastatin:wp:rhabdomyolysis',
        'iatrogenic_ade:lisinopril:wp:hyperkalemia',
        'iatrogenic_ade:tacrolimus:wp:acute_kidney_injury',
        # PGx + silent Lamisil (terbinafine) CYP2D6 phenoconversion overriding genetic UM -> PM
        'pgx_avoid:simvastatin:slco1b1:strong',
        'pk_phenoconversion:codeine:cyp2d6_poor_metabolizer:terbinafine',
        'pgx_avoid:codeine:cyp2d6:strong',
        # Multi-drug PD burden + CYP3A4/OATP1B1/1B3 inhibition on home Prograf & Zocor
        'pd_burden:triple_whammy_aki:renal:avoid',
        'pd_burden:ibuprofen:nephrotoxin_stack:tacrolimus',
        'pd_burden:diphenhydramine:anticholinergic_acb3:elderly_avoid',
        'pd_burden:fondaparinux:dup_dual_anticoagulation:rivaroxaban',
        'pk_avoid:tacrolimus:cyp3a4_cyp_inh:clarithromycin',
        'pk_avoid:simvastatin:cyp3a4_cyp_inh:clarithromycin',
        'pk_dose_adjust:simvastatin:oatp1b1_inh:clarithromycin',
    } <= set(scr['alerts'])
    # Phenoconversion override replaced genetic UM toxicity with functional PM bioactivation failure
    assert [r['rule_id'] for r in scr['pharmacogenomics']['recommendations'] if r['drug'] == 'codeine'] == [
        'CPIC_AVOID_codeine__cyp2d6_poor_metabolizer'
    ]
    # Exact CPIC 2022 statin specificity: Crestor (rosuvastatin) is NOT flagged on SLCO1B1 decreased_function
    assert not check_pharmacogenomics('crestor', pgx = profile['pgx'], engine = engines['pgx_engine'])['actionable']

    # Stage 2A: Dual-gene compositional CRE bacteremia MYCIN backtrack (4 consecutive vetoes -> cefiderocol)
    cre_cands = ('meropenem_vaborbactam', 'ceftazidime_avibactam', 'aztreonam', 'piperacillin_tazobactam', 'cefiderocol')
    out_cre = attach_clinical_safety(
        _regimen_choice_kb('ICU CRE Bacteremia', 'cre_sepsis', cre_cands),
        drug_filter = list(cre_cands),
    ).run(
        backward_facts = {'patient.cre_sepsis': True}, backward_goals = ('therapy.regimen',),
        reactive_facts = ['organism:klebsiella_pneumoniae', 'amr_gene:blaNDM-1', 'amr_gene:blaCTX-M-15', 'condition:bacteremia'],
    )
    sb_cre = out_cre['safety_backtrack']
    assert sb_cre['selected_regimen'] == 'cefiderocol'
    assert [v['regimen'] for v in sb_cre['vetoed_candidates']] == list(cre_cands[:-1])
    assert all(d['citation'] and d['quote'] for v in sb_cre['vetoed_candidates'] for d in v['veto_details'])

    # Stage 2B: 3-KB MRSA pneumonia MYCIN backtrack on home Zoloft (mecA + surfactant + MAOI serotonin -> ceftaroline)
    mrsa_cands = ('cefazolin', 'daptomycin', 'linezolid', 'ceftaroline')
    out_mrsa = attach_clinical_safety(
        _regimen_choice_kb('ICU MRSA Pneumonia', 'mrsa_pna', mrsa_cands),
        drug_filter = [*mrsa_cands, 'sertraline'],
    ).run(
        backward_facts = {'patient.mrsa_pna': True}, backward_goals = ('therapy.regimen',),
        patient_profile = dict(home_medications = ['zoloft']),
        reactive_facts = ['amr_gene:mecA', 'condition:pneumonia'],
    )
    sb_mrsa = out_mrsa['safety_backtrack']
    assert sb_mrsa['selected_regimen'] == 'ceftaroline'
    assert [v['regimen'] for v in sb_mrsa['vetoed_candidates']] == ['cefazolin', 'daptomycin', 'linezolid']
    assert all(d['citation'] and d['quote'] for v in sb_mrsa['vetoed_candidates'] for d in v['veto_details'])

    # Stage 3: Single composed 6-KB Live RETE/TMS ExpertSession (>45 alerts -> 3 chronic -> 1 Crestor liver CI -> 0 clean)
    session_drugs = [
        'tacrolimus', 'clopidogrel', 'omeprazole', 'pantoprazole', 'simvastatin', 'rosuvastatin', 'pravastatin',
        'terbinafine', 'metformin', 'lisinopril', 'furosemide', 'sertraline', 'codeine', 'ibuprofen',
        'rivaroxaban', 'fondaparinux', 'diphenhydramine', 'linezolid', 'ceftaroline', 'melatonin',
    ]
    sess = attach_clinical_safety(
        dict(name = 'icu_transplant_cirrhosis_tms', reactive = dict(binds = [], rules = [])),
        drug_filter = session_drugs,
    ).start_session(
        session_id = 'transplant_cirrhosis_icu',
        patient_profile = dict(
            age_years = 69, sex = 'female', weight_kg = 52.0, height_cm = 160.0,
            comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none',
            home_medications = ['prograf', 'plavix', 'lisinopril', 'lasix', 'zoloft'],
            pgx = dict(CYP2C19 = 'normal_metabolizer', SLCO1B1 = 'decreased_function'),
        ),
    )

    # Turn 1 (Admission crisis): >140 rules & >45 cross-KB alerts fire in one fixpoint, 100% provenance
    t1 = sess.update(
        interventions = _orders(
            'start', 'glucophage', 'zocor', 'prilosec', 'lamisil',
            'codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'zyvox',
        ),
        measurements = crisis_meas,
    )
    t1_alerts = set(t1['reactive']['alerts'])
    t1_prov = t1['reactive']['active_rule_provenance']
    assert len(t1['reactive']['active_rules']) >= 140
    assert len(t1_alerts) >= 45
    assert all(t1_prov[rid].get('citation') and t1_prov[rid].get('quote') for rid in t1['reactive']['active_rules'])
    assert {
        # Dual simultaneous OTC/antifungal CYP phenoconversions -> CPIC cascade + Lamisil liver CI/DILI
        'pk_phenoconversion:clopidogrel:cyp2c19_poor_metabolizer:omeprazole',
        'pgx_avoid:clopidogrel:cyp2c19:strong',
        'pk_phenoconversion:sertraline:cyp2c19_poor_metabolizer:omeprazole',
        'pgx_dose_adjust:sertraline:cyp2c19:moderate',
        'pk_phenoconversion:codeine:cyp2d6_poor_metabolizer:terbinafine',
        'pgx_avoid:codeine:cyp2d6:strong',
        'contraindication:terbinafine:ci_with:liver_diseases',
        'hepatic_dili_risk:terbinafine:warning_precaution:sev8',
        # Cross-KB PD/serotonin/organ/ADE cascade
        'pk_avoid:linezolid:serotonin_syndrome:sertraline',
        'pd_burden:triple_whammy_aki:renal:avoid',
        'pd_burden:diphenhydramine:anticholinergic_acb3:elderly_avoid',
        'hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid',
        'renal_avoid:fondaparinux:crcl_lt_30:avoid',
        'iatrogenic_ade:metformin:bw:lactic_acidosis',
        'iatrogenic_ade:simvastatin:wp:rhabdomyolysis',
        'pgx_avoid:simvastatin:slco1b1:strong',
    } <= t1_alerts

    # Turn 2 (Acute deprescribing + lab recovery): TMS retracts all acute/phenoconversion alerts,
    # leaving ONLY the 3 chronic hazards (Glucophage in cirrhosis + Zocor on SLCO1B1)
    t2 = sess.update(
        interventions = [
            *_orders('stop', 'prilosec', 'lamisil', 'codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'zyvox'),
            *_orders('start', 'protonix', 'ceftaroline', 'melatonin'),
        ],
        measurements = dict(
            serum_creatinine = 0.85, lactate = 1.2, ck = 140.0, potassium = 4.2,
            bilirubin = 2.4, albumin = 3.1, inr = 1.8, alt = 32.0,
        ),
    )
    assert set(t2['reactive']['alerts']) == {
        'contraindication:metformin:ci_with:liver_diseases',
        'hepatic_avoid:metformin:hepatic_impairment:avoid',
        'pgx_avoid:simvastatin:slco1b1:strong',
    }

    # Turn 3 (Chronic reconciliation): Crestor clears SLCO1B1 PGx yet still triggers MED-RT liver_diseases CI;
    # switching to hepatology-safe pravastatin + holding Glucophage retracts every remaining alert -> 0!
    t3_crestor = sess.update(
        interventions = [*_orders('stop', 'glucophage', 'zocor'), *_orders('start', 'crestor')],
    )
    assert t3_crestor['reactive']['alerts'] == ['contraindication:rosuvastatin:ci_with:liver_diseases']

    t3_clean = sess.update(
        interventions = [*_orders('stop', 'crestor'), *_orders('start', 'pravastatin')],
    )
    assert t3_clean['reactive']['alerts'] == []

    # Stage 4: 7th KB (Orphadata/HPO Rare Dx) cross-check on lactic acidosis + high CK + cirrhosis
    # derives exact lab HPO phenotypes yet stays epistemically calibrated (no false rare-disease conclusion
    # when Stage 1 already pinned the true iatrogenic metformin + SLCO1B1 simvastatin phenocopy)
    rdx_check = diagnose_rare_disease(
        ['Cirrhosis', 'Myalgia'],
        measurements = dict(lactate = 5.4, ck = 4100.0, alt = 135.0),
        engine = build_rare_dx_engine(),
        top_k = 3,
    )
    assert {'HP:0003128', 'HP:0003236', 'HP:0002910'} <= {d['hpo_id'] for d in rdx_check['derived_findings']}
    assert rdx_check['concluded_diagnoses'] == []
