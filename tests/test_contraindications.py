import zipfile
import pytest

from clinical_calculator_tooluse import (
    CLINICAL_CALCULATOR_FNS,
    DEFAULT_CONTRAINDICATIONS_KB_PATH,
    ExpertEngine,
    attach_contraindications,
    audit_expert_kb,
    build_contraindications_engine,
    build_contraindications_kb,
    check_contraindications,
    compile_medrt_contraindications_kb,
    compose_with_contraindications,
    load_kb,
    parse_ddinter_csvs,
    parse_medrt_xml,
    parse_mesh_trees,
    save_kb,
)
from clinical_calculator_tooluse.expert_clinical import CLINICAL_LABEL_ATTRS, KB_DIR, get_engine

SYNTHETIC_MEDRT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<terminology>
  <referencedNamespace>
    <name>RxNorm</name>
    <version>2026.10.05.26AA</version>
  </referencedNamespace>
  <referencedNamespace>
    <name>MeSH</name>
    <version>2026_2026.07.01</version>
  </referencedNamespace>
  <!-- CI_with: warfarin & exact salt duplicate warfarin sodium -->
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>11289</from_code><from_name>warfarin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0017471</to_code><to_name>Pregnancy</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>11289</from_code><from_name>warfarin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0006829</to_code><to_name>Drug Hypersensitivity</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>3288</from_code><from_name>warfarin sodium</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0017471</to_code><to_name>Pregnancy</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>3288</from_code><from_name>warfarin sodium</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0006829</to_code><to_name>Drug Hypersensitivity</to_name>
  </association>
  <!-- Salt with extra CI must NOT collapse into base -->
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>9999</from_code><from_name>warfarin special</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0017471</to_code><to_name>Pregnancy</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>9999</from_code><from_name>warfarin special</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0006829</to_code><to_name>Drug Hypersensitivity</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>9999</from_code><from_name>warfarin special</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0025974</to_code><to_name>Kidney Failure</to_name>
  </association>
  <!-- Ketorolac CI_with Kidney Diseases (parent in MeSH tree of Kidney Failure, Chronic) -->
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>35827</from_code><from_name>ketorolac</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0012014</to_code><to_name>Kidney Diseases</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>6809</from_code><from_name>metformin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0012016</to_code><to_name>Kidney Failure, Chronic</to_name>
  </association>
  <!-- Self-loop CI_ChemClass (class allergy) + EPC/SC class allergy on piperacillin without self-loop -->
  <association>
    <name>CI_ChemClass</name>
    <from_namespace>RxNorm</from_namespace><from_code>723</from_code><from_name>amoxicillin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0016152</to_code><to_name>Penicillins</to_name>
  </association>
  <association>
    <name>Parent Of</name>
    <from_namespace>MED-RT</from_namespace><from_code>N0000175722</from_code><from_name>Penicillin-class Antibacterial [EPC]</from_name>
    <to_namespace>RxNorm</to_namespace><to_code>723</to_code><to_name>amoxicillin</to_name>
  </association>
  <association>
    <name>has_SC</name>
    <from_namespace>RxNorm</from_namespace><from_code>8339</from_code><from_name>piperacillin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0016152</to_code><to_name>Penicillins</to_name>
  </association>
  <association>
    <name>CI_with</name>
    <from_namespace>RxNorm</from_namespace><from_code>8339</from_code><from_name>piperacillin</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0006829</to_code><to_name>Drug Hypersensitivity</to_name>
  </association>
  <!-- Concomitant CI_ChemClass via has_SC + has_MoA->CI_ChemClass bridge (lisinopril + sacubitril) -->
  <association>
    <name>CI_ChemClass</name>
    <from_namespace>RxNorm</from_namespace><from_code>136411</from_code><from_name>sildenafil</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0014874</to_code><to_name>Nitrates</to_name>
  </association>
  <association>
    <name>has_SC</name>
    <from_namespace>RxNorm</from_namespace><from_code>6054</from_code><from_name>isosorbide mononitrate</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0014874</to_code><to_name>Nitrates</to_name>
  </association>
  <association>
    <name>CI_ChemClass</name>
    <from_namespace>RxNorm</from_namespace><from_code>1656328</from_code><from_name>sacubitril</from_name>
    <to_namespace>MeSH</to_namespace><to_code>M0001207</to_code><to_name>Angiotensin-Converting Enzyme Inhibitors</to_name>
  </association>
  <association>
    <name>has_MoA</name>
    <from_namespace>RxNorm</from_namespace><from_code>29046</from_code><from_name>lisinopril</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000000191</to_code><to_name>Angiotensin-converting Enzyme Inhibitors [MoA]</to_name>
  </association>
  <!-- CI_MoA with Parent Of hierarchy rollup (child MoA -> parent MoA) -->
  <association>
    <name>CI_MoA</name>
    <from_namespace>RxNorm</from_namespace><from_code>190376</from_code><from_name>linezolid</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000000184</to_code><to_name>Monoamine Oxidase Inhibitors [MoA]</to_name>
  </association>
  <association>
    <name>Parent Of</name>
    <from_namespace>MED-RT</from_namespace><from_code>N0000000184</from_code><from_name>Monoamine Oxidase Inhibitors [MoA]</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000999999</to_code><to_name>Selective MAO-B Inhibitors [MoA]</to_name>
  </association>
  <association>
    <name>has_MoA</name>
    <from_namespace>RxNorm</from_namespace><from_code>9639</from_code><from_name>selegiline</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000999999</to_code><to_name>Selective MAO-B Inhibitors [MoA]</to_name>
  </association>
  <!-- CI_PE with EPC-level inheritance (EPC has_PE -> child RxNorm drug) -->
  <association>
    <name>CI_PE</name>
    <from_namespace>RxNorm</from_namespace><from_code>8536</from_code><from_name>polymyxin B</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000008953</to_code><to_name>Decreased Striated Muscle Contraction [PE]</to_name>
  </association>
  <association>
    <name>has_PE</name>
    <from_namespace>MED-RT</from_namespace><from_code>N0000175731</from_code><from_name>Nondepolarizing Neuromuscular Blocker [EPC]</from_name>
    <to_namespace>MED-RT</to_namespace><to_code>N0000008953</to_code><to_name>Decreased Striated Muscle Contraction [PE]</to_name>
  </association>
  <association>
    <name>Parent Of</name>
    <from_namespace>MED-RT</from_namespace><from_code>N0000175731</from_code><from_name>Nondepolarizing Neuromuscular Blocker [EPC]</from_name>
    <to_namespace>RxNorm</to_namespace><to_code>68139</to_code><to_name>rocuronium</to_name>
  </association>
</terminology>
"""

SYNTHETIC_MESH_TREES = """Urologic Diseases;C12.050.351.968
Kidney Diseases;C12.050.351.968.419
Kidney Failure, Chronic;C12.050.351.968.419.780.750
"""

SYNTHETIC_DDINTER_CSV = """DDInterID_A,Drug_A,DDInterID_B,Drug_B,Level
DDInter1,Warfarin,DDInter2,Fluconazole,Major
DDInter3,Amoxicillin,DDInter4,Acetaminophen,Unknown
DDInter5,Acetylsalicylic acid,DDInter1,Warfarin,Major
"""

def test_gzip_kb_roundtrip_and_invalid_extensions(tmp_path):
    sample = dict(
        name = 'mini_gz',
        reactive = dict(
            binds = [],
            rules = [
                dict(
                    id = 'R1',
                    salience = 10,
                    conditions = [dict(key = 'flag_a', op = 'present')],
                    alerts = ['alert_a'],
                    citation = 'test',
                    quote = 'flag_a -> alert_a',
                )
            ],
        ),
    )
    for fname in ('kb.json.gz', 'kb.yml.gz', 'kb.yaml.gz'):
        p = tmp_path / fname
        save_kb(sample, p)
        loaded = load_kb(p)
        assert loaded == sample
        eng = ExpertEngine.from_file(p)
        assert eng.run(reactive_facts = ['flag_a'])['reactive']['alerts'] == ['alert_a']

    bad = tmp_path / 'kb.txt.gz'
    bad.write_bytes(b'nope')
    with pytest.raises(ValueError, match = 'unsupported kb file extension'):
        load_kb(bad)

def test_medrt_mesh_ddinter_parsers_and_compiler(tmp_path):
    xml_path = tmp_path / 'Core_MEDRT_2026.11.02_XML.xml'
    xml_path.write_text(SYNTHETIC_MEDRT_XML, encoding = 'utf-8')
    zip_path = tmp_path / 'Core_MEDRT_XML.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        zf.write(xml_path, arcname = 'Core_MEDRT_2026.11.02_XML.xml')

    mesh_path = tmp_path / 'mtrees2025.bin'
    mesh_path.write_text(SYNTHETIC_MESH_TREES, encoding = 'utf-8')

    ddi_path = tmp_path / 'code_B.csv'
    ddi_path.write_text(SYNTHETIC_DDINTER_CSV, encoding = 'utf-8')

    for src in (xml_path, zip_path, zip_path.read_bytes()):
        data = parse_medrt_xml(src)
        assert data.version == '2026.11.02'
        assert data.salt_to_base.get('warfarin_sodium') == 'warfarin'
        assert 'warfarin_special' not in data.salt_to_base
        assert 'monoamine_oxidase_inhibitors' in data.drug_has_moa['selegiline']
        assert 'penicillins' in data.drug_has_chem_class['amoxicillin']
        assert 'penicillins' in data.drug_allergy_classes['piperacillin']
        assert 'angiotensin_converting_enzyme_inhibitors' in data.drug_has_chem_class['lisinopril']
        assert 'decreased_striated_muscle_contraction' in data.drug_has_pe['rocuronium']

    data = parse_medrt_xml(zip_path)
    mesh_isa = parse_mesh_trees(mesh_path, data.conditions.keys())
    assert 'kidney_diseases' in mesh_isa.get('kidney_failure_chronic', set())
    ddi = parse_ddinter_csvs(ddi_path, levels = ('Major',), salt_to_base = data.salt_to_base)
    assert ('fluconazole', 'warfarin') in ddi.pairs
    # USAN synonym canonicalization: Acetylsalicylic acid -> aspirin
    assert ('aspirin', 'warfarin') in ddi.pairs
    assert ('acetaminophen', 'amoxicillin') not in ddi.pairs

    kb = compile_medrt_contraindications_kb(
        data,
        mesh_isa = mesh_isa,
        ddinter = ddi,
        include_fda_boxed_layer = False,
        include_lab_contraindications = False,
    )
    aud = audit_expert_kb(kb, require_provenance = True)
    assert aud.ok and len(aud.errors) == 0 and len(aud.warnings) == 0
    assert aud.stats['provenance']['citation_pct'] == 100.0
    assert aud.stats['provenance']['quote_pct'] == 100.0

    eng = ExpertEngine.from_dict(kb)
    assert check_contraindications('warfarin_sodium', patient_profile = dict(pregnant = True), engine = eng)['alerts'] == ['contraindication:warfarin:ci_with:pregnancy']
    assert check_contraindications('warfarin_special', conditions = ['kidney_failure'], engine = eng)['alerts'] == ['contraindication:warfarin_special:ci_with:kidney_failure']
    # MeSH IS-A rollup: kidney_failure_chronic -> kidney_diseases catches ketorolac
    assert 'contraindication:ketorolac:ci_with:kidney_diseases' in check_contraindications('ketorolac', conditions = ['kidney_failure_chronic'], engine = eng)['alerts']
    # EPC/SC class allergy catches piperacillin even without CI_ChemClass self-loop
    assert 'contraindication:piperacillin:class_allergy:penicillins' in check_contraindications('piperacillin', allergies = ['penicillin'], engine = eng)['alerts']
    # Self-loop amoxicillin does NOT fire alone
    assert not check_contraindications('amoxicillin', engine = eng)['contraindicated']
    # has_MoA -> CI_ChemClass bridge catches lisinopril + sacubitril
    assert 'contraindication:sacubitril:ci_chemclass:angiotensin_converting_enzyme_inhibitors' in check_contraindications(['lisinopril', 'sacubitril'], engine = eng)['alerts']
    # Concomitant CI_ChemClass, transitive CI_MoA, EPC-inherited CI_PE, and DDInter Major
    assert check_contraindications('sildenafil', home_medications = ['isosorbide_mononitrate'], engine = eng)['alerts'] == ['contraindication:sildenafil:ci_chemclass:nitrates']
    assert check_contraindications('linezolid', home_medications = ['selegiline'], engine = eng)['alerts'] == ['contraindication:linezolid:ci_moa:monoamine_oxidase_inhibitors']
    assert check_contraindications('polymyxin_b', home_medications = ['rocuronium'], engine = eng)['alerts'] == ['contraindication:polymyxin_b:ci_pe:decreased_striated_muscle_contraction']
    assert check_contraindications(['warfarin', 'fluconazole'], engine = eng)['alerts'] == ['major_ddi:fluconazole:ddi:warfarin']
    assert check_contraindications(['aspirin', 'warfarin'], engine = eng)['alerts'] == ['major_ddi:aspirin:ddi:warfarin']
    # Severity toggle: include_major_ddi=False suppresses DDInter major_ddi while preserving hard contraindications
    assert not check_contraindications(['warfarin', 'fluconazole'], include_major_ddi = False, engine = eng)['contraindicated']

def test_bundled_kb_audit_and_scale():
    assert DEFAULT_CONTRAINDICATIONS_KB_PATH.exists()
    kb = build_contraindications_kb()
    assert kb['source']['database'].startswith('MED-RT')
    stats = kb['provenance']['stats']
    assert stats['canonical_drugs'] >= 3000
    assert stats['conditions'] >= 700
    assert stats['mesh_isa_rules'] >= 300
    assert stats['ddinter_major_rules'] >= 38000
    assert stats['fda_boxed_rules'] >= 80
    assert stats['lab_contraindication_rules'] >= 60
    assert stats['total_rules'] >= 55000

    eng = build_contraindications_engine()
    assert get_engine('contraindications').metadata['version'] == kb['version']

    aud = audit_expert_kb(eng, require_provenance = True)
    assert aud.ok and len(aud.errors) == 0 and len(aud.warnings) == 0
    assert aud.stats['provenance']['citation_pct'] == 100.0
    assert aud.stats['provenance']['quote_pct'] == 100.0

def test_high_stakes_clinical_axes_ddi_boxed_and_labs():
    # 1. CI_with + MeSH hierarchy rollup + trimester & pediatric numeric bridges
    r_preg3 = check_contraindications(
        ['warfarin', 'aspirin'],
        patient_profile = dict(pregnant = True, gestational_age_weeks = 32),
        check_pairwise_drugs = False,
    )
    assert 'contraindication:warfarin:ci_with:pregnancy' in r_preg3['alerts']
    assert 'contraindication:aspirin:ci_with:pregnancy_trimester_third' in r_preg3['alerts']

    r_preg1 = check_contraindications('aspirin', patient_profile = dict(pregnant = True, gestational_age_weeks = 10))
    assert 'contraindication:aspirin:ci_with:pregnancy_trimester_third' not in r_preg1['alerts']

    assert 'contraindication:aspirin:ci_with:infant' in check_contraindications('aspirin', patient_profile = dict(age_months = 6))['alerts']
    assert not check_contraindications('aspirin', patient_profile = dict(age_years = 35))['contraindicated']

    # MeSH hierarchy rollup: kidney_failure -> kidney_diseases catches ketorolac; heart_block -> av_block catches verapamil
    assert 'contraindication:ketorolac:ci_with:kidney_diseases' in check_contraindications('ketorolac', conditions = ['kidney_failure'])['alerts']
    assert 'contraindication:verapamil:ci_with:atrioventricular_block' in check_contraindications('verapamil', conditions = ['heart_block'])['alerts']

    # 2. Drug-specific allergy + EPC/SC class-wide allergies
    assert check_contraindications('warfarin', allergies = ['warfarin_sodium'])['alerts'] == ['contraindication:warfarin:allergy:warfarin']
    assert not check_contraindications('warfarin', allergies = ['amoxicillin'])['contraindicated']
    assert 'contraindication:amoxicillin:class_allergy:penicillins' in check_contraindications('amoxicillin', allergies = ['penicillin'])['alerts']
    assert 'contraindication:piperacillin:class_allergy:penicillins' in check_contraindications('piperacillin', allergies = ['penicillin'])['alerts']
    assert 'contraindication:ceftriaxone:class_allergy:cephalosporins' in check_contraindications('ceftriaxone', allergies = ['cephalosporin'])['alerts']
    assert 'contraindication:sulfamethoxazole:class_allergy:sulfonamides' in check_contraindications('sulfamethoxazole', allergies = ['sulfa'])['alerts']
    assert 'contraindication:ibuprofen:class_allergy:nsaids' in check_contraindications('ibuprofen', allergies = ['nsaid'])['alerts']
    assert 'contraindication:naproxen:class_allergy:nsaids' in check_contraindications('naproxen', allergies = ['nsaid'])['alerts']

    # 3. High-priority DDIs across MED-RT (ChemClass/MoA/PE), DDInter 2.0 Major, and FDA Boxed DDIs
    for pair, expected_alert in (
        (('sildenafil', 'nitroglycerin'), 'contraindication:sildenafil:ci_chemclass:nitrates'),
        (('ciprofloxacin', 'tizanidine'), 'contraindication:tizanidine:ci_moa:cytochrome_p450_1a2_inhibitors'),
        (('linezolid', 'phenelzine'), 'contraindication:linezolid:ci_moa:monoamine_oxidase_inhibitors'),
        (('linezolid', 'fluoxetine'), 'major_ddi:fluoxetine:ddi:linezolid'),
        (('lisinopril', 'sacubitril'), 'contraindication:sacubitril:ci_chemclass:angiotensin_converting_enzyme_inhibitors'),
        (('methotrexate', 'sulfamethoxazole'), 'boxed_warning:methotrexate:ddi:sulfamethoxazole'),
        (('warfarin', 'fluconazole'), 'major_ddi:fluconazole:ddi:warfarin'),
        (('warfarin', 'ibuprofen'), 'major_ddi:ibuprofen:ddi:warfarin'),
        (('morphine', 'lorazepam'), 'major_ddi:lorazepam:ddi:morphine'),
        (('amiodarone', 'haloperidol'), 'major_ddi:amiodarone:ddi:haloperidol'),
        (('clopidogrel', 'omeprazole'), 'major_ddi:clopidogrel:ddi:omeprazole'),
        (('spironolactone', 'potassium_chloride'), 'major_ddi:potassium_chloride:ddi:spironolactone'),
        (('polymyxin_b', 'rocuronium'), 'contraindication:polymyxin_b:ci_pe:decreased_striated_muscle_contraction'),
    ):
        res = check_contraindications(pair)
        assert expected_alert in res['alerts'], f'{pair} missing {expected_alert}, got {res["alerts"]}'
        for rec in res['contraindications']:
            assert rec['citation'] and rec['quote'] and rec['rule_id'] and rec['severity']

    # 4. FDA Boxed Warnings absent from MED-RT CI_with
    assert 'boxed_warning:levofloxacin:condition:myasthenia_gravis' in check_contraindications('levofloxacin', conditions = ['myasthenia_gravis'])['alerts']
    assert 'boxed_warning:gentamicin:condition:myasthenia_gravis' in check_contraindications('gentamicin', conditions = ['myasthenia_gravis'])['alerts']
    assert 'boxed_warning:ibuprofen:condition:peptic_ulcer' in check_contraindications('ibuprofen', conditions = ['peptic_ulcer'])['alerts']
    assert 'boxed_warning:lisinopril:condition:hyperkalemia' in check_contraindications('lisinopril', conditions = ['hyperkalemia'])['alerts']

    # 5. Quantitative Lab / Organ-Function Contraindication Gates
    assert 'lab_contraindication:metformin:lab:severe_renal_impairment_egfr_lt_30' in check_contraindications('metformin', measurements = dict(egfr = 22.0))['alerts']
    assert not check_contraindications('metformin', measurements = dict(egfr = 65.0))['contraindicated']
    assert 'contraindication:spironolactone:ci_with:hyperkalemia' in check_contraindications('spironolactone', measurements = dict(potassium = 6.1))['alerts']
    assert not check_contraindications('spironolactone', measurements = dict(potassium = 4.2))['contraindicated']
    assert 'lab_contraindication:apixaban:lab:severe_thrombocytopenia_plt_lt_50k' in check_contraindications('apixaban', measurements = dict(platelets_k = 35.0))['alerts']
    assert not check_contraindications('apixaban', measurements = dict(platelets_k = 220.0))['contraindicated']
    assert 'lab_contraindication:ondansetron:lab:qtc_prolonged_gte_500ms' in check_contraindications('ondansetron', measurements = dict(qtc_ms = 530.0))['alerts']
    assert not check_contraindications('ondansetron', measurements = dict(qtc_ms = 430.0))['contraindicated']
    assert 'contraindication:clozapine:ci_with:neutropenia' in check_contraindications('clozapine', measurements = dict(anc = 0.6))['alerts']
    assert not check_contraindications('clozapine', measurements = dict(anc = 3.2))['contraindicated']
    assert 'lab_contraindication:warfarin:lab:severe_coagulopathy_inr_gte_3_5' in check_contraindications('warfarin', measurements = dict(inr = 4.8))['alerts']
    assert not check_contraindications('warfarin', measurements = dict(inr = 2.4))['contraindicated']

    # 6. Salt equivalence
    r_met_base = check_contraindications('metformin', conditions = ['kidney_failure', 'diabetic_ketoacidosis'])
    r_met_hcl = check_contraindications('metformin_hydrochloride', conditions = ['kidney_failure', 'diabetic_ketoacidosis'])
    assert r_met_base['alerts'] == r_met_hcl['alerts']

def test_adversarial_falsification_no_self_loops_benign_controls_and_longitudinal_tms():
    # Solo drugs that belong to a class/MoA/PE they also have a CI edge to must NEVER self-trigger
    for solo in (
        'amoxicillin', 'ampicillin', 'cefuroxime', 'clarithromycin',
        'rasagiline', 'vericiguat', 'aliskiren', 'haloperidol',
        'oxytocin', 'dihydrocodeine', 'warfarin', 'linezolid', 'sildenafil', 'amlodipine',
    ):
        res = check_contraindications(solo)
        assert not res['contraindicated'], f'unexpected self-loop on {solo}: {res["alerts"]}'

    # Same drug + its exact salt duplicate in pairwise list must not self-trigger
    assert not check_contraindications(['warfarin', 'warfarin_sodium'])['contraindicated']

    # Standard-of-care / benign drug pairs must produce ZERO false positives (including lisinopril+amlodipine & aspirin+heparin!)
    for a, b in (
        ('amoxicillin', 'acetaminophen'),
        ('metformin', 'lisinopril'),
        ('atorvastatin', 'aspirin'),
        ('ceftriaxone', 'acetaminophen'),
        ('vancomycin', 'acetaminophen'),
        ('metoprolol', 'atorvastatin'),
        ('lisinopril', 'amlodipine'),
        ('omeprazole', 'metformin'),
        ('albuterol', 'fluticasone'),
        ('amoxicillin', 'ibuprofen'),
        ('aspirin', 'heparin'),
        ('metoprolol', 'lisinopril'),
        ('losartan', 'furosemide'),
        ('ceftriaxone', 'azithromycin'),
    ):
        res = check_contraindications((a, b))
        assert not res['contraindicated'], f'false positive on benign SOC pair ({a}, {b}): {res["alerts"]}'

    # Unrelated background home-med DDI must NOT fire when evaluating an unrelated candidate drug
    r_bg = check_contraindications('acetaminophen', home_medications = ['warfarin', 'fluconazole'])
    assert not r_bg['contraindicated']

    # Longitudinal ExpertSession: TMS activates on pregnancy & lab threshold, retracts cleanly on recovery/stop
    eng = build_contraindications_engine()
    sess = eng.start_session(
        session_id = 'ci_tms_test',
        patient_profile = dict(age_years = 30, sex = 'female', pregnant = False),
    )
    s1 = sess.update(interventions = [dict(name = 'warfarin', action = 'start')], measurements = dict(inr = 2.2))
    assert s1['reactive']['alerts'] == []

    s2 = sess.update(patient_profile = dict(pregnant = True), measurements = dict(inr = 4.6))
    assert {
        'contraindication:warfarin:ci_with:pregnancy',
        'lab_contraindication:warfarin:lab:severe_coagulopathy_inr_gte_3_5',
    } <= set(s2['reactive']['alerts'])

    s3 = sess.update(measurements = dict(inr = 2.3))
    assert 'lab_contraindication:warfarin:lab:severe_coagulopathy_inr_gte_3_5' not in s3['reactive']['alerts']
    assert 'contraindication:warfarin:ci_with:pregnancy' in s3['reactive']['alerts']

    s4 = sess.update(interventions = [dict(name = 'warfarin', action = 'stop')])
    assert s4['reactive']['alerts'] == []

def test_compose_with_existing_clinical_kbs():
    # 1. Antimicrobial backward chaining -> MED-RT pregnancy contraindication on metronidazole
    abx_ci = attach_contraindications(
        KB_DIR / 'antimicrobial_sepsis.yml',
        drug_filter = ['metronidazole', 'vancomycin', 'piperacillin', 'aztreonam', 'meropenem', 'ceftriaxone', 'levofloxacin', 'daptomycin'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    assert audit_expert_kb(abx_ci, calculators = CLINICAL_CALCULATOR_FNS).ok

    abx_facts = {
        'patient.age': 29,
        'patient.immunosuppressed': False,
        'patient.icu_stay': False,
        'patient.indwelling_catheter': False,
        'patient.penicillin_allergy': False,
        'patient.vancomycin_allergy': False,
        'patient.metronidazole_contraindicated': False,
        'culture.site': 'blood',
        'culture.source': 'intra_abdominal',
        'organism.gram': 'neg',
        'organism.morphology': 'rod',
        'organism.aerobicity': 'anaerobic',
        'organism.growth_conformation': 'none',
    }
    out_ok = abx_ci.run(
        backward_facts = abx_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(age_years = 29, sex = 'female', pregnant = False),
    )
    assert out_ok['backward']['goal_findings']['therapy.regimen'][0]['value'] == 'metronidazole'
    assert not any(a.startswith('contraindication:') for a in out_ok['reactive']['alerts'])

    out_preg = abx_ci.run(
        backward_facts = abx_facts,
        backward_goals = ('organism.identity', 'therapy.regimen'),
        patient_profile = dict(age_years = 29, sex = 'female', pregnant = True),
    )
    assert out_preg['safety_backtrack']['selected_regimen'] == 'meropenem'
    assert 'contraindication:metronidazole:ci_with:pregnancy' in out_preg['safety_backtrack']['vetoed_candidates'][0]['veto_alerts']
    assert 'contraindication:metronidazole:ci_with:pregnancy' not in out_preg['reactive']['alerts']

    # 2. ICU multiorgan KB: backward therapy.regimen:linezolid_iv catches BOTH MED-RT MAOI AND DDInter Major SSRI!
    icu_ci = attach_contraindications(
        KB_DIR / 'icu_multiorgan.yml',
        drug_filter = ['linezolid', 'metformin', 'warfarin', 'enoxaparin'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    assert audit_expert_kb(icu_ci, calculators = CLINICAL_CALCULATOR_FNS).ok

    mrsa_facts = {
        'patient.severe_betalactam_allergy': False,
        'patient.icu_stay': True,
        'patient.prior_carbapenem': False,
        'patient.indwelling_cvc': True,
        'culture.source': 'line_bacteremia',
        'organism.gram': 'pos',
        'organism.morphology': 'coccus',
        'organism.clusters': True,
        'labs.egfr': 24.0,
        'labs.ck_elevated': True,
        'culture.meca_pos': True,
    }
    out_mrsa_maoi = icu_ci.run(
        backward_facts = mrsa_facts,
        backward_goals = ('therapy.regimen',),
        patient_profile = dict(home_medications = ['phenelzine']),
    )
    assert out_mrsa_maoi['backward']['goal_findings']['therapy.regimen'][0]['value'] == 'linezolid_iv'
    assert 'contraindication:linezolid:ci_moa:monoamine_oxidase_inhibitors' in out_mrsa_maoi['reactive']['alerts']

    out_mrsa_ssri = icu_ci.run(
        backward_facts = mrsa_facts,
        backward_goals = ('therapy.regimen',),
        patient_profile = dict(home_medications = ['fluoxetine']),
    )
    assert 'major_ddi:fluoxetine:ddi:linezolid' in out_mrsa_ssri['reactive']['alerts']

    # 3. Acid-Base & Renal KB: concluded DKA + prerenal AKI automatically flags active metformin
    abr_ci = attach_contraindications(
        KB_DIR / 'acid_base_renal.yml',
        drug_filter = ['metformin'],
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    assert audit_expert_kb(abr_ci, calculators = CLINICAL_CALCULATOR_FNS).ok

    out_dka = abr_ci.run(
        calculators = dict(
            anion_gap = dict(sodium = 130, chloride = 92, bicarbonate = 10),
            sodium_correction = dict(sodium = 130, glucose = 460),
            fena = dict(serum_sodium = 130, serum_creatinine = 2.6, urine_sodium = 10, urine_creatinine = 180),
        ),
        present = ['serum_ketones_positive', 'polyuria_polydipsia', 'kussmaul_respirations', 'oliguria', 'orthostatic_hypotension'],
        absent = ['muddy_brown_casts', 'hydronephrosis_or_retention'],
        measurements = dict(bicarbonate = 10.0, glucose = 460.0, serum_creatinine = 2.6, lactate = 1.4),
        interventions = [dict(name = 'metformin', action = 'start')],
    )
    assert {'diabetic_ketoacidosis', 'prerenal_aki'} <= {c['hypothesis_id'] for c in out_dka['hypotheses']['concluded_hypotheses']}
    assert {
        'contraindication:metformin:ci_with:diabetic_ketoacidosis',
        'contraindication:metformin:ci_with:kidney_failure',
    } <= set(out_dka['reactive']['alerts'])

    # 4. Full unfiltered composition audits cleanly across remaining bundled KBs
    for fname in ('cardiopulm_vte.yml', 'hepato_onco_rheum.yml'):
        merged = compose_with_contraindications(KB_DIR / fname)
        assert audit_expert_kb(merged, calculators = CLINICAL_CALCULATOR_FNS).ok
