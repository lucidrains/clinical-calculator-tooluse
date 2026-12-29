# native nim kb loader, contraindication screener, and benchmark cli

import std/[algorithm, json, monotimes, os, osproc, sequtils, strformat, strutils, times]
import zippy
import expert_engine

const
  default_kbs_dir = "clinical_calculator_tooluse/kbs"
  default_ci_kb = "clinical_calculator_tooluse/kbs/contraindications_medrt.json.gz"
  default_ades_kb = "clinical_calculator_tooluse/kbs/ades_onsides.json.gz"
  default_pgx_kb = "clinical_calculator_tooluse/kbs/pharmacogenomics_cpic.json.gz"
  default_organ_kb = "clinical_calculator_tooluse/kbs/organ_dosing_fda.json.gz"
  default_pk_kb = "clinical_calculator_tooluse/kbs/pk_ddi_fda.json.gz"
  default_amr_kb = "clinical_calculator_tooluse/kbs/amr_eucast_ncbi.json.gz"
  default_rare_dx_kb = "clinical_calculator_tooluse/kbs/rare_dx_orphanet_hpo.json.gz"
  default_neuro_kb = "clinical_calculator_tooluse/kbs/neuro_semio2brain.json.gz"
  default_public_kbs = [
    default_ci_kb, default_ades_kb, default_pgx_kb, default_organ_kb,
    default_pk_kb, default_amr_kb, default_rare_dx_kb, default_neuro_kb,
  ]
  default_cache_dir = "/tmp/clinical-kb-cache"
  medrt_zip_url = "https://evs.nci.nih.gov/ftp1/MED-RT/Core_MEDRT_XML.zip"
  mesh_trees_url = "https://nlmpubs.nlm.nih.gov/projects/mesh/2025/meshtrees/mtrees2025.bin"
  ddinter_url_prefix = "https://ddinter2.scbdd.com/static/media/download/ddinter_downloads_code_"
  ddinter_atc_codes = ["A", "B", "C", "D", "G", "H", "J", "L", "M", "N", "P", "R", "S", "V"]
  openfda_ndc_url = "https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip"
  onsides_zip_url = "https://github.com/tatonetti-lab/onsides/releases/download/v3.1.1/onsides-v3.1.1.zip"
  cpic_sql_url = "https://files.cpicpgx.org/data/database/cpic_db_dump-v1.62.0.sql.gz"
  fda_dilirank_url = "https://www.fda.gov/media/113052/download?attachment"
  fda_cyp_url = "https://www.fda.gov/drugs/drug-interactions-labeling/healthcare-professionals-fdas-examples-drugs-interact-cyp-enzymes-and-transporter-systems"
  ncbi_amr_url = "https://ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/AMRFinderPlus/database/latest/ReferenceGeneHierarchy.txt"
  orphadata_p4_url = "https://www.orphadata.com/data/xml/en_product4.xml"
  hpo_json_url = "https://purl.obolibrary.org/obo/hp.json"
  loinc2hpo_url = "https://raw.githubusercontent.com/TheJacksonLaboratory/loinc2hpoAnnotation/master/loinc2hpo-annotations.tsv"
  semio2brain_xlsx_url = "https://raw.githubusercontent.com/thenineteen/Semio2Brain-Database/main/Semio2Brain%20Database.xlsx"
  semio2brain_dict_url = "https://raw.githubusercontent.com/fepegar/Semiology-Visualisation-Tool/stable/resources/semiology_dictionary.yaml"

# timing & io helpers

func elapsed_ms(t0: MonoTime): float64 {.inline.} =
  float64((getMonoTime() - t0).inNanoseconds) / 1_000_000.0

func norm_slug(raw: string): string =
  var prev_sep = false

  for ch in raw.strip().toLowerAscii():
    if ch in {'a'..'z', '0'..'9'}:
      result.add(ch)
      prev_sep = false
    elif not prev_sep and result.len > 0:
      result.add('_')
      prev_sep = true

  result.removeSuffix('_')

proc read_kb_json(path: string): tuple[node: JsonNode, read_ms: float64] =
  let t0 = getMonoTime()
  let lower = path.toLowerAscii()

  let text =
    if lower.endsWith(".json.gz"):
      uncompress(readFile(path), dfGzip)
    elif lower.endsWith(".json"):
      readFile(path)
    elif lower.endsWith(".yml") or lower.endsWith(".yaml"):
      let cmd = "import json, sys, yaml; json.dump(yaml.safe_load(open(sys.argv[1], encoding='utf-8')), sys.stdout)"
      let (output, exit_code) = execCmdEx(
        "python3 -c " & quoteShell(cmd) & " " & quoteShell(path)
      )
      if exit_code != 0:
        raise newException(IOError, &"yaml conversion failed for {path}: {output.strip()}")
      output
    else:
      raise newException(IOError, &"unsupported kb extension: {path}")

  (parseJson(text), elapsed_ms(t0))

func split_csv(raw: string): seq[string] =
  for part in raw.split(','):
    let cleaned = part.strip()
    if cleaned.len > 0:
      result.add(cleaned)

func parse_meas_csv(raw: string): JsonNode =
  result = newJObject()

  for item in split_csv(raw):
    let sep = item.find(':')
    let eq = item.find('=')
    let idx = if sep >= 0: sep else: eq

    if idx <= 0:
      raise newException(ValueError, &"invalid measurement '{item}', expected key:value")

    let key = item[0 ..< idx].strip()
    let val = parseFloat(item[idx + 1 .. ^1].strip())
    result[key] = %val

# kb compilation summary

type
  LoadSummary = object
    name, kind: string
    b_rules, h_hyps, h_rules, r_rules, r_binds: int
    read_ms, compile_ms: float64

proc compile_bundle_node(node: JsonNode, summary: var LoadSummary) =
  if node.hasKey("backward") and node["backward"].kind == JObject:
    let stats = backward_stats(compile_backward_kb($node["backward"]))
    summary.b_rules += stats["num_rules"].getInt()

  if node.hasKey("hypotheses") and node["hypotheses"].kind == JObject:
    let stats = hypothesis_stats(compile_hypothesis_kb($node["hypotheses"]))
    summary.h_hyps += stats["num_hypotheses"].getInt()
    summary.h_rules += stats["num_rules"].getInt()

  if node.hasKey("reactive") and node["reactive"].kind == JObject:
    let stats = reactive_stats(compile_reactive_session($node["reactive"]))
    summary.r_rules += stats["num_rules"].getInt()
    summary.r_binds += stats["num_binds"].getInt()

proc load_and_compile_kb(path: string): LoadSummary =
  let (node, read_ms) = read_kb_json(path)
  result.name = extractFilename(path)
  result.read_ms = read_ms

  let t0 = getMonoTime()

  let is_bundle =
    node.kind == JObject and (
      (node.hasKey("backward") and node["backward"].kind == JObject) or
      (node.hasKey("hypotheses") and node["hypotheses"].kind == JObject) or
      (node.hasKey("reactive") and node["reactive"].kind == JObject)
    )

  if node.kind == JObject and node.hasKey("findings") and node.hasKey("hypotheses"):
    result.kind = "hypotheses"
    let stats = hypothesis_stats(compile_hypothesis_kb($node))
    result.h_hyps = stats["num_hypotheses"].getInt()
    result.h_rules = stats["num_rules"].getInt()
  elif node.kind == JObject and node.hasKey("contexts") and node.hasKey("parameters"):
    result.kind = "backward"
    let stats = backward_stats(compile_backward_kb($node))
    result.b_rules = stats["num_rules"].getInt()
  elif is_bundle:
    result.kind = "bundle"
    compile_bundle_node(node, result)
  elif node.kind == JObject and node.hasKey("rules") and not node.hasKey("contexts"):
    result.kind = "reactive"
    let stats = reactive_stats(compile_reactive_session($node))
    result.r_rules = stats["num_rules"].getInt()
    result.r_binds = stats["num_binds"].getInt()
  elif result.name == "sim_scenarios.yml" and node.kind == JObject:
    result.kind = &"sim({node.len})"
    for _, entry in node.pairs:
      if entry.kind == JObject and entry.hasKey("kb"):
        compile_bundle_node(entry["kb"], result)
  else:
    result.kind = &"mappings({node.len})"

  result.compile_ms = elapsed_ms(t0)

# download public databases into /tmp cache, compile kb, and load in nim

proc download_cached(url, dest_path: string, force: bool): bool =
  if not force and fileExists(dest_path) and getFileSize(dest_path) > 0:
    return false

  createDir(parentDir(dest_path))
  let tmp_path = dest_path & ".tmp"
  let cmd = &"curl -fsSL --retry 2 --max-time 90 -o {quoteShell(tmp_path)} {quoteShell(url)}"
  let (output, exit_code) = execCmdEx(cmd)

  if exit_code != 0:
    if fileExists(tmp_path):
      removeFile(tmp_path)
    raise newException(IOError, &"download failed ({url}): {output.strip()}")

  moveFile(tmp_path, dest_path)
  true

proc fetch_and_compile_ci_kb(cache_dir, out_path: string, force: bool) =
  let t_all = getMonoTime()
  let medrt_path = cache_dir / "Core_MEDRT_XML.zip"
  let mesh_path = cache_dir / "mtrees2025.bin"
  let ddinter_dir = cache_dir / "ddinter"
  let ndc_path = cache_dir / "drug-ndc-0001-of-0001.json.zip"
  let onsides_path = cache_dir / "onsides-v3.1.1.zip"
  let cpic_path = cache_dir / "cpic_db_dump-v1.62.0.sql.gz"
  let dilirank_path = cache_dir / "fda_dilirank.bin"
  let fda_cyp_path = cache_dir / "fda_cyp_clinical.html"
  let ncbi_amr_path = cache_dir / "ReferenceGeneHierarchy.txt"
  let orpha_path = cache_dir / "en_product4.xml"
  let hpo_path = cache_dir / "hp.json"
  let loinc2hpo_path = cache_dir / "loinc2hpo-annotations.tsv"
  let semio_xlsx_path = cache_dir / "Semio2Brain_Database.xlsx"
  let semio_dict_path = cache_dir / "semiology_dictionary.yaml"
  createDir(ddinter_dir)

  echo &"Fetching public clinical databases into {cache_dir} ..."

  for (url, dest) in [
    (medrt_zip_url, medrt_path),
    (mesh_trees_url, mesh_path),
    (openfda_ndc_url, ndc_path),
    (onsides_zip_url, onsides_path),
    (cpic_sql_url, cpic_path),
    (fda_dilirank_url, dilirank_path),
    (fda_cyp_url, fda_cyp_path),
    (ncbi_amr_url, ncbi_amr_path),
    (orphadata_p4_url, orpha_path),
    (hpo_json_url, hpo_path),
    (loinc2hpo_url, loinc2hpo_path),
    (semio2brain_xlsx_url, semio_xlsx_path),
    (semio2brain_dict_url, semio_dict_path),
  ]:
    if download_cached(url, dest, force):
      echo &"  downloaded {extractFilename(dest)} ({getFileSize(dest) div 1024} KB)"
    else:
      echo &"  cached     {extractFilename(dest)} ({getFileSize(dest) div 1024} KB)"

  var ddinter_new = 0
  for code in ddinter_atc_codes:
    let csv_path = ddinter_dir / &"ddinter_downloads_code_{code}.csv"
    if download_cached(&"{ddinter_url_prefix}{code}.csv", csv_path, force):
      inc ddinter_new

  echo &"  ddinter    {ddinter_atc_codes.len} ATC CSVs ({ddinter_new} downloaded, {ddinter_atc_codes.len - ddinter_new} cached)"

  let out_dir = parentDir(out_path)
  let ades_out = if out_path == default_ci_kb: default_ades_kb else: out_dir / "ades_onsides.json.gz"
  let pgx_out = if out_path == default_ci_kb: default_pgx_kb else: out_dir / "pharmacogenomics_cpic.json.gz"
  let organ_out = if out_path == default_ci_kb: default_organ_kb else: out_dir / "organ_dosing_fda.json.gz"
  let pk_out = if out_path == default_ci_kb: default_pk_kb else: out_dir / "pk_ddi_fda.json.gz"
  let amr_out = if out_path == default_ci_kb: default_amr_kb else: out_dir / "amr_eucast_ncbi.json.gz"
  let rare_out = if out_path == default_ci_kb: default_rare_dx_kb else: out_dir / "rare_dx_orphanet_hpo.json.gz"
  let neuro_out = if out_path == default_ci_kb: default_neuro_kb else: out_dir / "neuro_semio2brain.json.gz"

  let t_build = getMonoTime()
  let py_code =
    "import sys; " &
    "from clinical_calculator_tooluse import build_and_save_medrt_kb, build_and_save_onsides_kb, build_and_save_cpic_kb, build_and_save_organ_dosing_kb, build_and_save_pk_ddi_kb, build_and_save_amr_kb, build_and_save_rare_dx_kb, build_and_save_neuro_kb; " &
    "ci = build_and_save_medrt_kb(sys.argv[1], source_path=sys.argv[2], mesh_trees_path=sys.argv[3], ddinter_dir=sys.argv[4], ndc_path=sys.argv[5]); " &
    "ade = build_and_save_onsides_kb(sys.argv[6], onsides_path=sys.argv[7], ndc_path=sys.argv[5]); " &
    "pgx = build_and_save_cpic_kb(sys.argv[8], cpic_path=sys.argv[9], ndc_path=sys.argv[5]); " &
    "org = build_and_save_organ_dosing_kb(sys.argv[10], dilirank_path=sys.argv[11], ndc_path=sys.argv[5]); " &
    "pk = build_and_save_pk_ddi_kb(sys.argv[12], fda_html_path=sys.argv[13], ndc_path=sys.argv[5]); " &
    "amr = build_and_save_amr_kb(sys.argv[14], ncbi_hierarchy_path=sys.argv[15], ndc_path=sys.argv[5]); " &
    "rdx = build_and_save_rare_dx_kb(sys.argv[16], orphadata_path=sys.argv[17], hpo_json_path=sys.argv[18], loinc2hpo_path=sys.argv[19]); " &
    "neu = build_and_save_neuro_kb(sys.argv[20], xlsx_path=sys.argv[21], dict_yaml_path=sys.argv[22]); " &
    "print(len(ci['reactive']['rules']), len(ade['reactive']['rules']), len(pgx['reactive']['rules']), len(org['reactive']['rules']), len(pk['reactive']['rules']), len(amr['reactive']['rules']), len(rdx['hypotheses']['hypotheses']), len(neu['hypotheses']['findings']))"

  let py_args = @[
    out_path, medrt_path, mesh_path, ddinter_dir, ndc_path,
    ades_out, onsides_path, pgx_out, cpic_path, organ_out, dilirank_path,
    pk_out, fda_cyp_path, amr_out, ncbi_amr_path, rare_out, orpha_path, hpo_path, loinc2hpo_path,
    neuro_out, semio_xlsx_path, semio_dict_path,
  ]
  let build_cmd = "PYTHONPATH=. python3 -c " & quoteShell(py_code) & " " & py_args.map(quoteShell).join(" ")

  let (build_out, exit_code) = execCmdEx(build_cmd)
  if exit_code != 0:
    raise newException(IOError, &"KB compilation failed: {build_out.strip()}")

  let build_ms = elapsed_ms(t_build)
  let counts = build_out.strip().splitWhitespace()
  for idx, entry in [
    (out_path, "rules"), (ades_out, "rules"), (pgx_out, "rules"),
    (organ_out, "rules"), (pk_out, "rules"), (amr_out, "rules"), (rare_out, "disorders"), (neuro_out, "semiologies"),
  ]:
    let (path, unit) = entry
    let suffix = if idx == counts.high: &"  [total compile {build_ms:.0f} ms]" else: ""
    echo &"  compiled   {path} ({getFileSize(path) div 1024} KB, {counts[idx]} {unit}){suffix}"

  # immediately load & verify all freshly compiled public kbs natively in nim
  for kb_file in [out_path, ades_out, pgx_out, organ_out, pk_out, amr_out]:
    let (bundle, read_ms) = read_kb_json(kb_file)
    let t_comp = getMonoTime()
    let sess = compile_reactive_session($bundle["reactive"])
    let comp_ms = elapsed_ms(t_comp)
    let stats = reactive_stats(sess)
    echo &"  nim load   {extractFilename(kb_file):<32} {stats[\"num_rules\"].getInt():>6} rules, {stats[\"num_fact_keys\"].getInt():>5} alpha keys (read={read_ms:.1f}ms, compile={comp_ms:.1f}ms)"

  for kb_file in [rare_out, neuro_out]:
    let (bundle, read_ms) = read_kb_json(kb_file)
    let t_comp = getMonoTime()
    let hkb = compile_hypothesis_kb($bundle["hypotheses"])
    let comp_ms = elapsed_ms(t_comp)
    let stats = hypothesis_stats(hkb)
    echo &"  nim load   {extractFilename(kb_file):<32} {stats[\"num_hypotheses\"].getInt():>6} hyps,  {stats[\"num_findings\"].getInt():>5} findings   (read={read_ms:.1f}ms, compile={comp_ms:.1f}ms)"

  echo &"  done       total={elapsed_ms(t_all):.0f}ms"

proc ensure_ci_kb(kb_path, cache_dir: string) =
  if not fileExists(kb_path):
    fetch_and_compile_ci_kb(cache_dir, kb_path, force = false)

proc ensure_public_kbs(cache_dir: string) =
  if not default_public_kbs.allIt(fileExists(it)):
    fetch_and_compile_ci_kb(cache_dir, default_ci_kb, force = false)

# subcommands

proc cmd_load(target, cache_dir: string) =
  var paths: seq[string] = @[]

  if target.len == 0 or target == "all":
    ensure_public_kbs(cache_dir)
    for kind, path in walkDir(default_kbs_dir):
      if kind == pcFile and (path.endsWith(".yml") or path.endsWith(".json") or path.endsWith(".json.gz")):
        paths.add(path)
    paths.sort()
  else:
    if target in default_public_kbs:
      ensure_public_kbs(cache_dir)
    paths.add(target)

  echo &"{\"KB FILE\":<34} {\"KIND\":<12} {\"B-RULE\":>6} {\"HYP\":>5} {\"H-RULE\":>6} {\"R-RULE\":>7} {\"READms\":>8} {\"COMPms\":>8}"
  echo repeat('-', 94)

  var
    tot_b = 0
    tot_h = 0
    tot_hr = 0
    tot_r = 0
    tot_read = 0.0
    tot_comp = 0.0

  for path in paths:
    let s = load_and_compile_kb(path)
    tot_b += s.b_rules
    tot_h += s.h_hyps
    tot_hr += s.h_rules
    tot_r += s.r_rules
    tot_read += s.read_ms
    tot_comp += s.compile_ms

    echo &"{s.name:<34} {s.kind:<12} {s.b_rules:>6} {s.h_hyps:>5} {s.h_rules:>6} {s.r_rules:>7} {s.read_ms:>8.1f} {s.compile_ms:>8.1f}"

  echo repeat('-', 94)
  let total_label = $paths.len & " files"
  echo &"{\"TOTAL\":<34} {total_label:<12} {tot_b:>6} {tot_h:>5} {tot_hr:>6} {tot_r:>7} {tot_read:>8.1f} {tot_comp:>8.1f}"

proc build_ci_batches(drugs, conditions, allergies: seq[string]): seq[JsonNode] =
  var base_facts: seq[string] = @[]

  for c in conditions:
    let slug = norm_slug(c)
    if slug.len > 0:
      base_facts.add("condition:" & slug)

  for a in allergies:
    let slug = norm_slug(a)
    if slug.len > 0:
      base_facts.add("allergy:" & slug)

  var drug_slugs: seq[string] = @[]
  for d in drugs:
    let slug = norm_slug(d)
    if slug.len > 0 and slug notin drug_slugs:
      drug_slugs.add(slug)

  if drug_slugs.len <= 1:
    let arr = newJArray()
    for f in base_facts:
      arr.add(%f)
    for slug in drug_slugs:
      arr.add(%("drug:" & slug))
    return @[arr]

  for focus in drug_slugs:
    let arr = newJArray()
    for f in base_facts:
      arr.add(%f)
    arr.add(%("drug:" & focus))
    for peer in drug_slugs:
      if peer != focus:
        arr.add(%("co_med:" & peer))
    result.add(arr)

proc run_ci_query(
  sess: ReactiveSession, drugs, conditions, allergies: seq[string], meas_node: JsonNode
): tuple[alerts: seq[string], eval_rules: int, query_ms: float64] =
  let batches = build_ci_batches(drugs, conditions, allergies)
  let meas_keys = newJArray()
  for k, _ in meas_node.pairs:
    meas_keys.add(%k)

  var seen: seq[string] = @[]
  let t_q = getMonoTime()

  for facts in batches:
    let res = reactive_update_impl(sess, $facts, "[]", $meas_node, "[]")
    result.eval_rules += res["alpha_stats"]["last_evaluated_rules"].getInt()
    for a in res["alerts"].items:
      let s = a.getStr()
      if s notin seen:
        seen.add(s)
    discard reactive_update_impl(sess, "[]", $facts, "{}", $meas_keys)

  result.query_ms = elapsed_ms(t_q)
  result.alerts = seen

proc cmd_check(kb_path, cache_dir: string, drugs, conditions, allergies: seq[string], meas_node: JsonNode) =
  ensure_ci_kb(kb_path, cache_dir)
  let (bundle, read_ms) = read_kb_json(kb_path)
  let t_comp = getMonoTime()
  let sess = compile_reactive_session($bundle["reactive"])
  let comp_ms = elapsed_ms(t_comp)

  discard reactive_update_impl(sess, "[]", "[]", "{}", "[]")
  let (alerts, eval_r, q_ms) = run_ci_query(sess, drugs, conditions, allergies, meas_node)

  let stats = reactive_stats(sess)
  echo &"Nim pure-native KB check ({extractFilename(kb_path)}, {stats[\"num_rules\"].getInt()} rules)"
  echo &"  load={read_ms:.1f}ms  compile={comp_ms:.1f}ms  query={q_ms:.3f}ms  eval_rules={eval_r}/{stats[\"num_rules\"].getInt()}"
  echo &"  drugs={drugs}  conditions={conditions}  allergies={allergies}  measurements={meas_node}"

  if alerts.len == 0:
    echo "  status: CLEAR (0 contraindications)"
    return

  echo &"  status: CONTRAINDICATED ({alerts.len} alert(s))"
  for a in alerts:
    echo "    - " & a

proc cmd_consult(kb_path, case_json_str: string) =
  let (node, read_ms) = read_kb_json(kb_path)
  let case_node = parseJson(if case_json_str.len > 0: case_json_str else: "{}")
  let output = newJObject()
  let t0 = getMonoTime()

  if node.hasKey("backward") or (node.hasKey("contexts") and node.hasKey("parameters")):
    let bkb_node = if node.hasKey("backward"): node["backward"] else: node
    let bkb = compile_backward_kb($bkb_node)
    let facts = if case_node.hasKey("facts"): $case_node["facts"] else: "{}"
    let goals = if case_node.hasKey("goals"): $case_node["goals"] else: "[]"
    output["backward"] = backward_consult_impl(bkb, facts, goals, false)

  if node.hasKey("hypotheses") and node["hypotheses"].kind == JObject:
    let hkb = compile_hypothesis_kb($node["hypotheses"])
    output["hypotheses"] = infer_hypothesis_impl(hkb, $case_node, "", 5, 5)
  elif node.hasKey("findings") and node.hasKey("hypotheses"):
    let hkb = compile_hypothesis_kb($node)
    output["hypotheses"] = infer_hypothesis_impl(hkb, $case_node, "", 5, 5)

  if node.hasKey("reactive") and node["reactive"].kind == JObject:
    let sess = compile_reactive_session($node["reactive"])
    let af = if case_node.hasKey("reactive_facts"): $case_node["reactive_facts"] else: "[]"
    let ms = if case_node.hasKey("measurements"): $case_node["measurements"] else: "{}"
    output["reactive"] = reactive_update_impl(sess, af, "[]", ms, "[]")

  output["timing_ms"] = %*{"read": read_ms, "compile_and_infer": elapsed_ms(t0)}
  echo pretty(output)

proc cmd_bench(kb_path, cache_dir: string) =
  ensure_ci_kb(kb_path, cache_dir)
  let (bundle, read_ms) = read_kb_json(kb_path)
  let t_comp = getMonoTime()
  let sess = compile_reactive_session($bundle["reactive"])
  let comp_ms = elapsed_ms(t_comp)

  let queries = @[
    ("enoxaparin + eGFR 22", @["enoxaparin"], newSeq[string](), %*{"egfr": 22.0}),
    ("heparin + thrombocytopenia", @["heparin"], @["thrombocytopenia"], newJObject()),
    ("argatroban + eGFR 22 + thrombocytopenia", @["argatroban"], @["thrombocytopenia"], %*{"egfr": 22.0}),
    ("ketorolac + warfarin + eGFR 24", @["ketorolac", "warfarin"], newSeq[string](), %*{"egfr": 24.0}),
    ("entresto + lisinopril (NDC combo)", @["entresto", "lisinopril"], newSeq[string](), newJObject()),
    ("eliquis + platelets 35k (NDC brand)", @["eliquis"], newSeq[string](), %*{"platelets_k": 35.0}),
    ("bactrim + methotrexate (NDC combo)", @["bactrim", "methotrexate"], newSeq[string](), newJObject()),
    ("spironolactone + K 5.8", @["spironolactone"], newSeq[string](), %*{"potassium": 5.8}),
  ]

  let t_warm = getMonoTime()
  discard reactive_update_impl(sess, "[]", "[]", "{}", "[]")
  let warm_ms = elapsed_ms(t_warm)

  let stats = reactive_stats(sess)
  echo &"Pure-Nim Rete/TMS Benchmark — {extractFilename(kb_path)}"
  echo &"  rules={stats[\"num_rules\"].getInt()}  fact_alpha_keys={stats[\"num_fact_keys\"].getInt()}  meas_alpha_keys={stats[\"num_meas_keys\"].getInt()}"
  echo &"  gzip+json load: {read_ms:.1f} ms  |  rete compile: {comp_ms:.1f} ms  |  init pass: {warm_ms:.1f} ms"
  echo repeat('-', 86)

  var total_q_ms = 0.0
  for (label, drugs, conds, meas) in queries:
    let (alerts, eval_r, q_ms) = run_ci_query(sess, drugs, conds, @[], meas)
    total_q_ms += q_ms

    let first_alert = if alerts.len > 0: alerts[0] else: "CLEAR"
    echo &"{label:<40} {q_ms:>7.3f}ms  eval={eval_r:<4} n={alerts.len}  {first_alert}"

  echo repeat('-', 86)
  echo &"mean incremental query latency across {queries.len} cases: {total_q_ms / float64(queries.len):.3f} ms"

# entrypoint

proc usage() =
  echo """Usage:
  kb_cli fetch [--cache-dir=/tmp/clinical-kb-cache] [--out=<kb_path>] [--force]
  kb_cli load [all | <kb_path>] [--cache-dir=/tmp/clinical-kb-cache]
  kb_cli check --drugs=a,b [--conditions=c,d] [--allergies=e] [--meas=egfr:22] [--kb=<path>] [--cache-dir=<dir>]
  kb_cli consult <kb_path> [--case=<json>]
  kb_cli bench [--kb=<path>] [--cache-dir=<dir>]"""

when isMainModule:
  var
    pos_args: seq[string] = @[]
    kb_path = default_ci_kb
    out_path = default_ci_kb
    cache_dir = getEnv("KB_CACHE_DIR", default_cache_dir)
    force_fetch = false
    drugs_raw = ""
    conds_raw = ""
    allergies_raw = ""
    meas_raw = ""
    case_raw = "{}"

  for raw_arg in commandLineParams():
    if raw_arg in ["-h", "--help"]:
      usage()
      quit(0)
    elif raw_arg == "--force":
      force_fetch = true
    elif raw_arg.startsWith("--"):
      let eq = raw_arg.find('=')
      if eq < 0:
        stderr.writeLine(&"expected --key=value, got: {raw_arg}")
        quit(2)
      let key = raw_arg[2 ..< eq].toLowerAscii()
      let val = raw_arg[eq + 1 .. ^1]
      case key
      of "kb": kb_path = val
      of "out": out_path = val
      of "cache-dir", "cache_dir": cache_dir = val
      of "drugs", "d": drugs_raw = val
      of "conditions", "c": conds_raw = val
      of "allergies", "a": allergies_raw = val
      of "meas", "m": meas_raw = val
      of "case": case_raw = val
      else:
        stderr.writeLine(&"unknown option: --{key}")
        quit(2)
    else:
      pos_args.add(raw_arg)

  if pos_args.len == 0:
    usage()
    quit(0)

  case pos_args[0].toLowerAscii()
  of "fetch":
    fetch_and_compile_ci_kb(cache_dir, out_path, force_fetch)
  of "load":
    cmd_load(if pos_args.len > 1: pos_args[1] else: "all", cache_dir)
  of "check":
    cmd_check(
      kb_path,
      cache_dir,
      split_csv(drugs_raw),
      split_csv(conds_raw),
      split_csv(allergies_raw),
      parse_meas_csv(meas_raw),
    )
  of "consult":
    if pos_args.len < 2:
      stderr.writeLine("consult requires <kb_path>")
      quit(2)
    cmd_consult(pos_args[1], case_raw)
  of "bench":
    cmd_bench(kb_path, cache_dir)
  else:
    stderr.writeLine(&"unknown subcommand: {pos_args[0]}")
    usage()
    quit(2)
