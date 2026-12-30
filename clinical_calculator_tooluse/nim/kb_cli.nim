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
  default_peds_kb = "clinical_calculator_tooluse/kbs/peds_clinical.json.gz"
  default_nephro_kb = "clinical_calculator_tooluse/kbs/nephro_clinical.json.gz"
  default_pulm_kb = "clinical_calculator_tooluse/kbs/pulm_clinical.json.gz"
  default_derm_kb = "clinical_calculator_tooluse/kbs/derm_clinical.json.gz"
  default_id_kb = "clinical_calculator_tooluse/kbs/id_clinical.json.gz"
  default_public_kbs = [
    default_ci_kb, default_ades_kb, default_pgx_kb, default_organ_kb,
    default_pk_kb, default_amr_kb, default_rare_dx_kb, default_neuro_kb,
    default_peds_kb, default_nephro_kb, default_pulm_kb, default_derm_kb,
    default_id_kb,
  ]
  default_cache_dir = "/tmp/clinical-kb-cache"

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

# download public databases into /tmp cache, compile all 13 kbs via scripts/fetch_kbs.py, and load in nim

proc fetch_and_compile_ci_kb(cache_dir, out_path: string, force: bool, skip_existing: bool = false) =
  let t_all = getMonoTime()
  let out_dir = parentDir(out_path)
  echo &"Fetching & compiling all 13 public clinical KBs (cache={cache_dir}) ..."

  var cmd_parts = @[
    "PYTHONPATH=.", "python3", "scripts/fetch_kbs.py",
    &"--cache-dir={quoteShell(cache_dir)}",
    &"--out-dir={quoteShell(out_dir)}",
  ]
  if force:
    cmd_parts.add("--force")
  elif skip_existing:
    cmd_parts.add("--skip-existing")

  let (build_out, exit_code) = execCmdEx(cmd_parts.join(" "))
  if build_out.strip().len > 0:
    echo build_out.strip()
  if exit_code != 0:
    raise newException(IOError, &"KB fetch/compile failed (exit={exit_code})")

  # immediately load & verify all freshly compiled public kbs natively in nim
  for default_kb in default_public_kbs:
    let kb_file = if out_path == default_ci_kb: default_kb else: out_dir / extractFilename(default_kb)
    if not fileExists(kb_file):
      continue
    let s = load_and_compile_kb(kb_file)
    echo &"  nim load   {s.name:<32} B={s.b_rules:>2} H={s.h_hyps:>4} R={s.r_rules:>6} (read={s.read_ms:.1f}ms, compile={s.compile_ms:.1f}ms)"

  echo &"  done       total={elapsed_ms(t_all):.0f}ms"

proc ensure_ci_kb(kb_path, cache_dir: string) =
  if not fileExists(kb_path):
    fetch_and_compile_ci_kb(cache_dir, kb_path, force = false, skip_existing = true)

proc ensure_public_kbs(cache_dir: string) =
  if not default_public_kbs.allIt(fileExists(it)):
    fetch_and_compile_ci_kb(cache_dir, default_ci_kb, force = false, skip_existing = true)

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
