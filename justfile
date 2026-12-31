# clinical-calculator-tooluse task runner (native nim kb cli + /tmp downloader + simulation demos + tests)

set shell := ["bash", "-euo", "pipefail", "-c"]

python := "python3"
nim := "nim"
kb_bin := "build/kb_cli"
kb_src := "clinical_calculator_tooluse/nim/kb_cli.nim"
engine_src := "clinical_calculator_tooluse/nim/expert_engine.nim"
kb_cache := env_var_or_default("KB_CACHE_DIR", "/tmp/clinical-kb-cache")
ci_kb := "clinical_calculator_tooluse/kbs/contraindications_medrt.json.gz"

# show available recipes
default:
    @just --list

# compile native release nim kb cli
build:
    mkdir -p build
    {{nim}} c -d:release --opt:speed --hints:off -o:{{kb_bin}} {{kb_src}}

# download upstream public clinical databases into /tmp cache, compile all 16 public kbs, and load them in nim
kb-fetch out=ci_kb cache_dir=kb_cache: build
    ./{{kb_bin}} fetch --cache-dir={{cache_dir}} --out={{out}}

# force re-download upstream public databases into /tmp cache, recompile all 16 public kbs, and load them in nim
kb-refresh out=ci_kb cache_dir=kb_cache: build
    ./{{kb_bin}} fetch --cache-dir={{cache_dir}} --out={{out}} --force

# list all registered clinical KB slugs, categories, aliases, and compiled status
kb-list category="":
    {{python}} scripts/fetch_kbs.py --list {{ if category != "" { "--category=" + category } else { "" } }}

# ingest selected KBs into PostgreSQL or SQLite (`kb_registry` catalog)
kb-load-db only="specialty" db="postgresql" cache_dir=kb_cache:
    {{python}} scripts/fetch_kbs.py --only={{only}} --load-db={{db}} --cache-dir={{cache_dir}}

# pure-python downloader/compiler for all 16 public kbs (no nim build required)
kb-fetch-py only="" cache_dir=kb_cache:
    {{python}} scripts/fetch_kbs.py --cache-dir={{cache_dir}} {{ if only != "" { "--only=" + only } else { "" } }}

# load and compile all kbs in nim (auto-fetches into /tmp cache if contraindications kb is missing)
kb-load kb="all" cache_dir=kb_cache: build
    ./{{kb_bin}} load {{kb}} --cache-dir={{cache_dir}}

# screen drugs/conditions/allergies/labs against the 55,438-rule contraindications kb in pure nim
kb-check drugs conditions="" allergies="" meas="" kb=ci_kb cache_dir=kb_cache: build
    ./{{kb_bin}} check --kb={{kb}} --cache-dir={{cache_dir}} --drugs={{drugs}} --conditions={{conditions}} --allergies={{allergies}} --meas={{meas}}

# consult any kb directly in nim given a json case payload (add --summary for tiered clinical UX)
kb-consult kb case="{}" flags="": build
    ./{{kb_bin}} consult {{kb}} --case='{{case}}' {{flags}}

# showcase 7-specialty Burn/Medical ICU clinical triage UX, longitudinal TMS diff, and LLM brief
demo-ux disable="":
    PYTHONPATH=. {{python}} scripts/demo_clinical_ux.py {{ if disable != "" { "--disable-kbs=" + disable } else { "" } }}

# benchmark pure-nim gzip load, rete compile, and incremental queries on the 55k contraindications kb
kb-bench kb=ci_kb cache_dir=kb_cache: build
    ./{{kb_bin}} bench --kb={{kb}} --cache-dir={{cache_dir}}

# run native nim kb load + benchmark + controlled clinical simulation ablation
demo-sim cache_dir=kb_cache: build
    ./{{kb_bin}} load all --cache-dir={{cache_dir}}
    @echo ""
    ./{{kb_bin}} bench --cache-dir={{cache_dir}}
    @echo ""
    PYTHONPATH=. {{python}} scripts/demo_sim.py

# run e2e clinical simulations across the 3 extended public kbs (pk/pd, amr, rare-dx)
demo-extended-sim:
    PYTHONPATH=. {{python}} scripts/demo_extended_kbs_sim.py

# run nim standalone smoke test + full pytest suite
test:
    {{nim}} c -r --hints:off -o:/tmp/test_expert_nim {{engine_src}} && rm -f /tmp/test_expert_nim
    {{python}} -m pytest -q

# remove compiled nim cli binary
clean:
    rm -f {{kb_bin}}

# remove downloaded raw public databases in /tmp cache
clean-cache cache_dir=kb_cache:
    rm -rf {{cache_dir}}
