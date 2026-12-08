#!/bin/bash
# Build the curve explorer and publish it with surge (https://surge.sh).
#
# The page is built by ixtli-site from the registries given in REGISTRIES and written to
# SITE_DIR/index.html, then SITE_DIR is published to DOMAIN. With IXTLI_OUTPUT set, the table
# of every experiment (scripts/results_table.py: one row per run and tile selection, its
# settings and its AUROC per budget) is written to SITE_DIR/results_table.csv, with its viewer
# SITE_DIR/results.html, and published with the page. surge needs Node.js and a surge account; the first run asks for the login and
# stores a token in ~/.netrc.
#
# Environment:
#   REGISTRIES  registry files, default "site/runs.yaml"
#   SITE_DIR    directory published, default site/build
#   PY          Python interpreter, default .venv/bin/python
#   NPX         npx executable, default npx
#   IXTLI_OUTPUT  output root of the runs, for the table of experiments (optional)
#
# Usage, from the repository root:
#   scripts/deploy_site.sh my-project.surge.sh
#   REGISTRIES="site/runs.yaml site/local.yaml" scripts/deploy_site.sh my-project.surge.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DOMAIN=${1:?usage: scripts/deploy_site.sh DOMAIN}
SITE_DIR=${SITE_DIR:-site/build}
PY=${PY:-.venv/bin/python}
NPX=${NPX:-npx}
read -r -a REG <<< "${REGISTRIES:-site/runs.yaml}"
ARGS=()
for r in "${REG[@]}"; do ARGS+=(--registry "$r"); done
mkdir -p "$SITE_DIR"
PYTHONPATH=src "$PY" -m ixtli_experiments.plots.site "${ARGS[@]}" --out "$SITE_DIR/index.html"
if [ -n "${IXTLI_OUTPUT:-}" ]; then
    "$PY" scripts/results_table.py --root "$IXTLI_OUTPUT" --registry "${REG[0]}" \
        --out "$SITE_DIR/results_table.csv" --html "$SITE_DIR/results.html"
fi
echo "$DOMAIN" > "$SITE_DIR/CNAME"
"$NPX" --yes surge "$SITE_DIR" "$DOMAIN"
