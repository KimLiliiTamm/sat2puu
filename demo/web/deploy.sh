#!/bin/bash
# build the static site into dist/, check it, then print the Cloudflare Pages command.
# with --deploy it also runs that command. run from anywhere:
#     bash demo/web/deploy.sh            build and check, print the deploy command
#     bash demo/web/deploy.sh --deploy   the same, then deploy
set -euo pipefail
cd "$(dirname "$0")/../.."

PROJECT=sat2puu  # the Cloudflare Pages project; its custom domain is sat2puu.osvald.nigola.net

# the data only when it is missing: it takes a few minutes and changes only with the store
if [ ! -f dist/data/meta.json ]; then
  .venv/bin/python -m demo.web.build_site
fi
if [ ! -d demo/web/node_modules ]; then
  (cd demo/web && npm ci --silent)  # the pinned libraries of package-lock.json
fi
.venv/bin/python -m demo.web.assemble

for file in dist/*.js; do node --check "$file"; done
for test in demo/web/test/*.test.mjs; do
  node --test "$test"
done
# one stand end to end: read from the satellite bucket, predict, compare with the stored result (about 200 MB)
node demo/web/test/run.mjs --stands 1

command="wrangler pages deploy dist --project-name $PROJECT --branch main --commit-dirty=true"
if [ "${1:-}" = "--deploy" ]; then
  $command
else
  echo "checks passed; to deploy:"
  echo "  $command"
fi
