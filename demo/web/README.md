# The demo as a static site

The map demo of the final model (`demo/server.py` + `demo/static/`) as a site that needs no server of ours:
everything the Python server did runs in the visitor's browser. It is meant for Cloudflare Pages
(`sat2puu.osvald.nigola.net`) and costs nothing to keep up. `SPEC.md` is the contract between the parts.

## What it is

- The page is the local demo's (`demo/static/`). `boot.js` answers its `api/...` requests inside the browser
  through `static_api.js`; everything else (map tiles, the forest register, the satellite files) goes to
  the network as before. All paths are relative, so the site also works under a sub-path.
- Stored results: `data/` holds the final run's 138,497 stands (test, validation, calibration, young) as 1,839
  files of one 5 km square each, loaded when the map reaches them, plus the overview, an index,
  the four networks (16 MB of weights) and the expected-error trees.
- A live run: `pipeline.js` (port of `demo/pipeline.py`) finds the Sentinel-2 tile and the 20 m cells of the
  polygon, reads the bands of the scenes from the Earth Search bucket with range requests, and builds the
  model's inputs; `model.js` (plain JavaScript, no libraries) runs the four networks, the correction and the
  expected error. For a test stand the result is compared with the stored one (the check mark).
- `vendor/` holds pinned copies of Leaflet, Leaflet-Geoman, geotiff.js and proj4, so no CDN is used (geotiff.js
  is fetched when the first run needs it). A visitor can stop a run with the Stop link; a stalled read is given up after 30 s.
- `assemble.py` also writes `_headers` (content security policy, caching: see Deploy), `404.html`, `robots.txt` and `licenses.txt`.
  The policy lists the services the page uses; a new one must be added there.

## Build and check

```
.venv/bin/python -m demo.web.build_site     # dist/data/ from data/final_ensemble/ (12 s)
.venv/bin/python -m demo.web.assemble       # page, scripts and vendor/ into dist/, privacy scan of all of dist/
bash demo/web/deploy.sh                     # assemble + all checks (about a minute), prints the deploy command
.venv/bin/python -m http.server 8860 --bind 127.0.0.1 --directory dist    # look at it
node demo/web/test/run.mjs                  # three test stands end to end against the stored results (about 70 s, 800 MB)
```

The libraries come from `package-lock.json` (`cd demo/web && npm ci`); `deploy.sh` does that when `node_modules/` is missing.
`build_site.py` is run again only when the store changes; changes to the page or the scripts need only `assemble.py`.

## Deploy

```
wrangler pages deploy dist --project-name sat2puu --branch main --commit-dirty=true
```

(`bash demo/web/deploy.sh --deploy` checks first and then runs it.) The custom domain is set on the Pages
project in the Cloudflare dashboard. To update the site: edit `demo/static/*` (or the scripts here), run
`deploy.sh --deploy`. `dist/` is not in Git (`.git/info/exclude`). Deploying needs `wrangler login` to the
Cloudflare account that holds the project (Osvald's).

Every file is served with `Cache-Control: private, no-cache`: the browser keeps it but asks whether it
changed before each use, so an update shows on the next page load and old and new scripts never mix.
Without `private` the nigola.net zone rewrites the header of `.js`, `.css` and `.bin` files to four hours.

A file taken out of the site stays reachable at its old address for up to a week in the Cloudflare data
centres that served it. To take one down at once, deploy a small file of the same name and purge the
zone's cache for the hostname (dashboard: Caching, Configuration, Custom Purge, Hostname). `assemble.py`
does the first half for `data/roles.bin` of the first deployment; those two lines can go after 12 December.

## What it ships and what it leaves out

Ships: the model weights, the stored predictions and register polygons of the four public sets, the
satellite viewer, drawing of areas anywhere on Earth. Leaves out: the benchmark and block sets (they come
from a partner's thesis data), the roster's roles (a register stand has a badge only when the site has its result), the roster's ineligibility reasons,
training settings, any local path, name or address (checked by the scan in `assemble.py`).
The page's baseline key `liis` is renamed `thesis` in the site's copy.

## What a live run costs the visitor

A run reads about 180-500 MB from the Sentinel-2 bucket, because the 10 m tiles are read whole (the Python
server reads the same). Measured on 2-3 December from a home connection:

| run | seconds | MB |
|---|---|---|
| test stand 11119229 (31 cells, 25 dates), browser | 19.7 | 178 |
| register stand 1736340 (not in the dataset), browser | 21.5 | 253 |
| drawn area in Estonia (0.66 ha), browser | 24.8 | not measured |
| drawn area in Finland (catalogue search), browser | 32 | 375 |
| drawn area in Germany (catalogue search, tile outside the dataset), browser | 42.5 | 495 (node) |
| the same stand again in the same session | 0.001 | 0 |
| three test stands in node (16-42 cells) | 17.6-31.9 | 230-344 |

The model itself takes 0.4-3 s (4 networks; the largest stand, 128 cells x 48 dates, 3 s) and yields to
the page every 25 ms. Results are kept in memory for the session only. Loading the map takes about 2 MB
(libraries, overview, index) before compression, then about 100 KB per visible 5 km square.

## Size of dist/

203 MiB in about 1,900 files; the largest file is 4.0 MiB (a network's weights); `data/squares/` is 179 MiB of that.
Cloudflare Pages allows 20,000 files and 25 MiB per file.
