# Vendored libraries

Pinned copies of the libraries the site ships, so that it loads nothing from a CDN at run time. Each
file is byte for byte the file of the npm package named (installed with `npm install` in `demo/web/`,
versions pinned in `package.json` and `package-lock.json`). The leaflet and leaflet-geoman files are the
same files the local demo loads from unpkg: their sha384 equals the `integrity` attributes in
`demo/static/index.html`. To update one: change its version in `package.json`, `npm install`, copy the
files below again and update this list.

| file | from | version | licence |
|---|---|---|---|
| `geotiff.js` | `geotiff/dist-browser/geotiff.js` | 3.0.5 | MIT; bundles pako (MIT and Zlib), lerc (Apache-2.0), zstddec (MIT and BSD-3-Clause), xml-utils (CC0-1.0), quick-lru (MIT), @petamoriken/float16 (MIT) |
| `proj4.js` | `proj4/dist/proj4.js` | 2.23.0 | MIT; bundles mgrs (MIT), wkt-parser (MIT) |
| `leaflet.js`, `leaflet.css` | `leaflet/dist/` | 1.9.4 | BSD-2-Clause |
| `images/*.png` (layers, layers-2x, marker-icon, marker-icon-2x, marker-shadow) | `leaflet/dist/images/` | 1.9.4 | BSD-2-Clause (`leaflet.css` refers to them as `images/...`) |
| `leaflet-geoman.js`, `leaflet-geoman.css` | `@geoman-io/leaflet-geoman-free/dist/` | 2.17.0 | MIT; bundles lodash 4.17.21, @turf 6.5 and polyclip-ts (all MIT) |

`licenses/` holds the licence texts of the libraries and of the code bundled inside them (lodash, turf,
polyclip-ts, rbush, quickselect, bignumber.js, mgrs, wkt-parser, quick-lru, float16, splaytree-ts, lerc).
lerc ships no licence file: `lerc.txt` has the Esri copyright line of its source header and the Apache-2.0
terms. `assemble.py` joins them into `licenses.txt`, which the About text links. The minified files keep
their `sourceMappingURL` comments; the maps are not copied, so a browser's developer tools may report a
missing map, nothing else asks for them.

sha384 (base64) of each file:

```
geotiff.js          QchpYxK+DqZYCChtK4SebrECTZEIQ0ahLhme9vwraN6KNxOGwtS66BG72wo1HQDN
proj4.js            KGba/0m6kKhwuERvWz69nrarKaRxkcEwit9R9pqp5+lKuLqW7TQDkWhbqEMCvo9/
leaflet.js          cxOPjt7s7Iz04uaHJceBmS+qpjv2JkIHNVcuOrM+YHwZOmJGBXI00mdUXEq65HTH
leaflet.css         sHL9NAb7lN7rfvG5lfHpm643Xkcjzp4jFvuavGOndn6pjVqS6ny56CAt3nsEVT4H
leaflet-geoman.js   7CTDkMmRSjHvjl8ftuwzLq/ogrEnsuNoi3825eH06KuMNWWwcfaNIHol5+I3EAzO
leaflet-geoman.css  nfYqa/3Xh7kCl9/bO8fCcmqGuhuVWAle+CQgdE/LdgaQiO6fSkKh8C0fLdCVrrQJ
```

How `pipeline.js` uses them: the page loads `geotiff.js` and `proj4.js` as classic scripts (they define
`globalThis.GeoTIFF` and `globalThis.proj4`) before any module; `pipeline.js` takes them from there and
in node imports the npm packages instead.
