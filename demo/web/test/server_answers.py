"""What demo/server.py answers, for the node checks of static_api.js (test/static_api.test.mjs).

    echo '[["get", "/api/scored", {"bbox": "26.7,58.3,26.8,58.4", "sets": "test"}]]' | .venv/bin/python -m demo.web.test.server_answers

Reads a JSON list of cases from stdin and writes a JSON list of answers: [status, body] per case.
A case is ["get", path, query] (the server's own route_get, with the model's correction and the test
stands' errors loaded as the server loads them at start; register paths ask the live WFS),
["drawn", geometry] (server.drawn_polygon: [400, error] or [200, hectares]) or ["peers", shares, error_pp].
"""

import json
import sys
from types import SimpleNamespace

from demo import pipeline, register, server, store


def main():
    frozen = json.loads((pipeline.DATA / "calibration.json").read_text(encoding="utf-8"))
    server.ENSEMBLE = SimpleNamespace(correction=frozen["corrections"][f"{frozen['primary_penalty']:g}"])
    server.PEER_ERRORS.update(store.test_errors_by_species())
    server.META = server.build_meta()
    answers = []
    for case in json.load(sys.stdin):
        try:
            if case[0] == "get":
                query = {name: [value] for name, value in case[2].items()}
                answers.append([200, server.route_get(case[1], query)])
            elif case[0] == "drawn":
                shape = server.drawn_polygon(case[1])
                zone = int((shape.centroid.x + 180) // 6) % 60 + 1
                moved = pipeline.to_crs(shape, 4326, (32600 if shape.centroid.y >= 0 else 32700) + zone)
                answers.append([200, moved.area / 10_000])
            elif case[0] == "peers":
                answers.append([200, server.peers(case[1], case[2])])
        except server.ApiError as error:
            answers.append([error.status, {"error": error.message, **error.extra}])
        except register.RegisterError as error:
            answers.append([502, {"error": str(error)}])
    json.dump(answers, sys.stdout, default=server.json_default)


if __name__ == "__main__":
    main()
