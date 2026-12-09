"""Check the Database tab's live reading.

  python src/check_live_db.py            no database needed: a stand-in answers
  python src/check_live_db.py --neo4j    ask your real database and compare
"""
import contextlib
import getpass
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import explorer_model
import live_db
import project_data
import serve_app
from load_neo4j import PROTEINS, ROOT, URI, USER
from load_results import build_rows as result_rows
from make_split import SPLIT_FILE, read

GUIDE_QUERIES = ROOT / "presentation" / "nosql_queries.cypher"
EXAMPLE = "1W66:8:183"
results = []


def report(name, ok, note=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  (' + note + ')' if note else ''}")


def file_region(key):
    """Hidden residues, and the known ones touching them, from the coordinate file."""
    entry, length, start = key.split(":")
    data = np.load(PROTEINS / f"{entry}.npz")
    xyz, names, numbers = data["xyz"].astype(float), data["residues"], data["positions"]
    hidden = range(int(start), int(start) + int(length))
    closest = {}
    for h in hidden:
        distance = np.linalg.norm(xyz - xyz[h], axis=1)
        for n in np.flatnonzero(distance < 8.0):
            if n not in hidden and abs(n - h) >= 5:
                closest[n] = min(distance[n], closest.get(n, np.inf))
    return ([{"residue": int(numbers[i]), "type": str(names[i])} for i in hidden],
            {int(numbers[n]): (str(names[n]), float(d)) for n, d in closest.items()})


def region_agrees(found, key):
    hidden, near = file_region(key)
    got = {r["residue"]: (r["type"], r["closest"]) for r in found["neighbours"]}
    return (found["hidden"] == hidden and got.keys() == near.keys()
            and all(got[n][0] == near[n][0] and abs(got[n][1] - near[n][1]) <= 0.051
                    for n in near))


class StandIn:
    """Answers the fixed queries from the project files, in place of Neo4j."""

    def __init__(self, expected, split, model=True, change=None):
        self.expected, self.split = expected, split
        self.model, self.change, self.sent = model, change, []
        self.gaps = {g["key"]: g for g in result_rows()[0]}

    def execute_query(self, query, parameters_=None, routing_=None):
        name = next(n for n, text in live_db.QUERIES.items() if text == query)
        self.sent.append((name, routing_))
        rows = self.answer(name, parameters_ or {})
        if self.change:
            rows = self.change(name, rows)
        return SimpleNamespace(records=[SimpleNamespace(data=lambda row=row: dict(row))
                                        for row in rows])

    def answer(self, name, values):
        e = self.expected
        if name in ("nodes", "relationships"):
            totals = dict(e[name])
            if self.model:
                label, extra = (("Run", "runs") if name == "nodes"
                                else ("SCORED", "scored"))
                totals[label] += e["model"][extra]
            return [{"name": k, "total": v} for k, v in totals.items()]
        if name == "leaks":
            return []
        if name == "leak_cover":
            return [{"links": e["relationships"]["IN_FAMILY"], "without_set": 0}]
        if name == "comparison":
            return [{k: r[k] for k in ("hidden", "method", "mean_rmsd", "regions")}
                    for r in e["comparison"]
                    if self.model or not r["method"].startswith("egnn")]
        if name == "proteins":
            return [{"entry": p} for p in sorted(self.split)
                    if self.split[p] == "validation"]
        if name == "regions":
            numbers = np.load(PROTEINS / f"{values['entry']}.npz")["positions"]
            found = [{"key": k, "length": g["length"],
                      "first": int(numbers[g["start_index"]]),
                      "last": int(numbers[g["start_index"] + g["length"] - 1])}
                     for k, g in self.gaps.items() if g["entry"] == values["entry"]]
            return sorted(found, key=lambda r: (r["length"], r["first"]))
        if values["gap"] not in self.gaps:
            return []
        hidden, near = file_region(values["gap"])
        if name == "hidden":
            return hidden
        return sorted(({"residue": n, "type": t, "closest": round(d, 1)}
                       for n, (t, d) in near.items()),
                      key=lambda r: (r["closest"], r["residue"]))


def offline():
    expected = project_data.database()
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}

    written = r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD|CALL|FOREACH)\b"
    bad = [n for n, q in live_db.QUERIES.items() if re.search(written, q, re.I)]
    report("no query can write", not bad, ", ".join(bad))
    users = sorted(p.name for p in Path(__file__).parent.glob("*.py")
                   if re.search(r"^\s*(import|from) live_db", p.read_text("utf-8"), re.M))
    report("the model code never imports the database module",
           users == ["check_live_db.py", "serve_app.py"], ", ".join(users))

    stand = StandIn(expected, split)
    live_db.use(stand)
    view = live_db.overview(expected)
    states = {r["name"]: r["state"] for r in view["contents"]}
    report("complete database: every count agrees",
           view["connected"] and "differs" not in states.values()
           and states["Run"] == states["SCORED"] == "with model")
    report("complete database: leak check passes", view["leak"]["state"] == "pass")
    report("complete database: comparison equals the files",
           len(view["comparison"]) == 15
           and all(r["state"] == "match" for r in view["comparison"]),
           f"{len(view['comparison'])} rows")
    found = live_db.region(EXAMPLE)
    report("example region", region_agrees(found, EXAMPLE),
           f"{len(found['neighbours'])} neighbours, closest "
           f"{found['neighbours'][0]['residue']} {found['neighbours'][0]['type']}")
    report("every query is sent in read mode",
           {mode for _, mode in stand.sent} == {"r"})

    live_db.use(StandIn(expected, split, model=False))
    view = live_db.overview(expected)
    waiting = [r for r in view["comparison"] if r["state"] == "not loaded"]
    report("model not loaded: shown as not loaded, nothing marked wrong",
           len(waiting) == 9 and all(r["state"] == "match" for r in view["contents"]))

    def damaged(name, rows):
        if name == "relationships":
            return [{**r, "total": r["total"] - (r["name"] == "CONTACT")} for r in rows]
        if name == "leaks":
            return [{"family": "x", "first": "A", "second": "B"}]
        if name == "comparison":
            return [{**rows[0], "mean_rmsd": rows[0]["mean_rmsd"] + 0.01}, *rows[1:]]
        return rows

    live_db.use(StandIn(expected, split, change=damaged))
    view = live_db.overview(expected)
    report("damaged data is caught",
           [r["name"] for r in view["contents"] if r["state"] == "differs"] == ["CONTACT"]
           and view["leak"]["state"] == "fail"
           and sum(r["state"] == "differs" for r in view["comparison"]) == 1)
    live_db.use(StandIn(expected, split, change=lambda name, rows:
                        [{"links": 0, "without_set": 0}] if name == "leak_cover" else rows))
    report("no families loaded: leak check does not pass",
           live_db.overview(expected)["leak"]["state"] == "not checked")

    over_http(expected, split)

    from neo4j.exceptions import AuthError

    class Refusing:
        calls = 0

        def execute_query(self, *args, **kwargs):
            Refusing.calls += 1
            raise AuthError("refused")

    live_db.use(Refusing())
    first, second = live_db.overview(expected), live_db.overview(expected)
    report("refused login: said once, then no more attempts",
           "login refused" in first.get("reason", "") and Refusing.calls == 1
           and "login refused" in second.get("reason", ""))

    began = time.time()
    said = live_db.connect("not-a-password", uri="neo4j://127.0.0.1:1")   # closed port
    view = live_db.overview(expected)
    report("database not running: reported, not a crash",
           "no database answered" in said and not view["connected"]
           and "no database answered" in view["reason"],
           f"{time.time() - began:.0f} s")

    environment = {k: v for k, v in os.environ.items() if k != "NEO4J_PASSWORD"}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(sys, "stdin", io.StringIO()):
        try:
            serve_app.connect_live()
            message = ""
        except SystemExit as stop:
            message = str(stop)
    report("--neo4j without a terminal stops with a message", "terminal" in message)


def over_http(expected, split):
    """The same through the web server, on a spare port, for the length of the test."""
    server = serve_app.Server(("127.0.0.1", 0), serve_app.Interface)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         headers={"Host": serve_app.HOSTS[0]})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def one(which):
        entry = next(p for p in sorted(split) if split[p] == which)
        return entry, f"{entry}:4:{next(g['start_index'] for g in result_rows()[0] if g['entry'] == entry)}"

    try:
        live_db.use(None)
        status, body = get("/api/live")
        report("web: without --neo4j the tab is told so",
               status == 200 and not body["connected"] and "--neo4j" in body["reason"])
        report("web: without --neo4j a region request is refused",
               get(f"/api/live/region?key={EXAMPLE}")[0] == 503)
        live_db.use(StandIn(expected, split))
        status, body = get("/api/live")
        report("web: overview", status == 200 and body["connected"]
               and len(body["proteins"]) == 7)
        status, body = get("/api/live/regions?entry=1W66")
        report("web: regions of a protein",
               status == 200 and len(body["regions"]) == 60)
        status, body = get(f"/api/live/region?key={EXAMPLE}")
        report("web: example region", status == 200 and region_agrees(body, EXAMPLE))
        locked, hidden_key = one("test")
        training, training_key = one("train")
        codes = [get(path)[0] for path in (
            f"/api/live/regions?entry={locked}", f"/api/live/region?key={hidden_key}",
            f"/api/live/regions?entry={training}",
            f"/api/live/region?key={training_key}")]
        report("web: test and training proteins refused", codes == [403] * 4, str(codes))
        codes = [get(path)[0] for path in (
            "/api/live/regions?entry=ZZZZ", "/api/live/region?key=1W66",
            "/api/live/region?key=1W66:8:183'%20OR%201=1", "/api/live/region?key=1W66:8:999",
            "/api/live/anything")]
        report("web: bad requests refused", codes == [404, 400, 400, 404, 404], str(codes))
        try:
            serve_app.Server(("127.0.0.1", port), serve_app.Interface).server_close()
            taken = False
        except OSError:
            taken = True
        report("a second copy cannot take the same port", taken)
    finally:
        server.shutdown()
        server.server_close()


def real():
    """Run the tab's queries, and the guide's, on your database and compare."""
    password = os.environ.get("NEO4J_PASSWORD") or getpass.getpass(
        f"password for Neo4j user '{USER}' (typing stays hidden): ")
    expected = project_data.database()
    try:
        print(live_db.connect(password))
    except live_db.Unavailable as error:
        sys.exit(str(error))
    view = live_db.overview(expected)
    if not view["connected"]:
        sys.exit(view["reason"])

    for r in view["contents"]:
        wanted = r["with_model"] if r["state"] == "with model" else r["expected"]
        print(f"      {r['name']:13s} stored {r['stored']:7,d}   expected {wanted:7,d}   {r['state']}")
    report("stored counts", all(r["state"] != "differs" for r in view["contents"]))
    loaded = all(r["state"] == "with model" for r in view["contents"] if r["with_model"])
    print("      model scores:",
          "loaded" if loaded else "NOT loaded: run python src/load_gnn_results.py")
    leak = view["leak"]
    report("family leak check", leak["state"] == "pass",
           f"{len(leak['found'])} rows, {leak['links']} family links checked")
    for r in view["comparison"]:
        value = "   -" if r["mean_rmsd"] is None else f"{r['mean_rmsd']:.2f}"
        print(f"      {r['hidden']:2d} hidden   {r['method']:16s} {value}   {r['state']}")
    report("method comparison equals the files",
           all(r["state"] in ("match", "not loaded") for r in view["comparison"]))

    validation = [g for g in result_rows()[0] if g["entry"] in view["proteins"]]
    keys = [EXAMPLE, validation[0]["key"], validation[-1]["key"]]
    try:
        listed = live_db.regions("1W66")["regions"]
        report("region list of 1W66", len(listed) == 60, f"{len(listed)} regions")
        for key in keys:
            found = live_db.region(key)
            report(f"neighbours of {key}", region_agrees(found, key),
                   f"{len(found['neighbours'])} residues")
    except live_db.Unavailable as error:
        report("hidden regions", False, str(error))

    # the five queries handed out with the guide, as written in the file
    text = "\n".join(line for line in GUIDE_QUERIES.read_text("utf-8").splitlines()
                     if not line.lstrip().startswith("//"))
    statements = [s.strip() for s in text.split(";") if s.strip()]
    runs = 5 if loaded else 2
    rows = [5, runs * 8, 18, 0, runs * 3]
    from neo4j import RoutingControl

    with live_db.open_driver(password) as driver:
        for number, (statement, wanted) in enumerate(zip(statements, rows), 1):
            try:
                got = len(driver.execute_query(statement,
                                               routing_=RoutingControl.READ).records)
            except Exception as error:                  # report it and go on
                report(f"guide query {number}", False, live_db.error_code(error))
                continue
            report(f"guide query {number}", got == wanted and len(statements) == 5,
                   f"{got} rows, expected {wanted}")


def main():
    if set(sys.argv[1:]) - {"--neo4j"}:
        sys.exit(__doc__)
    if "--neo4j" in sys.argv:
        real()
    else:
        with contextlib.redirect_stderr(io.StringIO()):     # driver warnings are expected
            offline()
    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
