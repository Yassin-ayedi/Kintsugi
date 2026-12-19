"""The project interface: read-only pages, plus live predictions for the Explorer.

  python src/serve_app.py            then open http://127.0.0.1:8765
  python src/serve_app.py --neo4j    the Database tab also reads Neo4j live

With --neo4j the password is asked here, at a hidden prompt (or taken from the
NEO4J_PASSWORD variable, like the loaders). Only the Database tab uses the
database; the other tabs and the model read the project files.

Listens on this computer only. It never changes a run or the database, and it
never uses the GPU. torch is loaded on the first prediction.
"""
import getpass
import json
import os
import re
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # set before anything imports torch

import explorer_model
import live_db
import project_data
from load_neo4j import USER

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
RUNS = ROOT / "outputs" / "runs"
# KINTSUGI_PUBLIC=1 is for the read-only hosted demo: listen on all addresses and
# accept any host name. Never set it on your own computer.
PUBLIC = os.environ.get("KINTSUGI_PUBLIC") == "1"
PORT = int(os.environ.get("PORT", "8765")) if PUBLIC else 8765
HOSTS = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css")}
FILES.update({f"/{name}.js": (f"{name}.js", "text/javascript") for name in
              ("app", "charts", "viewer", "training", "explorer", "pages")})
last_good = {}                          # used while a file is being rewritten


# ---------- training runs ----------
def read_json(path):
    try:
        last_good[path] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return last_good.get(path)


def read_metrics(path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:              # a line that is still being written
            continue
    return rows


def log_tail(path, count=40):
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:]
    except OSError:
        return []


def run_ids():
    """Folders that hold a run. Short test runs are not listed."""
    if not RUNS.is_dir():
        return []
    return sorted(p.name for p in RUNS.iterdir()
                  if (p / "config.json").is_file() and "smoke" not in p.name)


def run_data(run_id):
    run = RUNS / run_id
    return {"id": run_id, "now": time.time(),
            "config": read_json(run / "config.json"),
            "status": read_json(run / "status.json"),
            "metrics": read_metrics(run / "metrics.jsonl"),
            "values": read_json(run / "samples.json"),
            "preview": read_json(run / "preview.json"),
            "log": log_tail(run / "train.log")}


# ---------- requests ----------
def api(path, query):
    """Return the data for one API address, or raise Refused."""
    def text(name):
        return query.get(name, [""])[0]

    def number(name):
        try:
            return int(text(name))
        except ValueError:
            raise explorer_model.Refused(400, f"{name} must be a whole number")

    if path == "/api/runs":
        return run_ids()
    if path == "/api/run" and text("id") in run_ids():     # never build paths from input
        return run_data(text("id"))
    if path == "/api/overview":
        return project_data.overview()
    if path == "/api/proteins":
        return {"proteins": project_data.proteins(),
                "seeds": sorted(explorer_model.seed_runs())}
    if path == "/api/protein":
        explorer_model.allowed(text("entry"))              # unknown or test: refused
        return project_data.protein(text("entry"))
    if path == "/api/predict":
        return explorer_model.predict(text("entry"), number("start"),
                                      number("length"), number("seed"))
    if path == "/api/results":
        return project_data.results()
    if path == "/api/database":
        return project_data.database()
    if path == "/api/live":
        return live_db.overview(project_data.database())
    if path == "/api/live/regions":
        return live_db.regions(validation_only(text("entry")))
    if path == "/api/live/region":
        key = text("key")
        if not re.fullmatch(r"[0-9A-Z]{4}:[0-9]{1,2}:[0-9]{1,4}", key):
            raise explorer_model.Refused(400, "a region key looks like 1W66:8:183")
        validation_only(key.split(":")[0])
        found = live_db.region(key)
        if not found["hidden"]:
            raise explorer_model.Refused(404, "the database has no such region")
        return found
    raise explorer_model.Refused(404, "not found")


def validation_only(entry):
    """Live results show validation proteins only, like the rest of the analysis."""
    if explorer_model.allowed(entry) != "validation":     # test and unknown: refused
        raise explorer_model.Refused(403, "live results show validation proteins only")
    return entry


class Interface(BaseHTTPRequestHandler):
    def reply(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # refuse requests addressed to any other host name (DNS rebinding)
        if not PUBLIC and self.headers.get("Host") not in HOSTS:
            return self.send_error(403)
        url = urlparse(self.path)
        if url.path in FILES:                               # only these files
            name, kind = FILES[url.path]
            if not (APP / name).is_file():
                return self.send_error(404)
            return self.reply((APP / name).read_bytes(), kind)
        try:
            status, data = 200, api(url.path, parse_qs(url.query))
        except explorer_model.Refused as refused:
            status, data = refused.status, {"error": str(refused)}
        except live_db.Unavailable as unavailable:
            status, data = 503, {"error": str(unavailable)}
        except Exception:
            traceback.print_exc()           # details stay in the server console
            status, data = 500, {"error": "the server hit an error"}
        self.reply(json.dumps(data).encode(), "application/json", status)

    def log_message(self, *args):
        pass                                        # keep the console quiet


class Server(ThreadingHTTPServer):
    # Windows would let a second copy take the same port, and either one could answer
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # the page left early
            super().handle_error(request, client_address)


def connect_live():
    """Ask for the password in the terminal. It is never stored or sent to the page."""
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        if not (sys.stdin and sys.stdin.isatty()):
            sys.exit("--neo4j asks for the password: run this command in a terminal")
        password = getpass.getpass(
            f"password for Neo4j user '{USER}' (typing stays hidden): ")
    try:
        print(live_db.connect(password), flush=True)
    except live_db.Unavailable as error:
        sys.exit(str(error))


def main(options):
    if set(options) - {"--neo4j"}:
        sys.exit(__doc__)
    try:                                    # first, so a busy port asks nothing
        server = Server(("0.0.0.0" if PUBLIC else "127.0.0.1", PORT), Interface)
    except OSError:
        sys.exit(f"port {PORT} is busy: is the interface already running? Stop it first.")
    if "--neo4j" in options:
        connect_live()
    print(f"interface ready on http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
