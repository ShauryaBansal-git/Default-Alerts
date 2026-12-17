"""
Endpoints:
    GET  /               the upload page
    GET  /api/health     {"ok": true, "llmAvailable": bool, "gate": {...}}
    POST /api/analyze    body = raw CSV (Content-Type: text/csv) or JSON
                         {"csv": "...", "store": {...}, "gate": "frequency|days", "minCount": 3, "useLlm": false}
                         query-string options for raw bodies: ?gate=frequency&minCount=3&useLlm=0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from .backend import submit_suggestions
from .loaders import CsvError, load_alert_catalog, load_env_file, parse_chat_csv
from .nlp_filter import filter_and_cluster
from .pipeline import run_pipeline, with_gate
from .preprocessing import preprocess_chat
from .schemas import StoreContext

log = logging.getLogger("default_alerts.web")
MAX_BYTES = 5 * 1024 * 1024  # largest accepted upload
MAX_ROWS = 1000  # clustering is O(n^2): keep uploads to a size that stays quick and light on memory


def llm_available() -> bool:
    """True if the server has an LLM key configured (``OPENAI_API_KEY``)."""
    return bool(os.environ.get("OPENAI_API_KEY"))


def analyze_csv(
    text: str,
    *,
    store: dict[str, Any] | None = None,
    gate: str | None = None,
    min_count: int | None = None,
    use_llm: bool = False,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Analyse CSV text and return the triggers (alert suggestions) found, plus context.

    Raises:
        CsvError: the CSV cannot be read (the message is safe to show to the user).
        ValueError: invalid options or store JSON.
    """
    history, info = parse_chat_csv(text)
    if info["rows"] > MAX_ROWS:
        raise CsvError(f"The file has {info['rows']} rows; the limit is {MAX_ROWS}. Split it and upload in parts.")
    if gate not in (None, "frequency", "days"):
        raise ValueError("gate must be 'frequency' or 'days'")
    warnings: list[str] = []
    try:
        store_ctx = StoreContext.model_validate(store) if store else StoreContext(store_id="upload", store_name="Uploaded chat")
    except ValidationError as exc:
        raise ValueError(f"The store JSON is not valid: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}") from exc
    if not store:
        warnings.append("No store details supplied: customers and items cannot be matched, so suggestions that "
                        "need a specific item (stock alerts) cannot be produced.")

    catalog = with_gate(load_alert_catalog(), gate, min_count)
    if not info["has_timestamps"]:
        warnings.append("The file has no timestamp column, so dates are synthetic and only the frequency gate "
                        "is meaningful." + (" The 'days' gate will find nothing." if catalog.gate.mode == "days" else ""))
    live = bool(use_llm or llm)
    if use_llm and llm is None and not llm_available():
        warnings.append("An LLM was requested but the server has no OPENAI_API_KEY; the offline mode was used.")
        live = False

    pre = preprocess_chat(history)
    stage2 = filter_and_cluster(pre, store_ctx, catalog.gate)
    result = run_pipeline(store_ctx, history, catalog, use_llm=True if live else False, llm=llm)
    preview = submit_suggestions(result, catalog, store_ctx)  # dry run: nothing is sent anywhere
    data = result.model_dump(mode="json", by_alias=True)
    gate_cfg = catalog.gate
    return {
        "summary": {
            "rows": info["rows"], "layout": info["layout"], "hasTimestamps": info["has_timestamps"],
            "sellerMessages": len(pre.seller_messages), "meaMessages": len(pre.mea_messages),
            "distinctDays": pre.distinct_seller_days,
            "clausesAnalysed": stage2.stats["clauses"], "noiseDropped": stage2.stats["noise"],
            "triggersFound": len(result.suggestions),
        },
        "gate": {"mode": gate_cfg.mode, "threshold": gate_cfg.threshold},
        "triggers": data["suggestions"],
        "unresolvedRequests": data["unresolved_requests"],
        "tokenUsage": data["token_usage"],
        "backendPreview": {"requests": preview.requests, "skipped": preview.skipped},
        "warnings": warnings,
    }


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # Excel "CSV" files


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


class Handler(BaseHTTPRequestHandler):
    """HTTP handler for the upload page and the JSON API."""

    server_version = "default-alerts"

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            page = resources.files("default_alerts").joinpath("static/index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif path == "/api/health":
            g = load_alert_catalog().gate
            self._json(200, {"ok": True, "llmAvailable": llm_available(),
                             "gate": {"mode": g.mode, "threshold": g.threshold},
                             "limits": {"maxBytes": MAX_BYTES, "maxRows": MAX_ROWS}})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/analyze":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._json(400, {"error": "Empty request: send the CSV file as the request body."})
        if length > MAX_BYTES:
            return self._json(413, {"error": f"File too large (limit {MAX_BYTES // (1024 * 1024)} MB)."})
        raw = self.rfile.read(length)
        try:
            q = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            if (self.headers.get("Content-Type") or "").startswith("application/json"):
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("csv"), str):
                    raise ValueError('JSON body must look like {"csv": "..."}')
                text, store = payload["csv"], payload.get("store")
                opts = {**q, **{k: payload[k] for k in ("gate", "minCount", "useLlm") if k in payload}}
            else:
                text, store, opts = _decode(raw), None, q
            count = opts.get("minCount")
            out = analyze_csv(text, store=store, gate=opts.get("gate") or None,
                              min_count=int(count) if count not in (None, "") else None,
                              use_llm=_bool(opts.get("useLlm", False)))
            self._json(200, out)
        except (CsvError, ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:  # never leak internals to the browser
            log.exception("analysis failed")
            self._json(500, {"error": "Something went wrong while analysing the file. See the server log."})

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
        log.info("%s - %s", self.address_string(), fmt % args)


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create (but do not start) the HTTP server. ``port=0`` picks a free port."""
    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    """Command line: ``default-alerts-web [--host H] [--port P]``."""
    parser = argparse.ArgumentParser(prog="default-alerts-web", description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 to let other machines connect (there is NO authentication)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    load_env_file()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    server = make_server(args.host, args.port)
    print(f"default-alerts web app: http://{args.host}:{server.server_address[1]}  (Ctrl+C to stop)")
    if args.host not in ("127.0.0.1", "localhost"):
        print("WARNING: no authentication; anyone who can reach this port can upload data.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
