"""A live eval of the built-in librarian, root and historian: paid, run by hand, never by
pytest.

Each case (scripts/librarian_cases.py) runs on a fresh Library that the app under test
seeds, with a data folder of its own like a user's (a sales CSV, a novel's chapters,
meeting notes, a rota): it sets up what it needs through the panel's API, asks one
plain-English request in a librarian chat (or a root one) and, where the point is to use
what was built, a follow-up in the helper built; then judges the stored Library and the
answers. Each arm is a checkout whose .venv runs the app; the arms' runs interleave.

The model is reached through a relay on 127.0.0.1 that streams each call to OpenAI (this
sandbox's proxy cuts a call that sends nothing for about 30 s), answers it whole, priced
by genai-prices, and refuses calls once the budget is spent; a run over RUN_CAP_USD is
stopped. Results go to OUT/results.jsonl as each case ends, and the table to
OUT/report.md.

OPENAI_API_KEY=... uv run python scripts/librarian_eval.py --arm main=PATH --arm new=.
    --reps 2 --budget 4.20 --out OUT [CASE ...]
"""

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from statistics import mean
from typing import Any

import httpx
import structlog
import yaml
from genai_prices import Usage, calc_price
from librarian_cases import CASES, Asked, Case, Outcome, write_data_folder

from deep_reasoning.settings import VENDORS

log = structlog.get_logger()
OPENAI = "https://api.openai.com/v1"
MODEL = "gpt-6.1-terra"
RELAY = "relay"
RELAY_KEY = "relay-key-for-the-eval"
RELAY_PORT = 8339
APP_PORTS = range(8331, 8339)
RUN_CAP_USD = 0.10
RUN_CAP_S = 600
POLL_S = 1.0
START_S = 60
UPSTREAM_TIMEOUT = httpx.Timeout(30, read=300)
# Keys the app would find in the shell: none reaches it, so every call goes to the relay.
KEY_NAMES = {vendor.key_env for vendor in VENDORS} | {"ANTHROPIC_API_KEY"}
DATA = "data"
STREAM_DATA = "data: "
STREAM_DONE = "[DONE]"


class Relay:
    """POST /v1/chat/completions, each call streamed to OpenAI and answered whole, with
    its cost in usage, until *budget* dollars are spent; GET /v1/models lists MODEL."""

    def __init__(self, budget: float, calls: Path) -> None:
        self.budget = budget
        self.spent = 0.0
        self.lock = threading.Lock()
        self.calls = calls
        key = os.environ["OPENAI_API_KEY"]
        self.upstream = httpx.Client(
            base_url=OPENAI,
            timeout=UPSTREAM_TIMEOUT,
            headers={"Authorization": f"Bearer {key}"},
        )

    def answer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            if self.spent >= self.budget:
                spent = {"message": f"The eval's budget, ${self.budget:.2f}, is spent."}
                return HTTPStatus.PAYMENT_REQUIRED, {"error": spent}
        started = time.monotonic()
        streamed = {**body, "stream": True, "stream_options": {"include_usage": True}}
        parts, finish, usage = [], "stop", {}
        with self.upstream.stream("POST", "/chat/completions", json=streamed) as reply:
            if reply.status_code != HTTPStatus.OK:
                reply.read()
                log.warning("relay.refused", status=reply.status_code, body=reply.text)
                return reply.status_code, reply.json()
            for line in reply.iter_lines():
                data = line.removeprefix(STREAM_DATA)
                if data == line or data == STREAM_DONE:
                    continue
                chunk = json.loads(data)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    parts.append(choice["delta"].get("content") or "")
                    finish = choice.get("finish_reason") or finish
        cost = priced(body["model"], usage)
        with self.lock:
            self.spent += cost
            spent = self.spent
        seconds = round(time.monotonic() - started, 1)
        with self.calls.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"usage": usage, "cost": cost, "seconds": seconds}))
            file.write("\n")
        log.info("relay.call", cost=round(cost, 4), spent=round(spent, 4), s=seconds)
        message = {"role": "assistant", "content": "".join(parts)}
        return HTTPStatus.OK, {
            "id": f"relayed-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {**usage, "cost": cost},
        }

    def serve(self) -> ThreadingHTTPServer:
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    self.reply(*relay.answer(body))
                except httpx.HTTPError as error:
                    log.warning("relay.failed", error=repr(error))
                    failed = {"error": {"message": f"The relay failed: {error!r}"}}
                    self.reply(HTTPStatus.BAD_GATEWAY, failed)

            def do_GET(self) -> None:
                listed = {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
                self.reply(HTTPStatus.OK, listed)

            def reply(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        server = ThreadingHTTPServer(("127.0.0.1", RELAY_PORT), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


def priced(model: str, usage: dict[str, Any]) -> float:
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    tokens = Usage(
        input_tokens=usage.get("prompt_tokens") or 0,
        cache_read_tokens=cached,
        output_tokens=usage.get("completion_tokens") or 0,
    )
    return float(calc_price(tokens, model, provider_api_url=OPENAI).total_price)


class App:
    """The app of the checkout *arm*, serving a fresh Library on *port*, from a home of its
    own in *folder*, with the relay as its one model server."""

    def __init__(self, arm: Path, port: int, folder: Path) -> None:
        self.library = folder / "library.sqlite"
        home = folder / "home"
        home.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if k not in KEY_NAMES}
        command = [arm / ".venv/bin/deep-reasoning", "--no-browser"]
        command += ["--library", self.library, "--port", str(port)]
        with (folder / "app.log").open("w") as output:
            self.process = subprocess.Popen(
                command, env=env | {"HOME": str(home)}, stdout=output, stderr=output
            )
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60
        )
        self.started()
        relay = {"name": RELAY, "base_url": f"http://127.0.0.1:{RELAY_PORT}/v1"}
        self.call("POST", "/api/servers", json=relay | {"key": RELAY_KEY})

    def started(self) -> None:
        until = time.monotonic() + START_S
        while time.monotonic() < until:
            try:
                self.http.get("/api/chats")
                return
            except httpx.TransportError:
                time.sleep(POLL_S)
        raise RuntimeError("the app didn't start")

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)
        self.http.close()

    def call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json() if response.content else None

    def panel(self) -> dict[str, Any]:
        return self.call("GET", "/api/library")

    def set_up(self, how: str, name: str, fields: dict[str, Any]) -> None:
        text = yaml.safe_dump(fields, sort_keys=False)
        if how == "add":
            self.call("POST", "/api/namespaces", json={"name": name, "yaml": text})
            return
        [was] = [
            each["yaml"] for each in self.panel()["namespaces"] if each["name"] == name
        ]
        self.call("PUT", f"/api/namespaces/{name}", json={"yaml": text, "was": was})

    def chat(self, namespace: str, folder: Path) -> str:
        chat = self.call("POST", "/api/chats")["id"]
        pick = {"namespace": namespace, "folder": str(folder)}
        pick["model"] = {"provider": RELAY, "name": MODEL}
        self.call("PATCH", f"/api/chats/{chat}", json=pick)
        return chat

    def ask(self, chat: str, prompt: str, namespace: str) -> Asked:
        """Run *prompt* in *chat* to its end, stopping it past the caps."""
        run = self.call("POST", f"/api/chats/{chat}/runs", json={"prompt": prompt})[
            "run"
        ]
        started, stopping = time.monotonic(), False
        while True:
            time.sleep(POLL_S)
            events = self.events(run)
            if events and events[-1]["kind"] == "turn.end":
                break
            over = sum(e.get("cost") or 0 for e in events if e["kind"] == "usage")
            late = time.monotonic() - started > RUN_CAP_S
            if (over > RUN_CAP_USD or late) and not stopping:
                log.warning("eval.stopping", run=run, cost=over, late=late)
                self.http.post(f"/api/runs/{run}/stop")
                stopping = True
        end = events[-1]
        return Asked(
            prompt=prompt,
            namespace=namespace,
            answer=str(
                end.get("shown") or end.get("answer") or end.get("detail") or ""
            ),
            outcome=end["outcome"],
            cost=end.get("cost") or 0.0,
            seconds=end.get("seconds") or 0.0,
            cells=sum(e["kind"] == "cell.end" for e in events),
            started=[e["namespace"] for e in events if e["kind"] == "agent.start"],
            changes=[e for e in events if e["kind"] == "library.change"],
            codes=[e["code"] for e in events if e["kind"] == "cell.end"],
            pages=sum(e["kind"] == "page.open" for e in events),
        )

    def events(self, run: str) -> list[dict[str, Any]]:
        uri = f"file:{self.library}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            rows = connection.execute(
                "SELECT data FROM events WHERE run = ? ORDER BY seq", (run,)
            )
            return [json.loads(data) for (data,) in rows]

    def outcome(self, asked: list[Asked], seeded: set[str]) -> Outcome:
        panel = self.panel()
        namespaces = {
            each["name"]: {
                "fields": yaml.safe_load(each["yaml"]) or {},
                "examples": [
                    {key: example[key] for key in ("name", "yaml", "problems")}
                    for example in each["decompositions"]
                ],
            }
            for each in panel["namespaces"]
        }
        tools = {
            each["name"]: {"source": each["source"], "granted_in": each["granted_in"]}
            for each in panel["tools"]
            if each.get("source")
        }
        return Outcome(asked, namespaces, tools, seeded)


def run_case(
    arm: str,
    checkout: Path,
    case: Case,
    rep: int,
    out: Path,
    ports: Queue,
    relay: Relay,
) -> dict[str, Any] | None:
    """Run *case* on the app of *checkout*, unless what it may cost would pass the
    budget; its result, also added to OUT/results.jsonl."""
    if relay.spent + RUN_CAP_USD * len(case.asks) > relay.budget:
        log.warning("eval.not_launched", arm=arm, case=case.name, spent=relay.spent)
        return None
    folder = out / arm / f"{case.name}-{rep}"
    data = folder / DATA
    write_data_folder(data)
    port = ports.get()
    app = App(checkout, port, folder)
    try:
        for how, name, fields in case.setup:
            app.set_up(how, name, fields)
        seeded = {each["name"] for each in app.panel()["namespaces"]}
        asked, chat = [], None
        for ask in case.asks:
            outcome = app.outcome(asked, seeded)
            namespace = ask.namespace
            if callable(namespace):
                namespace = namespace(outcome)
            if namespace is None:
                break
            if chat is None or namespace != asked[-1].namespace:
                chat = app.chat(namespace, data)
            asked.append(app.ask(chat, ask.prompt, namespace))
        outcome = app.outcome(asked, seeded)
    finally:
        app.close()
        ports.put(port)
    result = judged(
        {
            "arm": arm,
            "case": case.name,
            "rep": rep,
            "cost": sum(each.cost for each in asked),
            "seconds": sum(each.seconds for each in asked),
            "cells": sum(each.cells for each in asked),
            "asked": [asdict(each) for each in asked],
            "namespaces": outcome.namespaces,
            "tools": outcome.tools,
            "seeded": sorted(seeded),
        }
    )
    with (out / "results.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(result) + "\n")
    problems = result["problems"]
    log.info(
        "eval.case",
        arm=arm,
        case=case.name,
        rep=rep,
        right=not problems,
        problems=problems,
        cost=round(result["cost"], 4),
    )
    return result


def judged(result: dict[str, Any]) -> dict[str, Any]:
    """*result* with its case's judgement of what it holds: right, and the problems."""
    [case] = [each for each in CASES if each.name == result["case"]]
    asked = [Asked(**each) for each in result["asked"]]
    outcome = Outcome(
        asked, result["namespaces"], result["tools"], set(result["seeded"])
    )
    problems = case.judge(outcome)
    if len(asked) < len(case.asks):
        problems.append("a follow-up had nowhere to go")
    return result | {"right": not problems, "problems": problems}


def report(results: list[dict[str, Any]], arms: list[str]) -> str:
    """The Markdown table: per case and arm, right of runs, mean cost, time and cells."""
    head = "| case | " + " | ".join(f"{arm}: right, $, s, cells" for arm in arms) + " |"
    lines = [head, "|---" * (len(arms) + 1) + "|"]
    ran = {each["case"] for each in results}
    for case in [*(each.name for each in CASES if each.name in ran), "total"]:
        cells = []
        for arm in arms:
            found = [
                each
                for each in results
                if each["arm"] == arm and case in (each["case"], "total")
            ]
            cells.append(summary(found))
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def summary(found: list[dict[str, Any]]) -> str:
    if not found:
        return "-"
    right = sum(each["right"] for each in found)
    cost = mean(each["cost"] for each in found)
    seconds = mean(each["seconds"] for each in found)
    cells = mean(each["cells"] for each in found)
    return f"{right}/{len(found)}, {cost:.3f}, {seconds:.0f}, {cells:.1f}"


def arm_of(text: str) -> tuple[str, Path]:
    name, _, path = text.partition("=")
    return name, Path(path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", type=arm_of, action="append", default=[])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--budget", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rejudge", type=Path, nargs="+", help="judge these results.jsonl afresh"
    )
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    # Importing deep_reasoner quiets structlog to warnings; the eval's lines are info.
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO)
    )
    if args.rejudge:
        rejudge(args.rejudge, args.out)
        return
    cases = [case for case in CASES if not args.cases or case.name in args.cases]
    args.out.mkdir(parents=True, exist_ok=True)
    relay = Relay(args.budget, args.out / "calls.jsonl")
    server = relay.serve()
    ports = Queue()
    for port in APP_PORTS:
        ports.put(port)
    jobs = [
        (arm, checkout, case, rep)
        for rep in range(1, args.reps + 1)
        for case in cases
        for arm, checkout in args.arm
    ]
    with ThreadPoolExecutor(len(APP_PORTS)) as pool:
        running = [pool.submit(run_case, *job, args.out, ports, relay) for job in jobs]
        results = []
        for each in running:
            try:
                result = each.result()
            except Exception:
                log.exception("eval.case_failed")
                continue
            if result is not None:
                results.append(result)
    server.shutdown()
    table = report(results, [arm for arm, _ in args.arm])
    (args.out / "report.md").write_text(table, encoding="utf-8")
    log.info(
        "eval.done", spent=round(relay.spent, 4), report=str(args.out / "report.md")
    )


def rejudge(files: list[Path], out: Path) -> None:
    """Judge the results in *files* afresh, writing them and their table to *out*."""
    results = [
        judged(json.loads(line))
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
    ]
    out.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(each) + "\n" for each in results)
    (out / "results.jsonl").write_text(lines, encoding="utf-8")
    arms = list(dict.fromkeys(each["arm"] for each in results))
    (out / "report.md").write_text(report(results, arms), encoding="utf-8")
    log.info("eval.rejudged", results=len(results), report=str(out / "report.md"))


if __name__ == "__main__":
    main()
