"""A live eval of the built-in librarian, root and historian: paid, run by hand, never by
pytest.

Each case (scripts/librarian_cases.py) runs on a fresh Library that the app under test
seeds, with a data folder of its own like a user's (a sales CSV, a novel's chapters,
meeting notes, a rota): it sets up what it needs through the panel's API, asks one
plain-English request in a librarian chat (or a root one) and, where the point is to use
what was built, a follow-up in the helper built; then judges the stored Library and the
answers. Each arm is a checkout whose .venv runs the app; the arms' runs interleave.

The model is reached through a relay on 127.0.0.1 that streams each call to OpenAI (this
sandbox's proxy cuts a call that sends nothing for about 30 s) and answers it whole,
priced by genai-prices. Nothing passes --budget: a case starts only once the most its
runs may cost (--run-cap each) is set aside, and the relay sends a call only while what
is spent, with the most every call going may cost, leaves room for it; a run past
--run-cap is stopped. Results go to OUT/results.jsonl as each case ends, the table to
OUT/report.md, and each invocation's Libraries and data to a folder of its own in OUT.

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
# After a Stop, how long a run may take to end before the case gives up on it.
STOP_GRACE_S = 60
APP_TIMEOUT_S = 60
EXIT_S = 30
UPSTREAM_CONNECT_S = 30
UPSTREAM_READ_S = 300
# Each call's reply is cut at this many tokens (the most seen was 1,420), so what a call
# may cost is known before it is sent: its prompt at this many characters a token, all
# uncached, and a reply this long.
MOST_REPLY_TOKENS = 4000
CHARS_PER_TOKEN = 3
# Keys the app would find in the shell: none reaches it, so every call goes to the relay.
KEY_NAMES = {vendor.key_env for vendor in VENDORS} | {"ANTHROPIC_API_KEY"}
DATA = "data"
STREAM_DATA = "data: "
STREAM_DONE = "[DONE]"
STUCK = "stuck"
APP_EXITED = "app exited"
STOPPED_OR_ENDED = {HTTPStatus.OK, HTTPStatus.CONFLICT}
# Each invocation's Libraries and data folders, named by when it began.
RUNS_FOLDER = "runs-%Y%m%d-%H%M%S"


class Relay:
    """POST /v1/chat/completions, each call streamed to OpenAI and answered whole, with
    its cost in usage, never past *budget* dollars; GET /v1/models lists MODEL."""

    def __init__(self, budget: float, calls: Path) -> None:
        self.budget = budget
        # What finished calls cost, the most the calls going may, and what running cases
        # have set aside.
        self.spent = 0.0
        self.in_flight = 0.0
        self.reserved = 0.0
        self.lock = threading.Lock()
        self.calls = calls
        key = os.environ["OPENAI_API_KEY"]
        self.upstream = httpx.Client(
            base_url=OPENAI,
            timeout=httpx.Timeout(UPSTREAM_CONNECT_S, read=UPSTREAM_READ_S),
            headers={"Authorization": f"Bearer {key}"},
        )

    def reserve(self, amount: float) -> bool:
        """Set *amount* aside for a case, unless that would pass the budget."""
        with self.lock:
            if self.spent + self.reserved + amount > self.budget:
                return False
            self.reserved += amount
            return True

    def release(self, amount: float) -> None:
        with self.lock:
            self.reserved -= amount

    def answer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        given = body.get("max_completion_tokens") or body.get("max_tokens")
        longest = min(given or MOST_REPLY_TOKENS, MOST_REPLY_TOKENS)
        most = priced(body["model"], prompt_tokens(body), longest)
        with self.lock:
            if self.spent + self.in_flight + most > self.budget:
                spent = {"message": f"The eval's budget, ${self.budget:.2f}, is spent."}
                return HTTPStatus.PAYMENT_REQUIRED, {"error": spent}
            self.in_flight += most
        started = time.monotonic()
        streamed = {key: value for key, value in body.items() if key != "max_tokens"}
        streamed |= {
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": longest,
        }
        parts, finish, usage, billed = [], "stop", {}, True
        try:
            with self.upstream.stream(
                "POST", "/chat/completions", json=streamed
            ) as reply:
                if reply.status_code != HTTPStatus.OK:
                    billed = False
                    reply.read()
                    log.warning(
                        "relay.refused", status=reply.status_code, body=reply.text
                    )
                    return reply.status_code, error_body(reply)
                for line in reply.iter_lines():
                    data = line.removeprefix(STREAM_DATA)
                    if data == line or data == STREAM_DONE:
                        continue
                    chunk = json.loads(data)
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        parts.append(choice["delta"].get("content") or "")
                        finish = choice.get("finish_reason") or finish
        finally:
            cost = self.counted(body, usage, parts, billed, most, started)
        message = {"role": "assistant", "content": "".join(parts)}
        return HTTPStatus.OK, {
            "id": f"relayed-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {**usage, "cost": cost},
        }

    def counted(
        self,
        body: dict[str, Any],
        usage: dict[str, Any],
        parts: list[str],
        billed: bool,
        most: float,
        started: float,
    ) -> float:
        """What a call cost, now it has ended, added to what is spent: its usage priced,
        or, for one cut off before its usage came, its prompt and what it replied priced
        from their length; none for one OpenAI refused."""
        if usage:
            cost = priced_usage(body["model"], usage)
        elif billed:
            replied = len("".join(parts)) // CHARS_PER_TOKEN
            cost = priced(body["model"], prompt_tokens(body), replied)
        else:
            cost = 0.0
        with self.lock:
            self.in_flight -= most
            self.spent += cost
            spent = self.spent
        seconds = round(time.monotonic() - started, 1)
        line = {
            "usage": usage,
            "cost": cost,
            "seconds": seconds,
            "estimated": billed and not usage,
        }
        with self.calls.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
        log.info("relay.call", cost=round(cost, 4), spent=round(spent, 4), s=seconds)
        return cost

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


def error_body(reply: httpx.Response) -> dict[str, Any]:
    """OpenAI's error as it sent it, or its text as one when it isn't JSON."""
    try:
        return reply.json()
    except ValueError:
        return {"error": {"message": reply.text}}


def prompt_tokens(body: dict[str, Any]) -> int:
    """The most tokens a call's messages may be."""
    return len(json.dumps(body["messages"])) // CHARS_PER_TOKEN


def priced(model: str, prompt: int, reply: int) -> float:
    tokens = Usage(input_tokens=prompt, output_tokens=reply)
    return float(calc_price(tokens, model, provider_api_url=OPENAI).total_price)


def priced_usage(model: str, usage: dict[str, Any]) -> float:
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
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=APP_TIMEOUT_S
        )
        try:
            self.started()
            relay = {"name": RELAY, "base_url": f"http://127.0.0.1:{RELAY_PORT}/v1"}
            self.call("POST", "/api/servers", json=relay | {"key": RELAY_KEY})
        except BaseException:
            self.close()
            raise

    def started(self) -> None:
        until = time.monotonic() + START_S
        while time.monotonic() < until and self.process.poll() is None:
            try:
                self.http.get("/api/chats")
                return
            except httpx.TransportError:
                time.sleep(POLL_S)
        raise RuntimeError("the app didn't start")

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=EXIT_S)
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

    def ask(self, chat: str, prompt: str, namespace: str, run_cap: float) -> Asked:
        """Run *prompt* in *chat* to its end, stopping it past the caps; a run still
        going STOP_GRACE_S after its Stop, or whose app exited, is given up as such."""
        run = self.call("POST", f"/api/chats/{chat}/runs", json={"prompt": prompt})[
            "run"
        ]
        started, stopped = time.monotonic(), None
        while True:
            time.sleep(POLL_S)
            events = self.events(run)
            if events and events[-1]["kind"] == "turn.end":
                return as_asked(
                    prompt, namespace, events, events[-1]["outcome"], started
                )
            if self.process.poll() is not None:
                return as_asked(prompt, namespace, events, APP_EXITED, started)
            if stopped is not None and time.monotonic() - stopped > STOP_GRACE_S:
                return as_asked(prompt, namespace, events, STUCK, started)
            cost = run_cost(events)
            late = time.monotonic() - started > RUN_CAP_S
            if (cost > run_cap or late) and stopped is None:
                log.warning("eval.stopping", run=run, cost=cost, late=late)
                response = self.http.post(f"/api/runs/{run}/stop")
                if response.status_code not in STOPPED_OR_ENDED:
                    log.warning("eval.stop_refused", run=run, said=response.text)
                stopped = time.monotonic()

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


def run_cost(events: list[dict[str, Any]]) -> float:
    return sum(e.get("cost") or 0 for e in events if e["kind"] == "usage")


def as_asked(
    prompt: str,
    namespace: str,
    events: list[dict[str, Any]],
    outcome: str,
    started: float,
) -> Asked:
    """A request as its run's *events* show it, ended with *outcome*."""
    end = events[-1] if events and events[-1]["kind"] == "turn.end" else {}
    return Asked(
        prompt=prompt,
        namespace=namespace,
        answer=str(end.get("shown") or end.get("answer") or end.get("detail") or ""),
        outcome=outcome,
        cost=end.get("cost") or run_cost(events),
        seconds=end.get("seconds") or round(time.monotonic() - started, 1),
        cells=sum(e["kind"] == "cell.end" for e in events),
        started=[e["namespace"] for e in events if e["kind"] == "agent.start"],
        changes=[e for e in events if e["kind"] == "library.change"],
        codes=[e["code"] for e in events if e["kind"] == "cell.end"],
        pages=sum(e["kind"] == "page.open" for e in events),
    )


def run_case(
    arm: str,
    checkout: Path,
    case: Case,
    rep: int,
    out: Path,
    ports: Queue,
    relay: Relay,
    run_cap: float,
) -> dict[str, Any] | None:
    """Run *case* on the app of *checkout* once the most it may cost is set aside, its
    Library and data in a folder of this invocation's; its result, also added to
    OUT/results.jsonl."""
    most = run_cap * len(case.asks)
    if not relay.reserve(most):
        log.warning("eval.not_launched", arm=arm, case=case.name, spent=relay.spent)
        return None
    try:
        result = judged(asked_in_app(arm, checkout, case, rep, out, ports, run_cap))
    finally:
        relay.release(most)
    with (out.parent / "results.jsonl").open("a", encoding="utf-8") as file:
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


def asked_in_app(
    arm: str,
    checkout: Path,
    case: Case,
    rep: int,
    runs: Path,
    ports: Queue,
    run_cap: float,
) -> dict[str, Any]:
    """*case*'s requests run on an app of its own, and the Library after them."""
    folder = runs / arm / f"{case.name}-{rep}"
    data = folder / DATA
    write_data_folder(data)
    port = ports.get()
    app = None
    try:
        app = App(checkout, port, folder)
        for how, name, fields in case.setup:
            app.set_up(how, name, fields)
        seeded = {each["name"] for each in app.panel()["namespaces"]}
        asked, chat = [], None
        for ask in case.asks:
            namespace = ask.namespace
            if callable(namespace):
                namespace = namespace(app.outcome(asked, seeded))
            if namespace is None:
                break
            if chat is None or namespace != asked[-1].namespace:
                chat = app.chat(namespace, data)
            asked.append(app.ask(chat, ask.prompt, namespace, run_cap))
        outcome = app.outcome(asked, seeded)
    finally:
        if app is not None:
            app.close()
        ports.put(port)
    return {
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
    parser.add_argument("--run-cap", type=float, default=RUN_CAP_USD)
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
    runs = args.out / time.strftime(RUNS_FOLDER)
    runs.mkdir(parents=True)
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
        running = [
            pool.submit(run_case, *job, runs, ports, relay, args.run_cap)
            for job in jobs
        ]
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
