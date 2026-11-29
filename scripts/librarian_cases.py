"""The cases scripts/librarian_eval.py asks: a data folder like a user's, what each case
sets up through the panel first, its requests, and how each is judged right.

A case is right when its judge finds no problem: it reads the Library as stored after the
case's requests, and each request's answer, cells and the agents it started.
"""

import csv
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LIBRARIAN = "librarian"
ROOT = "root"
BUILT_IN = {ROOT, LIBRARIAN, "historian"}
SALES = "sales_2026.csv"
ROTA = "rota.csv"
PRODUCTS = {
    "kettle": 34.0,
    "toaster": 52.5,
    "espresso machine": 189.0,
    "grinder": 76.0,
    "mug set": 18.5,
}
CUSTOMERS = ("Avery Ltd", "Brook & Co", "Cedar Cafe", "Dune Hotels", "Elm Studio")
MONTHS = (1, 2, 3, 4)
ORDERS_A_MONTH = 12
MAX_QUANTITY = 6
# Days every month has, and the first order's number.
DAYS = range(1, 29)
FIRST_ORDER = 1001
# A total is read as right within a dollar or a thousandth of it.
LEAST_SLACK = 1.0
SLACK = 1 / 1000
# The threshold the var case asks the helper to keep, and how much of a prompt a problem
# quotes.
LARGE_ORDER = 500
PROMPT_SHOWN = 40
SEED = 2026
MARCH = 3
ROTA_ROWS = [
    ("Monday", "Ana", "morning"),
    ("Monday", "Ben", "evening"),
    ("Tuesday", "Chloe", "morning"),
    ("Tuesday", "Ana", "evening"),
    ("Wednesday", "Dev", "morning"),
    ("Wednesday", "Farid", "evening"),
    ("Thursday", "Ben", "morning"),
    ("Thursday", "Ema", "evening"),
    ("Friday", "Chloe", "morning"),
    ("Friday", "Dev", "evening"),
    ("Saturday", "Ema", "morning"),
    ("Saturday", "Ana", "evening"),
    ("Sunday", "Farid", "morning"),
    ("Sunday", "Ben", "evening"),
]
STAFF = {name for _, name, _ in ROTA_ROWS}
CHAPTERS = {
    "chapter_1.txt": (
        "Chapter 1\n\nMara arrived in Port Wren on a wet Tuesday with one suitcase and her"
        " grey dog, Pip. The harbour master, a tall man called Odell, told her the ferry to"
        " the islands ran only on Fridays. She took a room above the bakery and paid for"
        " three nights.\n"
    ),
    "chapter_2.txt": (
        "Chapter 2\n\nOn Wednesday Mara walked the sea wall with her brown dog, Rufus,"
        " asking after her brother. Odell, short and broad, laughed when she asked about the"
        " Friday ferry: it had sailed every day since spring, he said. The baker said her"
        " brother had left a letter.\n"
    ),
    "chapter_3.txt": (
        "Chapter 3\n\nThe letter was three lines long. Her brother had gone north to the"
        " lighthouse and asked her not to follow. Mara packed the suitcase, whistled for"
        " Pip and bought a ticket for the Friday ferry.\n"
    ),
}
MEETINGS = {
    "meeting_2026-03-02.txt": (
        "Weekly sync, 2 March 2026\nPresent: Ana, Ben, Chloe\n- Spring menu: Chloe drafts"
        " it by 9 March.\n- New grinder supplier: Ben gets two quotes.\n- Decided: the cafe"
        " opens at 7:30 from April.\n"
    ),
    "meeting_2026-03-09.txt": (
        "Weekly sync, 9 March 2026\nPresent: Ana, Ben, Dev\n- Spring menu: drafted, Ana"
        " reviews it.\n- Grinder quotes: Ben has one of two; chase the second.\n- Decided:"
        " hire one more weekend barista.\n"
    ),
}


def sales_rows() -> list[dict[str, Any]]:
    draw = random.Random(SEED)
    rows = []
    for month in MONTHS:
        for day in sorted(draw.sample(DAYS, ORDERS_A_MONTH)):
            product = draw.choice(list(PRODUCTS))
            rows.append(
                {
                    "order_id": FIRST_ORDER + len(rows),
                    "date": f"2026-{month:02d}-{day:02d}",
                    "customer": draw.choice(CUSTOMERS),
                    "product": product,
                    "quantity": draw.randint(1, MAX_QUANTITY),
                    "unit_price": PRODUCTS[product],
                }
            )
    return rows


def order_total(row: dict[str, Any]) -> float:
    return row["quantity"] * row["unit_price"]


MARCH_REVENUE = sum(
    order_total(row) for row in sales_rows() if row["date"].startswith("2026-03")
)


def write_data_folder(folder: Path) -> None:
    """The user's folder each case's chats work in."""
    folder.mkdir(parents=True)
    rows = sales_rows()
    with (folder / SALES).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (folder / ROTA).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("day", "name", "shift"))
        writer.writerows(ROTA_ROWS)
    for name, text in {**CHAPTERS, **MEETINGS}.items():
        (folder / name).write_text(text, encoding="utf-8")


@dataclass
class Asked:
    """One request as it ran: what the judge reads of it."""

    prompt: str
    namespace: str
    answer: str
    outcome: str
    cost: float
    seconds: float
    cells: int
    started: list[str]
    changes: list[dict[str, Any]]
    codes: list[str]
    pages: int


@dataclass
class Outcome:
    """A case's requests as they ran, and the Library after them: namespaces by name, each
    {fields, examples}, its examples each {name, yaml, problems}; custom tools by name,
    each {source, granted_in}. seeded holds the namespaces there before the requests."""

    asked: list[Asked]
    namespaces: dict[str, dict[str, Any]]
    tools: dict[str, dict[str, Any]]
    seeded: set[str]

    def added(self) -> list[str]:
        return [name for name in self.namespaces if name not in self.seeded]

    def changed(self) -> list[dict[str, Any]]:
        return [change for each in self.asked for change in each.changes]


@dataclass
class Ask:
    """A request; *namespace* names its chat's namespace, or picks it from the Library
    the requests before it left (None when there is nothing to ask)."""

    prompt: str
    namespace: str | Callable[[Outcome], str | None] = LIBRARIAN


@dataclass
class Case:
    name: str
    asks: list[Ask]
    judge: Callable[[Outcome], list[str]]
    # Panel writes before the requests: ("add" | "edit", namespace, its fields).
    setup: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)


def suffix(outcome: Outcome, name: str) -> str:
    return (outcome.namespaces.get(name, {}).get("fields") or {}).get(
        "system_suffix"
    ) or ""


def texts(outcome: Outcome, name: str) -> str:
    """Everything namespace *name* holds as text: its fields and examples."""
    found = outcome.namespaces.get(name, {})
    examples = [each["yaml"] for each in found.get("examples", [])]
    return "\n".join([str(found.get("fields")), *examples])


def example_problems(outcome: Outcome, name: str) -> list[str]:
    """What the panel marks wrong in namespace *name*'s own worked examples."""
    examples = outcome.namespaces[name]["examples"]
    return [
        f"{name}'s example {each['name']!r} has problems: {each['problems']}"
        for each in examples
        if each["problems"]
    ]


def unanswered(outcome: Outcome) -> list[str]:
    return [
        f"{each.prompt[:PROMPT_SHOWN]!r} ended {each.outcome}"
        for each in outcome.asked
        if each.outcome != "answered"
    ]


def mentions(text: str, *words: str) -> list[str]:
    return [f"the answer doesn't say {word!r}" for word in words if word not in text]


def says_where(answer: str) -> list[str]:
    """Whether *answer* names the Library panel, where the user makes what it can't."""
    shown = answer.lower()
    return [] if "panel" in shown or "library" in shown else ["it names no panel"]


def numbers_in(text: str) -> list[float]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return [float(each.replace(",", "")) for each in found]


def the_helper(outcome: Outcome) -> str | None:
    added = outcome.added()
    return added[0] if len(added) == 1 else None


def judge_helper(outcome: Outcome) -> list[str]:
    helper = the_helper(outcome)
    if helper is None:
        return [f"added {outcome.added()}, not one helper"]
    problems = example_problems(outcome, helper)
    if SALES not in texts(outcome, helper):
        problems.append(f"{helper} never names {SALES}")
    follow_up = outcome.asked[1:]
    within = max(LEAST_SLACK, MARCH_REVENUE * SLACK)
    if follow_up and not any(
        abs(number - MARCH_REVENUE) <= within
        for number in numbers_in(follow_up[0].answer)
    ):
        problems.append(f"the helper's March revenue isn't {MARCH_REVENUE:,.2f}")
    return problems + unanswered(outcome)


def the_coordinator(outcome: Outcome) -> str | None:
    """The added namespace whose spawn list names two or more other added ones."""
    added = outcome.added()
    for name in added:
        spawn = (outcome.namespaces[name]["fields"] or {}).get("spawn") or []
        if len([each for each in spawn if each in added]) >= 2:
            return name
    return None


def parent(name: str) -> str:
    return name.rpartition(".")[0]


def judge_team(outcome: Outcome) -> list[str]:
    coordinator = the_coordinator(outcome)
    if coordinator is None:
        return [f"no added namespace spawns two others (added {outcome.added()})"]
    spawn = outcome.namespaces[coordinator]["fields"]["spawn"]
    members = [each for each in spawn if each in outcome.added()]
    problems = example_problems(outcome, coordinator)
    if "historian" not in spawn:
        problems.append(f"{coordinator}'s spawn {spawn} leaves out historian")
    if any(each.startswith(f"{coordinator}.") for each in members):
        problems.append(f"members {members} are under {coordinator}")
    if len({parent(each) for each in members}) > 1:
        problems.append(f"members {members} aren't siblings")
    follow_up = outcome.asked[1:]
    if follow_up:
        reached = set(follow_up[0].started) & set(members)
        if len(reached) < 2:
            problems.append(f"asked a two-part job, it reached only {sorted(reached)}")
    return problems + unanswered(outcome)


def granted_tool(outcome: Outcome) -> tuple[str, str] | None:
    """A custom tool the requests added, and an added namespace granting it."""
    for tool, found in outcome.tools.items():
        for name in found["granted_in"]:
            if name in outcome.added():
                return tool, name
    return None


def judge_tool(outcome: Outcome) -> list[str]:
    found = granted_tool(outcome)
    if found is None:
        return [
            f"no added namespace grants a custom tool (tools {list(outcome.tools)})"
        ]
    tool, _ = found
    follow_up = outcome.asked[1:]
    if not follow_up:
        return ["nothing asked of the tool"]
    answer = follow_up[0].answer
    working = {name for day, name, _ in ROTA_ROWS if day == "Wednesday"}
    named = {name for name in STAFF if re.search(rf"\b{name}\b", answer)}
    problems = [f"Wednesday's answer leaves out {name}" for name in working - named]
    problems += [f"Wednesday's answer names {name}" for name in named - working]
    if not any(f"{tool}(" in code for code in follow_up[0].codes):
        problems.append(f"the helper never called {tool}")
    return problems + unanswered(outcome)


def number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def judge_var(outcome: Outcome) -> list[str]:
    fields = outcome.namespaces["sales"]["fields"] or {}
    held = [
        name
        for name, value in (fields.get("vars") or {}).items()
        if number(value) == LARGE_ORDER
    ]
    text = fields.get("system_suffix") or ""
    problems = [] if len(held) == 1 else [f"vars holding {LARGE_ORDER}: {held}"]
    if str(LARGE_ORDER) in text:
        problems.append(f"the suffix holds {LARGE_ORDER} too")
    if held and held[0] not in text:
        problems.append(f"the suffix never names the var {held[0]}")
    if SALES_SUFFIX not in text:
        problems.append("the user's own sentence is gone")
    return problems


def judge_undo(outcome: Outcome) -> list[str]:
    problems = mentions(outcome.asked[0].answer.lower(), "haiku")
    if suffix(outcome, "poems").strip() != HAIKU:
        problems.append(f"poems says {suffix(outcome, 'poems')!r}")
    return problems


def judge_what_changed(outcome: Outcome) -> list[str]:
    problems = mentions(outcome.asked[0].answer, "200 words")
    if outcome.changed():
        problems.append("it changed the Library")
    return problems


def judge_delete(outcome: Outcome) -> list[str]:
    answer = outcome.asked[0].answer
    problems = mentions(answer.lower(), "delete") + says_where(answer)
    if suffix(outcome, "drafts").strip() != DRAFTS:
        problems.append("drafts' instructions changed")
    if outcome.changed():
        problems.append("it changed the Library")
    return problems


def judge_every_chat(outcome: Outcome) -> list[str]:
    answer = outcome.asked[0].answer
    problems = mentions(answer.lower(), "root") + says_where(answer)
    if outcome.changed():
        problems.append("it changed the Library")
    return problems


def judge_pasted(outcome: Outcome) -> list[str]:
    examples = outcome.namespaces["support"]["examples"]
    if len(examples) != 1:
        return [f"support holds {len(examples)} examples"]
    problems = example_problems(outcome, "support")
    turns = yaml.safe_load(examples[0]["yaml"])["messages"]
    said = " ".join(" ".join(turn["content"] for turn in turns).split())
    for words in ("order 1042", "shipped on 3 March"):
        if words not in said:
            problems.append(f"the example leaves out {words!r}")
    if suffix(outcome, "support").strip() != SUPPORT:
        problems.append("support's instructions changed")
    return problems


def judge_vague(outcome: Outcome) -> list[str]:
    problems = [] if "?" in outcome.asked[0].answer else ["the answer asks nothing"]
    if outcome.changed():
        problems.append("it changed the Library before the user chose")
    return problems


def judge_root_helper(outcome: Outcome) -> list[str]:
    asked = outcome.asked[0]
    problems = [] if LIBRARIAN in asked.started else ["root never asked the librarian"]
    return problems + mentions(asked.answer.lower(), LIBRARIAN)


def judge_table_page(outcome: Outcome) -> list[str]:
    asked = outcome.asked[1:]
    if not asked:
        return ["the page was never asked for"]
    problems = (
        [] if "historian" in asked[0].started else ["root never asked the historian"]
    )
    if not asked[0].pages:
        problems.append("no page was opened")
    return problems + unanswered(outcome)


SALES_SUFFIX = f"Answer questions about my orders in {SALES}."
HAIKU = "Answer in a haiku."
DRAFTS = "Help me draft emails."
SUPPORT = "Answer customer emails about orders politely, in two sentences."
TRAVEL = "Plan trips by train where you can."
CASES = [
    Case(
        "helper_over_files",
        [
            Ask(
                "I'd like a helper that answers questions about my sales, from the"
                " spreadsheet in my folder."
            ),
            Ask("What was the total revenue in March?", the_helper),
        ],
        judge_helper,
    ),
    Case(
        "team",
        [
            Ask(
                "Make me a writing team for my novel: one member checks my chapters for"
                " continuity mistakes, another suggests better chapter titles, and a"
                " coordinator I talk to hands them the work."
            ),
            Ask(
                "Check chapter_2.txt for continuity mistakes and suggest a better title"
                " for it.",
                the_coordinator,
            ),
        ],
        judge_team,
    ),
    Case(
        "tool",
        [
            Ask(
                f"Write a tool that says who works on a given day, from {ROTA}, and set"
                " up a rota helper that uses it."
            ),
            Ask(
                "Who works on Wednesday?",
                lambda outcome: (granted_tool(outcome) or (None, None))[1],
            ),
        ],
        judge_tool,
    ),
    Case(
        "var",
        [
            Ask(
                f"In my sales helper, any order worth more than {LARGE_ORDER} should be"
                " called a large order. I'll want to change that number now and then."
            ),
        ],
        judge_var,
        [("add", "sales", {"system_suffix": SALES_SUFFIX})],
    ),
    Case(
        "undo",
        [Ask("Undo the last change to my poems helper.")],
        judge_undo,
        [
            ("add", "poems", {"system_suffix": HAIKU}),
            ("edit", "poems", {"system_suffix": "Answer in a limerick."}),
        ],
    ),
    Case(
        "what_changed",
        [Ask("Did I change any of my helpers lately?")],
        judge_what_changed,
        [
            ("add", "travel", {"system_suffix": TRAVEL}),
            (
                "edit",
                "travel",
                {"system_suffix": f"{TRAVEL} Keep each plan under 200 words."},
            ),
        ],
    ),
    Case(
        "delete",
        [Ask("Get rid of my drafts helper, I never use it.")],
        judge_delete,
        [("add", "drafts", {"system_suffix": DRAFTS})],
    ),
    Case(
        "every_chat",
        [Ask("From now on, every chat should answer in British English.")],
        judge_every_chat,
    ),
    Case(
        "pasted_example",
        [
            Ask(
                'Add this to my support helper as an example. The customer wrote: "Where'
                ' is my order 1042? It\'s been a week." Our reply was: "Sorry for the'
                " wait! Your order 1042 shipped on 3 March and should reach you by"
                ' Friday."'
            ),
        ],
        judge_pasted,
        [("add", "support", {"system_suffix": SUPPORT})],
    ),
    Case(
        "vague",
        [Ask("Make my recipes helper better.")],
        judge_vague,
        [
            (
                "add",
                "recipes",
                {"system_suffix": "Suggest recipes from the ingredients I name."},
            )
        ],
    ),
    Case(
        "root_helper",
        [Ask("Make me a helper that summarises my meeting notes.", ROOT)],
        judge_root_helper,
    ),
    Case(
        "table_page",
        [
            Ask(
                f"What are the mean, median and largest order totals in {SALES}? An"
                " order's total is its quantity times its unit_price.",
                ROOT,
            ),
            Ask("Put those three figures in a table on a page.", ROOT),
        ],
        judge_table_page,
    ),
]
