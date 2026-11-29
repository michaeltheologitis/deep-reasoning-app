"""Update built-ins: bring the app's own parts of a Library an earlier version made up to
what a new Library is seeded with, changing only what is still as a version seeded it.

The built-ins are root's system_suffix, the historian's and the librarian's own fields
that the app seeds, and the worked examples it seeds in those three namespaces, by name.
seed_versions.json holds the digest of each as every version of the app seeded it,
written from git history by scripts/seed_versions.py: a field's as dump() writes it alone
(null for one a version left unset), an example's as its row holds it. One still at a
digest there is brought up to date, a seeded example missing from a namespace the Library
holds is added, and one the app seeds no more is removed; anything else was changed since,
so it is kept and listed. A namespace that is gone isn't made again, nor are root's
hand-offs to it.
"""

import hashlib
import json
from contextlib import closing
from pathlib import Path

from deep_reasoning.library import (
    BY_WHOM,
    FRESH_HISTORIAN,
    FRESH_LIBRARIAN,
    HISTORIAN,
    LIBRARIAN,
    PANEL,
    ROOT,
    UPSERT_DECOMPOSITION,
    ChangedMeanwhile,
    dump,
    fields_of,
    handed_to,
    open_library,
    parsed,
    read_library,
    recorded,
    write_namespace,
    writing,
)

SEED_VERSIONS_FILE = Path(__file__).with_name("seed_versions.json")
SEED_VERSIONS = json.loads(SEED_VERSIONS_FILE.read_text(encoding="utf-8"))
# Root's other fields are the user's, as an import writes them.
BUILT_IN_FIELDS = {
    ROOT: ("system_suffix",),
    HISTORIAN: tuple(FRESH_HISTORIAN),
    LIBRARIAN: tuple(FRESH_LIBRARIAN),
}
# A Library's namespace and decomposition rows, in order, as a version seeded them.
SEED_QUERIES = (
    "SELECT name, yaml FROM namespaces ORDER BY rowid",
    "SELECT namespace, name, yaml FROM decompositions ORDER BY rowid",
)
CHANGED_SINCE = "it was changed since the app wrote it"
SAID = {
    ("field", "add"): "Add {namespace}'s {name}",
    ("field", "update"): "Update {namespace}'s {name}",
    ("field", "remove"): "Take out {namespace}'s {name}: the app no longer sets it",
    ("field", "keep"): "Keep {namespace}'s {name} as it is: {why}",
    ("example", "add"): 'Add "{name}" to {namespace}',
    ("example", "update"): 'Update "{name}" in {namespace}',
    ("example", "remove"): 'Remove "{name}" from {namespace}: the app no longer has it',
    ("example", "keep"): 'Keep "{name}" in {namespace} as it is: {why}',
    ("namespace", "keep"): "Keep {namespace} as it is: {why}",
}


def digest(text):
    """*text*'s digest as seed_versions.json keeps it; None for none."""
    return (
        None
        if text is None
        else hashlib.sha256(text.encode(errors="surrogatepass")).hexdigest()
    )


def field_digest(field, value):
    """A namespace's own *field* holding *value*, as seed_versions.json keeps it."""
    return None if value is None else digest(dump({field: value}))


def seed_digests(namespaces, decompositions):
    """The built-ins of a Library whose rows are *namespaces* (name, yaml) and
    *decompositions* (namespace, name, yaml), as seed_versions.json keeps them."""
    fields = {
        name: {
            field: field_digest(field, fields_of(text).get(field))
            for field in BUILT_IN_FIELDS[name]
        }
        for name, text in namespaces
        if name in BUILT_IN_FIELDS
    }
    examples = {}
    for namespace, name, text in decompositions:
        if namespace in BUILT_IN_FIELDS:
            examples.setdefault(namespace, {})[name] = digest(text)
    return {"fields": fields, "examples": examples}


def fresh_rows():
    """The namespace and decomposition rows a new Library is seeded with, in order."""
    with closing(open_library(":memory:")) as connection:
        return [connection.execute(query).fetchall() for query in SEED_QUERIES]


def action(held, now, known):
    """What Update built-ins does with a built-in at digest *held*, None when unset or
    missing, whose current seed is at *now*: add, update, remove or keep it; None when
    it is up to date. *known* holds every digest a version seeded it at."""
    if held == now:
        return None
    if held not in known:
        return "keep"
    return "add" if held is None else "remove" if now is None else "update"


def planned(what, namespace, name, act, now=None, why=CHANGED_SINCE):
    """A step of the plan, as built_ins_plan() lists it; *why* says why one is kept."""
    said = SAID[what, act].format(namespace=namespace, name=name, why=why)
    row = {"what": what, "namespace": namespace, "name": name, "action": act}
    return {**row, "said": said, "now": now}


def built_ins_plan(connection):
    """What Update built-ins would do to the Library: each built-in it would add, update
    or remove, and each it keeps, as {what, namespace, name, action, said, now}, now
    being what it would write (a field's value or an example's YAML; None takes it out)."""
    read = read_library(connection)
    namespaces, decompositions = fresh_rows()
    seeds = {name: fields_of(text) for name, text in namespaces}
    held = {}
    for row in read["decompositions"]:
        # One too long to show is no seed, so it is kept.
        text = "" if row["yaml"] is None else row["yaml"]
        held.setdefault(row["namespace"], {})[row["name"]] = text
    plan = []
    for namespace, fields in BUILT_IN_FIELDS.items():
        if namespace in read["namespaces_left"]:
            why = "it is left out of the Library (Namespaces says why)"
            plan.append(planned("namespace", namespace, namespace, "keep", why=why))
            continue
        if namespace not in read["namespaces"]:
            continue
        own = read["namespaces"][namespace]
        for field in fields:
            now = seeds[namespace].get(field)
            plan += field_plan(namespace, field, own.get(field), now, read)
        seeded = {name: text for at, name, text in decompositions if at == namespace}
        plan += examples_plan(namespace, held.get(namespace, {}), seeded, read)
    return plan


def field_plan(namespace, field, value, now, read):
    """What to do with *namespace*'s own *field*, holding *value*, which the app now
    seeds as *now*; a spawn naming a namespace the Library no longer holds is kept."""
    known = SEED_VERSIONS["fields"][namespace][field]
    act = action(field_digest(field, value), field_digest(field, now), known)
    if act is None:
        return []
    gone = [each for each in now or [] if each not in read["namespaces"]]
    if field == "spawn" and act != "keep" and gone:
        why = f"the app's names {', '.join(gone)}, which the Library no longer has"
        return [planned("field", namespace, field, "keep", why=why)]
    return [planned("field", namespace, field, act, now)]


def examples_plan(namespace, held, seeded, read):
    """What to do with each of *namespace*'s built-in worked examples, the seeded ones
    first, in their order: *held* by name its stored YAML, *seeded* the app's now. Root's
    hand-off to a namespace the Library no longer holds isn't added."""
    versions = SEED_VERSIONS["examples"].get(namespace, {})
    plan = []
    for name in {**seeded, **versions}:
        now = seeded.get(name)
        known = {None, *versions.get(name, [])}
        act = action(digest(held.get(name)), digest(now), known)
        if act == "add" and handed_to(parsed(now)) not in (None, *read["namespaces"]):
            continue
        if act:
            plan.append(planned("example", namespace, name, act, now))
    return plan


def plan_shown(plan):
    """The plan as the panel is shown it, and sends back to apply it."""
    return [
        {key: value for key, value in each.items() if key != "now"} for each in plan
    ]


def update_built_ins(connection, seen, by=PANEL):
    """Make the changes built_ins_plan() lists, in one transaction, recorded as made
    *by*; ChangedMeanwhile unless the plan is still *seen*, as plan_shown() gave it.
    How many built-ins it changed."""
    with writing(connection):
        plan = built_ins_plan(connection)
        if plan_shown(plan) != seen:
            raise ChangedMeanwhile(
                f"The Library changed after you looked {BY_WHOM}, so nothing was"
                " updated: look at the list as it is now, then update again."
            )
        changing = [each for each in plan if each["action"] != "keep"]
        examples = [each for each in changing if each["what"] == "example"]
        fields = [each for each in changing if each["what"] == "field"]
        namespaces = list(dict.fromkeys(each["namespace"] for each in fields))
        rows = [("namespace", name, name) for name in namespaces]
        rows += [
            ("decomposition", each["namespace"], each["name"]) for each in examples
        ]
        with recorded(connection, by, *rows):
            write_examples(connection, examples)
            for name in namespaces:
                own = [each for each in fields if each["namespace"] == name]
                write_fields(connection, name, own)
    return len(changing)


def write_examples(connection, examples):
    """Write each of the worked *examples* planned, then put those of a namespace given
    one in the order a new Library holds them."""
    for each in examples:
        where = (each["namespace"], each["name"])
        if each["now"] is None:
            connection.execute(
                "DELETE FROM decompositions WHERE namespace = ? AND name = ?", where
            )
        else:
            connection.execute(UPSERT_DECOMPOSITION, (*where, each["now"]))
    _, seeded = fresh_rows()
    for namespace in {
        each["namespace"] for each in examples if each["action"] == "add"
    }:
        names = [name for at, name, _ in seeded if at == namespace]
        in_seeded_order(connection, namespace, names)


def in_seeded_order(connection, namespace, seeded):
    """Move *namespace*'s decompositions after every other row in the order a new
    Library holds them, which is the order agents are shown them in: the app's, *seeded*
    by name in their order, then the rest in theirs; their text untouched."""
    rows = connection.execute(
        "SELECT rowid, name FROM decompositions WHERE namespace = ? ORDER BY rowid",
        (namespace,),
    ).fetchall()
    place = {name: at for at, name in enumerate(seeded)}
    for rowid, _ in sorted(rows, key=lambda row: place.get(row[1], len(place))):
        connection.execute(
            "UPDATE decompositions SET rowid = (SELECT max(rowid) + 1 FROM decompositions)"
            " WHERE rowid = ?",
            (rowid,),
        )


def write_fields(connection, namespace, changes):
    """Write each of the planned *changes* to *namespace*'s own fields, with the panel's
    checks, keeping the rest."""
    fields = dict(read_library(connection)["namespaces"][namespace])
    for each in changes:
        if each["now"] is None:
            fields.pop(each["name"], None)
        else:
            fields[each["name"]] = each["now"]
    text = dump(fields) if fields else ""
    write_namespace(connection, namespace, text, False, fields.get("vars", {}))
