"""Update built-ins: bring the app's own parts of a Library an earlier version made up to
what a new Library is seeded with, changing only what is still as a version seeded it.

The built-ins are the fields the app seeds in root, the historian and the librarian, and
the worked examples it seeds in those three namespaces, by name. seed_versions.json holds
the digest of each as every version of the app seeded it, written from git history by
scripts/seed_versions.py: a field's as dump() writes it alone (null for one a version left
unset), an example's as its row holds it. One the user changed or deleted last, as the
record of changes says, is kept and listed; any other still at a digest there is brought
up to date, a seeded example missing from a namespace the Library holds is added, and one
the app seeds no more is removed; the rest was changed since, so it is kept and listed. A
namespace that is gone isn't made again, nor are root's hand-offs to it. The update is
recorded as the panel's Update built-ins, so a later one tells it from the user's.
"""

import hashlib
import json
from contextlib import closing
from pathlib import Path

from deep_reasoning.app_tools import made_at
from deep_reasoning.library import (
    BY_WHOM,
    FRESH_NAMESPACES,
    PANEL,
    UPSERT_DECOMPOSITION,
    ChangedMeanwhile,
    LibraryError,
    accepted,
    config_and_registry,
    dump,
    fields_of,
    handed_to,
    merged,
    namespace_yaml,
    open_library,
    parsed,
    read_changes,
    read_library,
    recorded,
    template_names,
    template_problems,
    write_namespace,
    writing,
)

SEED_VERSIONS_FILE = Path(__file__).with_name("seed_versions.json")
SEED_VERSIONS = json.loads(SEED_VERSIONS_FILE.read_text(encoding="utf-8"))
BUILT_IN_FIELDS = {name: tuple(fields) for name, fields in FRESH_NAMESPACES.items()}
# A Library's namespace and decomposition rows, in order, as a version seeded them.
SEED_QUERIES = (
    "SELECT name, yaml FROM namespaces ORDER BY rowid",
    "SELECT namespace, name, yaml FROM decompositions ORDER BY rowid",
)
UPDATE_BUILT_INS = "Update built-ins"
UPDATED_BY = PANEL | {"label": UPDATE_BUILT_INS}
CHANGED_SINCE = "it was changed since the app wrote it"
NAMES_GONE = "the app's names {}, which the Library no longer has"
# What the user did to a built-in, by kind, when the record says so.
TAKEN_OUT = {"field": "took it out", "example": "deleted it"}
SAID = {
    ("field", "add"): "Add {namespace}'s {name}",
    ("field", "update"): "Update {namespace}'s {name}",
    ("field", "remove"): "Take out {namespace}'s {name}: the app no longer sets it",
    ("field", "keep"): "Keep {namespace}'s {name} as it is: {why}",
    ("field", "keep out"): "Keep {namespace}'s {name} unset: {why}",
    ("example", "add"): 'Add "{name}" to {namespace}',
    ("example", "update"): 'Update "{name}" in {namespace}',
    ("example", "remove"): 'Remove "{name}" from {namespace}: the app no longer has it',
    ("example", "keep"): 'Keep "{name}" in {namespace} as it is: {why}',
    ("example", "keep out"): 'Keep "{name}" out of {namespace}: {why}',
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


def users_changes(connection):
    """The newest recorded change to each built-in, by (what, namespace, name), where
    the user made it (in the panel, a chat or an import), not Update built-ins."""
    newest = {}
    for change in read_changes(connection):
        for key in touched(change):
            newest.setdefault(key, change)
    updated = PANEL["by"], UPDATE_BUILT_INS
    return {
        key: change
        for key, change in newest.items()
        if (change["by"], change["label"]) != updated
    }


def touched(change):
    """The built-ins a recorded *change* touched, as (what, namespace, name)."""
    namespace = change["namespace"]
    if namespace not in BUILT_IN_FIELDS:
        return []
    if change["what"] == "decomposition":
        return [("example", namespace, change["name"])]
    if change["what"] != "namespace":
        return []
    before, after = fields_of(change["before"]), fields_of(change["after"])
    return [
        ("field", namespace, field)
        for field in BUILT_IN_FIELDS[namespace]
        if before.get(field) != after.get(field)
    ]


def judged(key, held, now, known, users):
    """What to do with the built-in *key*, (what, namespace, name), at digest *held*
    (None when unset or missing) whose current seed is at *now*, and why if it is kept:
    add, update, remove or keep it, or None when it is up to date. *known* holds every
    digest a version seeded it at; one the user changed last, by *users*, is kept."""
    if held == now:
        return None, None
    change = users.get(key)
    if change is not None:
        did = "changed it" if held is not None else TAKEN_OUT[key[0]]
        return "keep", f"you {did} ({made_at(change['made'])})"
    if held not in known:
        return "keep", CHANGED_SINCE
    return "add" if held is None else "remove" if now is None else "update", None


def planned(key, act, now=None, why=None, gone=False):
    """A step of the plan for the built-in *key*, as built_ins_plan() lists it; *why*
    says why one is kept, *gone* when it is unset or missing."""
    what, namespace, name = key
    said = SAID[what, "keep out" if act == "keep" and gone else act]
    shown = {"what": what, "namespace": namespace, "name": name, "action": act}
    return shown | {"said": said.format(**shown, why=why), "now": now}


def built_ins_plan(connection):
    """What Update built-ins would do to the Library: each built-in it would add, update
    or remove, and each it keeps, as {what, namespace, name, action, said, now}, now
    being what it would write (a field's value or an example's YAML; None takes it out)."""
    read = read_library(connection)
    namespaces, decompositions = fresh_rows()
    seeds = {name: fields_of(text) for name, text in namespaces}
    users = users_changes(connection)
    held = {}
    for row in read["decompositions"]:
        # One too long to show is no seed, so it is kept.
        text = "" if row["yaml"] is None else row["yaml"]
        held.setdefault(row["namespace"], {})[row["name"]] = text
    plan = []
    for namespace in BUILT_IN_FIELDS:
        if namespace in read["namespaces_left"]:
            why = "it is left out of the Library (Namespaces says why)"
            plan.append(planned(("namespace", namespace, namespace), "keep", why=why))
        if namespace not in read["namespaces"]:
            continue
        plan += fields_plan(namespace, seeds[namespace], read, users)
        seeded = {name: text for at, name, text in decompositions if at == namespace}
        plan += examples_plan(namespace, held.get(namespace, {}), seeded, read, users)
    return plan


def fields_plan(namespace, seeds, read, users):
    """What to do with each of *namespace*'s built-in fields, which the app now seeds as
    *seeds*; a spawn naming a namespace the Library no longer holds is kept."""
    plan = []
    for field in BUILT_IN_FIELDS[namespace]:
        key = ("field", namespace, field)
        value, now = read["namespaces"][namespace].get(field), seeds.get(field)
        known = SEED_VERSIONS["fields"][namespace][field]
        held = field_digest(field, value)
        act, why = judged(key, held, field_digest(field, now), known, users)
        gone = [each for each in now or [] if each not in read["namespaces"]]
        if field == "spawn" and act in ("add", "update") and gone:
            act, why = "keep", NAMES_GONE.format(", ".join(gone))
        if act:
            plan.append(planned(key, act, now, why, gone=value is None))
    return plan


def examples_plan(namespace, held, seeded, read, users):
    """What to do with each of *namespace*'s built-in worked examples, the seeded ones
    first, in their order: *held* by name its stored YAML, *seeded* the app's now. Root's
    hand-off to a namespace the Library no longer holds isn't added."""
    versions = SEED_VERSIONS["examples"].get(namespace, {})
    plan = []
    for name in {**seeded, **versions}:
        key, now = ("example", namespace, name), seeded.get(name)
        known = {None, *versions.get(name, [])}
        act, why = judged(key, digest(held.get(name)), digest(now), known, users)
        if act == "add" and handed_to(parsed(now)) not in (None, *read["namespaces"]):
            continue
        if act:
            plan.append(planned(key, act, now, why, gone=name not in held))
    return plan


def plan_shown(plan):
    """The plan as the panel is shown it, and sends back to apply it."""
    return [
        {key: value for key, value in each.items() if key != "now"} for each in plan
    ]


def update_built_ins(connection, seen):
    """Make the changes built_ins_plan() lists, in one transaction, with the panel's
    checks, recorded as made by Update built-ins; ChangedMeanwhile unless the plan is
    still *seen*, as plan_shown() gave it. How many built-ins it changed."""
    with writing(connection):
        plan = built_ins_plan(connection)
        if plan_shown(plan) != seen:
            raise ChangedMeanwhile(
                f"The Library changed after you looked {BY_WHOM}, so nothing was"
                " updated: look at the list as it is now, then update again."
            )
        changing = [each for each in plan if each["action"] != "keep"]
        with recorded(connection, UPDATED_BY, *rows_written(changing)):
            write_plan(connection, changing)
    return len(changing)


def rows_written(changing):
    """The Library's rows the planned *changing* writes, as recorded() takes them."""
    rows = [
        ("namespace", each["namespace"], each["namespace"])
        if each["what"] == "field"
        else ("decomposition", each["namespace"], each["name"])
        for each in changing
    ]
    return list(dict.fromkeys(rows))


def write_plan(connection, changing):
    """Write the planned *changing*: the worked examples, then each namespace's fields,
    then check the Library as the engine would."""
    write_examples(connection, [each for each in changing if each["what"] == "example"])
    fields = [each for each in changing if each["what"] == "field"]
    for name in dict.fromkeys(each["namespace"] for each in fields):
        write_fields(
            connection, name, [each for each in fields if each["namespace"] == name]
        )
    accepted(connection)


def write_examples(connection, examples):
    """Write each of the worked *examples* planned, refusing one a run couldn't render
    as a panel save does, then put each added one in its seeded place."""
    config, _ = config_and_registry(connection)
    names = template_names(config.prompt_template_variables)
    for each in examples:
        write_example(connection, each, names)
    added = {}
    for each in examples:
        if each["action"] == "add":
            added.setdefault(each["namespace"], set()).add(each["name"])
    for namespace, names_added in added.items():
        place_added(connection, namespace, names_added)


def write_example(connection, example, names):
    """Write the worked *example* planned, its templates reading only *names*."""
    where = (example["namespace"], example["name"])
    if example["now"] is None:
        connection.execute(
            "DELETE FROM decompositions WHERE namespace = ? AND name = ?", where
        )
        return
    if problems := template_problems(parsed(example["now"]), names):
        lead = f'"{example["name"]}" in {example["namespace"]} wouldn\'t render'
        raise LibraryError("\n".join([f"{lead}, so nothing was updated:", *problems]))
    connection.execute(UPSERT_DECOMPOSITION, (*where, example["now"]))


def place_added(connection, namespace, added):
    """Move each of the worked examples *added* to *namespace* to its seeded place:
    before the first of its other seeded examples that a new Library holds after it,
    else after the last of them. Every other row keeps its place among the rest."""
    _, seeded = fresh_rows()
    place = {name: at for at, (held, name, _) in enumerate(seeded) if held == namespace}
    rows = connection.execute(
        "SELECT rowid, name FROM decompositions WHERE namespace = ? ORDER BY rowid",
        (namespace,),
    ).fetchall()
    order = [row for row in rows if row[1] not in added]
    new = sorted(
        (row for row in rows if row[1] in added), key=lambda row: place[row[1]]
    )
    for row in new:
        order.insert(seeded_place(order, place, place[row[1]]), row)
    for rowid, _ in order:
        connection.execute(
            "UPDATE decompositions SET rowid = (SELECT max(rowid) + 1 FROM decompositions)"
            " WHERE rowid = ?",
            (rowid,),
        )


def seeded_place(order, place, at):
    """Where in *order*, rows as (rowid, name), an example a new Library holds at *at*
    goes, by *place* the seeded ones': before the first seeded after it, else after the
    last seeded, else last."""
    later = [i for i, (_, name) in enumerate(order) if place.get(name, -1) > at]
    if later:
        return later[0]
    seeded = [i for i, (_, name) in enumerate(order) if name in place]
    return seeded[-1] + 1 if seeded else len(order)


def write_fields(connection, namespace, changes):
    """Write each of the planned *changes* to *namespace*'s own fields, with the panel's
    checks, keeping the rest of its stored YAML's fields as they are."""
    before = namespace_yaml(connection, namespace)
    given = dump({each["name"]: each["now"] for each in changes})
    vars_before = fields_of(before).get("vars", {})
    write_namespace(connection, namespace, merged(before, given), False, vars_before)
