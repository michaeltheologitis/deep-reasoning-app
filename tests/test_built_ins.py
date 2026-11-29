import re
from contextlib import closing

import pytest
from conftest import EARLY, LATER, made_by

from deep_reasoning.built_ins import (
    BUILT_IN_FIELDS,
    SEED_QUERIES,
    SEED_VERSIONS,
    built_ins_plan,
    fresh_rows,
    plan_shown,
    seed_digests,
    update_built_ins,
    write_example,
)
from deep_reasoning.library import (
    ChangedMeanwhile,
    LibraryError,
    add_decomposition,
    change_namespace,
    delete_decomposition,
    delete_namespace,
    fields_of,
    namespace_yaml,
    open_library,
    read_changes,
    writing,
)

# How a line says the user did it, in the app's local time.
TODAY = r"\(today \d\d:\d\d\)"
OWN_EXAMPLE = """\
name: count the open tickets
messages:
- role: user
  content: How many tickets are still open?
- role: assistant
  content: |
    <repl>
    FinalAnswer(sum(t["status"] == "open" for t in tickets))
    </repl>
"""


def built_ins(rows):
    """Each built-in namespace's own YAML and its worked examples, in order, from the
    Library's *rows* as SEED_QUERIES read them."""
    namespaces, decompositions = rows
    return {
        name: (text, [tuple(row[1:]) for row in decompositions if row[0] == name])
        for name, text in namespaces
        if name in BUILT_IN_FIELDS
    }


def held(connection):
    return built_ins([connection.execute(query).fetchall() for query in SEED_QUERIES])


def said(connection):
    return [each["said"] for each in built_ins_plan(connection)]


def update(connection):
    return update_built_ins(connection, plan_shown(built_ins_plan(connection)))


def names_in(connection, namespace):
    return [name for name, _ in held(connection)[namespace][1]]


def written(library, sql, *values):
    """Run *sql* on the Library at *library* as an earlier version could have written
    it, before the record of changes kept anything."""
    with closing(open_library(library)) as connection, writing(connection):
        connection.execute(sql, values)


def test_the_seed_versions_hold_every_current_seed():
    current = seed_digests(*fresh_rows())
    for kind, by_namespace in current.items():
        for namespace, items in by_namespace.items():
            for name, digest in items.items():
                assert digest in SEED_VERSIONS[kind][namespace][name], (
                    f"{namespace}'s {name} isn't in seed_versions.json:"
                    " run uv run python scripts/seed_versions.py"
                )


@pytest.mark.parametrize("version", [EARLY, LATER])
def test_an_older_library_gets_the_built_ins_a_new_one_is_seeded_with(library, version):
    with closing(open_library(made_by(library, version))) as connection:
        assert update(connection) > 0
        assert held(connection) == built_ins(fresh_rows())
        assert built_ins_plan(connection) == []


def test_an_early_library_is_told_each_built_in_it_gets(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        lines = said(connection)
    assert {
        "Add root's system_suffix",
        "Add librarian's system_suffix",
        "Add librarian's spawn",
        "Update historian's system_suffix",
        'Add "what changed" to librarian',
        'Add "read the Library" to root',
        'Update "explain an earlier answer" in root',
    } <= set(lines)
    assert not [line for line in lines if line.startswith(("Keep", "Remove"))]


def test_an_example_the_app_no_longer_seeds_is_removed(library):
    with closing(open_library(made_by(library, LATER))) as connection:
        assert said(connection) == [
            "Update librarian's system_suffix",
            'Update "undo a change" in librarian',
            'Add "what changed" to librarian',
            'Remove "what a change did" from librarian: the app no longer has it',
        ]
        update(connection)
        names = [name for name, _ in held(connection)["librarian"][1]]
    assert "what a change did" not in names


def test_a_changed_suffix_or_example_is_kept_and_listed(library):
    made_by(library, EARLY)
    name = "explain an earlier answer"
    written(
        library,
        "UPDATE decompositions SET yaml = yaml || '# mine\n' WHERE namespace = 'root'"
        " AND name = ?",
        name,
    )
    with closing(open_library(library)) as connection:
        change_namespace(
            connection, "historian", "system_suffix: Answer in French.\n", merge=True
        )
        mine = dict(held(connection)["root"][1])[name]
        lines = said(connection)
        update(connection)
        stored = held(connection)
    assert any(
        re.fullmatch(
            f"Keep historian's system_suffix as it is: you changed it {TODAY}", line
        )
        for line in lines
    )
    assert (
        f'Keep "{name}" in root as it is: it was changed since the app wrote it'
        in lines
    )
    assert "Answer in French." in stored["historian"][0]
    assert (name, mine) in stored["root"][1]


def test_what_the_user_deleted_or_took_out_stays_out(library):
    with closing(open_library(library)) as connection:
        was = dict(held(connection)["librarian"][1])["what changed"]
        delete_decomposition(connection, "librarian", "what changed", was)
        change_namespace(connection, "librarian", "spawn: null\n", merge=True)
        lines = said(connection)
        update(connection)
        stored = held(connection)
    assert re.fullmatch(
        f"Keep librarian's spawn unset: you took it out {TODAY}", lines[0]
    )
    assert re.fullmatch(
        f'Keep "what changed" out of librarian: you deleted it {TODAY}', lines[1]
    )
    assert len(lines) == 2
    assert "spawn" not in fields_of(stored["librarian"][0])
    assert "what changed" not in dict(stored["librarian"][1])


@pytest.mark.parametrize(
    ("deleted", "examples", "hand_off", "kept"),
    [
        (
            "historian",
            3,
            "put a table on a page",
            (
                "Keep librarian's spawn unset: the app's names historian, which the"
                " Library no longer has"
            ),
        ),
        ("librarian", 0, "read the Library", None),
    ],
)
def test_a_deleted_built_in_namespace_isnt_made_again(
    library, deleted, examples, hand_off, kept
):
    with closing(open_library(made_by(library, EARLY))) as connection:
        delete_namespace(connection, deleted, examples)
        lines = said(connection)
        update(connection)
        stored = held(connection)
        root = names_in(connection, "root")
    assert deleted not in stored
    assert f'Add "{hand_off}" to root' not in lines
    assert hand_off not in root
    assert kept is None or kept in lines
    assert not [line for line in lines if deleted in line and line != kept]


def test_an_update_keeps_the_namespaces_other_fields(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        change_namespace(connection, "librarian", "vars:\n  tone: brief\n", merge=True)
        update(connection)
        fields = fields_of(namespace_yaml(connection, "librarian"))
    seeded = fields_of(built_ins(fresh_rows())["librarian"][0])
    assert fields == seeded | {"vars": {"tone": "brief"}}


def test_root_granting_history_as_once_seeded_grants_llm_alone(library):
    made_by(library, EARLY)
    written(
        library,
        "UPDATE namespaces SET yaml = ? WHERE name = 'root'",
        "tools:\n- llm\n- history\n",
    )
    with closing(open_library(library)) as connection:
        assert "Update root's tools" in said(connection)
        update(connection)
        assert fields_of(namespace_yaml(connection, "root"))["tools"] == ["llm"]


def test_an_example_that_wouldnt_render_refuses_the_update(library):
    broken = OWN_EXAMPLE.replace(
        "    <repl>", "    {{ tickets.__class__ }}\n    <repl>"
    )
    example = {"namespace": "root", "name": "count the open tickets", "now": broken}
    with closing(open_library(library)) as connection:
        with pytest.raises(
            LibraryError, match="wouldn't render, so nothing was updated"
        ):
            write_example(connection, example | {"action": "add"}, set())
        assert "count the open tickets" not in names_in(connection, "root")


def test_a_library_as_new_is_up_to_date(library):
    with closing(open_library(library)) as connection:
        assert built_ins_plan(connection) == []
        assert update(connection) == 0


def test_the_users_own_examples_follow_the_apps(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        add_decomposition(connection, "root", OWN_EXAMPLE)
        update(connection)
        names = names_in(connection, "root")
    seeded = [name for name, _ in built_ins(fresh_rows())["root"][1]]
    assert names == [*seeded, "count the open tickets"]


def test_the_users_own_examples_keep_their_place(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        add_decomposition(connection, "root", OWN_EXAMPLE)
        for name in ("say what each sub-agent did", "show it on a page"):
            connection.execute(
                "UPDATE decompositions SET rowid = (SELECT max(rowid) + 1 FROM"
                " decompositions) WHERE namespace = 'root' AND name = ?",
                (name,),
            )
        before = names_in(connection, "root")
        update(connection)
        after = names_in(connection, "root")
    seeded = [name for name, _ in built_ins(fresh_rows())["root"][1]]
    assert before[1] == "count the open tickets"
    assert [name for name in after if name in before] == before
    assert [name for name in after if name in seeded] == seeded


def test_the_preview_changes_nothing(library):
    made_by(library, EARLY)
    before = library.read_bytes()
    with closing(open_library(library)) as connection:
        assert built_ins_plan(connection)
    assert library.read_bytes() == before


def test_the_update_is_recorded_as_the_panels_and_can_be_undone(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        plan = built_ins_plan(connection)
        update(connection)
        changes = read_changes(connection)
        librarian = next(each for each in changes if each["name"] == "librarian")
        change_namespace(connection, "librarian", librarian["before"])
        undone = namespace_yaml(connection, "librarian")
        lines = said(connection)
    rows = {(each["what"], each["namespace"], each["name"]) for each in plan}
    namespaces = {namespace for what, namespace, _ in rows if what == "field"}
    assert len(changes) == len(namespaces) + len(rows) - len(
        [row for row in rows if row[0] == "field"]
    )
    assert {(each["by"], each["label"]) for each in changes} == {
        ("panel", "Update built-ins")
    }
    assert librarian["before"] == "tools:\n- library\n"
    assert undone == librarian["before"]
    assert [line for line in lines if "librarian's" in line] == [
        line
        for line in lines
        if re.fullmatch(f".* unset: you took it out {TODAY}", line)
    ]


def test_an_update_after_the_library_changed_is_refused(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        seen = plan_shown(built_ins_plan(connection))
        change_namespace(
            connection, "librarian", "system_suffix: Be brief.\n", merge=True
        )
        before = held(connection)
        with pytest.raises(ChangedMeanwhile, match="nothing was updated"):
            update_built_ins(connection, seen)
        assert held(connection) == before
