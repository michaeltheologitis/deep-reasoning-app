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
)
from deep_reasoning.library import (
    ChangedMeanwhile,
    add_decomposition,
    change_namespace,
    delete_namespace,
    edit_decomposition,
    fields_of,
    namespace_yaml,
    open_library,
    read_changes,
)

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
    with closing(open_library(made_by(library, EARLY))) as connection:
        change_namespace(
            connection, "historian", "system_suffix: Answer in French.\n", merge=True
        )
        name = "explain an earlier answer"
        was = held(connection)["root"][1][0][1]
        edit_decomposition(connection, "root", name, was, was + "# mine\n")
        lines = said(connection)
        update(connection)
        stored = held(connection)
    assert (
        "Keep historian's system_suffix as it is: it was changed since the app wrote it"
        in lines
    )
    assert (
        f'Keep "{name}" in root as it is: it was changed since the app wrote it'
        in lines
    )
    assert "Answer in French." in stored["historian"][0]
    assert (name, was + "# mine\n") in stored["root"][1]


def test_a_deleted_historian_isnt_made_again(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        delete_namespace(connection, "historian", 3)
        lines = said(connection)
        update(connection)
        stored = held(connection)
    assert "historian" not in stored
    assert (
        "Keep librarian's spawn as it is: the app's names historian, which the Library"
        " no longer has"
    ) in lines
    assert 'Add "put a table on a page" to root' not in lines
    assert "spawn" not in fields_of(stored["librarian"][0])


def test_a_library_as_new_is_up_to_date(library):
    with closing(open_library(library)) as connection:
        assert built_ins_plan(connection) == []
        assert update(connection) == 0


def test_the_users_own_examples_follow_the_apps(library):
    with closing(open_library(made_by(library, EARLY))) as connection:
        add_decomposition(connection, "root", OWN_EXAMPLE)
        update(connection)
        names = [name for name, _ in held(connection)["root"][1]]
    seeded = [name for name, _ in built_ins(fresh_rows())["root"][1]]
    assert names == [*seeded, "count the open tickets"]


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
    rows = {(each["what"], each["namespace"], each["name"]) for each in plan}
    namespaces = {namespace for what, namespace, _ in rows if what == "field"}
    assert len(changes) == len(namespaces) + len(rows) - len(
        [row for row in rows if row[0] == "field"]
    )
    assert {each["by"] for each in changes} == {"panel"}
    assert librarian["before"] == "tools:\n- library\n"
    assert undone == librarian["before"]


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
