"""Write src/deep_reasoning/seed_versions.json: the digest of each built-in (built_ins.py)
as every version of the app in this checkout's history seeded a new Library, and as this
checkout does. Run it from the repo root, in a clone with its whole history (git fetch
--unshallow), whenever what a new Library is seeded with changes:

    uv run python scripts/seed_versions.py

Each version's own code seeds the Library, in a process of its own, so what it stored is
known whatever its layout. With --rows COMMIT..., it prints the rows each of those
versions seeded instead, as JSON, as tests/old_libraries.json holds two of them:

    uv run python scripts/seed_versions.py --rows a846e61 7d56c56 > tests/old_libraries.json
"""

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import structlog

from deep_reasoning.built_ins import (
    SEED_QUERIES,
    SEED_VERSIONS_FILE,
    fresh_rows,
    seed_digests,
)

log = structlog.get_logger()
REPO = Path(__file__).resolve().parents[1]
PACKAGE = "src/deep_reasoning"
# Run with a version's package first on the path, so its own open_library seeds the file.
SEED = """
import json, sys
from contextlib import closing
from deep_reasoning.library import open_library
library, out, *queries = sys.argv[1:]
with closing(open_library(library)) as connection:
    rows = [connection.execute(query).fetchall() for query in queries]
with open(out, "w", encoding="utf-8") as file:
    json.dump(rows, file)
"""


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True
    ).stdout


def versions():
    """Each commit on the first-parent history that changed the package since it had a
    Library, oldest first: the commits before it are an earlier app's."""
    library = f"{PACKAGE}/library.py"
    first = git("rev-list", "--first-parent", "--reverse", "HEAD", "--", library)
    commits = git("rev-list", "--first-parent", "--reverse", "HEAD", "--", PACKAGE)
    commits = commits.decode().split()
    return commits[commits.index(first.decode().split()[0]) :]


def rows_at(commit):
    """The namespace and decomposition rows a new Library of *commit*'s version holds."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        archive = git("archive", "--format=tar", commit, PACKAGE)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder, filter="data")
        out = folder / "rows.json"
        env = os.environ | {"PYTHONPATH": str(folder / "src"), "HOME": str(folder)}
        subprocess.run(
            [
                sys.executable,
                "-c",
                SEED,
                str(folder / "lib.sqlite"),
                str(out),
                *SEED_QUERIES,
            ],
            cwd=folder,
            env=env,
            check=True,
            capture_output=True,
        )
        return json.loads(out.read_text(encoding="utf-8"))


def merged(found):
    """Every digest in *found*, each a seed_digests(), by built-in, sorted: null first."""
    digests = defaultdict(set)
    for each in found:
        for kind, namespace, name, value in items(each):
            digests[kind, namespace, name].add(value)
    merged = {"fields": {}, "examples": {}}
    for (kind, namespace, name), values in sorted(digests.items()):
        held = sorted(values, key=lambda value: (value is not None, value or ""))
        merged[kind].setdefault(namespace, {})[name] = held
    return merged


def items(digests):
    """Each built-in in seed_digests() *digests*, as (kind, namespace, name, digest)."""
    return [
        (kind, namespace, name, value)
        for kind, by_namespace in digests.items()
        for namespace, by_name in by_namespace.items()
        for name, value in by_name.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", metavar="COMMIT", nargs="+")
    args = parser.parse_args()
    # Importing deep_reasoner quiets structlog to warnings; the summary goes to stderr.
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
    )
    if git("rev-parse", "--is-shallow-repository").strip() == b"true":
        sys.exit("This clone is shallow: run git fetch --unshallow first.")
    if args.rows:
        rows = {commit: rows_at(commit) for commit in args.rows}
        sys.stdout.write(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
        return
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        found = list(pool.map(rows_at, versions()))
    digests = [seed_digests(*rows) for rows in [*found, fresh_rows()]]
    text = json.dumps(merged(digests), indent=1, sort_keys=True)
    SEED_VERSIONS_FILE.write_text(text + "\n", encoding="utf-8")
    log.info(
        "seed_versions.written", versions=len(found) + 1, file=str(SEED_VERSIONS_FILE)
    )


if __name__ == "__main__":
    main()
