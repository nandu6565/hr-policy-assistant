"""Index version: a hash of the policy documents, so cached answers stop matching when the docs change."""
import hashlib  # sha256 digest of the file names and contents
from functools import lru_cache  # compute the hash once per process, not once per request
from pathlib import Path  # read the docs folder


@lru_cache(maxsize=4)  # the same folder always gives the same version during one process
def compute_index_version(docs_dir: str) -> str:
    """Hash every markdown file in the folder, names and contents, in a fixed order."""
    root = Path(docs_dir)  # the folder holding the policy markdown
    digest = hashlib.sha256()  # running hash over everything below
    for path in sorted(root.glob("*.md")):  # sorted, so the order is the same on every machine
        digest.update(path.name.encode("utf-8"))  # a renamed file counts as a change
        digest.update(path.read_bytes())  # the file contents
    return digest.hexdigest()[:16]  # 16 hex characters are enough for a cache key