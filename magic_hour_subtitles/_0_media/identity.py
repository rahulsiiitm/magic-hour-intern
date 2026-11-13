"""Stable byte identity shared by analysis caching and saved-plan replay."""
from pathlib import Path
import hashlib

# One job asks for its source video's identity several times (speech cache,
# frame-analysis cache, person-matte cache, the sealed plan); a large upload
# is read once. Keyed by path, size and modification time, so a file edited
# in place is hashed again.
_KNOWN: dict[tuple[str, int, int], str] = {}
_KNOWN_LIMIT = 64


def media_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    path = Path(path)
    status = path.stat()
    key = (str(path.resolve()), status.st_size, status.st_mtime_ns)
    known = _KNOWN.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    if len(_KNOWN) >= _KNOWN_LIMIT:
        _KNOWN.clear()
    _KNOWN[key] = digest.hexdigest()
    return _KNOWN[key]
