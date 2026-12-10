"""An explicit, bounded, revision-bound cache of exact HTTP weight ranges."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile

MIB = 1024**2
MANIFEST = "manifest.json"


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def select_ranges(plan, budget):
    selected = []
    used = 0
    for start, end in dict.fromkeys(plan):
        length = end - start
        if length <= budget - used:
            selected.append((start, length))
            used += length
    return selected


class WeightCache:
    def __init__(self, directory, weights, *, create=False):
        self.root = Path(directory)
        self.manifest = self.root / MANIFEST
        self.identity = {
            "origin": weights.base_url,
            "size": weights.size,
            "header_sha256": hashlib.sha256(
                json.dumps(weights.header, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        if self.manifest.is_file():
            d = json.loads(self.manifest.read_text(encoding="utf-8"))
            if d.get("version") != 1 or d.get("checkpoint") != self.identity:
                raise ValueError("Cache checkpoint does not match the HTTP revision")
            self.entries = d["ranges"]
            if not isinstance(self.entries, dict) or not all(
                re.fullmatch(r"\d+-\d+", key) and isinstance(sha, str)
                and re.fullmatch(r"[a-f0-9]{64}", sha)
                for key, sha in self.entries.items()
            ):
                raise ValueError("Invalid weight cache manifest")
        elif create:
            if any(self.root.iterdir()):
                raise ValueError("Use an empty directory for a new weight cache")
            self.entries = {}
            self.save()
        else:
            raise ValueError(f"Missing weight cache manifest: {self.manifest}")

    @staticmethod
    def key(start, length):
        return f"{start}-{length}"

    def save(self):
        data = {"version": 1, "checkpoint": self.identity, "ranges": self.entries}
        write_atomic(self.manifest, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    def expected(self, start, length):
        return self.entries.get(self.key(start, length))

    def get(self, start, length):
        key = self.key(start, length)
        expected = self.entries.get(key)
        if expected is None:
            return None
        try:
            with (self.root / f"{key}.bin").open("rb") as stream:
                raw = bytearray(stream.read(length + 1))
        except OSError:
            return None
        if len(raw) != length or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected):
            return None
        return raw

    def prepare(self, selected, fetch, pool, workers):
        keys = {self.key(*span) for span in selected}
        if self.entries.keys() - keys:
            raise ValueError("Existing cache uses another range plan or budget; use a separate directory")
        missing = [span for span in selected if self.get(*span) is None]
        # Atomic writes can temporarily coexist with a damaged entry.
        replacements = [n for start, n in missing if (self.root / f"{self.key(start, n)}.bin").exists()]
        new_bytes = sum(n for _, n in missing) - sum(replacements)
        replace_bytes = sum(sorted(replacements, reverse=True)[:workers])
        if new_bytes + replace_bytes > shutil.disk_usage(self.root).free:
            raise ValueError("Not enough space for this weight cache; reduce --cache-mib or use another directory")

        def install(span):
            start, length = span
            key = self.key(start, length)
            raw = fetch(start, length)
            actual = hashlib.sha256(raw).hexdigest()
            old = self.entries.get(key)
            if old is not None and not hmac.compare_digest(old, actual):
                raise ValueError(f"HTTP hash does not match manifest for cache block {key}")
            write_atomic(self.root / f"{key}.bin", raw)
            return key, actual

        # Bound work and commit the manifest only in the parent thread.
        for i in range(0, len(missing), workers):
            for key, digest in pool.map(install, missing[i:i + workers]):
                self.entries[key] = digest
                self.save()
        return {"cached_bytes": sum(n for _, n in selected), "cached_ranges": len(selected),
                "downloaded_weight_bytes": sum(n for _, n in missing)}
