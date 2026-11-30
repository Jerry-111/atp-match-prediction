"""Verify split experiment archives; optionally restore without overwriting files.

Uses only the standard library and never imports/unpickles archived models.
With --round, only that round's assets need to be present; manifest.json,
files.csv and SHA256SUMS are always required. Hashes establish consistency,
not authenticity: obtain the manifest from the trusted release.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tarfile
import uuid

CHUNK = 1024 * 1024
PART_LIMIT = 1024 ** 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular_open(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"Not a regular file: {path}")
    return os.fdopen(fd, "rb")


def digest_file(path):
    with regular_open(path) as handle:
        size = os.fstat(handle.fileno()).st_size
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return size, digest


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def member_path(name, number):
    require(isinstance(name, str) and "\\" not in name and "\0" not in name,
            "Invalid member path")
    parts = name.split("/")
    folder = "modeling" if number == 1 else f"round{number}"
    require(len(parts) >= 3 and parts[:2] == ["results", folder]
            and all(part not in ("", ".", "..") for part in parts),
            f"Unsafe or wrong-round path: {name}")
    return parts


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load_index(directory, selected_round):
    with regular_open(directory / "manifest.json") as handle:
        manifest = json.load(handle, object_pairs_hook=unique_object)
    require(manifest.get("format_version") == 1, "Unsupported manifest format")
    require(digest_file(directory / "files.csv")[1] == manifest["files_csv_sha256"],
            "files.csv hash mismatch")
    files = {}; folded = set()
    with regular_open(directory / "files.csv") as handle:
        reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8", newline=""))
        require(reader.fieldnames == ["path", "bytes", "sha256", "round", "tracked_at_source_commit"],
                "Unexpected files.csv schema")
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), "Malformed CSV row")
            number, size = int(row["round"]), int(row["bytes"])
            require(1 <= number <= 15 and size >= 0 and valid_hash(row["sha256"]), "Invalid file metadata")
            member_path(row["path"], number)
            require(row["path"].casefold() not in folded, "Duplicate/case-colliding file path")
            require(row["tracked_at_source_commit"] in ("True", "False"), "Invalid tracking flag")
            folded.add(row["path"].casefold())
            files[row["path"]] = {**row, "round": number, "bytes": size}
    require(len(files) == manifest["file_count"] and
            sum(row["bytes"] for row in files.values()) == manifest["uncompressed_bytes"],
            "Manifest file count or byte total differs from files.csv")
    tracked = sum(row["tracked_at_source_commit"] == "True" for row in files.values())
    require(tracked == manifest["tracked_file_count"] and len(files) - tracked ==
            manifest["previously_ignored_file_count"], "Manifest tracking counts disagree")
    assets = {}
    for asset in manifest["assets"]:
        name, size = asset["name"], asset["bytes"]
        require(isinstance(name, str) and Path(name).name == name and name not in assets
                and isinstance(size, int) and not isinstance(size, bool) and 0 < size <= PART_LIMIT
                and valid_hash(asset["sha256"]), "Invalid/duplicate archive asset")
        assets[name] = asset
    rounds = set(); used_assets = []
    for group in manifest["groups"]:
        number = group["round"]
        require(isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= 15
                and number not in rounds, "Invalid/duplicate round group")
        rounds.add(number)
        members = [row for row in files.values() if row["round"] == number]
        require(members and len(members) == group["files"] and
                sum(row["bytes"] for row in members) == group["uncompressed_bytes"], "Round totals disagree")
        names = group["assets"]
        require(names and names == [f"round{number:02d}-results.tar.gz.part{i:03d}"
                                   for i in range(1, len(names) + 1)]
                and all(name in assets for name in names), "Missing, reordered or invalid part sequence")
        used_assets.extend(names)
    require(len(used_assets) == len(set(used_assets)) and set(used_assets) == set(assets)
            and rounds == {row["round"] for row in files.values()}, "Unassigned or repeated assets/rounds")
    require(selected_round is None or selected_round in rounds, "Requested round is absent")
    sums = {}
    with regular_open(directory / "SHA256SUMS") as handle:
        for line in io.TextIOWrapper(handle, encoding="utf-8"):
            match = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n]+)\n?", line)
            require(match is not None and match[2] not in sums, "Invalid/duplicate SHA256SUMS entry")
            sums[match[2]] = match[1]
    expected_sums = {name: entry["sha256"] for name, entry in assets.items()}
    expected_sums.update({name: digest_file(directory / name)[1] for name in ("manifest.json", "files.csv")})
    require(sums == expected_sums, "SHA256SUMS disagrees with manifest or files.csv")
    groups = [group for group in manifest["groups"] if selected_round in (None, group["round"])]
    for group in groups:
        for name in group["assets"]:
            require(digest_file(directory / name) == (assets[name]["bytes"], assets[name]["sha256"]),
                    f"Asset size/hash mismatch: {name}")
    return manifest, files, assets, groups


class JoinedParts(io.RawIOBase):
    """A forward-only stream, rechecking each part while it is consumed."""
    def __init__(self, directory, names, assets):
        self.directory, self.names, self.assets = directory, iter(names), assets
        self.handle = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.handle is None:
                name = next(self.names, None)
                if name is None:
                    return 0
                self.entry = self.assets[name]
                self.handle = regular_open(self.directory / name)
                self.digest, self.count = hashlib.sha256(), 0
            count = self.handle.readinto(buffer)
            if count:
                self.digest.update(memoryview(buffer)[:count]); self.count += count
                return count
            self.handle.close(); self.handle = None
            require((self.count, self.digest.hexdigest()) == (self.entry["bytes"], self.entry["sha256"]),
                    "Asset changed during verification")

    def close(self):
        if self.handle is not None:
            self.handle.close()
        super().close()


def existing_matches(parent, name, expected):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size == expected["bytes"],
                f"Existing destination conflicts: {expected['path']}")
        require(hashlib.file_digest(handle, "sha256").hexdigest() == expected["sha256"],
                f"Existing destination hash conflicts: {expected['path']}")
    return True


def consume_member(stream, expected, root_fd):
    """Hash every byte; install verified new files atomically without replacement."""
    parent = None; temporary = None; destination = None; action = "verified"
    try:
        if root_fd is not None:
            parts = member_path(expected["path"], expected["round"])
            parent = os.dup(root_fd)
            for part in parts[:-1]:
                try:
                    os.mkdir(part, mode=0o755, dir_fd=parent)
                except FileExistsError:
                    pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                os.close(parent); parent = child
            if existing_matches(parent, parts[-1], expected):
                action = "existing_identical"
            else:
                temporary = ".archive-verify-" + uuid.uuid4().hex
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=parent)
                destination = os.fdopen(fd, "wb")
        digest, count = hashlib.sha256(), 0
        while data := stream.read(CHUNK):
            digest.update(data); count += len(data)
            require(count <= expected["bytes"], "Member exceeds declared size")
            if destination is not None:
                destination.write(data)
        require((count, digest.hexdigest()) == (expected["bytes"], expected["sha256"]),
                f"Member size/hash mismatch: {expected['path']}")
        if destination is not None:
            destination.flush(); os.fchmod(destination.fileno(), 0o644); destination.close(); destination = None
            try:
                os.link(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                action = "restored"
            except FileExistsError:
                require(existing_matches(parent, parts[-1], expected), "Destination appeared during restore")
                action = "existing_identical"
        return action
    finally:
        if destination is not None:
            destination.close()
        if temporary is not None:
            os.unlink(temporary, dir_fd=parent)
        if parent is not None:
            os.close(parent)


def verify(directory, number=None, restore=None):
    directory = Path(directory)
    manifest, files, assets, groups = load_index(directory, number)
    root_fd = None; counts = {"verified": 0, "restored": 0, "existing_identical": 0}; seen = set()
    try:
        if restore is not None:
            restore = Path(restore).absolute()
            require(not restore.is_symlink(), "Restore root cannot be a symlink")
            restore.mkdir(parents=True, exist_ok=True)
            root_fd = os.open(restore.resolve(), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for group in groups:
            with JoinedParts(directory, group["assets"], assets) as joined:
                with io.BufferedReader(joined) as buffered, gzip.GzipFile(fileobj=buffered, mode="rb") as compressed:
                    with tarfile.open(fileobj=compressed, mode="r|", ignore_zeros=True) as archive:
                        for member in archive:
                            member_path(member.name, group["round"])
                            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.sparse,
                                    f"Non-regular archive member: {member.name}")
                            require(member.name in files and member.name not in seen, f"Unexpected/repeated member: {member.name}")
                            expected = files[member.name]
                            require(member.size == expected["bytes"], f"Tar size differs from index: {member.name}")
                            with archive.extractfile(member) as stream:
                                counts[consume_member(stream, expected, root_fd)] += 1
                            seen.add(member.name)
                    while compressed.read(CHUNK):
                        pass  # Force gzip trailer/CRC and all part checks.
        wanted = {path for path, row in files.items() if number in (None, row["round"])}
        require(seen == wanted, "Archive members missing from files.csv coverage: " + str(sorted(wanted - seen)[:5]))
    finally:
        if root_fd is not None:
            os.close(root_fd)
    return {"status": "passed", "source_commit": manifest["source_commit"],
            "rounds": [group["round"] for group in groups], "files_verified": len(seen),
            "bytes_verified": sum(files[path]["bytes"] for path in seen),
            "asset_parts_verified": sum(len(group["assets"]) for group in groups),
            "manifest_sha256": digest_file(directory / "manifest.json")[1],
            "files_csv_sha256": manifest["files_csv_sha256"], "restore_root": str(restore) if restore else None,
            **counts, "models_loaded_or_fitted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=range(1, 16))
    parser.add_argument("--restore", type=Path, help="Safely restore under ROOT/results; never overwrite")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.directory, args.round, args.restore)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError, csv.Error) as exc:
        result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                  "note": "No existing files overwritten; already verified new files may remain after a failed restore."}
    output = json.dumps(result, indent=2) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(output)
    print(output, end="")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
