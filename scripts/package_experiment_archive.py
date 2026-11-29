"""Package existing experiment artifacts without loading or refitting models."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PART_BYTES = 1024 ** 3


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Parts:
    def __init__(self, directory, prefix):
        self.directory, self.prefix = directory, prefix
        self.handle = None
        self.assets = []
        self.offset = 0

    def finish_part(self):
        if self.handle is not None:
            self.handle.close()
            self.assets.append({"name": self.path.name, "bytes": self.count,
                                "sha256": self.digest.hexdigest()})
            self.handle = None

    def write(self, data):
        total = len(data)
        while data:
            if self.handle is None:
                self.path = self.directory / f"{self.prefix}.part{len(self.assets) + 1:03d}"
                self.handle = self.path.open("xb")
                self.digest, self.count = hashlib.sha256(), 0
            take = min(len(data), PART_BYTES - self.count)
            chunk, data = data[:take], data[take:]
            self.handle.write(chunk)
            self.digest.update(chunk)
            self.count += take
            self.offset += take
            if self.count == PART_BYTES:
                self.finish_part()
        return total

    def tell(self):
        return self.offset

    def flush(self):
        if self.handle is not None:
            self.handle.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory outside the repository")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Archive output must be outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z", "results"], cwd=ROOT, text=True).split("\0"))
    files, excluded = [], []
    for path in sorted((ROOT / "results").rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".DS_Store":
            excluded.append({"path": relative, "reason": "Interpreter/OS cache, not an experiment artifact"})
            continue
        group = path.relative_to(ROOT).parts[1]
        number = 1 if group == "modeling" else int(group.removeprefix("round"))
        files.append({"path": relative, "bytes": path.stat().st_size,
                      "sha256": sha256(path), "round": number,
                      "tracked_at_source_commit": relative in tracked})
    groups, assets = [], []
    for number in sorted({entry["round"] for entry in files}):
        members = [entry for entry in files if entry["round"] == number]
        prefix = f"round{number:02d}-results.tar.gz"
        writer = Parts(output, prefix)
        with gzip.GzipFile(filename="", mode="wb", fileobj=writer, compresslevel=3, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for member in members:
                    info = tarfile.TarInfo(member["path"])
                    info.size, info.mode, info.mtime = member["bytes"], 0o644, 0
                    with (ROOT / member["path"]).open("rb") as source:
                        archive.addfile(info, source)
        writer.finish_part()
        assets.extend(writer.assets)
        groups.append({"round": number, "files": len(members),
                       "uncompressed_bytes": sum(x["bytes"] for x in members),
                       "assets": [x["name"] for x in writer.assets]})
        print(f"Round {number}: {len(members)} files, {sum(x['bytes'] for x in writer.assets):,} compressed bytes", flush=True)
    with (output / "files.csv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(files[0]))
        table.writeheader()
        table.writerows(files)
    manifest = {
        "format_version": 1, "archive_date": "2026-11-29",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "release_repository": "Will7480/atp-match-prediction",
        "release_tag": "experiments-r1-r15-2026-11-29",
        "file_count": len(files), "uncompressed_bytes": sum(x["bytes"] for x in files),
        "tracked_file_count": sum(x["tracked_at_source_commit"] for x in files),
        "previously_ignored_file_count": sum(not x["tracked_at_source_commit"] for x in files),
        "files_csv_sha256": sha256(output / "files.csv"),
        "groups": groups, "assets": assets, "excluded_files": excluded,
        "scope": "Every existing non-cache file under results/ across rounds 1–15. Code, reports and notebooks also remain in Git.",
        "not_included": ["Virtual environments, raw provider download caches and OS/interpreter caches",
                         "Temporary /tmp execution logs already absent at closeout; their original recorded hashes remain in Git"],
        "final_test_evaluated": False, "goal_reached": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksum_rows = assets + [{"name": name, "sha256": sha256(output / name)}
                              for name in ("files.csv", "manifest.json")]
    (output / "SHA256SUMS").write_text("".join(f"{x['sha256']}  {x['name']}\n" for x in checksum_rows))
    print(f"Packaged {len(files)} files in {len(assets)} asset parts", flush=True)


if __name__ == "__main__":
    main()
