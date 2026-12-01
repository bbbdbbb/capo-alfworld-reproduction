"""Normalize the published x86_64 TextWorld 1.7.0 wheel's compound platform tag."""

import base64
import csv
from email.parser import Parser
import hashlib
import io
from pathlib import Path
import sys
from zipfile import ZipFile


PUBLISHER_SHA256 = "ca7486cff540c4d90865c54a3465e948c2790357aa78ad64de4406387854cbc8"
WHEEL = "textworld-1.7.0.dist-info/WHEEL"
RECORD = "textworld-1.7.0.dist-info/RECORD"
REPAIRED_TAG = "py3-none-manylinux_2_17_x86_64"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record_hash(data):
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def repair(original):
    if digest(original.read_bytes()) != PUBLISHER_SHA256:
        raise ValueError("Source file does not match the PyPI-published SHA-256")
    target = original.with_name(f"textworld-1.7.0-{REPAIRED_TAG}.whl")
    with ZipFile(original) as source:
        metadata = source.read(WHEEL).decode("utf-8").splitlines()
        published_tags = [line.removeprefix("Tag: ") for line in metadata if line.startswith("Tag: ")]
        platforms = published_tags[0].split("-", 2)[-1].split(".")
        if len(published_tags) != 1 or "manylinux_2_17_x86_64" not in platforms:
            raise ValueError(f"Unexpected source wheel tags: {published_tags}")
        normalized = [line for line in metadata if line.strip() and not line.startswith("Tag: ")]
        normalized.append(f"Tag: {REPAIRED_TAG}")
        new_wheel = ("\n".join(normalized) + "\n").encode("utf-8")
        if Parser().parsestr(new_wheel.decode()).get_all("Tag") != [REPAIRED_TAG]:
            raise ValueError("Platform tag must be in the WHEEL metadata headers")
        payload_hashes = {}
        record = io.StringIO(newline="")
        entries = csv.writer(record, lineterminator="\n")
        with ZipFile(target, "w") as output:
            for item in source.infolist():
                name = item.filename
                if name == RECORD:
                    continue
                payload = new_wheel if name == WHEEL else source.read(name)
                output.writestr(item, payload)
                if not item.is_dir():
                    entries.writerow((name, record_hash(payload), str(len(payload))))
                if name != WHEEL:
                    payload_hashes[name] = digest(payload)
            entries.writerow((RECORD, "", ""))
            output.writestr(source.getinfo(RECORD), record.getvalue().encode("utf-8"))
    with ZipFile(target) as fixed:
        verified = {name: digest(fixed.read(name)) for name in fixed.namelist() if name not in (WHEEL, RECORD)}
    if payload_hashes != verified:
        raise RuntimeError("An application payload file changed")
    print(f"{len(verified)} wheel members unchanged except WHEEL and RECORD")
    print(target)
    return target


if __name__ == "__main__":
    repair(Path(sys.argv[1]))
