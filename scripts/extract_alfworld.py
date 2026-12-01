"""Extract the released ALFWorld archive after its SHA-256 check."""

from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def extract_games(archive: Path) -> None:
    destination = archive.parent / "games"
    if destination.is_symlink():
        raise ValueError(f"Expected a directory, found a link: {destination}")
    with ZipFile(archive) as zip_file:
        entries = zip_file.infolist()
        seen = set()
        file_count = 0
        for entry in entries:
            name = entry.filename
            path = PurePosixPath(name)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if (not path.parts or path.parts[0] != "games" or path.is_absolute() or ".." in path.parts
                    or "\\" in name or path in seen or kind not in {0, stat.S_IFDIR, stat.S_IFREG}):
                raise ValueError(f"Unexpected ZIP member: {name!r}")
            seen.add(path)
            if not entry.is_dir():
                file_count += 1
        if file_count != 11_481:
            raise ValueError(f"Expected 11,481 files in the pinned archive, found {file_count}")

        if destination.exists():
            for entry in entries:
                if not entry.is_dir():
                    target = archive.parent / entry.filename
                    if not target.is_file() or target.stat().st_size != entry.file_size:
                        raise ValueError(f"Existing games directory has a missing or incomplete member: {target}")
        else:
            with TemporaryDirectory(prefix=".alfworld-", dir=archive.parent) as temporary:
                if shutil.disk_usage(temporary).free < sum(entry.file_size for entry in entries):
                    raise OSError("Insufficient space to extract ALFWorld")
                zip_file.extractall(temporary)
                (Path(temporary) / "games").rename(destination)
    print(f"ALFWorld games ready at {destination} ({file_count:,} files)")


if __name__ == "__main__":
    extract_games(Path(sys.argv[1]))
