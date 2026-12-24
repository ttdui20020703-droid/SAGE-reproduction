"""Rebuild the published ZIP from the downloaded release-source-v1 directory."""
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    destination = root / "SAGE-reproduction-ready.zip"
    expected = "9a54d9b00e151770d1e374658010230145638693def1df76601b311d79de8ffd"
    if destination.exists():
        with destination.open("rb") as source:
            digest = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() == expected:
            print("Verified:", destination)
            return
        raise SystemExit("A different ZIP already exists at " + str(destination))

    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=root, suffix=".partial", delete=False) as output:
        temporary = Path(output.name)
    try:
        with temporary.open("wb") as output:
            for number in range(48):
                part = root / "parts" / f"part-{number:03d}"
                with part.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
        if digest.hexdigest() != expected:
            raise SystemExit("Checksum mismatch. Download the release-source-v1 ZIP again.")
        with zipfile.ZipFile(temporary) as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise SystemExit("Archive verification failed: " + damaged)
        if destination.exists():
            raise SystemExit("Destination already exists: " + str(destination))
        os.replace(temporary, destination)
        print("Verified:", destination)
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
