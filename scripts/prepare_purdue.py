"""Prepare the Purdue videos and refined annotations in the repository root."""

from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from nanotrack import parameters as params

if __package__:
    from . import dev_parameters as dev
else:
    import dev_parameters as dev

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    (
        params.EVALUATION_VIDEOS_DIR,
        dev.PURDUE_VIDEO_URL,
        dev.PURDUE_VIDEO_NAME,
    ),
    (
        params.EVALUATION_ANNOTATIONS_DIR,
        dev.PURDUE_ANNOTATION_URL,
        dev.PURDUE_ANNOTATION_NAME,
    ),
)


def prepare(folder, url, filename_pattern):
    expected = {filename_pattern.format(clip) for clip in range(1, dev.PURDUE_CLIP_COUNT + 1)}
    existing = {
        path.name for path in (ROOT / folder).rglob("Clip_*")
        if path.is_file() and path.stat().st_size > 0
    }
    missing = expected - existing
    if not missing:
        print(f"{folder}: all {len(expected)} files already present", flush=True)
        return

    with TemporaryDirectory(prefix=".purdue-", dir=ROOT) as temporary:
        staging = Path(temporary)
        archive_name = f"{folder}.zip"
        archive = Path.home() / "Downloads" / archive_name
        if not archive.is_file():
            archive = staging / archive_name
            print(f"Downloading {archive_name}", flush=True)
            request = Request(url, headers={"User-Agent": "NanoTrackV3 dataset setup"})
            with urlopen(request, timeout=dev.PURDUE_DOWNLOAD_TIMEOUT) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)

        print(f"Preparing {len(missing)} missing files from {archive_name}", flush=True)
        allowed_parents = {PurePosixPath(folder), PurePosixPath(folder, "refined_gt")}
        with ZipFile(archive) as source:
            members = {}
            for entry in source.infolist():
                path = PurePosixPath(entry.filename)
                if path.parts[:1] != (folder,) or path.name not in missing:
                    continue
                if path.parent not in allowed_parents or entry.file_size == 0 or path.name in members:
                    raise ValueError(f"Invalid or duplicate archive member: {entry.filename}")
                members[path.name] = entry
            if missing - members.keys():
                raise ValueError(f"{archive_name} is missing: {sorted(missing - members.keys())}")

            for entry in members.values():
                source.extract(entry, staging)

        for entry in members.values():
            destination = ROOT / entry.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Publish only after extraction succeeds, without overwriting an existing file.
            destination.hardlink_to(staging / entry.filename)

    print(f"{folder}: ready", flush=True)


if __name__ == "__main__":
    for dataset in DATASETS:
        prepare(*dataset)
