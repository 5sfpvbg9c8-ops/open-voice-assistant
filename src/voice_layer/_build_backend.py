"""Dependency-free PEP 517 wheel backend for offline builds."""
from __future__ import annotations

import base64
import csv
import hashlib
from pathlib import Path
import zipfile

NAME = "voice_layer"
VERSION = "0.1.0"
DIST_INFO = f"{NAME}-{VERSION}.dist-info"
ROOT = Path(__file__).resolve().parent.parent


def _metadata() -> str:
    return (
        "Metadata-Version: 2.1\n"
        "Name: voice-layer\n"
        f"Version: {VERSION}\n"
        "Summary: Dependency-light injectable voice layer\n"
        "Requires-Python: >=3.10\n"
        "License: MIT\n"
        "Provides-Extra: audio\n"
        "Requires-Dist: sounddevice>=0.4; extra == 'audio'\n"
    )


def _wheel() -> str:
    return "Wheel-Version: 1.0\nGenerator: voice-layer-build-backend\nRoot-Is-Purelib: true\nTag: py3-none-any\n"


def _digest(data: bytes) -> str:
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + encoded.decode("ascii")


def _files() -> list[tuple[str, bytes]]:
    result: list[tuple[str, bytes]] = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix == ".py" and path.name != "_build_backend.py":
            result.append((str(path.relative_to(ROOT)).replace("\\", "/"), path.read_bytes()))
    result.extend(
        [
            (f"{DIST_INFO}/METADATA", _metadata().encode()),
            (f"{DIST_INFO}/WHEEL", _wheel().encode()),
            (
                f"{DIST_INFO}/entry_points.txt",
                b"[console_scripts]\nvoice-layer = voice_layer.cli:main\n",
            ),
        ]
    )
    return result


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    del config_settings, metadata_directory
    destination = Path(wheel_directory)
    destination.mkdir(parents=True, exist_ok=True)
    wheel_name = f"{NAME}-{VERSION}-py3-none-any.whl"
    output = destination / wheel_name
    entries = _files()
    record_rows: list[list[str]] = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
            record_rows.append([name, _digest(data), str(len(data))])
        record_rows.append([f"{DIST_INFO}/RECORD", "", ""])
        record = __import__("io").StringIO(newline="")
        csv.writer(record, lineterminator="\n").writerows(record_rows)
        info = zipfile.ZipInfo(f"{DIST_INFO}/RECORD", date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, record.getvalue().encode())
    return wheel_name


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    del config_settings
    target = Path(metadata_directory) / DIST_INFO
    target.mkdir(parents=True, exist_ok=True)
    (target / "METADATA").write_text(_metadata(), encoding="utf-8")
    (target / "WHEEL").write_text(_wheel(), encoding="utf-8")
    return DIST_INFO


def get_requires_for_build_wheel(config_settings=None):
    del config_settings
    return []
