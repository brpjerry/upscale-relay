"""Stage the Arch split-package build from this checkout, without fetching code.

One PKGBUILD builds three packages from one source archive:

- upscale-relay-common: relay_protocol and relay_media, which both sides import.
- upscale-relay-client: the desktop player and the headless client.
- upscale-relay-server: the relay server, its inference worker and upscale-cli.

pacman lets only one package own a file, so the shared modules get their own
package rather than a copy in each.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tomllib


ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "packaging" / "arch"
SOURCE_DIR = "upscale-relay"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}\Z")
PKGREL_RE = re.compile(r"^[1-9][0-9]*(?:\.[0-9]+)?\Z")
PRERELEASE_TAG_RE = re.compile(
    r"^v(?P<ver>[0-9]+(?:\.[0-9]+)*)-(?P<pre>(?:alpha|beta|rc)(?:\.[0-9]+|[0-9]+)?)\Z"
)

# part: (package name, description, modules, commands, data files)
PARTS = {
    "common": (
        "upscale-relay-common",
        "Shared protocol and media modules for Upscale Relay",
        ("relay_media", "relay_protocol"),
        (),
        (),
    ),
    "client": (
        "upscale-relay-client",
        "Desktop and headless clients for Upscale Relay",
        ("desktop_client", "relay_client_core"),
        ("relay-client", "relay-desktop"),
        ("upscale-relay-client.desktop",),
    ),
    "server": (
        "upscale-relay-server",
        "Upscale Relay server: ONNX upscaling with TensorRT and NVENC",
        ("relay_server", "upscale_cli"),
        ("relay-server", "relay-server-gui", "upscale-cli"),
        ("upscale-relay-server.service",),
    ),
}


def _dependencies(project: dict, part: str) -> list[str]:
    """Python metadata only; pacman's depends are in PKGBUILD.in."""
    if part == "common":
        # relay_protocol and relay_media import only PyAV beyond the stdlib.
        return [dep for dep in project["dependencies"] if re.match(r"av\b", dep)]
    dependencies = [*project["dependencies"], f"upscale-relay-common=={project['version']}"]
    if part == "client":
        dependencies += project["optional-dependencies"]["gui"]
    return dependencies


def _metadata(metadata: dict, part: str) -> str:
    project = metadata["project"]
    name, description, modules, commands, _ = PARTS[part]
    quote = json.dumps
    lines = [
        "[build-system]",
        f"requires = {quote(metadata['build-system']['requires'])}",
        f"build-backend = {quote(metadata['build-system']['build-backend'])}",
        "[project]",
        f"name = {quote(name)}",
        f"version = {quote(project['version'])}",
        f"description = {quote(description)}",
        f"requires-python = {quote(project['requires-python'])}",
        f"dependencies = {quote(_dependencies(project, part))}",
    ]
    if commands:
        # Keep the root project's launcher definitions authoritative.
        lines.append("[project.scripts]")
        lines += [f"{command} = {quote(project['scripts'][command])}" for command in commands]
    lines += [
        "[tool.setuptools.packages.find]",
        f"include = {quote([module + '*' for module in modules])}",
        "",
    ]
    return "\n".join(lines)


def _source_date_epoch() -> int:
    raw = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if raw:
        if not raw.isdigit():
            raise ValueError(f"Invalid SOURCE_DATE_EPOCH: {raw!r}")
        return int(raw)
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%ct", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return 0
    if proc.returncode == 0 and proc.stdout.strip().isdigit():
        return int(proc.stdout.strip())
    return 0


def _source_revision() -> str:
    env_rev = os.environ.get("SOURCE_REVISION", "").strip()
    if env_rev:
        if not COMMIT_SHA_RE.match(env_rev):
            raise ValueError(f"Invalid SOURCE_REVISION: {env_rev!r}")
        return env_rev
    rev_file = ROOT / ".source-revision"
    if rev_file.is_file():
        file_rev = rev_file.read_text(encoding="utf-8").strip()
        if not COMMIT_SHA_RE.match(file_rev):
            raise ValueError(f"Invalid .source-revision value: {file_rev!r}")
        return file_rev
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ValueError("Could not determine source revision: git is not available") from exc
    if proc.returncode != 0:
        raise ValueError(f"Could not determine source revision via git: {proc.stderr.strip()}")
    commit = proc.stdout.strip()
    if not COMMIT_SHA_RE.match(commit):
        raise ValueError(f"Unexpected git HEAD commit SHA: {commit!r}")
    return commit


def _pep440_variants(ver: str, pre: str) -> set[str]:
    compact = pre.replace(".", "")
    variants = {f"{ver}-{pre}", f"{ver}{compact}"}
    for prefix, short in (("alpha", "a"), ("beta", "b"), ("rc", "rc")):
        if compact.startswith(prefix):
            suffix = compact[len(prefix) :]
            variants.add(f"{ver}{short}{suffix or '0'}")
    return variants


def _resolve_tag_and_pkgrel(
    version: str, tag: str | None, pkgrel: str | None
) -> str:
    resolved_pkgrel = pkgrel if pkgrel is not None else os.environ.get("PKGBUILD_PKGREL", "").strip()
    tag_pkgrel: str | None = None

    if tag is not None:
        rebuild_match = re.fullmatch(
            rf"v{re.escape(version)}-(?P<rel>[2-9]|[1-9][0-9]+)", tag
        )
        pre_match = PRERELEASE_TAG_RE.match(tag)
        if tag == f"v{version}":
            tag_pkgrel = "1"
        elif rebuild_match:
            tag_pkgrel = rebuild_match.group("rel")
        elif pre_match and version in _pep440_variants(
            pre_match.group("ver"), pre_match.group("pre")
        ):
            tag_pkgrel = "1"
        else:
            raise ValueError(f"Release tag {tag!r} does not match project version {version!r}")

    if resolved_pkgrel:
        if not PKGREL_RE.match(resolved_pkgrel):
            raise ValueError(f"Unsupported pacman pkgrel: {resolved_pkgrel!r}")
        if tag_pkgrel is not None and resolved_pkgrel != tag_pkgrel:
            raise ValueError(
                f"Release tag {tag!r} expects pkgrel {tag_pkgrel!r}, got {resolved_pkgrel!r}"
            )
        return resolved_pkgrel

    return tag_pkgrel or "1"


def _source_bytes(path: Path) -> bytes:
    target = path.resolve(strict=True)
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Package source leaves the checkout: {path}")
    return target.read_bytes()


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes, *, mtime: int) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = mtime
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.type = tarfile.REGTYPE
    archive.addfile(info, io.BytesIO(data))


def prepare(
    destination: Path, tag: str | None = None, pkgrel: str | None = None
) -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    effective_pkgrel = _resolve_tag_and_pkgrel(version, tag, pkgrel)
    prerelease = PRERELEASE_TAG_RE.fullmatch(tag or "") or PRERELEASE_TAG_RE.fullmatch(
        f"v{version}"
    )
    pkgver = version
    if prerelease:
        pkgver = prerelease["ver"] + prerelease["pre"].replace(".", "")
    if not re.fullmatch(r"[0-9][A-Za-z0-9.]*", pkgver):
        raise ValueError(f"Unsupported pacman release version: {pkgver!r}")
    source_revision = _source_revision()
    mtime = _source_date_epoch()

    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / f"{SOURCE_DIR}.tar.gz"
    with archive_path.open("wb") as raw_fp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fp, mtime=0) as gz_fp:
            with tarfile.open(
                fileobj=gz_fp, mode="w", format=tarfile.GNU_FORMAT
            ) as archive:
                _add_bytes(
                    archive,
                    f"{SOURCE_DIR}/.source-revision",
                    f"{source_revision}\n".encode("utf-8"),
                    mtime=mtime,
                )
                for part, (_, _, modules, _, data_files) in PARTS.items():
                    base = f"{SOURCE_DIR}/{part}"
                    _add_bytes(
                        archive,
                        f"{base}/pyproject.toml",
                        _metadata(metadata, part).encode("utf-8"),
                        mtime=mtime,
                    )
                    for module in modules:
                        for path in sorted((ROOT / module).rglob("*.py")):
                            rel = path.relative_to(ROOT).as_posix()
                            _add_bytes(
                                archive,
                                f"{base}/{rel}",
                                _source_bytes(path),
                                mtime=mtime,
                            )
                    for name in data_files:
                        _add_bytes(
                            archive,
                            f"{base}/{name}",
                            _source_bytes(ARCH / name),
                            mtime=mtime,
                        )
    recipe = (ARCH / "PKGBUILD.in").read_text(encoding="utf-8")
    replacements = {
        "VERSION": pkgver,
        "PKGREL": effective_pkgrel,
        "PYTHON_MIN": f"{sys.version_info.major}.{sys.version_info.minor}",
        "PYTHON_MAX": f"{sys.version_info.major}.{sys.version_info.minor + 1}",
        "SHA256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    }
    for key, value in replacements.items():
        recipe = recipe.replace(f"@{key}@", value)
    (destination / "PKGBUILD").write_text(recipe, encoding="utf-8")
    # makepkg reads install scriptlets beside the PKGBUILD, not from source.
    (destination / "upscale-relay-server.install").write_text(
        (ARCH / "upscale-relay-server.install").read_text(encoding="utf-8"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--tag",
        help="validate a release, prerelease, or Arch rebuild tag against the project version",
    )
    parser.add_argument(
        "--pkgrel",
        help="Arch package release number (defaults to PKGBUILD_PKGREL, the tag's pkgrel, or 1)",
    )
    args = parser.parse_args()
    prepare(args.destination, args.tag, args.pkgrel)
