"""Verify the source payload and metadata used by the real pacman build."""

import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_arch", ROOT / "packaging/arch/prepare.py")
prepare_arch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_arch)

_EXPECTED = {
    "common": ({"relay_media", "relay_protocol"}, set(), set()),
    "client": (
        {"desktop_client", "relay_client_core"},
        {"relay-client", "relay-desktop"},
        {"upscale-relay-client.desktop"},
    ),
    "server": (
        {"relay_server", "upscale_cli"},
        {"relay-server", "relay-server-gui", "upscale-cli"},
        {"upscale-relay-server.service"},
    ),
}


@pytest.fixture(autouse=True)
def packaging_environment(monkeypatch):
    monkeypatch.delenv("PKGBUILD_PKGREL", raising=False)
    monkeypatch.setenv("SOURCE_REVISION", "a" * 40)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")


def _stage_minimal_checkout(root: Path, version: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    updated = re.sub(
        r'(?m)^version\s*=\s*"[^"]+"',
        f'version = "{version}"',
        pyproject_text,
        count=1,
    )
    (root / "pyproject.toml").write_text(updated, encoding="utf-8")
    for _, _, modules, _, _ in prepare_arch.PARTS.values():
        for module in modules:
            pkg_dir = root / module
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    arch_dir = root / "packaging" / "arch"
    arch_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "PKGBUILD.in",
        "upscale-relay-client.desktop",
        "upscale-relay-server.service",
        "upscale-relay-server.install",
    ):
        shutil.copy2(ROOT / "packaging" / "arch" / name, arch_dir / name)


# Bugs caught: 0, False positives: 1
def test_each_package_contains_only_its_code_and_metadata(tmp_path):
    upstream = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    prepare_arch.prepare(tmp_path, f"v{upstream['version']}")
    source = tmp_path / "upscale-relay.tar.gz"
    with tarfile.open(source) as archive:
        names = archive.getnames()
        assert all("__pycache__" not in name for name in names)
        assert "upscale-relay/.source-revision" in names
        revision = archive.extractfile("upscale-relay/.source-revision").read().decode("utf-8").strip()
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
        part_names = [name for name in names if name != "upscale-relay/.source-revision"]
        assert {name.split("/")[1] for name in part_names} == set(_EXPECTED)
        packaged_modules = []
        for part, (modules, commands, data) in _EXPECTED.items():
            top = {name.split("/")[2] for name in part_names if name.split("/")[1] == part}
            assert top == modules | data | {"pyproject.toml"}, part
            packaged_modules += modules
            project = tomllib.loads(
                archive.extractfile(f"upscale-relay/{part}/pyproject.toml").read().decode("utf-8")
            )["project"]
            assert project["name"] == f"upscale-relay-{part}"
            assert project["version"] == upstream["version"]
            assert project.get("scripts", {}) == {
                name: upstream["scripts"][name] for name in commands
            }
            assert "optional-dependencies" not in project
            common = f"upscale-relay-common=={upstream['version']}"
            if part == "common":
                assert project["dependencies"] == [
                    dep for dep in upstream["dependencies"] if re.match(r"av\b", dep)
                ]
            elif part == "client":
                assert project["dependencies"] == (
                    [*upstream["dependencies"], common]
                    + upstream["optional-dependencies"]["gui"]
                )
            else:
                assert project["dependencies"] == [*upstream["dependencies"], common]
        # Every importable package of the project is in exactly one pacman package.
        assert sorted(packaged_modules) == sorted(
            prefix.rstrip("*") for prefix in tomllib.loads(
                (ROOT / "pyproject.toml").read_text(encoding="utf-8")
            )["tool"]["setuptools"]["packages"]["find"]["include"]
        )
    recipe = (tmp_path / "PKGBUILD").read_text(encoding="utf-8")
    assert hashlib.sha256(source.read_bytes()).hexdigest() in recipe
    release, _, prerelease = upstream["version"].partition("-")
    assert f"pkgver={release}{prerelease.replace('.', '')}\n" in recipe
    assert "pkgrel=1\n" in recipe
    assert not re.search(r"@[A-Z_]+@", recipe)  # every placeholder filled
    assert (tmp_path / "upscale-relay-server.install").is_file()


# Bugs caught: 0, False positives: 0
def test_server_package_depends_on_system_cuda():
    # The Linux runtime installs only ONNX Runtime and TensorRT; CUDA 13 and
    # cuDNN 9 are the sonames its providers link against.
    recipe = (ROOT / "packaging/arch/PKGBUILD.in").read_text(encoding="utf-8")
    server = recipe.split("package_upscale-relay-server()", 1)[1]
    for dependency in ("'cudnn>=9'", "'cudnn<10'", "'libcudart.so=13-64'", "'libcublas.so=13-64'",
                       "'python-pip'", "'nvidia-utils'", "'ffmpeg'"):
        assert dependency in server


# Bugs caught: 0, False positives: 0
def test_release_tag_must_match_packaged_version(tmp_path):
    destination = tmp_path / "build"
    with pytest.raises(ValueError, match="does not match"):
        prepare_arch.prepare(destination, "v99999.0.0")
    assert not destination.exists()


# Bugs caught: 0, False positives: 0
def test_prepare_archive_is_deterministic_and_embeds_source_revision(tmp_path, monkeypatch):
    rev = "b" * 40
    monkeypatch.setenv("SOURCE_REVISION", rev)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000123")

    first = tmp_path / "first"
    second = tmp_path / "second"
    prepare_arch.prepare(first)
    prepare_arch.prepare(second)

    first_bytes = (first / "upscale-relay.tar.gz").read_bytes()
    second_bytes = (second / "upscale-relay.tar.gz").read_bytes()
    assert first_bytes == second_bytes
    assert (first / "PKGBUILD").read_text(encoding="utf-8") == (
        second / "PKGBUILD"
    ).read_text(encoding="utf-8")

    with tarfile.open(first / "upscale-relay.tar.gz") as archive:
        for member in archive.getmembers():
            assert member.mtime == 1700000123
            assert member.uid == 0 and member.gid == 0
            assert member.uname == "root" and member.gname == "root"
        assert archive.extractfile("upscale-relay/.source-revision").read().decode("utf-8") == f"{rev}\n"

    recipe = (first / "PKGBUILD").read_text(encoding="utf-8")
    for pkg in ("upscale-relay-common", "upscale-relay-client", "upscale-relay-server"):
        assert f"/usr/share/doc/{pkg}/source-revision" in recipe


# Bugs caught: 0, False positives: 0
def test_prepare_supports_pkgrel_override_and_arch_rebuild_tags(tmp_path, monkeypatch):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    # Tag-only rebuild derives pkgrel from the tag without explicit arg or env.
    from_tag_only = tmp_path / "tag-only"
    prepare_arch.prepare(from_tag_only, tag=f"v{version}-2")
    assert "pkgrel=2\n" in (from_tag_only / "PKGBUILD").read_text(encoding="utf-8")

    from_arg = tmp_path / "arg"
    prepare_arch.prepare(from_arg, tag=f"v{version}-2", pkgrel="2")
    assert "pkgrel=2\n" in (from_arg / "PKGBUILD").read_text(encoding="utf-8")

    monkeypatch.setenv("PKGBUILD_PKGREL", "3")
    from_env = tmp_path / "env"
    prepare_arch.prepare(from_env, tag=f"v{version}-3")
    assert "pkgrel=3\n" in (from_env / "PKGBUILD").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="expects pkgrel"):
        prepare_arch.prepare(tmp_path / "mismatch", tag=f"v{version}-2", pkgrel="4")

    with pytest.raises(ValueError, match="Unsupported pacman pkgrel"):
        prepare_arch.prepare(tmp_path / "badrel", pkgrel="0")


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    "manifest_version, tag, expected_pkgver",
    [
        ("0.27.0a1", "v0.27.0-alpha.1", "0.27.0alpha1"),
        ("0.27.0-alpha.1", "v0.27.0-alpha.1", "0.27.0alpha1"),
        ("0.27.0-alpha.1", None, "0.27.0alpha1"),
        ("0.27.0b1", "v0.27.0-beta.1", "0.27.0beta1"),
        ("0.27.0-beta.1", "v0.27.0-beta.1", "0.27.0beta1"),
        ("0.27.0rc2", "v0.27.0-rc.2", "0.27.0rc2"),
        ("0.27.0-rc.2", "v0.27.0-rc.2", "0.27.0rc2"),
    ],
)
def test_prepare_derives_pacman_prerelease_pkgver_and_keeps_python_version(
    tmp_path, monkeypatch, manifest_version, tag, expected_pkgver
):
    fake_root = tmp_path / "repo"
    _stage_minimal_checkout(fake_root, manifest_version)
    monkeypatch.setattr(prepare_arch, "ROOT", fake_root)
    monkeypatch.setattr(prepare_arch, "ARCH", fake_root / "packaging" / "arch")

    out = tmp_path / "out"
    prepare_arch.prepare(out, tag=tag)

    recipe = (out / "PKGBUILD").read_text(encoding="utf-8")
    assert f"pkgver={expected_pkgver}\n" in recipe
    assert "pkgrel=1\n" in recipe
    with tarfile.open(out / "upscale-relay.tar.gz") as archive:
        for part in ("common", "client", "server"):
            project = tomllib.loads(
                archive.extractfile(f"upscale-relay/{part}/pyproject.toml").read().decode("utf-8")
            )["project"]
            assert project["version"] == manifest_version


# Bugs caught: 0, False positives: 0
def test_prepare_source_revision_file_and_missing_git_fallbacks(tmp_path, monkeypatch):
    fake_root = tmp_path / "snapshot"
    _stage_minimal_checkout(fake_root, "0.27.0")
    monkeypatch.setattr(prepare_arch, "ROOT", fake_root)
    monkeypatch.setattr(prepare_arch, "ARCH", fake_root / "packaging" / "arch")
    monkeypatch.delenv("SOURCE_REVISION", raising=False)
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)

    def missing_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing_git)

    # Without env, .source-revision, or git, revision resolution fails cleanly.
    with pytest.raises(ValueError, match="git is not available"):
        prepare_arch.prepare(tmp_path / "no-marker")

    # Invalid .source-revision marker is rejected.
    (fake_root / ".source-revision").write_text("not-a-sha\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid .source-revision"):
        prepare_arch.prepare(tmp_path / "bad-marker")

    # Valid .source-revision succeeds even without git; mtime falls back to 0.
    marker = "c" * 40
    (fake_root / ".source-revision").write_text(f"{marker}\n", encoding="utf-8")
    out = tmp_path / "ok"
    prepare_arch.prepare(out)
    with tarfile.open(out / "upscale-relay.tar.gz") as archive:
        assert archive.extractfile("upscale-relay/.source-revision").read().decode("utf-8") == f"{marker}\n"
        assert all(member.mtime == 0 for member in archive.getmembers())


# Bugs caught: 0, False positives: 0
@pytest.mark.skipif(sys.platform == "win32", reason="symlinks require privileges on Windows")
def test_prepare_rejects_symlinks_escaping_checkout(tmp_path, monkeypatch):
    fake_root = tmp_path / "repo"
    _stage_minimal_checkout(fake_root, "0.27.0")
    outside = tmp_path / "outside.py"
    outside.write_text("# secret\n", encoding="utf-8")
    (fake_root / "relay_protocol" / "escape.py").symlink_to(outside)

    monkeypatch.setattr(prepare_arch, "ROOT", fake_root)
    monkeypatch.setattr(prepare_arch, "ARCH", fake_root / "packaging" / "arch")

    with pytest.raises(ValueError, match="leaves the checkout"):
        prepare_arch.prepare(tmp_path / "out")
