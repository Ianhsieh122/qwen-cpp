#!/usr/bin/env python3
"""Regression checks for the prebuilt Web UI asset provisioning.

`scripts/ui-assets.cmake` has to accept every layout a SvelteKit UI build can
produce, because the `latest` archive on the ggml-org/llama-ui bucket is built
by a different llama.cpp revision than this fork:

  - this fork's UI sets `bundleStrategy: 'single'`, so it emits
    `_app/immutable/bundle[hash].js` and `_app/immutable/assets/bundle[hash].css`;
  - a newer llama.cpp uses the default split strategy, so it emits
    `_app/immutable/entry/start[hash].js` and `_app/immutable/assets/*.css`.

Accepting only the first layout made every build that fell back to `latest`
die in `emit_files()` with "UI: missing required asset(s): bundle[hash].css".
An archive has to be checked inside `hf_download()` instead, where the next
candidate can still be tried; that check withdrawing to a warning (no embedded
UI) is what keeps CI green when the bucket is unreachable or changed shape.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/ui-assets.cmake"


def require(haystack: str, needle: str, message: str) -> None:
    if needle not in haystack:
        raise AssertionError(message)


# A minimal dist that any SvelteKit + vite-pwa build produces.
COMMON_ASSETS = {
    "index.html": "<html><script>__sveltekit_abc</script></html>",
    "build.json": '{"version":"12500"}',
    "manifest.webmanifest": '{"name":"llama.cpp"}',
    "sw.js": "if(!self.define){self.define=1}",
    "workbox-1a2b3c4d.js": 'define(["./workbox-1a2b3c4d"],function(){})',
    "_app/version.json": '{"version":"1"}',
    "favicon.ico": "ico",
}

# bundleStrategy: 'single' - what tools/ui builds
SINGLE_BUNDLE_ASSETS = {
    "_app/immutable/bundle.DRX6R7il.js": "console.log(1)",
    "_app/immutable/assets/bundle.0a1b2c.css": "body{}",
}

# default split strategy - what a newer llama.cpp builds
SPLIT_BUNDLE_ASSETS = {
    "_app/immutable/entry/start.Cde78901.js": "export const start=1",
    "_app/immutable/nodes/1.Fgh23456.js": "export default 1",
    "_app/immutable/assets/0.DRX6R7il.css": "body{}",
}


def check_script_accepts_both_layouts() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    require(
        script,
        "(^|/)_app/immutable/entry/start",
        "ui-assets.cmake must accept the SvelteKit split-build entry "
        "(_app/immutable/entry/start[hash].js) produced by a newer llama.cpp",
    )
    require(
        script,
        "(^|/)_app/immutable/assets/",
        "ui-assets.cmake must accept CSS from the SvelteKit split build "
        "(_app/immutable/assets/[name][hash].css)",
    )
    require(
        script,
        '"^bundle.*\\\\.js$"',
        "ui-assets.cmake must keep accepting this fork's single-bundle "
        "bundle[hash].js",
    )
    require(
        script,
        '"^bundle.*\\\\.css$"',
        "ui-assets.cmake must keep accepting this fork's single-bundle "
        "bundle[hash].css",
    )
    require(
        script,
        '"service-worker.js"',
        "ui-assets.cmake must accept SvelteKit's service-worker.js service worker",
    )


def check_archive_is_validated_in_hf_download() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    hf_download = script.split("function(hf_download", 1)
    if len(hf_download) != 2:
        raise AssertionError("ui-assets.cmake has no hf_download() function")
    body = hf_download[1].split("\n# ------", 1)[0]
    require(
        body,
        'ui_missing_assets("${extracted}"',
        "hf_download() must validate the extracted archive; validating only for "
        "index.html lets an unusable archive reach emit_files() and fail the whole build",
    )
    require(
        body,
        'file(REMOVE_RECURSE "${DIST_DIR}")',
        "hf_download() must drop an archive it rejected so the next candidate starts clean",
    )
    require(
        body,
        "list(REMOVE_DUPLICATES candidates)",
        "hf_download() must not fetch the same revision twice when the pinned "
        "version is already `latest`",
    )


def check_workflows_pin_a_reachable_ui_revision() -> None:
    # A fork's `git rev-list --count HEAD` never matches a llama.cpp build number
    # on the bucket (a shallow checkout even yields "b1"), so every build used to
    # spend a request on a revision that cannot exist before falling back. The
    # value has to be written out literally; deriving it from the checkout is
    # exactly what broke.
    for name in ("ci.yml", "release.yml"):
        workflow = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        line = next(
            (l.strip() for l in workflow.splitlines() if l.strip().startswith("HF_UI_VERSION:")),
            None,
        )
        if line is None:
            raise AssertionError(
                f"{name} must set HF_UI_VERSION to a revision that exists on the "
                f"llama-ui bucket; leaving it unset derives b<commit count>, which "
                f"this fork never has"
            )
        if "${{" in line:
            raise AssertionError(f"{name} must pin HF_UI_VERSION literally, got: {line}")

    release = (ROOT / ".github" / "workflows/release.yml").read_text(encoding="utf-8")
    if release.count("LLAMA_UI_HAS_ASSETS") < 2:
        raise AssertionError(
            "release.yml must assert LLAMA_UI_HAS_ASSETS on both platforms so a "
            "release never ships a llama-server without an embedded UI"
        )


def write_dist(src_dir: Path, assets: dict) -> None:
    for name, content in assets.items():
        path = src_dir / "dist" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def provision(work: Path, src_dir: Path, tag: str) -> "subprocess.CompletedProcess":
    build = work / f"build-{tag}"
    build.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            "cmake",
            f"-DUI_SOURCE_DIR={src_dir}",
            f"-DUI_BINARY_DIR={build}",
            f"-DLLAMA_SOURCE_DIR={ROOT}",
            "-DHF_BUCKET=ggml-org/llama-ui",
            "-DHF_VERSION=",
            "-DHF_ENABLED=OFF",
            "-DBUILD_UI=OFF",
            "-DLLAMA_UI_GZIP=OFF",
            "-DLLAMA_BUILD_NUMBER=1",
            "-P",
            str(SCRIPT),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


def embeds_assets(work: Path, tag: str) -> bool:
    header = work / f"build-{tag}" / "ui.h"
    if not header.exists():
        return False
    return "#define LLAMA_UI_HAS_ASSETS 1" in header.read_text(encoding="utf-8")


def check_provisioning_behaviour() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        for tag, extra in (
            ("single", SINGLE_BUNDLE_ASSETS),
            ("split", SPLIT_BUNDLE_ASSETS),
        ):
            src_dir = work / f"src-{tag}"
            write_dist(src_dir, {**COMMON_ASSETS, **extra})
            result = provision(work, src_dir, tag)
            if result.returncode != 0:
                raise AssertionError(
                    f"ui-assets.cmake rejected the '{tag}' dist layout "
                    f"(exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
                )
            if not embeds_assets(work, tag):
                raise AssertionError(f"'{tag}' dist layout produced ui.h without LLAMA_UI_HAS_ASSETS")

        # A truncated tree from our own build still has to fail loudly.
        truncated = {k: v for k, v in COMMON_ASSETS.items() if k != "workbox-1a2b3c4d.js"}
        src_dir = work / "src-truncated"
        write_dist(src_dir, {**truncated, **SINGLE_BUNDLE_ASSETS})
        result = provision(work, src_dir, "truncated")
        if result.returncode == 0:
            raise AssertionError("ui-assets.cmake accepted a truncated local dist tree")
        if "UI: missing required asset(s)" not in result.stderr + result.stdout:
            raise AssertionError(
                "a truncated local dist should report the missing assets, got:\n"
                f"{result.stdout}\n{result.stderr}"
            )

        # No assets at all (bucket unreachable / archive rejected) must warn and
        # still generate ui.cpp, otherwise the llama-server target cannot build.
        src_dir = work / "src-empty"
        src_dir.mkdir()
        result = provision(work, src_dir, "empty")
        if result.returncode != 0:
            raise AssertionError(
                "ui-assets.cmake failed instead of warning when no assets are available:\n"
                f"{result.stdout}\n{result.stderr}"
            )
        if embeds_assets(work, "empty"):
            raise AssertionError("ui.h claims embedded assets for an empty dist tree")
        if "building without an embedded UI" not in result.stderr + result.stdout:
            raise AssertionError("missing warning for the no-assets fallback")


def main() -> None:
    check_script_accepts_both_layouts()
    check_archive_is_validated_in_hf_download()
    check_workflows_pin_a_reachable_ui_revision()

    if shutil.which("cmake") is None:
        print("[ui-assets-static] cmake not found, skipped provisioning behaviour checks")
        return

    check_provisioning_behaviour()
    print("[ui-assets-static] ok")


if __name__ == "__main__":
    main()
