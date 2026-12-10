# runtime-tts

Standalone ModoForge runtimes are under `runtimes/`. Each directory includes
its installer, manifest, and Python package.

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-tts.git`.
After switching branches run `git submodule update --init`.

## Shared source and installation

This repository pins one `runtime-common/` submodule. Run
`git submodule update --init` after cloning or changing branches. To upgrade
the shared code, update the submodule pointer and test the affected runtimes.

Local installers install the runtime and common sources into the selected
profile's environment. Image installers install both into the base image's
system Python with its existing constraints. Include the pinned `runtime-common/`
source in the image build context. With a runtime-directory context and a
Dockerfile that copies the whole context to `/opt/runtime`, stage the submodule's
`pyproject.toml` and `src/` under `runtime-common/` in that context. With a
repository-level context, copy those sources to `/opt/runtime-common/`
alongside the runtime at `/opt/runtime/`. The image installer also accepts
`MODOFORGE_RUNTIME_COMMON_ROOT` for a custom path.

Both installers consume source directories. The build backend generates the
installation metadata, including the CLI entry point and the runtime version.

Each runtime uses a local uv path dependency on `../../runtime-common` so it
can use its own Python and backend dependency versions. Install using the
runtime's profile script to apply its Torch and platform constraints.
