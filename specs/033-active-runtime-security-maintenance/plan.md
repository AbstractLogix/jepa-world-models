# Implementation Plan: Active tutorial runtime security maintenance

## Scope and constitution check

The maintainer approved using the latest compatible stable Python for active
projects while preserving research environments. The old current-project
3.10–3.13 constraint is amended to 3.11.5–3.14 (3.14.11 recommended), with an
explicit separation for historical research revisions. This is a backward-
incompatible support change (constitution 3.0.0); it does not change the five
core principles. Existing research specifications remain historical records.

## Compatibility

The official [CPU](https://download.pytorch.org/whl/cpu/) and
[CUDA 12.8](https://download.pytorch.org/whl/cu128/) indexes list CPython 3.14
wheels for the retained trio on Linux x86_64; CPU wheels also exist for Windows
x64 and macOS arm64. No CPython 3.15 wheel was found for the exact trio.
The CUDA torchcodec 0.10.0+cu128 wheel is Linux-only for these interpreter
versions; on Windows use the CPU setup or WSL/Linux for the complete CUDA
override. Wheel availability is not a GPU execution result.

Soup Sieve 4.0.0 requires Python >=3.11.5, which replaces the previously
vulnerable older interpreter-specific variant. Keep the normal tutorial lock
separate from any research-specific environment.

## Changes and verification

Update README, pyproject and universal uv lock; add a fresh-install Python pin.
Regenerate selected dependency versions rather than edit lock entries manually.
Resolve and test the optional Transformers extra if possible. The validation
uses synthetic/trusted inputs only and no external model downloads. Existing
scientific files, checkpoint references and protocol hashes remain unchanged.
