# Repository Guidelines

## Project Structure & Module Organization
- Core package: `vggt/` (models, heads, layers, utils, dependencies).
- Service API: `service.py` (Blacksheep app; served by Uvicorn).
- Demos: `demo_gradio.py`, `demo_viser.py`, `demo_colmap.py`.
- Clients/remote helpers: `vggt_client.py`, `vggt_remote.py`, `client_example.py`.
- Examples and docs: `examples/`, `docs/`.
- Tests: none yet; `test/images/` holds assets.

## Build, Test, and Development Commands
- Install (editable): `pip install -e .` (Python ≥3.10). Optional demos: `pip install -r requirements_demo.txt`.
- Run demos:
  - Gradio UI: `python demo_gradio.py`
  - Viser viewer: `python demo_viser.py --image_folder path/to/images`
  - COLMAP export: `python demo_colmap.py --scene_dir /YOUR/SCENE_DIR [--use_ba]`
- Serve API: `uvicorn service:app --host 0.0.0.0 --port 8000`
- Optional Pixi env: `pixi install && pixi shell -e default`

## Coding Style & Naming Conventions
- Python style: PEP 8, 4‑space indentation, max line length 100.
- Naming: modules `lower_snake_case.py`; functions/vars `snake_case`; classes `PascalCase`.
- Type hints required for new/modified public APIs; prefer docstrings with concise param/return notes.
- Imports grouped: stdlib, third‑party, local; avoid wildcard imports.

## Testing Guidelines
- Prefer `pytest`. Place tests under `tests/` with `test_*.py` names; use small image fixtures.
- Aim for coverage on core paths in `vggt/models` and `vggt/utils`.
- Fast tests (<10s) by default; mark slow GPU/integration tests with `@pytest.mark.slow` and skip by default.
- Run locally: `pytest -q`.

## Commit & Pull Request Guidelines
- Commits: imperative mood, concise summary, context in body; reference issues (`Fixes #123`).
- PRs: clear description, motivation, scope, before/after notes, and usage examples. Link related issues/PRs and include screenshots for UI/demos when relevant.
- CI friendliness: keep diffs focused; avoid unrelated refactors.

## Security & Configuration Tips
- Model weights download from Hugging Face; for offline runs, preload and set cache (e.g., `HF_HOME`).
- Validate all external inputs in `service.py`; never trust client file names/URLs.
- Large tensors: prefer `bfloat16/float16` with AMP where supported.

## Agent‑Specific Instructions
- Respect this file’s guidance across the entire tree.
- Do not change public API names in `vggt/` without deprecation shims and release notes.
- Prefer minimal patches; update README/examples when behavior changes.
