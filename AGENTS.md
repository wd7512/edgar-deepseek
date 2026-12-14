# Agent instructions

- **Never touch the upstream repo.** Upstream is Reilly Tilbury's EDGAR, `https://github.com/reillytilbury/EDGAR` — read-only reference only. Never push to it (any branch or tag, `--delete`, or `push origin HEAD` from a script), never open or retarget a pull request or issue against it, and never create, comment on, or delete anything there. No exceptions, even if a remote points there or GitHub offers it as a pull-request base. Our only writable remote is `origin` = `https://github.com/wd7512/edgar-deepseek` (a fork of upstream): before every push, verify `git remote get-url origin` is exactly that URL, and stop and ask if it is anything else or if any remote points at upstream. Pull requests are only ever opened within `wd7512/edgar-deepseek` itself.
- Use `uv` for everything: `uv sync --locked`, `uv run pytest`, `uv run gate`, `uv run check`. No pip, no direct `python`.
- The six upstream modules in `src/edgar_upstream/` (`diagnostic`, `genetic_helpers`, `hypothesis_engine`, `loss_functions`, `seed_programs`, `utils`) are frozen at upstream commit `0943922`. Never edit them or add an `__init__.py` there; `edgar_study.upstream.import_upstream` refuses to run if they differ.
- Never call paid models or pass `--allow-paid`. Tests must not need the dataset, an API key or the network.
- Work only in your worktree. One change, one commit. Push your own branch, or the branch of a pull request you were asked to update, whenever you commit; open a pull request when the work is done. Never push to `main` or force-push. Do not use `gh`.
- Tests first: write the test, see it fail for the expected reason, then write the code. Assert on outputs, not on which internal functions were called.
- Add a fragment file under `changes/` for every branch.
- No comments in code unless asked. Docstrings on public functions are fine. Log with `logging`; `print` only for a command's final output.
- Do not add a dependency unless the brief names it.
- Never pipe a gate or test command through `tail` or `head`; report the real exit code.
