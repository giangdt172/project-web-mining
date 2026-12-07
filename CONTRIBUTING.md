# Contributing

Start here before working on a feature, whether you are a teammate or a coding
agent. This page is the practical workflow: branches, commits, tests, pull
requests and the rules that keep our results valid. The research design lives in
the [v3 design spec](docs/stack_overflow_quality_aware_expert_recommendation_v3.md);
this page does not repeat it.

> **Coding agents:** follow every section below. When this page and the design
> spec disagree on method (labels, features, evaluation), the spec wins; mention
> the conflict in your handoff.

## 1. Before you start

1. Update your local `main`: `git switch main && git pull --rebase origin main`.
   Git refuses if you have uncommitted changes; commit them on a branch or
   `git stash` them first.
2. Read, in this order:
   - [README.md](README.md): project layout and pipeline scripts.
   - The [design spec](docs/stack_overflow_quality_aware_expert_recommendation_v3.md):
     always §3 (point-in-time rules), plus the sections you touch. §11 lists the
     milestones (M1–M8) and their exit criteria.
   - The log for your milestone, `docs/milestone_<n>_*.md`: what was built, how to
     run it, and the results so far. Not every milestone has one.
   - The affected source and tests.
3. Check what is still a stub: `grep -rn NotImplementedError src`.
4. Check that nobody else is on the same work: look at open pull requests and
   remote branches (`git fetch && git branch -r`). One person owns a shared
   interface at a time (see [section 6](#shared-interfaces)).
5. Write down the task: objective, files you will change, what is out of scope, and
   how you will know it works. Split a big feature into small, reviewable tasks.

## 2. Branches

Never commit feature work directly to `main`. Create a branch from an up-to-date
`main` for every feature, fix or docs change:

```bash
git switch main && git pull --rebase origin main
git switch -c feat/m6-dense-retrieval
```

Name branches `<type>/<milestone>-<short-slug>`. Leave out the milestone when the
work belongs to none (`fix/snapshot-rebuild`).

| Type | Use for |
|---|---|
| `feat` | New behavior |
| `fix` | Bug fixes |
| `refactor` | Behavior-preserving restructuring |
| `test` | Tests only |
| `docs` | Documentation only |
| `chore` | Tooling, dependencies, housekeeping |

- One feature per branch. Keep branches short-lived and merge in slices.
- Keep the branch current with `git pull --rebase origin main`. Do not force-push a
  branch someone else is using without telling them.
- Running several agents in parallel? Give each its own branch and worktree:
  `git worktree add ../web-mining-m6 -b feat/m6-dense-retrieval`. `data/` contents
  are gitignored, so a new worktree starts without any datasets or snapshots.

## 3. Commits

- Use [Conventional Commits](https://www.conventionalcommits.org/):
  `type(scope): imperative summary`, for example
  `feat(graph): add asker-answerer edges`. Scopes usually match a package or area:
  `data`, `graph`, `retrieval`, `eval`, `viz`, `config`. Explain *why* in the body
  when it is not obvious.
- Make small, logical commits that each pass the tests.
- Stage explicit paths (`git add src/so_expert_rec/graph/ppr.py tests/test_graph_and_ppr.py`).
  Avoid `git add -A` and `git add .`: they sweep up personal edits, local tool
  folders such as `.codegraph/`, and generated files.
- Never commit credentials (GCP, Kaggle), data dumps, Parquet/NumPy files,
  snapshots, embeddings or generated reports. `.gitignore` covers the usual
  locations; do not bypass it with `git add -f`. Clear notebook outputs first.
- Agent-assisted commits may carry a `Co-Authored-By:` trailer for the agent.

## 4. Development environment

Python 3.10 or newer, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev      # base dependencies + pytest and ruff
uv sync --all-extras     # also dense (torch), ltr and demo; a large download
```

You also need `7z` (p7zip) on your `PATH` to read `.7z` dumps directly.

Scripts run in numeric order and take a config. Use the small Data Science sample
for development. Put its dump in `data/raw/` first; see
[milestone 1](docs/milestone_1_implementation.md).

```bash
CFG=configs/sample_datascience.yaml
uv run python scripts/01_extract_and_validate.py --config $CFG
uv run python scripts/02_build_dataset.py --config $CFG
uv run python scripts/03_build_snapshots.py --config $CFG --split val
uv run python scripts/04_run_tuning.py --config $CFG --milestone 2
```

Milestones 3 and 4 continue from the tuned config of the previous one; see
[milestone 3](docs/milestone_3_implementation.md) and
[milestone 4](docs/milestone_4_implementation.md).

- **Always pass `--config`.** Scripts 01–04 default to `configs/default.yaml`,
  which is the full Stack Overflow dataset.
- **Watch disk space.** Tuning leaves many snapshot variants behind; the sample alone
  can reach about 1 GB in `data/snapshots/`.
- **Give each dataset its own paths** in its config, as `sample_datascience.yaml`
  does, so runs never mix.

## 5. Tests

There is no CI yet, so your local run is the only check. Before every push:

```bash
uv run pytest -q
uv run ruff check path/to/changed_file.py
```

- Tests use `pytest` with small synthetic fixtures; they need no real dataset. Add or
  change tests with the behavior. A feature without tests is not done.
- `ruff check .` already reports some older findings. Do not add new ones, and do
  not mix a repo-wide `ruff format` or `--fix` into a feature branch.
- Anything that reads dated events needs a **leakage test**: an event on or after the
  first day of month `M` must not affect snapshot `S_M`. Follow
  [tests/test_point_in_time_leakage.py](tests/test_point_in_time_leakage.py).
- Import optional dependencies (`torch`, `sentence-transformers`, `lightgbm`,
  `fastapi`) lazily, and skip their tests cleanly when they are missing.
- For critical logic (time boundaries, labels, PPR, metrics), break the code on
  purpose once and confirm a test fails.
- Passing tests do not prove a ranking improvement. Run the validation evaluation,
  or say plainly that you did not.

## 6. Rules that keep results valid

A mistake here usually does not crash. It quietly produces wrong numbers.

### No time leakage

- Features for questions in month `M` use only data dated **before the first day of
  `M`**. This includes IDF, `μ_t`, `κ` and BM25 statistics.
- Queries use the **initial** title, body and tags from `PostHistory`.
- Never use dump-time fields as features: `Users.Reputation`, `LastAccessDate`,
  `Posts.Score`, `ViewCount`, `AnswerCount`, `FavoriteCount`, `ClosedDate`.

### The test set is touched once

- Tune on validation months 1–4 and check for overfitting on months 5–6.
- `scripts/05_evaluate_test.py` evaluates the test splits. Run it only with a frozen
  config, after the team agrees. Never change parameters because of a test result.
- `scripts/06_run_ablations_and_analyses.py` **uses the main test split by default**.
  While developing, always pass `--split val_all` or `--split val_check`.

### Fair comparisons

- Every system ranks the same full candidate pool, with the same tie-breaking. No
  sampled negatives.
- Each hypothesis (H1–H4) changes exactly one thing. Baselines get equal tuning effort.
- Report confidence intervals and Holm-corrected p-values, including null results. If
  the complex system does not clearly win, keep the simpler one.
- Keep seeds in the config, and record which config and dataset produced a number.
  Sample results are not full Stack Overflow results.

### Caches can be stale

Snapshots are cached by a hash of **config parameters**
(`cache_key_for_stage` in [config.py](src/so_expert_rec/config.py)). The hash does not
cover the code or the input data.

- Added a parameter that changes a cached artifact? Add it to the cache key.
- Changed snapshot or graph code, or rebuilt the dataset? Move that dataset's
  `data/snapshots/<dataset>/` aside and build again.
- Do not rely on `03_build_snapshots.py --rebuild`: it currently recomputes
  snapshots and graphs without replacing the cached files.

### Shared interfaces

Agree with the team before changing these, because most of the code depends on them:
`ExperimentConfig` and cache keys, the Parquet/NPZ files in `data/processed/`,
`PrecomputedStore` and `MonthlySnapshot`, `HeterogeneousGraph`, and the labels and
metrics.

### Data and scope

- Raw dumps and tuned configs are slow to recreate. Ask before deleting anything in
  `data/` or `reports/`.
- Before a BigQuery export, do a dry run to see how much data it scans.
- Posts are CC BY-SA: keep attribution and links when showing them publicly.
- Do not refactor code outside your task, and leave unrelated working-tree changes
  alone.

## 7. Documentation

Update docs in the same pull request as the code:

- the design spec, **before** changing the method it describes;
- your milestone's log (`docs/milestone_<n>_*.md`): what was built, how to run it,
  results, and next steps;
- the README, when you add a script or change how one is used.

Label proposed features as proposed until they exist. Check a command's real `--help`
before documenting it. Generated output stays in the ignored `reports/` folder; copy
the key numbers into the milestone log.

## 8. Pull requests

1. Push your branch and open a pull request into `main`.
2. Describe what changed and why, the milestone, any config or interface changes, the
   commands you ran with their results (including skips), and what is unfinished.
   For ranking changes, add before/after validation metrics.
3. Get a review, from the owner of any shared interface you touched.
4. Merge through the pull request, then delete the branch.

Checklist:

- [ ] Branch created from up-to-date `main`; one feature only
- [ ] Tests added or updated; `pytest` passes; no new `ruff` findings
- [ ] No time leakage; leakage test added if dated data is involved
- [ ] Nothing tuned on the test set
- [ ] Cache keys updated if cached artifacts changed
- [ ] No secrets, datasets or generated output committed
- [ ] Docs and milestone log updated

## 9. Rules for coding agents

- Create the feature branch before editing files; never work on `main`.
- Unless the person you are working with has said otherwise, give them the commit and
  push commands, and let them run git, PRs and merges themselves.
- Ask before anything outward-facing or hard to undo: pushing, opening or merging PRs,
  deleting data, running the test evaluation, or using BigQuery or Kaggle quota.
- If a `.codegraph/` index exists, use CodeGraph before grepping or reading files.
- Estimate disk, memory and runtime before full-dataset runs or large downloads.
- Report problems you find, including in real data, rather than working around them.
  Never invent or round up results.
- Finish with a handoff in the pull request or milestone log:

```markdown
**Done:** what changed, and why
**Verified:** commands run and their results
**Not verified:** skipped checks, and why
**Next:** remaining work, known problems, where to continue
```
