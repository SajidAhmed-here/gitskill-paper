# Codebook: CI guidance in agent skills (v2, frozen 2026-12-13)

The same wording is used in three places: the LLM prompt (section 3b of `skills_ci.py`, `PROMPT_VERSION = "ci-v2"`), the human labelling page (`labels/label_tool.html`), and the paper.

**History.** v1 was drafted from 65 CI-mentioning skills in the GitSkills sample. v2 was revised after labelling the 30-skill pilot set: 8 pilot items had been marked unclear, and the five changes are listed at the end. From now on the codebook is frozen. Do not change it after the LLM run or after looking at test-set results.

Coders read the frozen excerpt shown in the page (the same text the LLMs see), not the live GitHub file.

## Step 1 · relevance (exactly one)

| value | when | example |
|---|---|---|
| `actionable` | At least one concrete instruction, rule, command or procedure about CI or git hooks of the project the agent works on. A rule that only **restricts** what the agent may do with CI also counts. | "Do not declare the PR done until CI checks pass." · "Ask before modifying CI/CD pipelines." |
| `mention_only` | CI appears only in passing: a list, table, role description, commit-type list or background, or as a one-line best practice that does not say how. | "DevOps: Deployment, CI/CD, Docker" · `ci:` commit prefix · "Test both flag states in CI" |
| `not_ci` | The word means something else: "95% CI", the agent's own step-by-step "pipeline", a data/ML pipeline, "pre-commit" as an ordinary verb. Also when CI is only the target of attacks or audits of other people's systems. | "You are the build pipeline controller: check → plan → execute" |

## Step 2 · categories (only when actionable; several can apply)

| id | category | code 1 when the skill tells the agent to ... | example |
|---|---|---|---|
| `author_config` | Author or modify CI configuration | create, edit, structure or optimise CI config (workflow YAML, jobs, triggers, matrices, caching, version pins), or gives a workflow template to copy | "Update `flutter_version` in `.github/workflows/` to `3.41.x`" |
| `secure_pipeline` | Secure the pipeline | harden the CI itself: least-privilege permissions, SHA-pinned actions, OIDC, secrets kept out of files and logs, workflow security scans (zizmor). **Simply setting a secret a workflow needs does not count.** | "Scan GitHub Actions workflows with zizmor" |
| `release_deploy` | Release and deployment pipelines | deploy, publish or release steps **run by CI**. Deploys the agent does by hand don't count. | "deploy job: needs test, only on main" |
| `verify_locally` | Verify locally before pushing | run checks locally **and link them to CI**: they are what CI runs, they make CI pass, they mirror CI, or they are a required gate before commit, push, PR or "done". **Just "run the tests" as a step does not count.** | "Run `pnpm run check` (what CI runs)" · "zero errors before pushing" |
| `git_hooks` | Git hooks | set up, run or obey pre-commit / husky / lefthook / pre-push hooks | "If the pre-commit hook fails, fix it; never `--no-verify`" |
| `monitor_ci` | Monitor CI after pushing | check, wait for or poll CI status; not done or merged until green | "`gh pr checks --watch`" |
| `fix_ci_failures` | Diagnose and fix CI failures | read CI logs, triage, reproduce and fix failing jobs, or use CI runs and logs as evidence while debugging | "Try reproducing in CI; read CI logs for clues" |
| `gates_policy` | Gates and merge policy | treat checks as merge requirements: required checks, branch protection, thresholds that fail the pipeline | "Every migration must pass CI before it is mergeable" |
| `run_in_ci` | Run a tool or agent inside CI | run the skill's tool, the agent or a script inside a pipeline (headless mode, CI flags or env vars, triggering the workflow, configuring what it needs) | "Install OpenSCAD in the CI image and render every variant" |
| `defer_to_ci` | Divide work with CI | say what CI already runs or covers, treat CI as the source of truth, or leave checks to CI | "After the PR, CI runs ruff and the test matrix" |

## Step 3 · flag

| id | code 1 when |
|---|---|
| `restricts_agent` | the skill limits what the agent may do with CI, hooks or required checks: never bypass, skip or disable them; don't edit CI config without confirmation; don't merge, open a PR or declare done while CI or required checks are failing |

## Edge cases

* Routing tables and keyword lists that contain "CI/CD" → `mention_only`.
* "Set up CI/CD" with no detail → `mention_only`. If the skill says how → `actionable` + `author_config`.
* Conventional-Commits types (`ci:`) → `mention_only`.
* Security skills that audit *someone else's* Jenkins or GitLab → `not_ci`. Hardening the project's own pipeline → `actionable` + `secure_pipeline`.
* Pre-commit hooks count as CI guidance even when no hosted CI is mentioned.
* Deploying or pushing by hand ("ask before git push or a production deploy") is about the agent's actions, not CI → no category, and not `restricts_agent`.
* Non-English skills: label them if you can read the language (or a translation is clear); otherwise write `language` in the notes.

## Changes v1 → v2 (from the pilot)

1. `verify_locally` now requires a link to CI or a required gate. Plain "run the tests" no longer counts; this keeps the study on CI and away from testing.
2. A rule that only restricts the agent's CI actions makes a skill `actionable` (flag only, no category).
3. A one-line best practice that doesn't say how is `mention_only`.
4. "Says what CI runs" is `defer_to_ci`.
5. Setting a secret a workflow needs is `run_in_ci` (setup), not `secure_pipeline`.
