# Results (full), generated 2026-12-19 03:18

## Data

| key | value |
|---|---|
| data.distinct_contents | 1877981 |
| data.occurrences | 3797117 |
| data.repos | 282200 |

## RQ1

| key | value |
|---|---|
| rq1.ci_focus.n | 7565 |
| rq1.ci_focus.pct | 0.4 |
| rq1.ci_local_only.pct | 0.66 |
| rq1.ci_mention.n | 196327 |
| rq1.ci_mention.pct | 10.45 |
| rq1.ci_remote.n | 183854 |
| rq1.ci_remote.pct | 9.79 |
| rq1.collection.ci_mention | 10.3 |
| rq1.copied_pct.ci | 15.4 |
| rq1.copied_pct.no_ci | 16.4 |
| rq1.llm.actionable_pct_of_all_skills | 6.45 |
| rq1.llm.actionable_pct_of_flagged | 41.7 |
| rq1.llm.mention_only_pct_of_flagged | 57.4 |
| rq1.llm.not_ci_pct_of_flagged | 0.8 |
| rq1.llm.screen_miss_share | 32.4 |
| rq1.or_project.ci_mention | 1.157 |
| rq1.p_project.ci_mention | 0.043 |
| rq1.platform.github_actions_pct | 30.0 |
| rq1.platform.none_named_pct | 68.3 |
| rq1.project.ci_mention | 12.0 |
| rq1.repos_with.ci_focus | 2.38 |
| rq1.repos_with.ci_mention | 27.58 |
| rq1.repos_with.ci_remote | 26.07 |

## LLM labelling

| key | value |
|---|---|
| llm.adjudicated_items | 1059 |
| llm.band.majority | 34.6 |
| llm.band.split | 36.8 |
| llm.band.unanimous | 28.6 |
| llm.fleiss.author_config | 0.433 |
| llm.fleiss.defer_to_ci | 0.092 |
| llm.fleiss.fix_ci_failures | 0.386 |
| llm.fleiss.gates_policy | 0.438 |
| llm.fleiss.git_hooks | 0.598 |
| llm.fleiss.monitor_ci | 0.314 |
| llm.fleiss.release_deploy | 0.556 |
| llm.fleiss.relevance | 0.404 |
| llm.fleiss.restricts_agent | 0.265 |
| llm.fleiss.run_in_ci | 0.115 |
| llm.fleiss.secure_pipeline | 0.409 |
| llm.fleiss.verify_locally | 0.388 |
| llm.unresolved_items | 0 |

## RQ2

| key | value |
|---|---|
| rq2.author_config.pct | 30.6 |
| rq2.defer_to_ci.pct | 15.5 |
| rq2.fix_ci_failures.pct | 7.6 |
| rq2.gates_policy.pct | 27.8 |
| rq2.git_hooks.pct | 13.9 |
| rq2.monitor_ci.pct | 8.8 |
| rq2.release_deploy.pct | 17.7 |
| rq2.restricts_agent.pct | 26.5 |
| rq2.run_in_ci.pct | 13.2 |
| rq2.secure_pipeline.pct | 4.4 |
| rq2.verify_locally.pct | 10.7 |

## RQ2b

| key | value |
|---|---|
| rq2b.failure_handling.pct | 6.4 |
| rq2b.pct_of_ci_skills | 6.0 |
| rq2b.pins_all_sha.pct | 1.1 |
| rq2b.pins_any_sha.pct | 1.7 |
| rq2b.pull_request_target.pct | 0.9 |
| rq2b.sets_concurrency.pct | 4.3 |
| rq2b.sets_permissions.pct | 17.5 |
| rq2b.sets_timeout.pct | 4.6 |
| rq2b.skills_with_workflow_yaml | 11845 |
| rq2b.uses_branch_ref.pct | 8.9 |
| rq2b.uses_cache.pct | 19.2 |
| rq2b.uses_matrix.pct | 11.1 |
| rq2b.uses_secrets.pct | 40.5 |

## RQ3

| key | value |
|---|---|
| rq3.candidate_occurrences | 189120 |
| rq3.candidate_repos | 56762 |
| rq3.cat.coverage.in_ci | 58.5 |
| rq3.cat.hook.in_ci | 13.9 |
| rq3.cat.lint.in_ci | 39.4 |
| rq3.cat.test.in_ci | 44.6 |
| rq3.cat.type.in_ci | 26.9 |
| rq3.copy.copied.in_ci | 24.8 |
| rq3.copy.unique.in_ci | 47.1 |
| rq3.eco_mismatch_pct | 29.8 |
| rq3.has_ci_pct | 74.2 |
| rq3.has_gha_pct | 73.7 |
| rq3.or_copied | 0.346 |
| rq3.p_copied | 0.0 |
| rq3.pairs | 11387 |
| rq3.platform.match_pct | 97.6 |
| rq3.platform.n | 1772 |
| rq3.real.copied.in_ci | 25.4 |
| rq3.real.in_ci | 40.6 |
| rq3.real.nowhere | 33.1 |
| rq3.real.unique.in_ci | 48.2 |
| rq3.repos_ok | 2748 |
| rq3.reverse.mean_share | 52.0 |
| rq3.reverse.none_named_pct | 24.8 |
| rq3.reverse.repos | 1264 |
| rq3.sens.copied_in_ci_without_top10 | 25.7 |
| rq3.sens.unit_copied_in_ci | 29.0 |
| rq3.sens.unit_unique_in_ci | 49.4 |
| rq3.status.error | 59 |
| rq3.status.ok | 2748 |
| rq3.status.unavailable | 193 |
| rq3.withci.in_CI | 39.6 |
| rq3.withci.in_neither | 34.8 |
| rq3.withci.in_repo_config | 65.2 |

## Figures

- fig_rq1_ci_location.png
- fig_rq2_categories.png
- fig_rq3_alignment.png