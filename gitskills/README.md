# What Do Agent Skills Tell Coding Agents About CI?  (MSR 2027, GitSkills)

One file, `skills_ci.py`, run step by step from a terminal. Slow steps save as they go: if something stops, run the same command again and it continues where it left off.

**Order of work: manual labels first, then the LLMs.** You label a sample by hand. The four open-weight models run on the lab PC (free, through Ollama) and are scored against your labels.

---

## A. On your laptop: setup (15 minutes)

1. Install **Python 3.10+** and **Git** (git-scm.com). On Windows, tick "Add to PATH" in both installers.
2. Unzip to a short path, e.g. `C:\msr\skills-ci`. Open the folder in VS Code, then Terminal → New Terminal:

```
python -m venv .venv
.venv\Scripts\activate                 (Windows)   |   source .venv/bin/activate   (mac/Linux)
pip install -r requirements.txt
python skills_ci.py setup              downloads the GitSkills sample, checks row counts
python skills_ci.py all                screen, RQ1, LLM items, gold sets, RQ3, RQ2b, summary  (~5 min)
```

The zip already contains these outputs. Running `all` checks that your machine gives the same numbers: compare `outputs/sample/SUMMARY.md`.

## B. On your laptop: manual labelling (~12 hours over 2–3 days)

Open **`labels/label_tool.html`** in Chrome, Edge or Firefox. It works offline and saves in the browser as you go. Choose the **Set** at the top and work through the sets in this order:

| Set | Items | What to do | Time |
|---|---|---|---|
| **pilot** | 30 | **Done.** The codebook was revised to v2 from it; its labels are in `labels/gold_labels_c1_pilot_v2.csv`. | done |
| **dev** | 50 | Label them yourself, without looking at any model output. With the prompt frozen after the pilot, dev is simply extra test data. | 3 h |
| **test** | 100 | Label them yourself, **without looking at any model output**. This set gives the paper's LLM-accuracy numbers. | 5 h |
| **negatives** | 200 | Skills the keyword screen did NOT flag. Mostly quick: pick "not ci" unless the skill really tells the agent something about CI. This answers the supervisor's question about what the keywords miss. | 2–3 h |

Keys: **1/2/3** pick relevance (actionable / mention only / not CI), **a–k** toggle the categories and the flag, **Enter** saves and goes to the next item. Untick "show definitions" once you know them.

**At the end of every session, click "Export labels (CSV)" and put the file in the `labels` folder.** Browser storage can be cleared; the exported files are your backup. "Restore" loads an export back into the page.

```
python skills_ci.py gold-import        merges all exports, lists your pilot notes, and gives the miss rate on the negatives
```

**Second coder** (supervisor or a labmate, 1–2 h): send them `label_tool.html`. They pick **Coder 2** and the **test** set, which then shows only their 40 items, and email you the exported CSV. Put it in `labels/` and run `gold-import` to get the human–human kappa.

## C. On the lab PC: the full run

Your supervisor follows **`../SUPERVISOR_RUN.md`**. It runs every step on the full GitSkills dataset with `--mode full`. The prompt is frozen at `ci-v2`. The full run also labels your human items (pilot, dev, test, negatives) with the same excerpts you saw, so they can be scored.

## D. Back on your laptop: results

Copy the `outputs/full/` folder he sends you into this folder, then:
```
python skills_ci.py gold --mode full                  adds a "splits" set to the labelling page if items were left unsettled
(label the splits set in labels/label_tool.html, export the CSV into labels/)
python skills_ci.py gold-import --mode full           merges your dev/test/negatives labels and the splits
python skills_ci.py score --set test --mode full      THE paper's LLM accuracy numbers
python skills_ci.py score --set dev --mode full
python skills_ci.py rq2 --mode full                   RQ2 categories, figure, evidence quotes
python skills_ci.py summary --mode full               every number in outputs/full/SUMMARY.md
```
If there are too many splits to settle, do a random sample and report the rest as unresolved; the EASE paper did the same.

Also hand-check **`labels/rq3_mismatch_check.csv`** (50 repos, 2–3 h). Open each link and fill `really_absent` with yes/no; this gives the false-mismatch rate for the threats section.

## Testing without models

`--dry-run` replaces the models with fake keyword "models" so you can try `label`, `score` and `agree`. **Afterwards delete** the `raw_stub-*` files and `final_labels.parquet` in `outputs/<mode>/llm/`.

## Threats to validity this design already measures

* What the keyword screen misses: your 200 negatives give the count and a 95% upper bound.
* LLM label quality: F1 and kappa on 100 held-out test items, and human–human kappa on 40 of them.
* LLM agreement: Fleiss' kappa across the 4 models, plus the share settled by the judge or by hand.
* RQ3 scanning errors: the 50-repo hand check.
