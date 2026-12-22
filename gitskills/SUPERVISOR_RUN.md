# Running the LLM panel on the lab PC (about 15 minutes of setup, then a few hours unattended)

The four open-weight models from Abrokwah & Ghaleb (EASE 2026), run through Ollama, label 1,533 agent-skill excerpts. Each run saves after every answer, so if it stops, run the same command again and it continues.

## 1. Install (once)

* **Ollama**: https://ollama.com/download
* **Python 3.10+**, then, in this folder: `pip install -r requirements.txt`
* Let Ollama answer 4 requests at a time, then restart Ollama:
  * Windows: `setx OLLAMA_NUM_PARALLEL 4`, then quit and reopen the Ollama app
  * Linux: `OLLAMA_NUM_PARALLEL=4 ollama serve`

## 2. Download the models

```
ollama pull llama3.1:8b
ollama pull gemma3:12b
ollama pull mistral:7b
ollama pull phi4:14b
```

Optional, if the GPU has **24 GB or more**: a larger judge for split labels. Run `ollama pull gemma3:27b`, then open `skills_ci.py`, find `OLLAMA_JUDGE=None` in SETTINGS at the top and change it to `OLLAMA_JUDGE="gemma3:27b"`. Without a judge, split labels are settled by hand later.

## 3. Run

```
python skills_ci.py llm-test     2 items per model: every line should say parsed=True
python skills_ci.py label        4 models x 1,533 items (prints progress and time left)
python skills_ci.py agree        Fleiss' kappa, 3-of-4 consensus, judge on split labels
```

No dataset download is needed: the items are already in `outputs/sample/llm/items.parquet`. Please don't open `outputs/sample/llm/` until Max has finished his manual test labels.

## 4. Send back

Zip the folder **`outputs/sample/llm/`** (the `raw_*.jsonl` files and `final_labels.parquet`) and send it to Max.

## If something goes wrong

* `llm-test` says Ollama is not reachable: start the Ollama app (or `ollama serve`).
* `llm-test` says a model is missing: run the `ollama pull` it prints.
* Out of GPU memory: set `OLLAMA_WORKERS=2` in SETTINGS and restart Ollama with `OLLAMA_NUM_PARALLEL=2`.
* Any other error: rerun the same command. It skips finished items.
