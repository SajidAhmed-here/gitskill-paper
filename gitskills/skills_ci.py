#!/usr/bin/env python3
"""
skills_ci.py  --  "What Do Agent Skills Tell Coding Agents About CI?"  (MSR 2027 Mining Challenge, GitSkills)

ONE file, run step by step from a terminal (VS Code: Terminal -> New Terminal):

    python skills_ci.py setup                 install check + download the data
    python skills_ci.py features              classify every skill once (keyword screen, tools)   [resumable]
    python skills_ci.py rq1                   RQ1: how often skills mention CI, and where
    python skills_ci.py prepare               pick the skills for the LLMs + frozen excerpts
    python skills_ci.py gold                  hand-labelling sets (pilot/dev/test/negatives) + labels/label_tool.html
    python skills_ci.py gold-import           read your exported labels (labels/gold_labels_*.csv), human kappa
    python skills_ci.py llm-test              send 2 test items to every model (check names / server)
    python skills_ci.py label [--set dev]     LLM panel labels the items (dev only while tuning the prompt) [resumable]
    python skills_ci.py score --set dev|test  models + consensus vs your labels (test = the number for the paper)
    python skills_ci.py agree                 agreement, consensus, adjudication; split items go to the labelling page
    python skills_ci.py rq2                   RQ2: kinds of CI guidance (+ RQ2b workflow practices)
    python skills_ci.py rq3                   RQ3: does the guidance fit the repository's real CI    [resumable]
    python skills_ci.py summary               every headline number in one file (outputs/<mode>/SUMMARY.md)
    python skills_ci.py all                   features, rq1, prepare, rq3, rq2, summary (no LLM, no coding)

Options:  --mode sample|full   (default: sample)     --dry-run  (fake keyword "models", to test the LLM steps)
          --models a,b,c       (label only these models this time)      --set dev|test|negatives|pilot

Everything is written to outputs/<mode>/ next to this file. Every slow step saves as it goes:
if it stops (laptop sleeps, Wi-Fi drops), run the same command again and it continues.

Requirements (once):  pip install pandas numpy pyarrow duckdb statsmodels scikit-learn matplotlib openai requests huggingface_hub
                      and Git (https://git-scm.com) on the PATH.
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, re, shutil, stat, subprocess, sys, tempfile, time, warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# Print non-English text safely on Windows consoles and when output is redirected to a file
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", module="sklearn")

# =====================================================================================================
# 0. SETTINGS  -- the only part you normally edit
# =====================================================================================================
SETTINGS = dict(
    # --- data -------------------------------------------------------------------------------------
    SAMPLE_REPO="https://github.com/giuseppedestefanis/gitskills-sample",
    FULL_DIR=os.environ.get("GSK_FULL_DIR", ""),     # folder with the full dataset (.db or .parquet); "" = data/full
    HASH_PREFIXES=None,          # full mode speed-up: e.g. ("0","1","2","3") = uniform 25% of distinct skills
    CHUNK_ROWS=20_000,
    RANDOM_SEED=2027,

    # --- LLM panel (RQ1 confirmation + RQ2) ------------------------------------------------------
    # Default: free open-weight models through Ollama on the lab PC (as in Abrokwah & Ghaleb, EASE 2026).
    # BACKEND "ollama":     needs Ollama installed and the models pulled (`ollama pull llama3.1:8b` etc.).
    # BACKEND "openrouter": any laptop, paid API (OPENROUTER_API_KEY); BACKEND "openai": any OpenAI-compatible URL.
    LLM_BACKEND="ollama",
    OLLAMA_HOST=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    OLLAMA_MODELS=["llama3.1:8b", "gemma3:12b", "mistral:7b", "phi4:14b"],   # the four models of the EASE 2026 paper
    OLLAMA_JUDGE=None,           # e.g. "gemma3:27b" if the GPU has >= 24 GB; None = you settle split labels by hand
    LLM_BASE_URL="https://openrouter.ai/api/v1",
    LLM_API_KEY_ENV="OPENROUTER_API_KEY",
    LLM_MODELS=["google/gemma-3-27b-it", "qwen/qwen3-32b", "meta-llama/llama-3.3-70b-instruct",
                "mistralai/mistral-small-3.2-24b-instruct"],
    LLM_JUDGE="openai/gpt-5",    # API judge (only with BACKEND openrouter/openai)
    LLM_ACCEPT_SHARE=0.75,       # label accepted when >= 3 of 4 models agree
    LLM_WORKERS=8,               # parallel requests (API); Ollama uses OLLAMA_WORKERS
    OLLAMA_WORKERS=4,            # match OLLAMA_NUM_PARALLEL on the lab PC
    LLM_N_CI={"sample": None, "full": 2000},   # None = every keyword-flagged skill
    LLM_N_NEG={"sample": 200, "full": 300},    # unflagged skills (screen check)

    # --- manual gold sets (labelled BEFORE the LLMs) -------------------------------------------------
    GOLD_SIZES={"pilot": 30, "dev": 50, "test": 100, "negatives": 200},
    SECOND_CODER_TEST=40,        # test items a second person also labels (human-human kappa)

    # --- RQ3 ---------------------------------------------------------------------------------------
    RQ3_MAX_REPOS={"sample": 1500, "full": 3000},
    RQ3_WORKERS=12,              # parallel git clones
    SHALLOW_SINCE="2026-04-01",  # history window used to rebuild each repo as of skill collection
)

config = SimpleNamespace(**SETTINGS)


def configure(mode: str = "sample", project_dir: Path | None = None):
    """Set paths for the chosen mode (called once by main())."""
    config.MODE = mode
    config.PROJECT_DIR = Path(project_dir or Path(__file__).resolve().parent)
    config.DATA_DIRS = {"sample": config.PROJECT_DIR / "data" / "gitskills-sample",
                        "full": Path(config.FULL_DIR) if config.FULL_DIR else config.PROJECT_DIR / "data" / "full"}
    config.DATA_DIR = config.DATA_DIRS[mode]
    config.OUT_DIR = config.PROJECT_DIR / "outputs" / mode
    config.CACHE_DIR = config.PROJECT_DIR / "cache"
    config.LABEL_DIR = config.PROJECT_DIR / "labels"
    config.LLM_DIR = config.OUT_DIR / "llm"
    for d in (config.OUT_DIR, config.CACHE_DIR, config.LABEL_DIR, config.LLM_DIR):
        d.mkdir(parents=True, exist_ok=True)


def rt(p: Path) -> str:
    return Path(p).read_text(encoding="utf-8")


def wt(p: Path, s: str):
    Path(p).write_text(s, encoding="utf-8")


def show(df, title: str | None = None):
    """Print a table to the terminal (stands in for notebook display)."""
    if title:
        print(f"\n--- {title} ---")
    with pd.option_context("display.max_columns", 40, "display.width", 200, "display.max_colwidth", 60):
        print(df.to_string() if hasattr(df, "to_string") else df)

# =====================================================================================================
# 1-3. DATA, KEYWORD SCREEN, TOOLS, REPO SNAPSHOTS, STATS  (no need to edit)
# =====================================================================================================
# =============================================================================
# 1. Loading (same SQL works on the sample SQLite and on the full dataset)
# =============================================================================
TABLES = ("artifacts", "repos", "artifact_siblings", "mining_runs")


class DB:
    """Thin wrapper: .sql(query) -> DataFrame, .iter(query, n) -> chunks of DataFrames.

    Uses SQLite when a *.db file is in DATA_DIR (sample, or the full file from Zenodo/HF),
    otherwise DuckDB views over Parquet files named after the tables (Hugging Face mirror).
    """

    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir or config.DATA_DIR)
        dbs = sorted(self.data_dir.rglob("*.db"))
        if dbs:
            import sqlite3
            self.kind, self.path = "sqlite", dbs[0]
            self.con = sqlite3.connect(f"file:{dbs[0]}?mode=ro", uri=True, check_same_thread=False)
        else:
            import duckdb
            self.kind, self.path = "parquet", self.data_dir
            self.con = duckdb.connect()
            found = 0
            for t in TABLES:
                files = [p for p in self.data_dir.rglob("*.parquet") if t in str(p.relative_to(self.data_dir))]
                if t == "artifacts":  # do not pick up artifact_siblings files for artifacts
                    files = [p for p in files if "sibling" not in str(p)]
                if files:
                    lst = ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in sorted(files))
                    self.con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet([{lst}], union_by_name=true)")
                    found += 1
            if not found:
                raise FileNotFoundError(f"No .db or .parquet files under {self.data_dir}")

    def sql(self, q: str) -> pd.DataFrame:
        if self.kind == "sqlite":
            return pd.read_sql(q, self.con)
        return self.con.execute(q).df()

    def iter(self, q: str, n: int = config.CHUNK_ROWS):
        if self.kind == "sqlite":
            yield from pd.read_sql(q, self.con, chunksize=n)
        else:
            res = self.con.execute(q)
            while True:
                df = res.fetch_df_chunk(max(1, n // 2048))
                if df is None or len(df) == 0:
                    break
                yield df


_DB = None


def connect() -> DB:
    global _DB
    if _DB is None:
        _DB = DB()
    return _DB


REP_COLS = ("repo_full_name, path, location_class, file_sha, name, description, content, "
            "frontmatter_valid, body_chars, has_scripts, has_references, sibling_count, discovered_at")


def iter_representatives(cols: str = REP_COLS, n: int = config.CHUNK_ROWS):
    """One row per distinct SKILL.md content (dedup_primary = 1), in chunks."""
    where = "dedup_primary = 1 AND content IS NOT NULL"
    if config.HASH_PREFIXES:  # deterministic random subset of distinct contents (file_sha is uniform)
        where += " AND substr(file_sha, 1, 1) IN (" + ", ".join(f"'{h}'" for h in config.HASH_PREFIXES) + ")"
    yield from connect().iter(f"SELECT {cols} FROM artifacts WHERE {where}", n)


def occurrences() -> pd.DataFrame:
    """Every file occurrence (no text): where each content appears."""
    return connect().sql("SELECT repo_full_name, path, location_class, file_sha, discovered_at FROM artifacts")


def repos() -> pd.DataFrame:
    return connect().sql("SELECT full_name AS repo_full_name, owner, stars, forks, is_fork, language, "
                         "created_at, pushed_at, description AS repo_description FROM repos")


# Paths where a skill is installed for an agent working *on this repository*
# (.claude/skills/x/SKILL.md, .agents/skills/..., .github/skills/..., .codex/skills/...).
AGENT_DIR = re.compile(r"(?:^|/)\.(?:claude|codex|agents?|cursor|github|opencode|gemini|windsurf|kiro|roo|cline|"
                       r"goose|augment|qwen|factory|kilocode|amp|continue|trae|junie|copilot|qoder|crush)/skills/", re.I)


def is_project_skill(path: str) -> bool:
    return bool(AGENT_DIR.search(path or ""))


def skill_folder(path: str) -> str:
    parts = (path or "").split("/")
    return parts[-2] if len(parts) >= 2 else ""


def stars_bucket(s) -> str:
    s = 0 if pd.isna(s) else s
    return "0" if s == 0 else "1-9" if s < 10 else "10-99" if s < 100 else "100+"


# =============================================================================
# 2. Text helpers
# =============================================================================
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
INLINE = re.compile(r"`([^`\n]+)`")
FRONT = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)


def body_of(md: str) -> str:
    return FRONT.sub("", md or "", count=1)


def code_text(md: str) -> str:
    """Fenced code blocks + inline code spans: where commands and tool invocations live."""
    md = md or ""
    return "\n".join(FENCE.findall(md) + INLINE.findall(FENCE.sub("", md)))


_NONLATIN = re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ]")


_NOT_LATIN_LETTER = re.compile(r"[^A-Za-z]+")


def non_english(md: str) -> bool:
    """True when CJK/Hangul/Cyrillic characters make up >= 15% of letters: the English lexicon under-counts these."""
    md = (md or "")[:20000]
    other = len(_NONLATIN.findall(md))
    latin = len(_NOT_LATIN_LETTER.sub("", md))
    return other + latin > 0 and other / (other + latin) >= 0.15


# =============================================================================
# 3. RQ1: does a skill talk about testing / CI?
# =============================================================================
R = lambda p, f=re.I | re.M: re.compile(p, f)

TEST_MENTION = R(
    r"\b(?:pytest|py\.test|unittest|jest|vitest|mocha|jasmine|rspec|minitest|junit|testng|xunit|nunit|phpunit|"
    r"playwright|cypress|selenium|testing[- ]library|nextest)\b"
    r"|\b(?:go|cargo|npm|yarn|pnpm|bun|deno|dotnet|mvn|gradle|make|swift|mix|flutter|dart)\s+(?:run\s+)?test\b"
    r"|\b(?:unit|integration|e2e|end[- ]to[- ]end|smoke|regression|snapshot|component|contract|acceptance|"
    r"property[- ]based|load|performance|api)\s+test(?:s|ing)?\b"
    r"|\btest\s+(?:suites?|cases?|files?|coverage|runner|harness|fixtures?)\b"
    r"|\b(?:comprehensive|more|additional|new|existing|automated|passing|green)\s+tests\b|(?:^|\s|`)tests?/"
    r"|\btesting\s+(?:frameworks?|steps?|rules|strategy|strategies|practices|pyramid)\b"
    r"|\b(?:run|write|add|update|fix)\s+(?:the\s+|all\s+|new\s+|unit\s+|failing\s+)?tests\b"
    r"|\b(?:failing|passing|broken|flaky)\s+tests?\b|\btests?\s+(?:pass|fail)(?:es|ed|ing)?\b"
    r"|\b(?:tdd|test[- ]driven|(?<!pressure-)(?<!pressure )test[- ]first|red[- ]green)\b"
    r"|\b(?:code|test|line|branch)\s+coverage\b")

# Hosted CI (remote) and local pre-push gates are kept apart so the paper can report both.
CI_REMOTE = re.compile(
    r"(?i:github\s+actions?|\.github/workflows|gitlab[- ]ci|\.gitlab-ci\.yml|jenkins(?:file)?|circleci|travis[- ]ci|"
    r"azure\s+pipelines|buildkite|bitbucket\s+pipelines|continuous\s+(?:integration|delivery|deployment)|"
    r"\bgh\s+run\b|\bgh\s+pr\s+checks|required\s+status\s+checks?|\b(?:pr|ci)\s+status\s+checks?|"
    r"\bcheck\s+runs\b|github\s+workflow\s+runs?|branch\s+protection|\b(?:build|ci|cd|deploy(?:ment)?|release)\s+pipelines?\b)"
    r"|\bCI(?:/CD)?\b")
# "CI" also means "confidence interval". In a skill that reads like statistics (>= 2 statistics cues),
# a bare "CI" only counts when its line also has CI vocabulary (pipeline, workflow, GitHub, build, ...).
STATS_CUES = R(r"confidence\s+interval|p-?values?|\bp\s*[<=]\s*0?\.\d|effect\s+sizes?|\d+\s*%\s*CI\b|odds\s+ratio|"
               r"hazard\s+ratio|standard\s+error|\bCI\s*[\[(:]?\s*[+\-–]?\d|statistical(?:ly)?\s+significan")
CI_VOCAB_LINE = R(r"pipeline|workflow|github|gitlab|jenkins|\bbuild|deploy|lint|merge|pull\s+request|\bPR\b|\bjobs?\b|"
                  r"runner|actions?\b|/CD\b|\bgreen\b|\bred\b")


def ci_remote_hits(body: str) -> int:
    statsy = len(STATS_CUES.findall(body)) >= 2
    n = 0
    for m in CI_REMOTE.finditer(body):
        if statsy and m.group(0) == "CI":
            a, b = body.rfind("\n", 0, m.start()) + 1, body.find("\n", m.end())
            if not CI_VOCAB_LINE.search(body[a:b if b >= 0 else None]):
                continue
        n += 1
    return n
CI_LOCAL = R(r"\bpre-commit\b|\bhusky\b|\blint-staged\b|\blefthook\b|\bgit\s+hooks?\b")

TEST_LIT = ("test", "jest", "mocha", "jasmine", "rspec", "junit", "xunit", "nunit", "phpunit", "playwright",
            "cypress", "selenium", "coverage", "tdd", "red-green", "red green")
CI_LIT = ("github action", ".github/workflows", "gitlab", "jenkins", "circleci", "travis", "azure pipelines",
          "buildkite", "bitbucket", "continuous", "gh run", "gh pr checks", "check", "workflow run", "branch protection",
          "pipeline")

TEST_NAME = R(r"(?:^|[\s\-_/])(?:tests?|testing|tdd|qa|e2e|coverage|pytest|jest|vitest|playwright|cypress|mocha|"
              r"xunit|junit|nunit|rspec|phpunit|unittest|unit[- _]?tests?|test[- _]?gen\w*|test[- _]?writ\w*|testers?)"
              r"(?:$|[\s\-_/:,.])")
CI_NAME = R(r"(?:^|[\s\-_/])(?:ci|cicd|ci[- _]cd|github[- _]actions?|gh[- _]actions?|gha|pre[- _]?commit|husky|"
            r"jenkins(?:file)?|gitlab[- _]ci|circleci|buildkite|(?:ci|cd|build|deploy|release)[- _]pipelines?|"
            r"workflows?[- _](?:ci|actions?)|ci[- _]\w+|\w+[- _]ci)(?:$|[\s\-_/:,.])")


def classify(row) -> dict:
    """RQ1 labels for one representative skill.

    mention  = the body mentions testing / CI at least once (any kind of guidance)
    focus    = the skill is *about* testing / CI (name or folder says so, or the description
               says so and the body backs it up with >= 3 mentions)
    """
    md = row["content"] or ""
    body = body_of(md)
    low = body.lower()
    name = f"{row.get('name') or ''} {skill_folder(row.get('path'))}"
    desc = row.get("description") or ""
    # cheap literal pre-checks first: the regexes only run when a keyword can possibly match
    t_hits = len(TEST_MENTION.findall(body)) if any(w in low for w in TEST_LIT) else 0
    cr_hits = ci_remote_hits(body) if ("CI" in body or any(w in low for w in CI_LIT)) else 0
    cl_hits = len(CI_LOCAL.findall(body)) if any(w in low for w in ("pre-commit", "husky", "lint-staged", "lefthook", "hook")) else 0
    # focus: the skill's name / folder says it is about testing or CI (and the body backs it up).
    # A description-based rule was tried in the pilot and dropped: it had ~20% (testing) and ~45% (CI)
    # precision because descriptions list testing/CI among many duties.
    test_focus = bool(TEST_NAME.search(name)) and t_hits >= 1
    ci_focus = bool(CI_NAME.search(name)) and cr_hits + cl_hits >= 1
    return dict(
        test_hits=t_hits, ci_remote_hits=cr_hits, ci_local_hits=cl_hits,
        test_mention=int(t_hits > 0), ci_mention=int(cr_hits + cl_hits > 0), ci_remote=int(cr_hits > 0),
        test_focus=int(test_focus), ci_focus=int(ci_focus),
        non_english=int(non_english(md)), chars=len(body),
    )


def mention_group(t: int, c: int) -> str:
    return "both" if t and c else "testing only" if t else "CI only" if c else "neither"


# =============================================================================
# 4. RQ2: themes (automatic indicators; the paper's numbers come from manual coding)
# =============================================================================
TEST_THEMES = {
    # --- "run" guidance: how to execute tests -------------------------------
    "commands": (R(r"(?:^|[\s`$>])(?:python3?\s+-m\s+pytest|pytest|npx\s+(?:jest|vitest|playwright\s+test|cypress\s+run)|"
                   r"(?:npm|yarn|pnpm|bun)\s+(?:run\s+)?test(?::\S+)?|go\s+test|cargo\s+(?:test|nextest)|dotnet\s+test|"
                   r"mvn\s+(?:\S+\s+)?test|\.?/?gradlew?\s+test|make\s+test|rspec|phpunit|tox|nox|deno\s+test|"
                   r"swift\s+test|mix\s+test|flutter\s+test|vitest|jest|uv\s+run\s+pytest)\b"), "code"),
    "locations": (R(r"(?:\btests?/|__tests__|\bspec/|\btest_\*?\w*\.py|\*?\.(?:test|spec)\.[jt]sx?|_test\.go|"
                    r"\btests?\s+(?:directory|folder|dir)\b|(?:place|put|store|keep|located|lives?|goes?|go)\s+"
                    r"(?:\w+\s+){0,3}(?:in|under)\s+`?\S*tests?\b)"), "all"),
    "framework_env": (R(r"\b(?:pytest|jest|vitest|mocha|jasmine|rspec|minitest|junit|testng|xunit|nunit|phpunit|"
                        r"playwright|cypress|selenium|testing[- ]library|testcontainers)\b|conftest\.py|jest\.config|"
                        r"vitest\.config|playwright\.config|pytest\.ini|test\s+(?:environment|database|db|"
                        r"configuration|setup|containers?)\b"), "all"),
    "tips": (R(r"\bflaky\b|watch\s+mode|--watch\b|--failfast|--bail\b|\b-k\s+\S|test\.only|it\.only|"
               r"run\s+(?:a\s+)?(?:single|specific|one|individual)\s+tests?|debug(?:ging)?\s+(?:\w+\s+)?tests?|"
               r"--headed\b|xdist|-n\s+auto|--lf\b|--last-failed|--update-snapshots|-u\b(?=.*snapshot)"), "all"),
    # --- "quality" guidance: what a good test is ---------------------------------
    "strategy": (R(r"\btest(?:ing)?\s+(?:strategy|approach|pyramid|philosophy|plan|priorities)\b|\bwhat\s+to\s+test\b|"
                   r"\btdd\b|test[- ]driven|test[- ]first|red[- ]green|arrange[- ]act[- ]assert|given[- ]when[- ]then|"
                   r"\bbdd\b|behaviou?r[- ]driven|\bedge\s+cases?\b|\bhappy\s+path\b|boundary\s+(?:values?|conditions?|cases?)"),
                 "all"),
    "types": (R(r"\b(?:unit|integration|e2e|end[- ]to[- ]end|smoke|regression|snapshot|component|contract|acceptance|"
                r"property[- ]based|fuzz|load|performance|visual(?:\s+regression)?|accessibility|a11y|security|api)\s+tests?\b"),
              "all"),
    "coverage": (R(r"\b(?:code|test|line|branch|statement)\s+coverage\b|\bcoverage\s+(?:report|threshold|target|goal|"
                   r"above|below|of\s+at\s+least|at\s+least)|--cov\b|pytest-cov|\bc8\b|\bnyc\b|\bistanbul\b|\bcodecov\b|"
                   r"\bcoveralls\b|\d{2,3}\s*%\s+(?:code\s+|test\s+)?coverage|coverage\s*(?:>=|≥|>)\s*\d"), "all"),
    "avoidance": (R(r"(?:avoid|don't|do\s+not|never)\s+(?:\w+\s+){0,4}(?:mock\w*|test(?:ing)?\s+implementation|"
                    r"implementation\s+details|sleep|hard[- ]?cod\w+|flaky|brittle|over[- ]?mock\w*|test\s+private|"
                    r"skip(?:ping)?\s+tests?|disabl\w+\s+tests?|delet\w+\s+tests?|weaken\w*|xfail)|"
                    r"tests?[^\n]{0,40}anti[- ]?patterns?|anti[- ]?patterns?[^\n]{0,40}tests?"), "all"),
    "mocking": (R(r"\b(?:mock(?:s|ing|ed)?|stub(?:s|bing|bed)?|spies|test\s+doubles?|monkeypatch|msw|nock|sinon|"
                  r"jest\.mock|vi\.mock|unittest\.mock|mockito|gomock|wiremock|freezegun)\b"), "all"),
    "examples": (R(r"def\s+test_\w+|\bit\(\s*['\"]|\bdescribe\(\s*['\"]|\btest\(\s*['\"]|#\[(?:tokio::)?test\]|"
                   r"func\s+Test\w+\s*\(|@Test\b|expect\([^)\n]*\)\.(?:to|not)"), "code"),
    "naming": (R(r"\b(?:test|spec)\s+(?:file\s+|function\s+|case\s+)?(?:names?|naming)\b|naming\s+(?:conventions?|"
                 r"patterns?)[^\n]{0,40}tests?|tests?[^\n]{0,40}naming|\bname\s+(?:\w+\s+){0,2}tests?\s+(?:after|by|"
                 r"with|using|descriptively)|test_<|should_\w+_when|\btest_\{"), "all"),
    # --- process attitude ----------------------------------------------------------
    "mentality": (R(r"(?:always|must|never|do\s+not|don't)\s+(?:\w+\s+){0,3}(?:run|write|add|skip|disable|delete|"
                    r"remove|modify|weaken|change)\s+(?:\w+\s+){0,2}tests?\b|\btests?\s+(?:must|should)\s+(?:\w+\s+){0,2}"
                    r"pass|(?:before|prior\s+to)\s+(?:\w+\s+){0,3}(?:commit|push|merg|complet|claim|declar|mark)\w*"
                    r"[^\n]{0,60}\btests?\b|no\s+(?:code|feature|change)\s+without\s+(?:a\s+)?tests?|"
                    r"verify\s+(?:\w+\s+){0,2}(?:with|by)\s+(?:running\s+)?tests?"), "all"),
}

CI_THEMES = {
    "ci_local_gates": (R(r"(?:before|prior\s+to)\s+(?:\w+\s+){0,3}(?:push\w*|commit\w*|opening\s+(?:a\s+)?(?:pr|pull\s+request)|"
                         r"creating\s+(?:a\s+)?(?:pr|pull\s+request)|merg\w+)[^\n]{0,80}(?:tests?|lint\w*|checks?|build|ci)\b|"
                         r"\b(?:tests?|lint\w*|checks?)\b[^\n]{0,80}(?:before|prior\s+to)\s+(?:\w+\s+){0,3}"
                         r"(?:push\w*|commit\w*|opening|creating|merg\w+)|\bpre-commit\b|\bhusky\b|\blint-staged\b|"
                         r"\blefthook\b|(?:same|all)\s+checks\s+(?:as|that)\s+(?:the\s+)?ci|run\s+(?:\w+\s+){0,2}ci\s+"
                         r"(?:checks\s+)?locally|\bmake\s+(?:check|ci|verify)\b"), "all"),
    "ci_authoring": (R(r"\.github/workflows|\.gitlab-ci\.yml|\bruns-on:|\buses:\s*actions/|\bon:\s*\n\s*(?:push|pull_request)|"
                       r"(?:write|create|add|edit|update|modify|set\s+up|configure)\s+(?:\w+\s+){0,3}(?:github\s+actions?|"
                       r"ci\b|workflow\s+files?|ci\s+workflows?|pipelines?)"), "all"),
    "ci_failures": (R(r"\bci\s+(?:is\s+)?(?:fail\w*|red|broke\w*|error\w*)|(?:fail\w*|broken|red)\s+(?:ci|checks?|"
                      r"pipelines?|workflows?|ci\s+jobs?)\b|gh\s+run\s+(?:view|list|watch|rerun)|gh\s+pr\s+checks|"
                      r"\b(?:ci|workflow|job|pipeline)\s+logs?\b|check\s+(?:the\s+)?(?:ci|pipeline|workflow)\s+"
                      r"(?:status|results?|output)|wait\s+for\s+(?:the\s+)?(?:ci|checks)"), "all"),
    "ci_gates": (R(r"required\s+(?:status\s+)?checks?|branch\s+protection|(?:must|should)\s+pass\s+(?:\w+\s+){0,2}"
                   r"(?:ci|checks?|pipelines?)|\b(?:ci|checks?)\s+(?:must|should)\s+(?:be\s+)?(?:pass\w*|green)|"
                   r"(?:quality|merge)\s+gates?|--cov-fail-under|fail[_-]under|coverage\s+threshold|"
                   r"block(?:s|ing)?\s+(?:the\s+)?merge"), "all"),
    "ci_release": (R(r"\b(?:release|deploy(?:ment)?|publish(?:ing)?|cd)\s+(?:pipelines?|workflows?|jobs?)\b|semantic-release|"
                     r"release-please|goreleaser|\bchangesets\b|continuous\s+(?:delivery|deployment)|"
                     r"(?:npm|pypi|crates\.io|docker\s+hub|ghcr)\b[^\n]{0,40}(?:workflow|action|pipeline)"), "all"),
}

RUN_THEMES = ["commands", "locations", "framework_env", "tips"]
QUALITY_THEMES = ["strategy", "types", "coverage", "avoidance", "mocking", "examples", "naming"]
PROCESS_THEMES = ["mentality"]
ALL_TEST_THEMES = RUN_THEMES + QUALITY_THEMES + PROCESS_THEMES
ALL_CI_THEMES = list(CI_THEMES)

# The SCAM 2026 AGENTS.md study, 300 repos (Table/Fig. in Ardic, Olsthoorn, Zaidman): an outside reference point.
SCAM_AGENTS_MD = {"commands": 249, "locations": 186, "strategy": 156, "mentality": 144, "framework_env": 142,
                  "tips": 109, "types": 74, "coverage": 71, "avoidance": 57, "mocking": 52, "examples": 39,
                  "naming": 38}
SCAM_N = 300


# a theme regex only runs when one of its keywords is present (speed; does not change results)
THEME_GATES = {
    "commands": ("test", "tox", "nox", "rspec", "phpunit", "jest"),
    "locations": ("test", "spec"),
    "framework_env": ("test", "jest", "mocha", "jasmine", "rspec", "junit", "unit", "playwright", "cypress", "selenium"),
    "tips": ("flaky", "watch", "fail", "bail", "-k ", "only", "single", "specific", "one test", "individual", "debug",
             "headed", "xdist", "-n auto", "--lf", "last-failed", "snapshot"),
    "strategy": ("test", "tdd", "red", "arrange", "given", "bdd", "behavio", "edge case", "happy path", "boundary"),
    "types": ("test",),
    "coverage": ("coverage", "--cov", "c8", "nyc", "istanbul", "codecov", "coveralls"),
    "avoidance": ("avoid", "don't", "do not", "never", "anti"),
    "mocking": ("mock", "stub", "spies", "double", "monkeypatch", "msw", "nock", "sinon", "freezegun"),
    "examples": ("test", "it(", "describe(", "@test", "expect("),
    "naming": ("nam", "test_<", "should_", "test_{"),
    "mentality": ("test",),
    "ci_local_gates": ("before", "prior", "pre-commit", "husky", "lint-staged", "lefthook", "ci", "make check", "make verify"),
    "ci_authoring": (".github/workflows", "gitlab-ci", "runs-on", "uses:", "on:", "github action", "ci", "workflow", "pipeline"),
    "ci_failures": ("ci", "fail", "broken", "red", "gh run", "gh pr checks", "log", "check", "wait for"),
    "ci_gates": ("required", "branch protection", "must", "should", "gate", "fail", "threshold", "block"),
    "ci_release": ("release", "deploy", "publish", "cd ", "semantic-release", "goreleaser", "changesets", "continuous",
                   "npm", "pypi", "crates", "docker", "ghcr"),
}


def themes(md: str) -> dict:
    body = body_of(md)
    low = body.lower()
    code = code_text(body)
    lcode = code.lower()
    out = {}
    for k, (rx, where) in {**TEST_THEMES, **CI_THEMES}.items():
        txt = code if where == "code" else low
        gate_txt = lcode if where == "code" else low
        out[k] = int(any(g in gate_txt for g in THEME_GATES[k]) and bool(rx.search(txt)))
    out["any_run"] = int(any(out[k] for k in RUN_THEMES))
    out["any_quality"] = int(any(out[k] for k in QUALITY_THEMES))
    out["n_test_themes"] = sum(out[k] for k in ALL_TEST_THEMES)
    out["n_ci_themes"] = sum(out[k] for k in ALL_CI_THEMES)
    return out


# =============================================================================
# 5. RQ3: tools named in skills vs tools the repository's CI really runs
# =============================================================================
# tool id -> (category, ecosystem, regex, code_only)
# code_only = only counted when it appears in code (fenced block / inline code) because the word is
# ambiguous in prose ("black", "mocha", "tox"...). The same regex is used on the repository's files.
TOOLS = {
    # test runners
    "pytest":      ("test", "python", r"\bpytest\b|\bpy\.test\b", False),
    "unittest":    ("test", "python", r"python3?\s+-m\s+unittest\b", True),
    "tox":         ("test", "python", r"\btox\b", True),
    "nox":         ("test", "python", r"\bnox\b", True),
    "jest":        ("test", "js", r"\bjest\b", False),
    "vitest":      ("test", "js", r"\bvitest\b", False),
    "mocha":       ("test", "js", r"\bmocha\b", True),
    "playwright":  ("test", "js", r"\bplaywright\b", False),
    "cypress":     ("test", "js", r"\bcypress\b", False),
    "go test":     ("test", "go", r"\bgo\s+test\b", False),
    "cargo test":  ("test", "rust", r"\bcargo\s+(?:test|nextest)\b", False),
    "rspec":       ("test", "ruby", r"\brspec\b", False),
    "phpunit":     ("test", "php", r"\bphpunit\b", False),
    "dotnet test": ("test", "dotnet", r"\bdotnet\s+test\b", False),
    "maven/gradle test": ("test", "jvm", r"\bmvn\s+(?:\S+\s+)*?(?:test|verify)\b|\bgradlew?\s+(?:\S+\s+)*?(?:test|check)\b", False),
    "bun test":    ("test", "js", r"\bbun\s+test\b", False),
    "deno test":   ("test", "js", r"\bdeno\s+test\b", False),
    "swift test":  ("test", "swift", r"\bswift\s+test\b|\bxcodebuild\s+(?:\S+\s+)*?test\b", False),
    # linters / formatters
    "eslint":      ("lint", "js", r"\beslint\b", False),
    "prettier":    ("lint", "js", r"\bprettier\b", False),
    "biome":       ("lint", "js", r"\bbiome\b", True),
    "ruff":        ("lint", "python", r"\bruff\b", False),
    "black":       ("lint", "python", r"\bblack\b", True),
    "flake8":      ("lint", "python", r"\bflake8\b", False),
    "pylint":      ("lint", "python", r"\bpylint\b", False),
    "isort":       ("lint", "python", r"\bisort\b", False),
    "golangci-lint": ("lint", "go", r"\bgolangci-lint\b", False),
    "gofmt":       ("lint", "go", r"\bgofmt\b|\bgo\s+vet\b", False),
    "clippy":      ("lint", "rust", r"\bclippy\b", False),
    "rustfmt":     ("lint", "rust", r"\brustfmt\b|\bcargo\s+fmt\b", False),
    "rubocop":     ("lint", "ruby", r"\brubocop\b", False),
    "shellcheck":  ("lint", "shell", r"\bshellcheck\b", False),
    "markdownlint": ("lint", "docs", r"\bmarkdownlint\b", False),
    # type checkers
    "mypy":        ("type", "python", r"\bmypy\b", False),
    "pyright":     ("type", "python", r"\bpyright\b|\bbasedpyright\b", False),
    "tsc":         ("type", "js", r"\btsc\b|\bvue-tsc\b", True),
    # hooks / coverage services
    "pre-commit":  ("hook", "any", r"\bpre-commit\b", False),
    "codecov":     ("coverage", "any", r"\bcodecov\b|\bcoveralls\b", False),
}
_TOOL_RX = {k: re.compile(v[2], re.I) for k, v in TOOLS.items()}


# literal keyword that must be present before a tool's regex is tried (speed only)
TOOL_LIT = {"pytest": "py", "unittest": "unittest", "tox": "tox", "nox": "nox", "jest": "jest", "vitest": "vitest",
            "mocha": "mocha", "playwright": "playwright", "cypress": "cypress", "go test": "go", "cargo test": "cargo",
            "rspec": "rspec", "phpunit": "phpunit", "dotnet test": "dotnet", "maven/gradle test": ("mvn", "gradle"),
            "bun test": "bun", "deno test": "deno", "swift test": ("swift", "xcodebuild"), "eslint": "eslint",
            "prettier": "prettier", "biome": "biome", "ruff": "ruff", "black": "black", "flake8": "flake8",
            "pylint": "pylint", "isort": "isort", "golangci-lint": "golangci", "gofmt": ("gofmt", "go vet"),
            "clippy": "clippy", "rustfmt": ("rustfmt", "cargo fmt"), "rubocop": "rubocop", "shellcheck": "shellcheck",
            "markdownlint": "markdownlint", "mypy": "mypy", "pyright": "pyright", "tsc": "tsc",
            "pre-commit": "pre-commit", "codecov": ("codecov", "coveralls")}


def tools_in_skill(md: str) -> set:
    body = body_of(md)
    low = body.lower()
    cand = [k for k, lit in TOOL_LIT.items() if any(l in low for l in ((lit,) if isinstance(lit, str) else lit))]
    if not cand:
        return set()
    code = code_text(body) if any(TOOLS[k][3] for k in cand) else ""
    return {k for k in cand if _TOOL_RX[k].search(code if TOOLS[k][3] else body)}


def tools_in_text(text: str) -> set:
    return {k for k, rx in _TOOL_RX.items() if rx.search(text or "")}


# Files cloned from each repository. "ci" files are what CI really runs; "build" files are what local
# scripts run (npm test -> jest lives in package.json), used for the indirect match level.
CI_PATTERNS = ["/.github/workflows/", "/.gitlab-ci.yml", "/.circleci/", "/.travis.yml", "/azure-pipelines.yml",
               "/Jenkinsfile", "/.buildkite/", "/bitbucket-pipelines.yml", "/.woodpecker.yml", "/.drone.yml"]
BUILD_PATTERNS = ["/package.json", "/pyproject.toml", "/setup.cfg", "/tox.ini", "/noxfile.py", "/Makefile",
                  "/makefile", "/justfile", "/Justfile", "/Cargo.toml", "/go.mod", "/.pre-commit-config.yaml",
                  "/.pre-commit-config.yml", "/requirements*.txt", "/.eslintrc*", "/eslint.config.*", "/ruff.toml",
                  "/.ruff.toml", "/mypy.ini", "/jest.config.*", "/vitest.config.*", "/playwright.config.*",
                  "/cypress.config.*", "/biome.json", "/biome.jsonc", "/.golangci.yml", "/.golangci.yaml",
                  "/rustfmt.toml", "/.rustfmt.toml", "/clippy.toml", "/phpunit.xml*", "/.rspec", "/Gemfile",
                  "/composer.json", "/build.gradle*", "/pom.xml", "/deno.json", "/bunfig.toml", "/.prettierrc*",
                  "/prettier.config.*", "/lefthook.yml", "/.husky/", "/.rubocop.yml", "/pytest.ini", "/conftest.py",
                  "/tsconfig*.json"]
# Monorepos keep tool config in sub-packages (apps/web/package.json): also take these one and two levels down.
NESTED = ["package.json", "pyproject.toml", "Cargo.toml", "go.mod", "tsconfig.json", "eslint.config.*", ".eslintrc*",
          "jest.config.*", "vitest.config.*", "playwright.config.*", "biome.json", "Makefile", "pom.xml", "build.gradle*",
          "*.csproj", "tox.ini", "setup.cfg", "ruff.toml", "pytest.ini", "phpunit.xml*", "composer.json"]
BUILD_PATTERNS += [f"/*/{n}" for n in NESTED] + [f"/*/*/{n}" for n in NESTED]


def is_ci_file(path: str) -> bool:
    p = "/" + path
    return any(p.startswith(x.rstrip("*")) if x.endswith("/") else p == x for x in CI_PATTERNS)


def _git(args, cwd=None, timeout=120):
    # never ask for a password (deleted/private repos would otherwise open a login window on Windows)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    return subprocess.run(["git", "-c", "credential.helper=", "-c", "core.longpaths=true", *args], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)


def _rmtree(p):
    """rmtree that also removes read-only git objects on Windows."""
    def onerr(func, path, _):
        os.chmod(path, stat.S_IWRITE); func(path)
    shutil.rmtree(p, onerror=onerr) if Path(p).exists() else None


def _cache_file(repo: str) -> Path:
    d = config.CACHE_DIR / "repo_ci"
    d.mkdir(parents=True, exist_ok=True)
    return d / (repo.replace("/", "__") + ".json")


def fetch_repo_snapshot(repo: str, as_of: str, max_bytes: int = 200_000) -> dict:
    """CI + build files of `repo` as they were when GitSkills saw the skill (`as_of`, ISO time).

    Sparse, blob-less git clone: only the listed files are downloaded, no GitHub API token needed.
    snapshot = "as_of"  -> last commit on or before as_of (history window since SHALLOW_SINCE)
               "head"   -> no commit since SHALLOW_SINCE, so HEAD is already the state at as_of
               "head_fallback" -> could not place as_of inside the window; HEAD used (flagged)
    status   = "ok" | "unavailable" (deleted, private, renamed) | "error"
    """
    cf = _cache_file(repo)
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="gsk_"))
    out = {"repo": repo, "status": "error", "snapshot": None, "commit": None, "files": {}}
    url = f"https://github.com/{repo}.git"
    try:
        r = _git(["clone", "-q", "--filter=blob:none", "--no-checkout", f"--shallow-since={config.SHALLOW_SINCE}",
                  url, str(tmp / "r")])
        snapshot = None
        if r.returncode != 0:
            _rmtree(tmp / "r")
            r = _git(["clone", "-q", "--filter=blob:none", "--no-checkout", "--depth", "1", url, str(tmp / "r")])
            snapshot = "head"
        if r.returncode != 0:
            msg = (r.stderr or "").lower()
            out["status"] = "unavailable" if ("not found" in msg or "authentication" in msg
                                               or "could not read" in msg or "terminal prompts" in msg) else "error"
            out["error"] = (r.stderr or "")[-300:]
        else:
            wd = tmp / "r"
            commit = None
            if snapshot is None:
                rl = _git(["rev-list", "-1", f"--before={as_of}", "HEAD"], cwd=wd)
                commit = rl.stdout.strip() or None
                snapshot = "as_of" if commit else "head_fallback"
            commit = commit or _git(["rev-parse", "HEAD"], cwd=wd).stdout.strip()
            _git(["sparse-checkout", "set", "--no-cone", *CI_PATTERNS, *BUILD_PATTERNS], cwd=wd)
            co = _git(["checkout", "-q", commit], cwd=wd, timeout=300)
            files = {}
            for p in wd.rglob("*"):
                if p.is_file() and ".git" not in p.relative_to(wd).parts:
                    rel = str(p.relative_to(wd))
                    try:
                        files[rel] = p.read_bytes()[:max_bytes].decode("utf-8", "replace")
                    except Exception:
                        pass
            out.update(status="ok" if co.returncode == 0 else "error", snapshot=snapshot, commit=commit, files=files)
    except subprocess.TimeoutExpired:
        out["error"] = "timeout"
    finally:
        try:
            _rmtree(tmp)
        except Exception:
            pass
    if out["status"] in ("ok", "unavailable"):
        wt(cf, json.dumps(out))
    return out


def fetch_many_snapshots(jobs: list[tuple[str, str]], workers: int = config.RQ3_WORKERS, every: int = 100) -> pd.DataFrame:
    """jobs = [(repo, as_of_iso), ...] -> one summary row per repo (texts stay in the cache)."""
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_repo_snapshot, r, a): r for r, a in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(summarise_snapshot(f.result()))
            if i % every == 0:
                print(f"  {i}/{len(jobs)} repos")
    return pd.DataFrame(rows)


def summarise_snapshot(s: dict) -> dict:
    ci = {p: t for p, t in s.get("files", {}).items() if is_ci_file(p)}
    build = {p: t for p, t in s.get("files", {}).items() if not is_ci_file(p)}
    ci_text = "\n".join(f"# FILE {p}\n{t}" for p, t in ci.items())
    all_text = ci_text + "\n" + "\n".join(f"# FILE {p}\n{t}" for p, t in build.items())
    tools_ci = tools_in_text(ci_text)
    tools_repo = tools_in_text(all_text)
    names = set(s.get("files", {}))
    # implicit availability (repo-config level only, never the CI level): the project type ships the tool
    base = {n.rsplit("/", 1)[-1] for n in names}
    if "go.mod" in base:
        tools_repo.add("go test")
    if "Cargo.toml" in base:
        tools_repo.add("cargo test")
    if any(b.startswith("tsconfig") for b in base):
        tools_repo.add("tsc")
    if base & {"pom.xml", "build.gradle", "build.gradle.kts"}:
        tools_repo.add("maven/gradle test")
    if any(n.endswith(".csproj") and re.search(r"Microsoft\.NET\.Test\.Sdk|xunit|nunit|mstest", t, re.I)
           for n, t in s.get("files", {}).items()):
        tools_repo.add("dotnet test")
    if any(b.startswith(".pre-commit-config") for b in base):
        tools_repo.add("pre-commit")
    gha = [p for p in ci if p.startswith(".github/workflows/")]
    return dict(repo_full_name=s["repo"], status=s["status"], snapshot=s.get("snapshot"), commit=s.get("commit"),
                has_ci=int(bool(ci)), has_gha=int(bool(gha)), n_ci_files=len(ci), n_build_files=len(build),
                tools_ci=sorted(tools_ci), tools_repo=sorted(tools_repo))


# =============================================================================
# 6. One pass over all representatives -> features table (resumable, parallel)
# =============================================================================
META_COLS = ["repo_full_name", "path", "location_class", "file_sha", "name", "description", "frontmatter_valid",
             "body_chars", "has_scripts", "has_references", "sibling_count", "discovered_at"]


def template_key(row: dict) -> str:
    """Near-duplicate key: body with the skill's own name tokens and all digits removed. Generated skill
    families ("climate-expert-83", "spatial-expert-31", ...) share one key; used as a sensitivity check."""
    b = body_of(row.get("content") or "").lower()
    for tok in set(re.split(r"[-_\s]+", f"{row.get('name') or ''} {skill_folder(row.get('path'))}")):
        if len(tok) >= 3:
            b = b.replace(tok.lower(), " ")
    b = re.sub(r"\s+", " ", re.sub(r"\d+", "0", b))
    return hashlib.md5(b.encode()).hexdigest()[:16]


def features_of(row: dict) -> dict:
    d = {k: row.get(k) for k in META_COLS}
    d["template_key"] = template_key(row)
    d["description"] = (d["description"] or "")[:300]
    d.update(classify(row))
    if d["test_mention"] or d["ci_mention"]:       # themes only matter for skills that mention testing / CI
        d.update(themes(row["content"]))
    d["tools"] = "|".join(sorted(tools_in_skill(row["content"])))
    return d


def _features_chunk(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([features_of(r) for r in df.to_dict("records")])


def build_features(workers: int | None = None, force: bool = False) -> pd.DataFrame:
    """Classify every distinct skill once. Each chunk is saved to outputs/<mode>/features/,
    so a crashed Colab session resumes where it stopped."""
    fdir = config.OUT_DIR / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    todo = []
    for i, ch in enumerate(iter_representatives()):
        part = fdir / f"part-{i:05d}.parquet"
        if part.exists() and not force:
            continue
        todo.append((part, ch))
        if len(todo) >= workers:
            _run_parts(todo, workers); todo = []
    if todo:
        _run_parts(todo, workers)
    parts = sorted(fdir.glob("part-*.parquet"))
    out = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    theme_cols = ALL_TEST_THEMES + ALL_CI_THEMES + ["any_run", "any_quality", "n_test_themes", "n_ci_themes"]
    for c in theme_cols:
        if c not in out:
            out[c] = 0
        out[c] = out[c].fillna(0).astype(int)
    print(f"features: {len(out):,} distinct skills from {len(parts)} chunks")
    return out


def _run_parts(todo, workers):
    if workers == 1 or len(todo) == 1:
        for part, ch in todo:
            _features_chunk(ch).to_parquet(part); print("  wrote", part.name)
        return
    with ProcessPoolExecutor(workers) as ex:
        for (part, _), res in zip(todo, ex.map(_features_chunk, [c for _, c in todo])):
            res.to_parquet(part); print("  wrote", part.name)


# =============================================================================
# 7. Statistics
# =============================================================================
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def pct(k, n, digits=1) -> str:
    p, lo, hi = wilson(int(k), int(n))
    return f"{100*p:.{digits}f}% [{100*lo:.{digits}f}, {100*hi:.{digits}f}]"


def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    ys = np.sort(y)
    gt = np.searchsorted(ys, x, side="left").sum()
    lt = (len(ys) - np.searchsorted(ys, x, side="right")).sum()
    return (gt - lt) / (len(x) * len(y))


def cohen_kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(a, b)


def gee_logit(formula: str, data: pd.DataFrame, groups: str):
    """Logistic regression with repository-clustered (robust) standard errors."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    return smf.gee(formula, groups=groups, data=data, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Independence()).fit()


def odds_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"OR": np.exp(res.params), "CI low": np.exp(ci[0]), "CI high": np.exp(ci[1]), "p": res.pvalues})
    return t.round(3)


def save(df: pd.DataFrame, name: str, index=False):
    p = config.OUT_DIR / f"{name}.csv"
    df.to_csv(p, index=index)
    print("  saved", p.relative_to(config.PROJECT_DIR))
    return p


# =============================================================================
# 8. Bookkeeping for the paper: every headline number goes to outputs/<mode>/results.json
# =============================================================================
def record(key: str, value):
    p = config.OUT_DIR / "results.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    d[key] = value.item() if hasattr(value, "item") else value
    wt(p, json.dumps(d, indent=1, sort_keys=True))
    return value


def load_features() -> pd.DataFrame:
    parts = sorted((config.OUT_DIR / "features").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError("Run notebook 00 first (it builds outputs/<mode>/features).")
    f = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    for c in ALL_TEST_THEMES + ALL_CI_THEMES + ["any_run", "any_quality", "n_test_themes", "n_ci_themes"]:
        f[c] = f[c].fillna(0).astype(int) if c in f else 0
    f["group"] = [mention_group(t, c) for t, c in zip(f.test_mention, f.ci_mention)]
    return f


GREY, ACCENT, LIGHT = "#8a8f98", "#2f6db5", "#c9ccd1"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "legend.frameon": False})


def savefig(fig, name: str):
    p = config.OUT_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(config.OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("  saved", p.relative_to(config.PROJECT_DIR))


THEME_LABEL = {"commands": "commands", "locations": "locations", "framework_env": "framework & env", "tips": "tips",
               "strategy": "strategy", "types": "test types", "coverage": "coverage", "avoidance": "avoidance",
               "mocking": "mocking", "examples": "examples", "naming": "naming", "mentality": "mentality",
               "ci_local_gates": "local gates", "ci_authoring": "workflow authoring", "ci_failures": "failure diagnosis",
               "ci_gates": "quality gates", "ci_release": "release / deploy"}


# =============================================================================
# 9. CI platforms named in a skill, and GitHub Actions practices in workflow YAML embedded in skills
# =============================================================================
PLATFORMS = {
    "github_actions": r"github\s+actions?|\.github/workflows|\bruns-on:|\buses:\s*actions/|\bgh\s+(?:run|pr\s+checks)",
    "gitlab_ci": r"gitlab[- ]ci|\.gitlab-ci\.yml",
    "jenkins": r"\bjenkins(?:file)?\b",
    "circleci": r"circleci|\.circleci/",
    "azure_pipelines": r"azure\s+(?:devops\s+)?pipelines?|azure-pipelines\.yml",
    "bitbucket": r"bitbucket\s+pipelines?|bitbucket-pipelines\.yml",
    "travis": r"travis[- ]ci|\.travis\.yml",
    "buildkite": r"buildkite",
}
_PLAT_RX = {k: re.compile(v, re.I) for k, v in PLATFORMS.items()}


def ci_platforms(md: str) -> set:
    b = body_of(md)
    return {k for k, rx in _PLAT_RX.items() if rx.search(b)}


def repo_platforms(files: list[str]) -> set:
    out = set()
    for p in files:
        if p.startswith(".github/workflows/"): out.add("github_actions")
        elif p == ".gitlab-ci.yml": out.add("gitlab_ci")
        elif p == "Jenkinsfile": out.add("jenkins")
        elif p.startswith(".circleci/"): out.add("circleci")
        elif p == "azure-pipelines.yml": out.add("azure_pipelines")
        elif p == "bitbucket-pipelines.yml": out.add("bitbucket")
        elif p == ".travis.yml": out.add("travis")
        elif p.startswith(".buildkite/"): out.add("buildkite")
    return out


_YAML_BLOCK = re.compile(r"```(?:ya?ml)?[^\n]*\n(.*?)```", re.S | re.I)
_USES = re.compile(r"^\s*-?\s*uses:\s*['\"]?([\w.\-]+/[\w.\-/]+)@([\w.\-/]+)", re.M)


def gha_practices(md: str) -> dict | None:
    """For a skill that embeds GitHub Actions workflow YAML: which of the practices from GitHub's documentation
    (and the EASE 2026 compliance checklist) the example follows. None if the skill has no workflow YAML."""
    blocks = [b for b in _YAML_BLOCK.findall(md or "") if re.search(r"^\s*(?:runs-on|steps):", b, re.M)]
    if not blocks:
        return None
    y = "\n".join(blocks)
    uses = [(a, ref) for a, ref in _USES.findall(y) if not a.startswith("./")]
    sha = sum(bool(re.fullmatch(r"[0-9a-f]{40}", ref)) for _, ref in uses)
    branch = sum(ref in ("main", "master", "latest", "HEAD") for _, ref in uses)
    return dict(
        n_yaml_blocks=len(blocks), n_actions=len(uses),
        pins_all_sha=int(bool(uses) and sha == len(uses)), pins_any_sha=int(sha > 0),
        uses_branch_ref=int(branch > 0),
        sets_permissions=int(bool(re.search(r"^\s*permissions:", y, re.M))),
        uses_cache=int(bool(re.search(r"actions/cache@|^\s*cache:\s*['\"]?\w", y, re.M))),
        sets_timeout=int(bool(re.search(r"^\s*timeout-minutes:", y, re.M))),
        sets_concurrency=int(bool(re.search(r"^\s*concurrency:", y, re.M))),
        uses_secrets=int("secrets." in y),
        uses_matrix=int(bool(re.search(r"^\s*matrix:", y, re.M))),
        pull_request_target=int("pull_request_target" in y),
        failure_handling=int(bool(re.search(r"if:\s*\$?\{?\{?\s*failure\(\)|if:\s*failure\(\)|continue-on-error:", y))),
    )


def snapshot_files(repo: str) -> list[str]:
    """File paths of a cached repository snapshot (empty if not fetched)."""
    cf = _cache_file(repo)
    return list(json.loads(cf.read_text(encoding="utf-8")).get("files", {})) if cf.exists() else []

# =====================================================================================================
# 3b. LLM LABELLING: codebook, prompt, backends, agreement, adjudication, validation  (edit the codebook here)
# =====================================================================================================
PROMPT_VERSION = "ci-v2"    # ci-v2: definitions revised after the 30-skill pilot (2026-12-13)

# =============================================================================
# 1. Codebook
# =============================================================================
RELEVANCE = {
    "actionable": "The skill gives the agent at least one concrete instruction, rule, command or procedure about "
                  "continuous integration (CI) or git hooks of the project it works on. A rule that only restricts "
                  "what the agent may do with CI (e.g. 'ask before modifying CI/CD pipelines') also counts.",
    "mention_only": "CI is only mentioned in passing: in a list, table, role description, commit-type list or "
                    "background, or as a one-line best practice that does not say how (e.g. 'test both states in "
                    "CI', 'CI/CD: build blocking on failures').",
    "not_ci": "The matched word means something else: confidence interval, an agent's own step-by-step 'pipeline' "
              "or 'build pipeline', a data/ML pipeline, 'pre-commit' used as an ordinary verb; or CI is only the "
              "subject of attacks or audits of other people's systems.",
}

CATEGORIES = {
    "author_config": ("Author or modify CI configuration",
        "Tells the agent how to create, edit, structure or optimise CI configuration (GitHub Actions workflow YAML, "
        ".gitlab-ci.yml, Jenkinsfile, jobs, steps, triggers, matrices, caching, version pins), including giving a "
        "workflow template to copy into the repo."),
    "secure_pipeline": ("Secure the pipeline",
        "Hardening the CI itself: least-privilege token permissions, pinning actions to commit SHAs, OIDC, keeping "
        "secrets out of workflow files and logs, scanning workflows for security problems (e.g. zizmor). Simply "
        "setting a secret a workflow needs is not enough."),
    "release_deploy": ("Release and deployment pipelines",
        "Continuous delivery/deployment: deploy, publish or release steps run by CI, environments, preview deploys, "
        "release workflows triggered by tags or merges. Deploys the agent does by hand do not count."),
    "verify_locally": ("Verify locally before pushing",
        "Run checks locally AND link them to CI: the skill says they are what CI runs, that they make CI pass, that "
        "they mirror or reproduce the CI pipeline, or makes them a required gate before commit, push, PR or 'done' "
        "(e.g. 'zero errors before pushing'). Just 'run the tests' as a step, with no link to CI or a gate, does not count."),
    "git_hooks": ("Git hooks",
        "Set up, run or obey git hooks (pre-commit, husky, lefthook, pre-push), e.g. 'if the pre-commit hook fails, fix "
        "it', 'never use --no-verify'."),
    "monitor_ci": ("Monitor CI after pushing",
        "Check, wait for or poll the CI status of a commit or pull request (e.g. 'gh pr checks --watch'); do not treat "
        "the work as done or merge until CI is green."),
    "fix_ci_failures": ("Diagnose and fix CI failures",
        "Read CI logs, classify, reproduce or triage failing CI jobs, and fix them; or use CI runs and CI logs as "
        "evidence while debugging."),
    "gates_policy": ("Gates and merge policy",
        "CI checks that must pass to merge, branch protection, required status checks, quality gates or thresholds that "
        "fail the pipeline, exit codes meant to block CI."),
    "run_in_ci": ("Run a tool or agent inside CI",
        "How to run the skill's own tool, the coding agent, or a script inside a CI pipeline (headless or non-interactive "
        "mode, CI flags, CI environment variables, triggering the workflow, configuring what it needs to run)."),
    "defer_to_ci": ("Divide work with CI",
        "Tells the agent what CI already runs or covers (e.g. 'after the PR, CI runs lint and the test matrix'), to "
        "treat CI as the source of truth, or to leave certain checks to CI."),
}
CAT_IDS = list(CATEGORIES)
FLAGS = {"restricts_agent": "The skill limits what the agent may do with CI, hooks or required checks: never bypass, "
                            "skip or disable checks or hooks; do not edit CI configuration without confirmation; do not "
                            "merge, open a PR or declare done while CI or the required checks are failing."}
LABELS = CAT_IDS + list(FLAGS)          # binary labels voted on
ALL_LABELS = ["relevance"] + LABELS

SYSTEM_PROMPT = ("You are a senior DevOps engineer and a careful research annotator. You read instructions written "
                 "for AI coding agents (agent skills, SKILL.md files) and classify what they tell the agent to do "
                 "about continuous integration (CI). Judge only what the text says; do not infer. Return only JSON.")


def codebook_text() -> str:
    rel = "\n".join(f'- "{k}": {v}' for k, v in RELEVANCE.items())
    cats = "\n".join(f'- "{k}" ({n}): {d}' for k, (n, d) in CATEGORIES.items())
    flags = "\n".join(f'- "{k}": {d}' for k, d in FLAGS.items())
    return (f"Step 1. relevance, exactly one of:\n{rel}\n\n"
            f"Step 2. Only if relevance is \"actionable\", mark every category that applies (true/false, several can "
            f"be true). If relevance is not \"actionable\", all categories are false.\n{cats}\n\n"
            f"Step 3. Flag (true/false, only when actionable):\n{flags}\n\n"
            f"Step 4. evidence: copy the single most important CI instruction from the text, at most 25 words, "
            f"or \"\" if none.")


def user_prompt(item: dict) -> str:
    return (f"Classify the CI guidance in this agent skill.\n\n{codebook_text()}\n\n"
            f"--- SKILL ---\nname: {item.get('name') or ''}\ndescription: {(item.get('description') or '')[:300]}\n"
            f"excerpt:\n{item['excerpt']}\n--- END ---\n\n"
            f"Answer with one JSON object with the keys: relevance, {', '.join(LABELS)}, evidence.")


JSON_SCHEMA = {
    "type": "object",
    "properties": {"relevance": {"type": "string", "enum": list(RELEVANCE)},
                   **{k: {"type": "boolean"} for k in LABELS},
                   "evidence": {"type": "string"}},
    "required": ["relevance", *LABELS, "evidence"],
}

# =============================================================================
# 2. Items: which skills, and what text each model reads
# =============================================================================
_CI_LINE = re.compile(CI_REMOTE.pattern + "|" + CI_LOCAL.pattern +
                      r"|(?i:\bworkflows?\b|\bpipelines?\b|--no-verify|\bdeploy\w*|\brelease\b|\bmerge\b|\bpull\s+request|\bPR\b)")


def build_excerpt(md: str, max_chars: int = 3500, window: int = 2) -> str:
    """The whole body when short; otherwise headings + every line near a CI term (+-window lines), in order."""
    body = body_of(md or "").strip()
    if len(body) <= max_chars:
        return body
    lines = body.splitlines()
    keep = set()
    for i, l in enumerate(lines):
        if l.lstrip().startswith("#"):
            keep.add(i)
        if _CI_LINE.search(l):
            keep.update(range(max(0, i - window), min(len(lines), i + window + 1)))
    out, last, size = [], -2, 0
    for i in sorted(keep):
        piece = lines[i][:300]
        if i != last + 1:
            out.append("[...]")
        out.append(piece); size += len(piece) + 1
        last = i
        if size > max_chars:
            out.append("[... truncated]"); break
    return "\n".join(out)


def build_items(feat: pd.DataFrame, n_ci: int | None = None, n_negative: int = 200, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Items for the LLMs.

    stratum "ci_mention": skills the keyword screen flags (all of them, or a random n_ci in full mode)
    stratum "ci_focus_extra": in full mode, extra CI-focused skills so rare categories get enough examples
    stratum "screen_negative": random skills the screen did NOT flag -> estimates what the keyword screen misses
    Each item keeps its sampling weight (pool size / sampled) so estimates generalise to the population.
    """
    rng = np.random.default_rng(seed)
    parts = []
    ci = feat[feat.ci_mention == 1]
    take = ci if (n_ci is None or n_ci >= len(ci)) else ci.sample(n_ci, random_state=seed)
    parts.append(take.assign(stratum="ci_mention", weight=len(ci) / len(take)))
    if n_ci is not None and n_ci < len(ci):
        extra = ci[(ci.ci_focus == 1) & ~ci.file_sha.isin(take.file_sha)]
        if len(extra):
            e = extra.sample(min(len(extra), max(100, n_ci // 10)), random_state=seed)
            parts.append(e.assign(stratum="ci_focus_extra", weight=np.nan))   # analysed separately, never pooled
    neg = feat[feat.ci_mention == 0]
    if n_negative:
        ns = neg.sample(min(n_negative, len(neg)), random_state=seed)
        parts.append(ns.assign(stratum="screen_negative", weight=len(neg) / len(ns)))
    items = pd.concat(parts, ignore_index=True)
    texts = connect().sql("SELECT file_sha, content FROM artifacts WHERE dedup_primary = 1 AND file_sha IN ("
                              + ",".join(f"'{s}'" for s in items.file_sha) + ")").set_index("file_sha").content
    items["excerpt"] = [build_excerpt(texts.get(s, "")) for s in items.file_sha]
    items["item_id"] = ["I" + s[:12] for s in items.file_sha]
    return items[["item_id", "file_sha", "stratum", "weight", "name", "description", "repo_full_name", "path",
                  "ci_focus", "ci_remote", "excerpt"]]


# =============================================================================
# 3. Backends
# =============================================================================
class OllamaBackend:
    """Local model served by Ollama (http://localhost:11434). Structured output via JSON schema."""
    def __init__(self, model: str, host: str = "http://localhost:11434", num_ctx: int = 8192, timeout: int = 600,
                 think: bool | None = None):
        self.model, self.host, self.num_ctx, self.timeout, self.think = model, host, num_ctx, timeout, think
        self.name = model

    def __call__(self, item: dict) -> str:
        import requests
        r = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False, "format": JSON_SCHEMA,
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.num_ctx},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(item)}],
            **({"think": self.think} if self.think is not None else {})})
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatBackend:
    """Any OpenAI-compatible chat API. Set the key in Colab 'Secrets'. Base URLs (use the provider's current model name):
        OpenAI    : base_url=None
        Gemini    : base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        Anthropic : base_url="https://api.anthropic.com/v1/"
        OpenRouter: base_url="https://openrouter.ai/api/v1"
    temperature=None leaves the provider default (some reasoning models do not accept temperature 0).
    """
    def __init__(self, model: str, api_key: str, base_url: str | None = None, temperature: float | None = 0,
                 name: str | None = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model, self.temperature = model, temperature
        self.name = name or model

    def __call__(self, item: dict) -> str:
        kw = dict(model=self.model, response_format={"type": "json_object"},
                  messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(item)}])
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        return self.client.chat.completions.create(**kw).choices[0].message.content


_STUB_RULES = {
    "author_config": r"\.github/workflows|runs-on:|\.gitlab-ci\.yml|jenkinsfile|(?:create|add|write|edit|update)\s+(?:a\s+|the\s+)?(?:github\s+action|workflow|pipeline)",
    "secure_pipeline": r"secrets?\b.{0,40}\b(?:ci|pipeline|workflow|actions)|\boidc\b|pin(?:ned)?\s+(?:actions?|to\s+(?:a\s+)?sha)|permissions:",
    "release_deploy": r"\bdeploy\w*\b.{0,40}\b(?:ci|pipeline|workflow|actions)|release\s+(?:workflow|pipeline)|continuous\s+deploy",
    "verify_locally": r"before\s+(?:\w+\s+){0,3}(?:push|commit|pr|pull request).{0,60}(?:test|lint|check|build)|run\s+(?:\w+\s+){0,2}ci\s+locally|local-first",
    "git_hooks": r"pre-commit|husky|lefthook|--no-verify|git\s+hooks?",
    "monitor_ci": r"gh\s+pr\s+checks|gh\s+run\s+(?:watch|list)|wait\s+for\s+(?:the\s+)?(?:ci|checks)|ci\s+(?:status|green)|checks\s+(?:must\s+)?pass",
    "fix_ci_failures": r"ci\s+(?:fail|red)|fail\w*\s+(?:ci|checks?|jobs?)|ci\s+logs?|gh\s+run\s+view",
    "gates_policy": r"branch\s+protection|required\s+(?:status\s+)?checks?|quality\s+gates?|block\w*\s+(?:the\s+)?merge|fail-on",
    "run_in_ci": r"headless|non-interactive|\bin\s+ci\b|ci\s+mode|--ci\b|ci=true",
    "defer_to_ci": r"what\s+ci\s+cannot|ci\s+(?:already|will)\s+(?:check|catch|run)|source\s+of\s+truth",
    "restricts_agent": r"never\s+(?:\w+\s+){0,3}(?:bypass|skip|disable)|--no-verify|do\s+not\s+(?:merge|declare|edit)|don't\s+(?:merge|declare)",
}


class StubBackend:
    """Keyword rules + random flips. ONLY to test the pipeline end to end without a GPU or API key."""
    def __init__(self, name: str = "stub-a", flip: float = 0.08, seed: int = 0):
        self.name, self.flip, self.rng = name, flip, random.Random(seed)
        self.rx = {k: re.compile(v, re.I | re.S) for k, v in _STUB_RULES.items()}

    def __call__(self, item: dict) -> str:
        t = item["excerpt"].lower()
        h = int(hashlib.md5((self.name + item["item_id"]).encode()).hexdigest(), 16)
        rnd = random.Random(h)
        lab = {k: bool(rx.search(t)) for k, rx in self.rx.items()}
        lab = {k: (not v if rnd.random() < self.flip else v) for k, v in lab.items()}
        any_ci = any(lab[k] for k in CAT_IDS)
        rel = "actionable" if any_ci else ("mention_only" if CI_REMOTE.search(item["excerpt"]) else "not_ci")
        return json.dumps({"relevance": rel, **lab, "evidence": ""})


# =============================================================================
# 4. Running a model (resumable) and parsing
# =============================================================================
def parse_answer(raw: str) -> dict | None:
    if raw is None:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    rel = str(d.get("relevance", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if rel not in RELEVANCE:
        return None
    out = {"relevance": rel}
    for k in LABELS:
        v = d.get(k, False)
        out[k] = int(v in (True, 1, "true", "True", "yes", "YES"))
        if rel != "actionable":
            out[k] = 0
    out["evidence"] = str(d.get("evidence", ""))[:300]
    return out


def run_model(items: pd.DataFrame, backend, workers: int = 4, retries: int = 3, every: int = 50) -> Path:
    """Label every item with one backend. Appends to outputs/<mode>/llm/raw_<model>.jsonl and skips items
    already done, so a Colab disconnect only costs the items in flight."""
    path = config.LLM_DIR / f"raw_{re.sub(r'[^A-Za-z0-9_.-]+', '_', backend.name)}__{PROMPT_VERSION}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("parsed") is not None:
                    done.add(r["item_id"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in items.to_dict("records") if r["item_id"] not in done]
    print(f"{backend.name}: {len(done)} done, {len(todo)} to go")

    def one(it):
        last = None
        for a in range(retries):
            try:
                t0 = time.time(); raw = backend(it); dt = time.time() - t0
                p = parse_answer(raw)
                if p is not None:
                    return {"item_id": it["item_id"], "model": backend.name, "prompt": PROMPT_VERSION, "parsed": p,
                            "raw": raw[:2000], "seconds": round(dt, 2)}
                last = raw
            except Exception as e:  # network / server hiccup
                last = repr(e); time.sleep(2 * (a + 1))
        return {"item_id": it["item_id"], "model": backend.name, "prompt": PROMPT_VERSION, "parsed": None,
                "raw": str(last)[:2000], "seconds": None}

    t0, n = time.time(), 0
    with open(path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(one, it) for it in todo]):
            fh.write(json.dumps(fut.result()) + "\n"); fh.flush(); n += 1
            if n % every == 0:
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(todo)}  ({rate:.2f} items/s, ~{(len(todo)-n)/max(rate,1e-9)/60:.0f} min left)")
    return path


def load_labels(models: list[str] | None = None, prompt: str | None = None) -> pd.DataFrame:
    """Long table: one row per (item, model) with parsed labels (last successful answer wins).
    Only answers given with the current PROMPT_VERSION count (older runs stay on disk for the record)."""
    prompt = prompt or PROMPT_VERSION
    rows = []
    for p in sorted(config.LLM_DIR.glob("raw_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("parsed") is None or r.get("prompt") != prompt:
                continue
            if models and r["model"] not in models:
                continue
            rows.append({"item_id": r["item_id"], "model": r["model"], **r["parsed"]})
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["item_id", "model"], keep="last") if len(df) else df


# =============================================================================
# 5. Agreement, consensus, adjudication
# =============================================================================
def fleiss_kappa_table(lab: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Fleiss' kappa per label over items labelled by every model."""
    from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
    l = lab[lab.model.isin(models)]
    full = l.groupby("item_id").model.nunique()
    l = l[l.item_id.isin(full[full == len(models)].index)]
    out = {}
    for k in ALL_LABELS:
        w = l.pivot(index="item_id", columns="model", values=k)
        if k == "relevance":
            w = w.apply(lambda col: col.map({c: i for i, c in enumerate(RELEVANCE)}))
        w = w.astype(int)
        if w.nunique().max() == 1 and w.iloc[:, 0].nunique() == 1:
            out[k] = {"fleiss_kappa": np.nan, "unanimous_%": 100.0, "positive_%": round(100 * (w.values == 1).mean(), 1)}
            continue
        tab, _ = aggregate_raters(w.values)
        unan = (w.nunique(axis=1) == 1).mean()
        pos = (w.values == (0 if k == "relevance" else 1)).mean()
        out[k] = {"fleiss_kappa": round(fleiss_kappa(tab), 3), "unanimous_%": round(100 * unan, 1),
                  "positive_%": round(100 * pos, 1)}
    t = pd.DataFrame(out).T
    t["items"] = len(full[full == len(models)])
    return t


def pairwise_kappa(lab: pd.DataFrame, models: list[str], label: str = "relevance") -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score
    w = lab[lab.model.isin(models)].pivot(index="item_id", columns="model", values=label).dropna()
    m = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            m.loc[a, b] = 1.0 if a == b else round(cohen_kappa_score(w[a].astype(str), w[b].astype(str)), 2)
    return m


def consensus(lab: pd.DataFrame, models: list[str], accept_share: float = 0.75) -> pd.DataFrame:
    """Per item and label: the majority value if at least accept_share of the models give it, else NaN (to adjudicate).
    Also returns band per item: 'unanimous', 'majority' (accepted, not unanimous), 'split' (some label needs adjudication)."""
    l = lab[lab.model.isin(models)]
    rows = []
    for iid, g in l.groupby("item_id"):
        r = {"item_id": iid, "n_models": len(g)}
        need, unanimous = [], True
        for k in ALL_LABELS:
            vc = g[k].value_counts()
            top, share = vc.index[0], vc.iloc[0] / len(g)
            r[k] = top if share >= accept_share else np.nan
            r[f"{k}_share"] = round(share, 2)
            if share < accept_share:
                need.append(k)
            if share < 1:
                unanimous = False
        r["needs_adjudication"] = "|".join(need)
        r["band"] = "unanimous" if unanimous else ("split" if need else "majority")
        rows.append(r)
    return pd.DataFrame(rows)


def adjudicate(cons: pd.DataFrame, items: pd.DataFrame, judge, workers: int = 4) -> pd.DataFrame:
    """Ask the stronger model about the split items only; fill only the labels that were split."""
    split = cons[cons.needs_adjudication != ""]
    sub = items[items.item_id.isin(split.item_id)]
    if len(sub) == 0:
        return cons.assign(source="consensus")
    run_model(sub, judge, workers=workers)
    j = load_labels([judge.name]).set_index("item_id")
    out = cons.copy()
    out["source"] = "consensus"
    for i, r in out[out.needs_adjudication != ""].iterrows():
        if r.item_id not in j.index:
            continue
        for k in r.needs_adjudication.split("|"):
            out.at[i, k] = j.loc[r.item_id, k]
        out.at[i, "source"] = "adjudicated"
    # an item judged not actionable has no categories
    act = out.relevance == "actionable"
    for k in LABELS:
        out.loc[~act & out.relevance.notna(), k] = 0
    return out


def final_labels(cons: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    f = cons.merge(items.drop(columns=["excerpt"]), on="item_id")
    f["unresolved"] = f[ALL_LABELS].isna().any(axis=1).astype(int)
    return f


# =============================================================================
# 6. Manual validation (after the LLMs, as in the EASE paper)
# =============================================================================
def validation_sheet(final: pd.DataFrame, items: pd.DataFrame, n: int = 150, second_share: float = 0.3,
                     seed: int = config.RANDOM_SEED, exclude: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified sample for two human coders: every category gets >= 8 positives, every agreement band and
    relevance class is covered, the rest is random. Coders do not see the LLM labels."""
    rng = np.random.default_rng(seed)
    pool = final[final.stratum.isin(["ci_mention", "screen_negative"])].copy()
    if exclude:
        pool = pool[~pool.item_id.isin(exclude)]          # skills already read while refining the codebook
    chosen = set()
    for k in CAT_IDS:
        pos = pool[(pool[k] == 1) & ~pool.item_id.isin(chosen)]
        chosen.update(pos.sample(min(8, len(pos)), random_state=seed).item_id)
    for col, vals in [("band", ["unanimous", "majority", "split"]), ("relevance", list(RELEVANCE)),
                      ("stratum", ["screen_negative"])]:
        for v in vals:
            c = pool[(pool[col] == v) & ~pool.item_id.isin(chosen)]
            chosen.update(c.sample(min(6, len(c)), random_state=seed).item_id)
    rest = pool[~pool.item_id.isin(chosen)]
    if len(chosen) < n:
        chosen.update(rest.sample(min(n - len(chosen), len(rest)), random_state=seed).item_id)
    s = items[items.item_id.isin(chosen)].copy().sample(frac=1, random_state=seed)
    s["val_id"] = [f"V{i:03d}" for i in range(1, len(s) + 1)]
    s["second_coder"] = (rng.random(len(s)) < second_share).astype(int)
    sheet = s[["val_id", "item_id", "second_coder", "name", "description", "repo_full_name", "path", "excerpt"]].copy()
    for c in ["c1", "c2"]:
        sheet[f"{c}_relevance"] = ""
        for k in LABELS:
            sheet[f"{c}_{k}"] = ""
    sheet["notes"] = ""
    return sheet, s[["val_id", "item_id"]]


def validation_results(sheet: pd.DataFrame, final: pd.DataFrame, lab: pd.DataFrame, models: list[str]) -> dict:
    """Human (c1, resolved) vs final LLM labels and vs each model; human-human kappa on double-coded rows."""
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, accuracy_score
    s = sheet[sheet.c1_relevance.astype(str).str.strip() != ""].copy()
    norm = {"true": "1", "yes": "1", "y": "1", "1.0": "1", "false": "0", "no": "0", "n": "0", "0.0": "0", "mention only": "mention_only",
            "not ci": "not_ci"}
    for c in [c for c in s.columns if c.startswith(("c1_", "c2_"))]:
        s[c] = s[c].astype(str).str.strip().str.lower().replace(norm)
    m = s.merge(final, on="item_id", suffixes=("", "_llm"))
    res = {}
    rows = []
    for k in ALL_LABELS:
        h = m[f"c1_{k}"].astype(str).str.strip()
        p = m[k].astype(str).str.replace(".0", "", regex=False)
        if k != "relevance":
            h = h.replace({"1.0": "1", "0.0": "0"})
        ok = p.ne("nan")
        pr, rc, f1, _ = precision_recall_fscore_support(h[ok], p[ok], average="macro" if k == "relevance" else "binary",
                                                        pos_label=None if k == "relevance" else "1", zero_division=0)
        rows.append({"label": k, "n": int(ok.sum()), "accuracy": round(accuracy_score(h[ok], p[ok]), 2),
                     "precision": round(pr, 2), "recall": round(rc, 2), "f1": round(f1, 2),
                     "kappa_vs_human": round(cohen_kappa_score(h[ok], p[ok]), 2)})
    res["final_vs_human"] = pd.DataFrame(rows)
    per_model = []
    for mod in models:
        w = lab[lab.model == mod].set_index("item_id")
        mm = s[s.item_id.isin(w.index)]
        for k in ["relevance"] + CAT_IDS:
            h = mm[f"c1_{k}"].astype(str).str.strip()
            p = w.loc[mm.item_id, k].astype(str).values
            per_model.append({"model": mod, "label": k, "kappa": round(cohen_kappa_score(h, p), 2)})
    res["per_model"] = pd.DataFrame(per_model).pivot(index="model", columns="label", values="kappa")
    d = s[(s.second_coder.astype(str).str.strip().isin(["1", "1.0"])) & (s.c2_relevance.astype(str).str.strip().isin(["", "nan"]) == False)]
    res["human_kappa"] = pd.Series({k: round(cohen_kappa_score(d[f"c1_{k}"].astype(str).str.strip().str.lower(),
                                                               d[f"c2_{k}"].astype(str).str.strip().str.lower()), 2)
                                    for k in ALL_LABELS}) if len(d) else pd.Series(dtype=float)
    return res

# =====================================================================================================
# 3c. OFFLINE LABELLING PAGE (written by `python skills_ci.py gold`; open labels/label_tool.html in a browser)
# =====================================================================================================
TOOL_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>CI guidance labelling</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--ink:#1d2430;--muted:#5d6675;--line:#d9dde3;--bg:#f6f7f9;--card:#fff;--acc:#2f6db5;--accbg:#e8f0fa;--ok:#2e7d4f;--warn:#a35d00;--hl:#fff1a8}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center}
header h1{font-size:15px;margin:0 8px 0 0}
select,button,input[type=text]{font:inherit;padding:5px 9px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink)}
button{cursor:pointer}button.primary{background:var(--acc);border-color:var(--acc);color:#fff}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.prog{color:var(--muted)}.prog b{color:var(--ink)}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:16px;padding:16px;max-width:1500px;margin:0 auto;align-items:start}
aside.card{position:sticky;top:100px;max-height:calc(100vh - 116px);overflow:auto}
body.nodefs label.opt small{display:none}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.meta{color:var(--muted);font-size:13px;margin:2px 0 10px}.meta a{color:var(--acc)}
h2{font-size:17px;margin:0}
pre{white-space:pre-wrap;word-wrap:break-word;font:12.5px/1.55 ui-monospace,Consolas,monospace;background:#fbfbfc;border:1px solid var(--line);border-radius:6px;padding:12px;max-height:calc(100vh - 220px);overflow:auto;margin:0}
mark{background:var(--hl);padding:0 1px}
fieldset{border:0;padding:0;margin:0 0 14px}legend{font-weight:600;margin-bottom:6px}
label.opt{display:flex;gap:8px;align-items:flex-start;padding:5px 6px;border-radius:6px;cursor:pointer}
label.opt:hover{background:var(--accbg)}label.opt small{display:block;color:var(--muted);font-size:12px;line-height:1.35}
kbd{font:11px ui-monospace,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;color:var(--muted);background:#fff}
textarea{width:100%;min-height:54px;font:inherit;border:1px solid var(--line);border-radius:6px;padding:6px}
.nav{display:flex;gap:8px;align-items:center;margin-top:10px}.nav .sp{flex:1}
.state{font-size:12px;padding:2px 8px;border-radius:10px;background:#eef0f3;color:var(--muted)}.state.done{background:#e3f3e9;color:var(--ok)}
.votes{font-size:12px;color:var(--muted);background:#fff8ec;border:1px solid #f0dcb8;border-radius:6px;padding:8px;margin-bottom:12px}
.disabled{opacity:.45;pointer-events:none}
.help{font-size:12px;color:var(--muted);margin-top:10px}
</style></head><body>
<header>
  <h1>CI guidance labelling</h1>
  <label>Coder <select id="coder"><option value="c1">Coder 1 (you)</option><option value="c2">Coder 2</option></select></label>
  <label>Set <select id="set"></select></label>
  <label><input type="checkbox" id="onlyOpen"> only unlabelled</label>
  <label><input type="checkbox" id="defs" checked> show definitions</label>
  <span class="prog" id="prog"></span>
  <span style="flex:1"></span>
  <button id="exportBtn" class="primary">Export labels (CSV)</button>
  <label style="font-size:12px">Restore <input type="file" id="importFile" accept=".csv"></label>
</header>
<main>
  <section class="card">
    <div style="display:flex;gap:10px;align-items:center"><h2 id="name"></h2><span class="state" id="state"></span></div>
    <div class="meta" id="meta"></div>
    <pre id="excerpt"></pre>
  </section>
  <aside class="card">
    <div id="votes" class="votes" hidden></div>
    <fieldset id="relBox"><legend>1 · Relevance</legend></fieldset>
    <fieldset id="catBox"><legend>2 · Categories <small style="font-weight:400;color:var(--muted)">(only if actionable; several can apply)</small></legend></fieldset>
    <fieldset id="flagBox"></fieldset>
    <fieldset><legend>Notes</legend>
      <label class="opt"><input type="checkbox" id="unclear"> <span>A definition was unclear for this skill</span></label>
      <textarea id="notes" placeholder="optional: why, or which definition was unclear"></textarea></fieldset>
    <div class="nav"><button id="prev">← Prev</button><span class="sp"></span><button id="next" class="primary">Save &amp; next →</button></div>
    <div class="help">Keys: <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> relevance · <kbd>a</kbd>–<kbd>k</kbd> categories/flag · <kbd>Enter</kbd> next · <kbd>←</kbd>/<kbd>→</kbd> move. Saved in this browser automatically; export the CSV at the end of every session and put it in the <code>labels</code> folder.</div>
  </aside>
</main>
<script>
const DATA = __DATA__;
const REL = __REL__;
const CATS = __CATS__;
const FLAGS = __FLAGS__;
const KEYS = "abcdefghijk";
const HL = /(\bCI\/CD\b|\bCI\b|github actions?|\.github\/workflows|gitlab[- ]ci|jenkins(?:file)?|circleci|pipelines?|workflows?|pre-commit|husky|lefthook|--no-verify|\bgh (?:run|pr checks)\b|deploy\w*|release|merge|pull request|status checks?|branch protection)/gi;
let coder = localStorage.getItem("gsk_coder") || "c1";
let store = JSON.parse(localStorage.getItem("gsk_labels") || "{}");   // key coder|item_id -> label object
const sets = [...new Set(DATA.map(d => d.set))];
let curSet = localStorage.getItem("gsk_set") || sets[0];
let idx = 0;
const $ = id => document.getElementById(id);
function esc(s){return (s||"").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function visible(){
  let v = DATA.filter(d => d.set === curSet && (coder === "c1" || d.second_coder));
  if ($("onlyOpen").checked) v = v.filter(d => !store[coder + "|" + d.item_id]);
  return v;
}
function buildForm(){
  $("relBox").innerHTML = "<legend>1 · Relevance</legend>" + Object.entries(REL).map(([k,d],i) =>
    `<label class="opt"><input type="radio" name="rel" value="${k}"> <span><b>${k.replace("_"," ")}</b> <kbd>${i+1}</kbd><small>${esc(d)}</small></span></label>`).join("");
  $("catBox").innerHTML = $("catBox").querySelector("legend").outerHTML + Object.entries(CATS).map(([k,[n,d]],i) =>
    `<label class="opt"><input type="checkbox" class="cat" value="${k}"> <span><b>${esc(n)}</b> <kbd>${KEYS[i]}</kbd><small>${esc(d)}</small></span></label>`).join("");
  $("flagBox").innerHTML = "<legend>3 · Flag</legend>" + Object.entries(FLAGS).map(([k,d],i) =>
    `<label class="opt"><input type="checkbox" class="cat" value="${k}"> <span><b>Restricts the agent</b> <kbd>${KEYS[Object.keys(CATS).length+i]}</kbd><small>${esc(d)}</small></span></label>`).join("");
  document.querySelectorAll("input[name=rel]").forEach(r => r.addEventListener("change", syncCats));
}
function syncCats(){
  const rel = (document.querySelector("input[name=rel]:checked")||{}).value;
  const on = rel === "actionable";
  ["catBox","flagBox"].forEach(id => $(id).classList.toggle("disabled", !on));
}
function render(){
  const v = visible();
  const all = DATA.filter(d => d.set === curSet && (coder === "c1" || d.second_coder));
  const done = all.filter(d => store[coder + "|" + d.item_id]).length;
  $("prog").innerHTML = `<b>${done}</b> / ${all.length} labelled in “${curSet}”`;
  if (!v.length){ $("name").textContent = "Nothing left in this view"; $("excerpt").textContent = ""; $("meta").textContent = ""; $("state").textContent=""; return; }
  idx = Math.max(0, Math.min(idx, v.length - 1));
  const d = v[idx];
  $("name").textContent = d.name || "(no name)";
  const url = "https://github.com/" + d.repo_full_name + "/blob/HEAD/" + d.path;
  $("meta").innerHTML = `${esc(d.description||"")}<br><a href="${url}" target="_blank" rel="noopener">${esc(d.repo_full_name)}/${esc(d.path)}</a> · item ${d.item_id} · ${idx+1} of ${v.length} in view`;
  $("excerpt").innerHTML = esc(d.excerpt).replace(HL, "<mark>$1</mark>");
  $("excerpt").scrollTop = 0; window.scrollTo(0, 0); document.querySelector("aside").scrollTop = 0;
  const lab = store[coder + "|" + d.item_id];
  $("state").textContent = lab ? "labelled" : "open"; $("state").className = "state" + (lab ? " done" : "");
  document.querySelectorAll("input[name=rel]").forEach(r => r.checked = lab ? r.value === lab.relevance : false);
  document.querySelectorAll("input.cat").forEach(c => c.checked = lab ? !!lab[c.value] : false);
  $("unclear").checked = lab ? !!lab.unclear : false; $("notes").value = lab ? (lab.notes||"") : "";
  if (d.votes){ $("votes").hidden = false; $("votes").innerHTML = "<b>LLM votes (split):</b><br>" + esc(d.votes).replace(/\n/g,"<br>"); } else $("votes").hidden = true;
  syncCats();
}
function save(){
  const v = visible(); if (!v.length) return true;
  const d = v[idx];
  const rel = (document.querySelector("input[name=rel]:checked")||{}).value;
  if (!rel){ alert("Pick a relevance first (keys 1–3)."); return false; }
  const lab = {relevance: rel, unclear: $("unclear").checked ? 1 : 0, notes: $("notes").value, set: d.set, ts: new Date().toISOString()};
  document.querySelectorAll("input.cat").forEach(c => lab[c.value] = (rel === "actionable" && c.checked) ? 1 : 0);
  store[coder + "|" + d.item_id] = lab;
  localStorage.setItem("gsk_labels", JSON.stringify(store));
  return true;
}
function move(step){ const before = visible().length; if (step > 0 && !save()) return; if ($("onlyOpen").checked && step > 0 && visible().length < before){ render(); return; } idx += step; render(); }
function toCSV(){
  const cols = ["item_id","set","coder","relevance",...Object.keys(CATS),...Object.keys(FLAGS),"unclear","notes","ts"];
  const rows = [cols.join(",")];
  for (const [k, lab] of Object.entries(store)){
    const [c, id] = k.split("|");
    rows.push(cols.map(col => { let x = col==="item_id"?id: col==="coder"?c: (lab[col] ?? ""); x = String(x).replace(/"/g,'""'); return /[",\n]/.test(x) ? `"${x}"` : x; }).join(","));
  }
  return rows.join("\n");
}
$("exportBtn").onclick = () => {
  const b = new Blob(["﻿" + toCSV()], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b);
  a.download = `gold_labels_${coder}_${new Date().toISOString().slice(0,16).replace(/[:T]/g,"-")}.csv`; a.click();
};
$("importFile").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const lines = (await f.text()).replace(/^﻿/,"").split(/\r?\n/).filter(Boolean);
  const head = lines.shift().split(",");
  for (const line of lines){
    const cells = []; let cur = "", q = false;
    for (let i = 0; i < line.length; i++){ const ch = line[i];
      if (q){ if (ch === '"' && line[i+1] === '"'){ cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
      else if (ch === '"') q = true; else if (ch === ","){ cells.push(cur); cur = ""; } else cur += ch; }
    cells.push(cur);
    const r = Object.fromEntries(head.map((h,i) => [h, cells[i]]));
    const lab = {relevance: r.relevance, unclear: +r.unclear||0, notes: r.notes||"", set: r.set, ts: r.ts};
    [...Object.keys(CATS), ...Object.keys(FLAGS)].forEach(k => lab[k] = +r[k]||0);
    store[r.coder + "|" + r.item_id] = lab;
  }
  localStorage.setItem("gsk_labels", JSON.stringify(store)); render(); alert("Restored " + lines.length + " labels.");
};
$("coder").value = coder; $("coder").onchange = e => { coder = e.target.value; localStorage.setItem("gsk_coder", coder); idx = 0; render(); };
$("set").innerHTML = sets.map(s => `<option>${s}</option>`).join(""); if (!sets.includes(curSet)) curSet = sets[0]; $("set").value = curSet;
$("set").onchange = e => { curSet = e.target.value; localStorage.setItem("gsk_set", curSet); idx = 0; render(); };
$("onlyOpen").onchange = () => { idx = 0; render(); };
$("defs").checked = localStorage.getItem("gsk_defs") !== "0"; document.body.classList.toggle("nodefs", !$("defs").checked);
$("defs").onchange = e => { localStorage.setItem("gsk_defs", e.target.checked ? "1" : "0"); document.body.classList.toggle("nodefs", !e.target.checked); };
$("next").onclick = () => move(1); $("prev").onclick = () => move(-1);
document.addEventListener("keydown", e => {
  if (["TEXTAREA","INPUT","SELECT"].includes(e.target.tagName) && e.target.type !== "checkbox" && e.target.type !== "radio") return;
  if (e.key >= "1" && e.key <= "3"){ const r = document.querySelectorAll("input[name=rel]")[+e.key-1]; if (r){ r.checked = true; syncCats(); } }
  else if (KEYS.includes(e.key) && e.key.length === 1){ const c = document.querySelectorAll("input.cat")[KEYS.indexOf(e.key)]; if (c && !$("catBox").classList.contains("disabled")) c.checked = !c.checked; }
  else if (e.key === "Enter"){ e.preventDefault(); move(1); }
  else if (e.key === "ArrowRight") move(1); else if (e.key === "ArrowLeft") move(-1);
});
buildForm(); render();
</script></body></html>"""

# =====================================================================================================
# 4. STEPS (what the command line runs)
# =====================================================================================================
def _texts(shas) -> pd.Series:
    shas = list(dict.fromkeys(shas))
    out = []
    for i in range(0, len(shas), 5000):
        part = shas[i:i + 5000]
        out.append(connect().sql("SELECT file_sha, content FROM artifacts WHERE dedup_primary = 1 AND file_sha IN ("
                                 + ",".join(f"'{s}'" for s in part) + ")"))
    df = pd.concat(out) if out else pd.DataFrame(columns=["file_sha", "content"])
    return df.set_index("file_sha").content


def step_setup():
    """Check packages and git, download the data, sanity-check row counts."""
    missing = []
    for m in ["pandas", "numpy", "pyarrow", "duckdb", "statsmodels", "sklearn", "matplotlib", "openai", "requests"]:
        try:
            __import__(m)
        except ImportError:
            missing.append(m)
    if missing:
        print("Missing packages:", " ".join(missing))
        print("Run:  pip install pandas numpy pyarrow duckdb statsmodels scikit-learn matplotlib openai requests huggingface_hub")
        sys.exit(1)
    if shutil.which("git") is None:
        print("Git is not on the PATH. Install it from https://git-scm.com and reopen VS Code."); sys.exit(1)
    d = config.DATA_DIR
    if config.MODE == "sample":
        if not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", config.SAMPLE_REPO, str(d)], check=True)
        if not list(d.glob("*.db")):
            import zipfile
            zipfile.ZipFile(d / "agent_skills_sample.zip").extractall(d)
    else:
        if not (list(d.rglob("*.db")) or list(d.rglob("*.parquet"))):
            from huggingface_hub import snapshot_download
            print("Downloading the full dataset (tens of GB) to", d)
            try:
                snapshot_download(repo_id="mvaccargiu/gitskills", repo_type="dataset", local_dir=str(d))
            except Exception as e:
                print(f"Download failed ({type(e).__name__}: {e}).\nDownload the full GitSkills dataset by hand "
                      f"(Hugging Face mvaccargiu/gitskills, or the Zenodo record linked from the GitSkills paper) into {d} "
                      f"and run setup again."); sys.exit(1)
    db = connect()
    c = db.sql("""SELECT (SELECT COUNT(*) FROM artifacts) AS occurrences,
                         (SELECT COUNT(*) FROM artifacts WHERE dedup_primary = 1) AS distinct_contents,
                         (SELECT COUNT(DISTINCT repo_full_name) FROM artifacts) AS repos""")
    show(c, f"data ({db.kind}: {db.path})")
    for k, v in c.iloc[0].items():
        record(f"data.{k}", int(v))
    print("\nExpected: sample 29,786 / 13,000 / 11,841;  full 3,797,117 / 1,877,981 / 282,200")


def step_features():
    t0 = time.time()
    f = build_features()
    print(f"{time.time()-t0:.0f} s")
    show(f[["ci_mention", "ci_remote", "ci_focus", "non_english"]].mean().round(4), "shares")


# ----------------------------------------------------------------------------------------------------- RQ1
def step_rq1():
    style()
    import matplotlib.pyplot as plt
    feat, occ, rep = load_features(), occurrences(), repos()
    N = len(feat)
    rows = []
    for col, label in [("ci_mention", "Mentions CI (hosted or local gates)"), ("ci_remote", "Mentions hosted CI"),
                       ("ci_focus", "CI-focused skill")]:
        k = int(feat[col].sum()); p, lo, hi = wilson(k, N)
        rows.append(dict(measure=label, n=k, share=round(100*p, 2), ci_low=round(100*lo, 2), ci_high=round(100*hi, 2)))
        record(f"rq1.{col}.n", k); record(f"rq1.{col}.pct", round(100*p, 2))
    record("rq1.ci_local_only.pct", round(100*((feat.ci_mention == 1) & (feat.ci_remote == 0)).mean(), 2))
    t = pd.DataFrame(rows); save(t, "rq1_prevalence"); show(t, "RQ1 prevalence (distinct skills)")

    cols = ["ci_mention", "ci_remote", "ci_focus"]
    o = occ.merge(feat[["file_sha"] + cols], on="file_sha", how="inner")
    w = pd.DataFrame({"distinct contents": feat[cols].mean(), "occurrences": o[cols].mean(),
                      "repositories (has >= 1)": o.groupby("repo_full_name")[cols].max().mean()}).mul(100).round(2)
    for c in cols:
        record(f"rq1.repos_with.{c}", float(w.loc[c, "repositories (has >= 1)"]))
    save(w.reset_index(names="measure"), "rq1_weighting"); show(w, "weighting")

    o["project_skill"] = o.path.map(is_project_skill).map({True: "project skill", False: "collection / other"})
    o = o.merge(rep[["repo_full_name", "stars", "language"]], on="repo_full_name", how="left")
    o["stars_bucket"] = o.stars.map(stars_bucket)
    for dim in ["location_class", "project_skill", "stars_bucket"]:
        b = o.groupby(dim)[cols].mean().mul(100).round(1); b["occurrences"] = o.groupby(dim).size()
        save(b.reset_index(), f"rq1_by_{dim}"); show(b, f"by {dim}")
        if dim == "project_skill":
            for g, v in b.iterrows():
                record(f"rq1.{'project' if g == 'project skill' else 'collection'}.ci_mention", float(v.ci_mention))
    top = o.language.value_counts().head(8).index
    ol = o[o.language.isin(top)]
    b = ol.groupby("language")[cols].mean().mul(100).round(1); b["occurrences"] = ol.groupby("language").size()
    save(b.reset_index(), "rq1_by_language"); show(b, "by language")

    o["is_project"] = (o.project_skill == "project skill").astype(int)
    o["log_stars"] = np.log1p(o.stars.fillna(0))
    ot = odds_table(gee_logit("ci_mention ~ is_project + log_stars", o, groups="repo_full_name"))
    record("rq1.or_project.ci_mention", float(ot.loc["is_project", "OR"])); record("rq1.p_project.ci_mention", float(ot.loc["is_project", "p"]))
    show(ot, "logistic model, repository-clustered")

    texts = _texts(feat.loc[feat.ci_mention == 1, "file_sha"])
    plat = pd.Series({s: ci_platforms(t) for s, t in texts.items()})
    pl = pd.Series([p for ps in plat for p in ps]).value_counts().rename("skills").to_frame()
    pl["% of CI skills"] = (100 * pl.skills / max(1, len(plat))).round(1)
    record("rq1.platform.github_actions_pct", float(pl["% of CI skills"].get("github_actions", 0)))
    record("rq1.platform.none_named_pct", round(100*(plat.map(len) == 0).mean(), 1))
    save(pl.reset_index(names="platform"), "rq1_platforms"); show(pl, "platforms named by CI skills")

    copies = occ.groupby("file_sha").repo_full_name.nunique().rename("n_repos")
    f2 = feat.merge(copies, on="file_sha", how="left"); f2["copied"] = (f2.n_repos >= 2).astype(int)
    cp = f2.groupby("ci_mention").agg(skills=("file_sha", "size"), copied_pct=("copied", "mean"))
    cp["copied_pct"] = (100 * cp.copied_pct).round(1)
    record("rq1.copied_pct.ci", float(cp.loc[1, "copied_pct"])); record("rq1.copied_pct.no_ci", float(cp.loc[0, "copied_pct"]))
    show(cp, "copied (in 2+ repos)")
    fam = feat.groupby("template_key")[cols].max(); eng = feat[feat.non_english == 0]
    rob = pd.DataFrame({"all": feat[cols].mean(), "one per template family": fam.mean(), "English only": eng[cols].mean()}).mul(100).round(2)
    save(rob.reset_index(names="measure"), "rq1_robustness"); show(rob, "robustness")

    lab = {"canonical": ".claude/skills/", "skills-dir": "skills/ folder", "other": "elsewhere"}
    t = o.groupby("location_class")[["ci_remote", "ci_mention"]].mean().mul(100).rename(index=lab).sort_values("ci_mention")
    fig, ax = plt.subplots(figsize=(5.2, 1.7))
    ax.barh(t.index, t.ci_mention, color=LIGHT, height=0.55, label="any CI (incl. local gates)")
    ax.barh(t.index, t.ci_remote, color=ACCENT, height=0.55, label="hosted CI")
    for i, b_ in enumerate(t.ci_mention):
        ax.text(b_ + 0.2, i, f"{b_:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("% of skill files"); ax.set_xlim(0, t.ci_mention.max() * 1.18)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    savefig(fig, "fig_rq1_ci_location")


# ----------------------------------------------------------------------------------------------------- LLM
def step_prepare():
    feat = load_features()
    items = build_items(feat, n_ci=config.LLM_N_CI[config.MODE], n_negative=config.LLM_N_NEG[config.MODE])
    if config.MODE == "full":
        # The human gold sets (pilot/dev/test/negatives) were drawn from the sample. Label them in the full run too,
        # with exactly the excerpt the coders saw, so the LLMs can be scored against them. Never pooled into estimates.
        gs_path, si_path = config.LABEL_DIR / "gold_sets.csv", config.PROJECT_DIR / "outputs" / "sample" / "llm" / "items.parquet"
        if gs_path.exists() and si_path.exists():
            gold_ids = set(pd.read_csv(gs_path, dtype=str).item_id)
            si = pd.read_parquet(si_path)
            extra = si[si.item_id.isin(gold_ids) & ~si.item_id.isin(items.item_id)].assign(stratum="gold_extra", weight=np.nan)
            items = pd.concat([items, extra[items.columns]], ignore_index=True)
            print(f"added {len(extra)} human-labelled sample items (stratum gold_extra)")
        else:
            print("WARNING: labels/gold_sets.csv or outputs/sample/llm/items.parquet missing: the human items are not included")
    items.to_parquet(config.LLM_DIR / "items.parquet")
    show(items.stratum.value_counts(), "items per stratum")
    chars = items.apply(lambda r: len(SYSTEM_PROMPT) + len(user_prompt(r.to_dict())), axis=1)
    print(f"\n{len(items):,} items; about {chars.sum()/4/1e6:.1f}M input tokens per model "
          f"(avg {chars.mean()/4:.0f} per item). Excerpts frozen in {config.LLM_DIR / 'items.parquet'}")


def _panel(dry: bool, only: list[str] | None = None):
    if dry:
        return [StubBackend(f"stub-{c}", flip=0.06 + 0.02 * i) for i, c in enumerate("abcd")]
    names = only or (config.OLLAMA_MODELS if config.LLM_BACKEND == "ollama" else config.LLM_MODELS)
    if config.LLM_BACKEND == "ollama":
        return [OllamaBackend(m, host=config.OLLAMA_HOST, think=False if m.startswith("qwen3") else None) for m in names]
    key = os.environ.get(config.LLM_API_KEY_ENV, "")
    if not key:
        print(f"Set the API key first.  PowerShell:  $env:{config.LLM_API_KEY_ENV}=\"sk-...\"   "
              f"bash/mac:  export {config.LLM_API_KEY_ENV}=sk-..."); sys.exit(1)
    return [OpenAICompatBackend(m, api_key=key, base_url=config.LLM_BASE_URL, temperature=0) for m in names]


def _judge(dry: bool):
    if dry:
        return StubBackend("stub-judge", flip=0.02)
    if config.LLM_BACKEND == "ollama":
        return OllamaBackend(config.OLLAMA_JUDGE, host=config.OLLAMA_HOST) if config.OLLAMA_JUDGE else None
    if not config.LLM_JUDGE:
        return None
    key = os.environ.get(config.LLM_API_KEY_ENV, "")
    return OpenAICompatBackend(config.LLM_JUDGE, api_key=key, base_url=config.LLM_BASE_URL, temperature=None, name="judge") if key else None


def _workers():
    return config.OLLAMA_WORKERS if config.LLM_BACKEND == "ollama" else config.LLM_WORKERS


def _panel_names(dry: bool, lab: pd.DataFrame | None = None) -> list[str]:
    want = ["stub-a", "stub-b", "stub-c", "stub-d"] if dry else (
        config.OLLAMA_MODELS if config.LLM_BACKEND == "ollama" else config.LLM_MODELS)
    return [m for m in want if lab is None or m in set(lab.model)]


def ollama_version_ok(host: str) -> bool:
    """Structured JSON output (the 'format' schema) needs Ollama 0.5.0 or newer."""
    import requests
    try:
        v = requests.get(f"{host}/api/version", timeout=5).json().get("version", "0")
        parts = [int(x) for x in re.findall(r"\d+", v)[:3]] + [0, 0, 0]
        if tuple(parts[:3]) < (0, 5, 0):
            print(f"Ollama {v} is too old (needs 0.5.0 or newer for JSON answers). Update it from https://ollama.com/download")
            return False
        print(f"Ollama version {v}: OK")
    except Exception:
        pass
    return True


def step_llm_test(dry: bool):
    items = pd.read_parquet(config.LLM_DIR / "items.parquet")
    if not dry and config.LLM_BACKEND == "ollama":
        import requests
        try:
            tags = {m["name"] for m in requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5).json()["models"]}
            print("Ollama is running. Models on this machine:", ", ".join(sorted(tags)) or "none")
            if not ollama_version_ok(config.OLLAMA_HOST):
                return
            for m in config.OLLAMA_MODELS + ([config.OLLAMA_JUDGE] if config.OLLAMA_JUDGE else []):
                if m not in tags and f"{m}:latest" not in tags:
                    print(f"  missing: {m}   ->  run: ollama pull {m}")
        except Exception:
            print(f"Ollama is not reachable at {config.OLLAMA_HOST}. Start the Ollama app (or `ollama serve`) first."); return
    for b in _panel(dry) + ([j] if (j := _judge(dry)) else []):
        for it in items.head(2).to_dict("records"):
            t0 = time.time()
            try:
                raw = b(it); ok = parse_answer(raw) is not None
                print(f"{b.name:40s} {time.time()-t0:5.1f}s parsed={ok}  {raw[:110]!r}")
            except Exception as e:
                print(f"{b.name:40s} FAILED: {str(e)[:200]}")
    print(f"\nprompt version: {PROMPT_VERSION}")


def _gold_sets() -> pd.DataFrame:
    p = config.LABEL_DIR / "gold_sets.csv"
    if not p.exists():
        print("Run `python skills_ci.py gold` first."); sys.exit(1)
    return pd.read_csv(p, dtype=str)


def step_label(dry: bool, only: list[str] | None, which: str | None):
    items = pd.read_parquet(config.LLM_DIR / "items.parquet")
    if which:
        gs = _gold_sets()
        items = items[items.item_id.isin(gs.loc[gs.set == which, "item_id"])]
    print(f"{len(items)} items{' (set ' + which + ')' if which else ''}, prompt {PROMPT_VERSION}")
    for b in _panel(dry, only):
        t0 = time.time()
        run_model(items, b, workers=_workers(), every=100)
        print(f"{b.name}: {(time.time()-t0)/60:.1f} min")
    lab = load_labels()
    lab = lab[lab.item_id.isin(items.item_id)]
    st = lab.groupby("model").agg(items=("item_id", "nunique"))
    st["actionable_%"] = lab.groupby("model").relevance.apply(lambda x: round(100 * (x == "actionable").mean(), 1))
    show(st, "labels so far (this item set, this prompt version)")


# ----------------------------------------------------------------------------------------------------- gold
def step_gold(force: bool = False):
    """Hand-labelling sets, made BEFORE any LLM runs, + the offline labelling page."""
    items = pd.read_parquet(config.LLM_DIR / "items.parquet")
    p = config.LABEL_DIR / "gold_sets.csv"
    if p.exists() and not force:
        gs = pd.read_csv(p, dtype=str)
        print(f"gold sets already fixed ({len(gs)} items) -> only the labelling page is rebuilt (use --force to redraw)")
    else:
        rng = config.RANDOM_SEED
        ci = items[items.stratum == "ci_mention"].sample(frac=1, random_state=rng)
        z = config.GOLD_SIZES
        pil_p = config.LABEL_DIR / "codebook_pilot.csv"
        pilot = list(pd.read_csv(pil_p, dtype=str).item_id) if pil_p.exists() else list(ci.item_id[:z["pilot"]])
        rest = [i for i in ci.item_id if i not in set(pilot)]
        dev, test = rest[:z["dev"]], rest[z["dev"]:z["dev"] + z["test"]]
        neg = list(items[items.stratum == "screen_negative"].sample(frac=1, random_state=rng).item_id[:z["negatives"]])
        gs = pd.DataFrame({"item_id": pilot + dev + test + neg,
                           "set": ["pilot"] * len(pilot) + ["dev"] * len(dev) + ["test"] * len(test) + ["negatives"] * len(neg)})
        second = set(pd.Series(test).sample(min(config.SECOND_CODER_TEST, len(test)), random_state=rng))
        gs["second_coder"] = gs.item_id.isin(second).astype(int).astype(str)
        gs.to_csv(p, index=False)
        print(f"gold sets fixed -> {p}"); show(gs.set.value_counts(), "items per set")
    data = gs.merge(items[["item_id", "name", "description", "repo_full_name", "path", "excerpt"]], on="item_id")
    data["second_coder"] = data.second_coder.astype(int)
    data["name"] = [n if isinstance(n, str) and n.strip() else skill_folder(p_) for n, p_ in zip(data.name, data.path)]
    data["votes"] = ""
    fpath = config.LLM_DIR / "final_labels.parquet"
    if fpath.exists():                       # split labels from `agree` -> a "splits" set you settle by hand
        fin = pd.read_parquet(fpath)
        sp = fin[fin.unresolved == 1]
        if len(sp):
            lab = load_labels()
            lab = lab[lab.model.isin(str(fin.panel.iloc[0]).split("|"))]          # panel votes only, not the judge
            rows = []
            for _, r in sp.iterrows():
                g = lab[lab.item_id == r.item_id]
                lines = [f"{m.model}: {m.relevance}" + ("; " + ", ".join(k for k in LABELS if getattr(m, k) == 1) if m.relevance == "actionable" else "")
                         for m in g.itertuples()]
                rows.append({"item_id": r.item_id, "set": "splits", "second_coder": 0, "votes": "\n".join(lines)})
            spd = pd.DataFrame(rows).merge(items[["item_id", "name", "description", "repo_full_name", "path", "excerpt"]], on="item_id")
            data = pd.concat([data, spd], ignore_index=True)
            print(f"{len(spd)} split items added as set 'splits'")
    html = (TOOL_HTML.replace("__DATA__", json.dumps(data.fillna("").to_dict("records"), ensure_ascii=False))
            .replace("__REL__", json.dumps(RELEVANCE)).replace("__CATS__", json.dumps(CATEGORIES))
            .replace("__FLAGS__", json.dumps(FLAGS)))
    wt(config.LABEL_DIR / "label_tool.html", html)
    print(f"\nOpen {config.LABEL_DIR / 'label_tool.html'} in Chrome/Edge/Firefox. Order: pilot -> (fix codebook) -> dev -> test -> negatives.")


def _gold_labels() -> pd.DataFrame:
    files = sorted(config.LABEL_DIR.glob("gold_labels_*.csv"))
    if not files:
        return pd.DataFrame()
    g = pd.concat([pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("") for f in files], ignore_index=True)
    g = g.sort_values("ts").drop_duplicates(["coder", "item_id"], keep="last")
    for k in LABELS + ["unclear"]:
        g[k] = pd.to_numeric(g[k], errors="coerce").fillna(0).astype(int)
    return g


def step_gold_import():
    g = _gold_labels()
    if g.empty:
        print("No exports found. In the labelling page click 'Export labels (CSV)' and save the file into the labels folder."); return
    g.to_csv(config.LABEL_DIR / "gold_merged.csv", index=False)
    show(g.groupby(["set", "coder"]).size().unstack(fill_value=0), "labels per set and coder")
    c1 = g[g.coder == "c1"]
    pil = c1[c1.set == "pilot"]
    if len(pil):
        un = pil[(pil.unclear == 1) | (pil.notes.str.strip() != "")]
        print(f"\npilot: {len(pil)} labelled, {len(un)} with an unclear definition or a note:")
        for r in un.itertuples():
            print(f"  {r.item_id}: {r.notes[:150]}")
    # agreement between coders. The paper's human-human number uses the TEST set only; the pilot is reported
    # separately because its Coder 1 labels were drafted by Claude and checked by Max (not an independent human).
    c2 = g[g.coder == "c2"]
    from sklearn.metrics import cohen_kappa_score
    for which, title, key in [("test", "human-human agreement (test set, for the paper)", "gold.human_kappa"),
                              ("pilot", "pilot agreement (Coder 1 = Claude draft checked by Max; codebook calibration only)", "gold.pilot_kappa")]:
        m = c1[c1.set == which].merge(c2[c2.set == which], on="item_id", suffixes=("_1", "_2"))
        if len(m) < 5:
            continue
        hk = pd.Series({k: round(cohen_kappa_score(m[f"{k}_1"].astype(str), m[f"{k}_2"].astype(str)), 2) for k in ALL_LABELS})
        hk["relevance (% agree)"] = round(100 * (m.relevance_1 == m.relevance_2).mean())
        show(hk.to_frame(f"kappa (n={len(m)})"), title)
        print(pd.crosstab(m.relevance_1.rename("coder 1"), m.relevance_2.rename("coder 2")).to_string())
        n_ticks = int(m[[f"{k}_2" for k in ALL_LABELS if k != "relevance"]].astype(int).values.sum())
        if (m.relevance_2 == "actionable").any() and n_ticks == 0:
            print("  WARNING: Coder 2 ticked no categories at all, so category agreement can't be measured. "
                  "Coder 2 must tick categories for every actionable item.")
        for k, v in hk.items():
            record(f"{key}.{k}", v)
        record(f"{key}.n", len(m))
    # what the keyword screen missed
    neg = c1[c1.set == "negatives"]
    if len(neg):
        k = int((neg.relevance == "actionable").sum()); p_, lo, hi = wilson(k, len(neg))
        record("gold.negatives.n", len(neg)); record("gold.negatives.actionable", k); record("gold.negatives.upper95_pct", round(100 * hi, 1))
        print(f"\nunflagged skills with real CI guidance: {k} of {len(neg)} (95% upper bound {100*hi:.1f}%)  -> threat to validity")
    for s_ in ["dev", "test"]:
        t = c1[c1.set == s_]
        if len(t):
            record(f"gold.{s_}.n", len(t)); record(f"gold.{s_}.actionable_pct", round(100 * (t.relevance == "actionable").mean(), 1))
    # hand-settled split labels -> final labels
    sp = c1[c1.set == "splits"]
    fpath = config.LLM_DIR / "final_labels.parquet"
    if len(sp) and fpath.exists():
        fin = pd.read_parquet(fpath).set_index("item_id")
        n = 0
        for r in sp.itertuples():
            if r.item_id in fin.index:
                for k in ALL_LABELS:
                    if pd.isna(fin.at[r.item_id, k]):
                        fin.at[r.item_id, k] = getattr(r, k)
                fin.at[r.item_id, "source"] = "manual adjudication"; fin.at[r.item_id, "unresolved"] = 0; n += 1
        fin.reset_index().to_parquet(fpath)
        record("llm.manual_adjudicated_items", n); print(f"\n{n} split items settled by hand -> final labels")


def _metrics(h: pd.Series, p: pd.Series, binary: bool) -> dict:
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, accuracy_score
    h, p = h.astype(str), p.astype(str)
    if binary:
        pr, rc, f1, _ = precision_recall_fscore_support(h, p, average="binary", pos_label="1", zero_division=0)
    else:
        pr, rc, f1, _ = precision_recall_fscore_support(h, p, average="macro", zero_division=0)
    return {"acc": round(accuracy_score(h, p), 2), "prec": round(pr, 2), "rec": round(rc, 2), "f1": round(f1, 2),
            "kappa": round(cohen_kappa_score(h, p), 2) if h.nunique() + p.nunique() > 2 else np.nan, "pos": int((h == "1").sum())}


def step_score(dry: bool, which: str):
    """Each model, the plain majority vote and (if present) the final labels against YOUR labels on one set."""
    g = _gold_labels()
    gold = g[(g.coder == "c1") & (g.set == which)] if len(g) else g
    if gold.empty:
        print(f"No labels of yours for set '{which}' yet (export from the labelling page, then gold-import)."); return
    lab = load_labels(); models = _panel_names(dry, lab)
    if not models:
        print("No LLM labels for the current prompt version."); return
    lab = lab[lab.model.isin(models) & lab.item_id.isin(gold.item_id)]
    gold = gold[gold.item_id.isin(lab.item_id)].set_index("item_id")
    preds = {m: lab[lab.model == m].set_index("item_id") for m in models}
    maj = lab.groupby("item_id")[ALL_LABELS].agg(lambda x: x.value_counts().index[0])   # plain majority, ties -> first
    preds["majority vote"] = maj
    fpath = config.LLM_DIR / "final_labels.parquet"
    if fpath.exists():
        fin = pd.read_parquet(fpath).set_index("item_id")
        preds["final (consensus+adjudication)"] = fin
    rows = []
    for name, P in preds.items():
        ids = gold.index.intersection(P.index)
        for k in ALL_LABELS:
            pk = P.loc[ids, k]
            ok = pk.notna().values
            hk, pk = gold.loc[ids, k][ok], pk[ok]
            if k != "relevance":
                pk, hk = pk.astype(float).astype(int), hk.astype(int)
            met = _metrics(hk, pk, k != "relevance")
            rows.append({"predictor": name, "label": k, "n": int(ok.sum()), **met})
    t = pd.DataFrame(rows)
    save(t, f"score_{which}")
    show(t.pivot(index="label", columns="predictor", values="f1"), f"F1 vs your labels, set '{which}' (relevance = macro-F1), n = {len(gold)}")
    show(t.pivot(index="label", columns="predictor", values="kappa"), "Cohen's kappa vs your labels")
    pos = t[t.predictor == models[0]].set_index("label").pos
    print("\npositives in your labels per category:", pos.drop("relevance").to_dict())
    if which == "test":
        best = t[t.predictor == ("final (consensus+adjudication)" if fpath.exists() else "majority vote")].set_index("label")
        for k, r in best.iterrows():
            record(f"score.test.{k}.f1", r.f1); record(f"score.test.{k}.kappa", r.kappa)
        record("score.test.n", len(gold))
        print("\n(test-set numbers recorded for the paper. Do NOT change the prompt after looking at them.)")


def step_agree(dry: bool):
    items = pd.read_parquet(config.LLM_DIR / "items.parquet")
    lab = load_labels()
    panel = _panel_names(dry, lab)
    full = lab[lab.model.isin(panel)].groupby("item_id").model.nunique()
    if len(panel) < 2 or (full == len(panel)).sum() < len(items) * 0.95:
        print(f"Label every item with every model first (panel {panel}; {int((full == len(panel)).sum())} of {len(items)} complete)."); return
    print("panel:", panel)
    fk = fleiss_kappa_table(lab, panel); save(fk.reset_index(names="label"), "llm_fleiss_kappa"); show(fk, "Fleiss kappa per label")
    for k, r in fk.iterrows():
        record(f"llm.fleiss.{k}", r.fleiss_kappa)
    pk = pairwise_kappa(lab, panel, "relevance"); save(pk.reset_index(names="model"), "llm_pairwise_kappa_relevance"); show(pk, "pairwise kappa (relevance)")
    cons = consensus(lab, panel, config.LLM_ACCEPT_SHARE)
    bands = cons.band.value_counts(normalize=True).mul(100).round(1)
    for b, v in bands.items():
        record(f"llm.band.{b}", v)
    show(bands, "agreement bands (% of items)")
    judge = _judge(dry)
    final = adjudicate(cons, items, judge, workers=_workers()) if judge else cons.assign(source="consensus")
    final = final_labels(final, items); final["panel"] = "|".join(panel)
    final.to_parquet(config.LLM_DIR / "final_labels.parquet")
    src = final.source.value_counts(); show(src, "label source")
    record("llm.adjudicated_items", int(src.get("adjudicated", 0))); record("llm.unresolved_items", int(final.unresolved.sum()))
    if final.unresolved.sum():
        print(f"\n{int(final.unresolved.sum())} items still split. Run `python skills_ci.py gold` to add them to the labelling page "
              f"(set 'splits'), settle them, export, then `python skills_ci.py gold-import`.")


# ----------------------------------------------------------------------------------------------------- RQ2
def step_rq2():
    style()
    import matplotlib.pyplot as plt
    feat, occ = load_features(), occurrences()
    fpath = config.LLM_DIR / "final_labels.parquet"
    if fpath.exists():
        fin = pd.read_parquet(fpath)
        if fin.panel.str.contains("stub").any():
            print("!!! DRY RUN labels (keyword stubs, not LLMs): nothing in the LLM part below is a result !!!")
        ci = fin[fin.stratum == "ci_mention"]; neg = fin[fin.stratum == "screen_negative"]
        rel = ci.relevance.value_counts(normalize=True).mul(100).round(1); show(rel, "relevance among keyword-flagged skills (%)")
        N, n_ci = len(feat), int(feat.ci_mention.sum())
        a_ci = (ci.relevance == "actionable").mean(); a_neg = (neg.relevance == "actionable").mean() if len(neg) else 0.0
        est = (a_ci * n_ci + a_neg * (N - n_ci)) / N
        missed = a_neg * (N - n_ci) / max(1e-9, a_ci * n_ci + a_neg * (N - n_ci))
        for k, v in rel.items():
            record(f"rq1.llm.{k}_pct_of_flagged", v)
        record("rq1.llm.actionable_pct_of_all_skills", round(100 * est, 2)); record("rq1.llm.screen_miss_share", round(100 * missed, 1))
        print(f"actionable CI guidance in all skills: {100*est:.2f}%   share the keyword screen misses: {100*missed:.1f}%")
        act = ci[ci.relevance == "actionable"].copy()
        rows = []
        for k in LABELS:
            n = int(act[k].sum()); p, lo, hi = wilson(n, len(act))
            rows.append(dict(label=k, category=CATEGORIES[k][0] if k in CATEGORIES else "Restricts the agent (flag)",
                             skills=n, pct=round(100*p, 1), ci_low=round(100*lo, 1), ci_high=round(100*hi, 1)))
            record(f"rq2.{k}.pct", round(100*p, 1))
        cat = pd.DataFrame(rows).sort_values("pct", ascending=False); save(cat, "rq2_categories"); show(cat, "RQ2 categories (actionable skills)")
        copies = occ.groupby("file_sha").repo_full_name.nunique().rename("n_repos")
        act = act.merge(copies, on="file_sha", how="left")
        act["project"] = act.path.map(is_project_skill).map({True: "project skill", False: "collection / other"})
        act["copied"] = np.where(act.n_repos >= 2, "copied", "unique")
        act["focus"] = np.where(act.ci_focus == 1, "CI-focused", "incidental")
        for d in ["project", "focus", "copied"]:
            t = act.groupby(d)[LABELS].mean().mul(100).round(1).T; save(t.reset_index(names="label"), f"rq2_by_{d}"); show(t, f"by {d}")
        co = act[CAT_IDS].T.dot(act[CAT_IDS]) / max(1, len(act)) * 100
        save(co.round(1).reset_index(names="category"), "rq2_cooccurrence")
        c2 = cat[cat.label.isin(CAT_IDS)].sort_values("pct")
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.barh(c2.category, c2.pct, color=ACCENT, height=0.6)
        ax.errorbar(c2.pct, c2.category, xerr=[c2.pct - c2.ci_low, c2.ci_high - c2.pct], fmt="none", ecolor="#555", lw=0.8)
        for i, v in enumerate(c2.pct):
            ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
        ax.set_xlabel("% of skills with actionable CI guidance"); savefig(fig, "fig_rq2_categories")
        ev = load_labels(); ev = ev[ev.evidence.str.len() > 10].drop_duplicates("item_id").set_index("item_id").evidence
        lines = []
        for k in CAT_IDS:
            ids = act.loc[act[k] == 1, "item_id"]
            lines.append(f"## {CATEGORIES[k][0]}")
            lines += [f"- {ev[i][:200]}  ({i})" for i in ids[ids.isin(ev.index)].head(5)]
        wt(config.OUT_DIR / "rq2_evidence_quotes.md", "\n".join(lines)); print("evidence quotes -> rq2_evidence_quotes.md")
    else:
        print("No LLM labels yet (run prepare, label, agree). Doing RQ2b only.")

    # RQ2b: GitHub Actions practices in workflow YAML embedded in skills (exact rules, no LLM)
    texts = _texts(feat.loc[feat.ci_mention == 1, "file_sha"])
    pr = pd.DataFrame({s: p for s, t in texts.items() if (p := gha_practices(t)) is not None}).T
    print(f"\n{len(pr)} of {len(texts)} CI skills embed a GitHub Actions workflow")
    record("rq2b.skills_with_workflow_yaml", len(pr)); record("rq2b.pct_of_ci_skills", round(100*len(pr)/max(1, len(texts)), 1))
    if len(pr):
        measures = ["pins_all_sha", "pins_any_sha", "uses_branch_ref", "sets_permissions", "uses_cache", "sets_timeout",
                    "sets_concurrency", "failure_handling", "uses_matrix", "uses_secrets", "pull_request_target"]
        base = pr[pr.n_actions > 0]
        def den(m):
            return base if m in ("pins_all_sha", "pins_any_sha", "uses_branch_ref") else pr
        tbl = pd.DataFrame({m: {"skills": int(den(m)[m].sum()), "of": len(den(m))} for m in measures}).T
        tbl["pct"] = [pct(k, n) for k, n in zip(tbl.skills, tbl["of"])]
        for m, r in tbl.iterrows():
            record(f"rq2b.{m}.pct", round(100 * r.skills / max(1, r["of"]), 1))
        save(tbl.reset_index(names="practice"), "rq2b_gha_practices"); show(tbl, "RQ2b practices in embedded workflows")


# ----------------------------------------------------------------------------------------------------- RQ3
def step_rq3():
    style()
    import matplotlib.pyplot as plt
    feat, occ, rep = load_features(), occurrences(), repos()
    copies = occ.groupby("file_sha").repo_full_name.nunique().rename("n_repos")
    o = occ.merge(feat[["file_sha", "tools", "name", "ci_mention", "ci_focus"]], on="file_sha").merge(copies, on="file_sha")
    o["project_skill"] = o.path.map(is_project_skill)
    proj = o[o.project_skill].copy()
    ptxt = _texts(proj.loc[proj.ci_mention == 1, "file_sha"].unique())
    plat = {s: "|".join(sorted(ci_platforms(t))) for s, t in ptxt.items()}
    proj["platforms"] = proj.file_sha.map(plat).fillna("")
    cand = proj[(proj.tools.str.len() > 0) | (proj.platforms.str.len() > 0)].copy()
    print(f"project-skill occurrences naming a check tool or CI platform: {len(cand):,} in {cand.repo_full_name.nunique():,} repos")
    record("rq3.candidate_occurrences", len(cand)); record("rq3.candidate_repos", int(cand.repo_full_name.nunique()))

    rl = cand.groupby("repo_full_name").discovered_at.min().reset_index().merge(rep[["repo_full_name", "stars"]], how="left")
    rl["stars_bucket"] = rl.stars.map(stars_bucket)
    cap = config.RQ3_MAX_REPOS[config.MODE]
    if len(rl) > cap:
        per = cap // rl.stars_bucket.nunique()
        rl = rl.groupby("stars_bucket", group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=config.RANDOM_SEED))
    print(f"fetching CI/build files of {len(rl)} repositories (cached in cache/repo_ci; re-runs are instant)")
    snap = fetch_many_snapshots(list(rl[["repo_full_name", "discovered_at"]].itertuples(index=False, name=None)),
                                workers=config.RQ3_WORKERS)
    save(snap.assign(tools_ci=snap.tools_ci.map("|".join), tools_repo=snap.tools_repo.map("|".join)), "rq3_repo_snapshots")
    for k, v in snap.status.value_counts().items():
        record(f"rq3.status.{k}", int(v))
    show(snap.status.value_counts(), "clone status"); show(snap.snapshot.value_counts(), "snapshot type")
    ok = snap[snap.status == "ok"]
    record("rq3.repos_ok", len(ok)); record("rq3.has_ci_pct", round(100*ok.has_ci.mean(), 1)); record("rq3.has_gha_pct", round(100*ok.has_gha.mean(), 1))

    pairs = cand[cand.repo_full_name.isin(ok.repo_full_name) & (cand.tools.str.len() > 0)].copy()
    pairs["tool"] = pairs.tools.str.split("|"); pairs = pairs.explode("tool")
    pairs = pairs.merge(ok[["repo_full_name", "has_ci", "tools_ci", "tools_repo", "snapshot", "n_build_files"]], on="repo_full_name")
    pairs["category"] = pairs.tool.map(lambda t: TOOLS[t][0]); pairs["ecosystem"] = pairs.tool.map(lambda t: TOOLS[t][1])
    pairs["in_ci"] = [int(t in s) for t, s in zip(pairs.tool, pairs.tools_ci)]
    pairs["in_repo"] = [int(t in s) for t, s in zip(pairs.tool, pairs.tools_repo)]
    pairs["copied"] = (pairs.n_repos >= 2).astype(int)
    pairs = pairs.merge(rep[["repo_full_name", "stars", "language"]], how="left")
    pairs["log_stars"] = np.log1p(pairs.stars.fillna(0))
    code_langs = {"Python", "TypeScript", "JavaScript", "Go", "Rust", "Java", "C#", "Ruby", "PHP", "Kotlin", "Swift", "Vue",
                  "Svelte", "C++", "C", "Dart", "Elixir", "Scala"}
    pairs["real_project"] = ((pairs.n_build_files > 0) & pairs.language.isin(code_langs)).astype(int)
    record("rq3.pairs", len(pairs))
    wc = pairs[pairs.has_ci == 1]

    def rates(df):
        return pd.Series({"pairs": len(df), "repos": df.repo_full_name.nunique(), "in CI %": round(100 * df.in_ci.mean(), 1),
                          "in repo config %": round(100 * df.in_repo.mean(), 1), "in neither %": round(100 * (1 - df.in_repo.mean()), 1)})
    ov = pd.DataFrame({"repos with CI": rates(wc), "repos without CI": rates(pairs[pairs.has_ci == 0])}).T
    record("rq3.withci.in_CI", ov.loc["repos with CI", "in CI %"]); record("rq3.withci.in_neither", ov.loc["repos with CI", "in neither %"])
    record("rq3.withci.in_repo_config", ov.loc["repos with CI", "in repo config %"])
    save(ov.reset_index(names="set"), "rq3_overall"); show(ov, "skill -> CI (main result)")
    bc = wc.groupby("category").apply(rates).sort_values("pairs", ascending=False); save(bc.reset_index(), "rq3_by_category"); show(bc, "by tool category")
    for k, r in bc.iterrows():
        record(f"rq3.cat.{k}.in_ci", r["in CI %"])
    by = wc.groupby(wc.copied.map({0: "unique to this repo", 1: "copied (>= 2 repos)"})).apply(rates)
    for k, r in by.iterrows():
        record(f"rq3.copy.{k.split(' ')[0]}.in_ci", r["in CI %"])
    save(by.reset_index(names="skill"), "rq3_by_copy"); show(by, "copied vs unique")

    rp = pd.DataFrame({"all repos with CI": rates(wc), "real code projects": rates(wc[wc.real_project == 1]),
                       "real projects, 10+ stars": rates(wc[(wc.real_project == 1) & (wc.stars >= 10)])}).T
    for c in ["copied", "unique"]:
        sub = wc[(wc.real_project == 1) & (wc.copied == int(c == "copied"))]
        record(f"rq3.real.{c}.in_ci", round(100 * sub.in_ci.mean(), 1))
    record("rq3.real.in_ci", float(rp.loc["real code projects", "in CI %"])); record("rq3.real.nowhere", float(rp.loc["real code projects", "in neither %"]))
    save(rp.reset_index(names="set"), "rq3_real_projects"); show(rp, "only real code projects")

    unit = wc.groupby(["repo_full_name", "file_sha"]).agg(in_ci=("in_ci", "mean"), copied=("copied", "first"))
    a = unit.groupby(unit.copied.map({0: "unique", 1: "copied"})).in_ci.mean().mul(100).round(1)
    top10 = wc[wc.copied == 1].groupby("file_sha").size().nlargest(10).index
    b = wc[(wc.copied == 1) & ~wc.file_sha.isin(top10)]
    record("rq3.sens.unit_copied_in_ci", float(a.get("copied", np.nan))); record("rq3.sens.unit_unique_in_ci", float(a.get("unique", np.nan)))
    record("rq3.sens.copied_in_ci_without_top10", round(100 * b.in_ci.mean(), 1))
    show(a, "one vote per (repo, skill): % in CI"); print(f"copied without the 10 biggest skills: {100*b.in_ci.mean():.1f}% in CI")

    skill_tools = pairs.groupby("repo_full_name").tool.agg(set)
    rev = []
    for _, r in ok[(ok.has_ci == 1) & ok.repo_full_name.isin(skill_tools.index)].iterrows():
        ci_t = set(r.tools_ci)
        if ci_t:
            named = ci_t & skill_tools[r.repo_full_name]
            rev.append({"repo_full_name": r.repo_full_name, "ci_tools": len(ci_t), "named": len(named), "share": len(named) / len(ci_t)})
    rev = pd.DataFrame(rev)
    if len(rev):
        record("rq3.reverse.repos", len(rev)); record("rq3.reverse.mean_share", round(100 * rev.share.mean(), 1))
        record("rq3.reverse.none_named_pct", round(100 * (rev.named == 0).mean(), 1)); save(rev, "rq3_reverse")
        print(f"\nCI -> skill: {len(rev)} repos; skills name {100*rev.share.mean():.1f}% of CI's check tools; none in {100*(rev.named==0).mean():.1f}%")

    pf = cand[(cand.platforms.str.len() > 0) & cand.repo_full_name.isin(ok[ok.has_ci == 1].repo_full_name)].copy()
    if len(pf):
        pf["repo_platforms"] = pf.repo_full_name.map(lambda r: "|".join(sorted(repo_platforms(snapshot_files(r)))))
        pf["match"] = [int(bool(set(x.split("|")) & set(y.split("|")))) for x, y in zip(pf.platforms, pf.repo_platforms)]
        record("rq3.platform.match_pct", round(100 * pf.match.mean(), 1)); record("rq3.platform.n", len(pf))
        print(f"platform: {100*pf.match.mean():.1f}% of {len(pf)} skills name the CI platform the repo uses")

    lang_eco = {"Python": "python", "Jupyter Notebook": "python", "TypeScript": "js", "JavaScript": "js", "Vue": "js", "Svelte": "js",
                "Go": "go", "Rust": "rust", "Ruby": "ruby", "PHP": "php", "C#": "dotnet", "Java": "jvm", "Kotlin": "jvm", "Swift": "swift"}
    e = wc[wc.ecosystem.isin(set(lang_eco.values())) & wc.language.isin(lang_eco)].copy()
    if len(e):
        e["eco_match"] = (e.ecosystem == e.language.map(lang_eco)).astype(int)
        em = e.groupby(e.eco_match.map({1: "tool fits repo language", 0: "tool from another ecosystem"})).apply(rates)
        record("rq3.eco_mismatch_pct", round(100 * (1 - e.eco_match.mean()), 1)); save(em.reset_index(names="ecosystem"), "rq3_ecosystem"); show(em, "ecosystem fit")

    mdl = wc.copy()
    mdl["is_lint"] = (mdl.category == "lint").astype(int); mdl["is_type"] = (mdl.category == "type").astype(int)
    mdl["is_other"] = mdl.category.isin(["hook", "coverage"]).astype(int)
    ot = odds_table(gee_logit("in_ci ~ copied + is_lint + is_type + is_other + log_stars + real_project", mdl, groups="repo_full_name"))
    record("rq3.or_copied", float(ot.loc["copied", "OR"])); record("rq3.p_copied", float(ot.loc["copied", "p"]))
    save(ot.reset_index(names="term"), "rq3_model"); show(ot, "model: tool named by skill is run by CI (repository-clustered)")
    bt = wc.groupby("tool").apply(rates).query("pairs >= 8").sort_values("pairs", ascending=False); save(bt.reset_index(), "rq3_by_tool")
    ex = wc[wc.in_repo == 0].sort_values("stars", ascending=False)[["repo_full_name", "path", "tool", "language", "stars", "n_repos", "tools_ci"]]
    save(ex.head(60), "rq3_mismatch_examples")
    hc = ex.drop_duplicates("repo_full_name").sample(min(50, ex.repo_full_name.nunique()), random_state=config.RANDOM_SEED)
    hc = hc.assign(github=lambda d: "https://github.com/" + d.repo_full_name, really_absent="", note="")
    hc.to_csv(config.LABEL_DIR / "rq3_mismatch_check.csv", index=False, encoding="utf-8-sig")
    print(f"\nhand-check sheet for 50 mismatches -> {config.LABEL_DIR / 'rq3_mismatch_check.csv'}")

    cats, names = ["test", "lint", "type"], {"test": "test runners", "lint": "linters / formatters", "type": "type checkers"}
    g = wc[wc.category.isin(cats)].groupby("category").agg(in_ci=("in_ci", "mean"), in_repo=("in_repo", "mean"), n=("in_ci", "size")).reindex(cats).dropna()
    fig, ax = plt.subplots(figsize=(5.2, 1.8)); y = np.arange(len(g))
    ax.barh(y, 100 * g.in_ci, color=ACCENT, height=0.55, label="run by CI")
    ax.barh(y, 100 * (g.in_repo - g.in_ci), left=100 * g.in_ci, color="#9fbbe0", height=0.55, label="only in build config")
    ax.barh(y, 100 * (1 - g.in_repo), left=100 * g.in_repo, color=LIGHT, height=0.55, label="nowhere in the repository")
    ax.set_yticks(y, [f"{names[c]} (n={int(n)})" for c, n in zip(g.index, g.n)])
    for i, (a_, b_) in enumerate(zip(g.in_ci, g.in_repo)):
        ax.text(100 * a_ / 2, i, f"{100*a_:.0f}%", color="white", ha="center", va="center", fontsize=8)
        ax.text(100 * b_ + (100 - 100 * b_) / 2, i, f"{100*(1-b_):.0f}%", color="#333", ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 100); ax.set_xlabel("% of check tools named in project skills (repos with CI)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8); savefig(fig, "fig_rq3_alignment")


# ----------------------------------------------------------------------------------------------------- summary
def step_summary():
    p = config.OUT_DIR / "results.json"
    d = json.loads(rt(p)) if p.exists() else {}
    lines = [f"# Results ({config.MODE}), generated {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for prefix, title in [("data.", "Data"), ("rq1.", "RQ1"), ("gold.", "Manual labels"), ("llm.", "LLM labelling"),
                          ("score.", "LLM vs manual (test set)"),
                          ("rq2.", "RQ2"), ("rq2b.", "RQ2b"), ("rq3.", "RQ3")]:
        keys = [k for k in sorted(d) if k.startswith(prefix) and not (prefix == "rq2." and k.startswith("rq2b."))]
        if keys:
            lines += [f"## {title}", "", "| key | value |", "|---|---|"] + [f"| {k} | {d[k]} |" for k in keys] + [""]
    figs = sorted(x.name for x in config.OUT_DIR.glob("fig_*.png"))
    lines += ["## Figures", ""] + [f"- {f}" for f in figs]
    wt(config.OUT_DIR / "SUMMARY.md", "\n".join(lines))
    print("\n".join(lines[:60])); print(f"\n-> {config.OUT_DIR / 'SUMMARY.md'}")


# =====================================================================================================
# 5. COMMAND LINE
# =====================================================================================================
def main():
    ap = argparse.ArgumentParser(description="CI guidance in agent skills (MSR 2027). See the top of this file.")
    ap.add_argument("step", choices=["setup", "features", "rq1", "prepare", "gold", "gold-import", "llm-test", "label",
                                     "score", "agree", "rq2", "rq3", "summary", "all"])
    ap.add_argument("--mode", default="sample", choices=["sample", "full"])
    ap.add_argument("--dry-run", action="store_true", help="fake keyword 'models' to test the LLM steps")
    ap.add_argument("--models", default="", help="comma-separated: label only these models now")
    ap.add_argument("--set", default=None, help="label/score: pilot, dev, test or negatives")
    ap.add_argument("--force", action="store_true", help="gold: redraw the sets (only before you start labelling!)")
    a = ap.parse_args()
    configure(a.mode)
    only = [m.strip() for m in a.models.split(",") if m.strip()] or None
    t0 = time.time()
    if a.step == "setup": step_setup()
    elif a.step == "features": step_features()
    elif a.step == "rq1": step_rq1()
    elif a.step == "prepare": step_prepare()
    elif a.step == "gold": step_gold(a.force)
    elif a.step == "gold-import": step_gold_import()
    elif a.step == "llm-test": step_llm_test(a.dry_run)
    elif a.step == "label": step_label(a.dry_run, only, a.set)
    elif a.step == "score": step_score(a.dry_run, a.set or "test")
    elif a.step == "agree": step_agree(a.dry_run)
    elif a.step == "rq2": step_rq2()
    elif a.step == "rq3": step_rq3()
    elif a.step == "summary": step_summary()
    elif a.step == "all":
        for s in (step_features, step_rq1, step_prepare, step_gold, step_rq3, step_rq2, step_summary):
            print(f"\n=================== {s.__name__} ==================="); s()
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
