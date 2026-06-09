"""
Prepare GitHub repo + README pairs for Pass 2 fine-tuning (onboarding guide generation).
Strategy: use GitHub API to fetch README + repo metadata directly (no cloning needed).
Falls back to git clone only if API fetch fails.
Produces JSONL with (repo_summary, onboarding_guide) pairs.
"""

import json
import os
import time
from pathlib import Path

import requests
from loguru import logger
from tqdm import tqdm

ONBOARDING_PROMPT_TEMPLATE = """\
### Instruction:
You are a senior software engineer. Based on the repository structure and key code snippets below,
generate a structured onboarding guide covering:
1. Project overview and purpose
2. Architecture overview (key components and how they interact)
3. Key files and their responsibilities
4. Data flow through the system
5. Setup and getting started steps
6. Common gotchas and important notes

### Repository Summary:
{repo_summary}

### Onboarding Guide:
{guide}"""

GITHUB_API = "https://api.github.com"


def _headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN", "")
    h = {"Accept": "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def get_repos(per_language: int = 50) -> list[dict]:
    """Fetch repo metadata via GitHub Search API — no cloning required."""
    repos = []
    for lang in ["python", "javascript", "java", "go"]:
        page = 1
        collected = 0
        while collected < per_language:
            resp = requests.get(
                f"{GITHUB_API}/search/repositories",
                params={
                    "q": f"language:{lang} stars:>500 has:readme",
                    "sort": "stars",
                    "order": "desc",
                    "per_page": min(30, per_language - collected),
                    "page": page,
                },
                headers=_headers(),
                timeout=15,
            )
            if not resp.ok:
                logger.warning(f"Search API error {resp.status_code} for {lang}: {resp.text[:200]}")
                break
            items = resp.json().get("items", [])
            if not items:
                break
            for item in items:
                repos.append({
                    "full_name": item["full_name"],
                    "description": item.get("description") or "",
                    "language": item.get("language") or lang,
                    "stars": item.get("stargazers_count", 0),
                    "topics": item.get("topics", []),
                    "default_branch": item.get("default_branch", "main"),
                })
            collected += len(items)
            page += 1
            time.sleep(0.5)  # stay within rate limits

        logger.info(f"  Found {collected} repos for language={lang}")

    logger.info(f"Total repos fetched: {len(repos)}")
    return repos


def fetch_readme(full_name: str) -> str | None:
    """Fetch decoded README via GitHub API — no clone needed."""
    resp = requests.get(
        f"{GITHUB_API}/repos/{full_name}/readme",
        headers={**_headers(), "Accept": "application/vnd.github.raw"},
        timeout=15,
    )
    if resp.ok and len(resp.text) >= 200:
        return resp.text[:4000]
    return None


def fetch_tree(full_name: str, branch: str) -> str:
    """Fetch top-level file tree via API."""
    resp = requests.get(
        f"{GITHUB_API}/repos/{full_name}/git/trees/{branch}",
        params={"recursive": "0"},
        headers=_headers(),
        timeout=15,
    )
    if not resp.ok:
        return ""
    items = resp.json().get("tree", [])
    lines = [i["path"] + ("/" if i["type"] == "tree" else "") for i in items[:60]]
    return "\n".join(lines)


def build_summary(repo: dict) -> str:
    full_name = repo["full_name"]
    tree = fetch_tree(full_name, repo["default_branch"])
    parts = [
        f"Repository: {full_name}",
        f"Language: {repo['language']}  |  Stars: {repo['stars']}",
        f"Description: {repo['description']}",
    ]
    if repo["topics"]:
        parts.append(f"Topics: {', '.join(repo['topics'])}")
    if tree:
        parts.append(f"\n=== Top-level files ===\n{tree}")
    return "\n".join(parts)


def process_repo(repo: dict) -> dict | None:
    full_name = repo["full_name"]
    try:
        readme = fetch_readme(full_name)
        if not readme:
            logger.debug(f"  Skipping {full_name}: README missing or too short")
            return None
        summary = build_summary(repo)
        return {
            "text": ONBOARDING_PROMPT_TEMPLATE.format(repo_summary=summary, guide=readme),
            "repo": full_name,
            "summary": summary,
            "guide": readme,
        }
    except Exception as e:
        logger.warning(f"  Failed {full_name}: {e}")
        return None


def main():
    # Load .env if present
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

    if not os.environ.get("GITHUB_TOKEN"):
        logger.warning(
            "GITHUB_TOKEN not set — unauthenticated requests are limited to "
            "60/hour and will likely fail. Set it in .env"
        )

    out_dir = Path("data/github_repos")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_language = int(os.environ.get("REPOS_PER_LANGUAGE", "50"))
    repos = get_repos(per_language=per_language)

    success = 0
    with (out_dir / "train.jsonl").open("w") as train_f, \
         (out_dir / "validation.jsonl").open("w") as val_f:

        for i, repo in enumerate(tqdm(repos, desc="Processing repos")):
            example = process_repo(repo)
            if example is None:
                continue
            # 90/10 train/val split
            out_f = val_f if i % 10 == 0 else train_f
            out_f.write(json.dumps(example) + "\n")
            success += 1
            time.sleep(0.3)  # be polite to GitHub API

    logger.info(f"Done: {success}/{len(repos)} repos written to {out_dir}")

    # Quick sanity check
    for split in ["train", "validation"]:
        p = out_dir / f"{split}.jsonl"
        lines = p.read_text().strip().splitlines()
        logger.info(f"  {split}.jsonl: {len(lines)} examples ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
