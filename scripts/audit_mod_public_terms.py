"""Inspect public repository metadata/terms, never dataset payloads."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


def fetch(url):
    request = Request(url, headers={"User-Agent": "PFE-dataset-terms-audit", "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=25) as response:
        data = response.read()
        return {"url": url, "http_status": response.status, "sha256": hashlib.sha256(data).hexdigest(),
                "body": json.loads(data)}


def main():
    base = "https://api.github.com/repos/ZZY-Zhou/RENet"
    urls = [base, base + "/git/trees/main?recursive=1", base + "/commits?path=README.md&per_page=1",
            base + "/issues?state=all&per_page=100", base + "/issues/comments?per_page=100"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(fetch, urls))
    repo, tree, commits, issues, comments = [item["body"] for item in responses]
    if tree.get("truncated") or len(issues) == 100 or len(comments) == 100:
        raise RuntimeError("Audit would be incomplete: inspect truncation/pagination before drawing conclusions.")
    license_paths = [item["path"] for item in tree["tree"]
                     if re.search(r"(^|/)(licen[cs]e|copying|notice|terms)(\.|$|/)", item["path"], re.I)]
    pattern = re.compile(r"licen[cs]e|copyright|non[ -]?commercial|terms of use|academic use|permission|authori[sz]ation|research use", re.I)
    matches = [{"url": item["html_url"], "author": item["user"]["login"],
                "author_association": item.get("author_association")}
               for item in issues + comments if pattern.search((item.get("title") or "") + " " + (item.get("body") or ""))]
    owners = [item for item in comments if item.get("author_association") == "OWNER"]
    report = {
        "source_status": "PUBLIC_PRIMARY_SOURCE_METADATA_NOT_DATASET_CONTENT",
        "created_utc": datetime.now(timezone.utc).isoformat(), "client_date": "2026-11-06",
        "repository": repo["html_url"], "github_detected_license": repo.get("license"),
        "default_branch": repo["default_branch"], "repository_pushed_at": repo["pushed_at"],
        "tree_sha": tree["sha"], "tree_entries": len(tree["tree"]), "tree_truncated": tree["truncated"],
        "license_or_terms_paths": license_paths,
        "latest_readme_commit": commits[0]["sha"],
        "readme_commit_date": commits[0]["commit"]["committer"]["date"],
        "issues_checked": len(issues), "comments_checked": len(comments), "owner_comments_checked": len(owners),
        "terms_keyword_matches": matches,
        "source_requests": [{key: item[key] for key in ("url", "http_status", "sha256")} for item in responses],
        "research_context_evidence": [
            {"url": "https://github.com/ZZY-Zhou/RENet#citation", "finding": "Authors request citation when code or MOD is used in research."},
            {"url": "https://github.com/ZZY-Zhou/RENet/issues/2#issuecomment-1666139832",
             "finding": "Owner directs users to downloads and supplied checkpoints to reproduce published results; no general dataset terms specified."},
        ],
        "other_primary_sources_checked": [
            {"url": "https://arxiv.org/html/2209.08323v2", "finding": "Paper announces public availability; displayed arXiv licence concerns the manuscript."},
            {"url": "https://dsec.ifi.uzh.ch/", "finding": "Original DSEC is CC BY-SA 4.0; scope of separate MOD annotations remains unestablished."},
            {"url": "https://sites.google.com/view/zwwu/accueil", "finding": "Accessible author page did not specify MOD dataset usage conditions."},
            {"url": "https://github.com/ZZY-Zhou/DSEC-MOS", "finding": "Different dataset; refers MOD users to RENet without separate MOD terms."},
        ],
        "conclusion": "EXPLICIT_PERMISSION_FOR_PLANNED_USE_NOT_ESTABLISHED",
        "academic_use_prohibited": "NOT_DETERMINED",
        "public_availability_confirmed": True,
        "download_condition_satisfied": False,
        "dataset_payloads_downloaded": False, "authors_contacted": False,
        "limitations": ["No conclusion that academic use is forbidden.",
                        "Public access, research citation requests and reproduction assistance are recorded separately from a dataset licence.",
                        "No archive-internal licence could be established from repository metadata.",
                        "Hugging Face metadata was inaccessible during the independent search; no official author mirror verified."],
    }
    path = Path(__file__).resolve().parents[1] / "results/reports/dsec_mod_terms_audit.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("github_detected_license", "tree_entries", "license_or_terms_paths",
                                                 "issues_checked", "comments_checked", "terms_keyword_matches", "conclusion")}, indent=2))


if __name__ == "__main__":
    main()
