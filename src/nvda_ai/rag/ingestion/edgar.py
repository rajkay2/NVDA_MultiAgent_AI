"""Read local EDGAR responses. Only refresh_sec makes HTTP requests."""

import json
import re
import time
from datetime import date
from pathlib import Path

import httpx
from dateutil.relativedelta import relativedelta


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected_filings(recent, company, cutoff, config):
    """Use filing date for availability and fiscal period end for coverage."""
    for i, form in enumerate(recent["form"]):
        base = form.removesuffix("/A")
        if base not in (company["annual"], company["interim"]):
            continue
        published = date.fromisoformat(recent["filingDate"][i])
        period = recent["reportDate"][i]
        if not period or published > cutoff:
            continue
        period = date.fromisoformat(period)
        years = config["annual_years" if base == company["annual"] else "detail_years"]
        if not cutoff - relativedelta(years=years) < period <= published:
            continue
        accession = recent["accessionNumber"][i]
        name = recent["primaryDocument"][i]
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession) or not re.fullmatch(
            r"[\w.-]+\.html?", name, re.IGNORECASE
        ):
            raise ValueError("Unexpected EDGAR filing identifier or document name")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(company['cik'])}/{accession.replace('-', '')}/{name}"
        yield {
            "form": form,
            "period": period,
            "published": published,
            "accession": accession,
            "url": url,
            "filename": accession + ".html",
        }


def discover(folder, company, cutoff, config):
    source = folder / "submissions.json"
    if not source.exists():
        return []
    index = read_json(source)
    if int(index["cik"]) != int(company["cik"]):
        raise ValueError("Submissions CIK mismatch")
    batches = [index["filings"]["recent"]]
    for item in index["filings"].get("files", []):
        if item["filingTo"] >= str(cutoff - relativedelta(years=config["annual_years"])):
            batches.append(read_json(folder / Path(item["name"]).name))
    return [row for batch in batches for row in selected_filings(batch, company, cutoff, config)]


def refresh_sec(raw, config, cutoff, email):
    """Explicit opt-in only. Refresh indexes and reuse immutable filing copies."""
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("Set SEC_CONTACT_EMAIL locally before enabling SEC access")
    headers = {"User-Agent": f"NVDA MultiAgent AI research {email}"}
    with httpx.Client(headers=headers, timeout=45) as client:

        def fetch(url, path):
            if path.suffix == ".html" and path.exists():
                return
            time.sleep(0.35)
            response = client.get(url)
            response.raise_for_status()
            if path.suffix == ".json":
                response.json()
            elif not response.content.strip():
                raise ValueError(f"Empty filing at {url}")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(response.content)
            tmp.replace(path)

        for ticker, company in config["companies"].items():
            folder = raw / "companies" / ticker / "sec_filings"
            folder.mkdir(parents=True, exist_ok=True)
            cik = company["cik"]
            base = "https://data.sec.gov/"
            fetch(f"{base}submissions/CIK{cik}.json", folder / "submissions.json")
            index = read_json(folder / "submissions.json")
            for item in index["filings"].get("files", []):
                if item["filingTo"] >= str(cutoff - relativedelta(years=config["annual_years"])):
                    name = Path(item["name"]).name
                    fetch(f"{base}submissions/{name}", folder / name)
            fetch(f"{base}api/xbrl/companyfacts/CIK{cik}.json", folder / "companyfacts.json")
            for filing in discover(folder, company, cutoff, config):
                fetch(filing["url"], folder / filing["filename"])


def financial_rows(payload, ticker, company, config, cutoff):
    """Preserve as-filed versions. Exclude YTD flows from quarter comparisons."""
    if int(payload["cik"]) != int(company["cik"]):
        raise ValueError("Company Facts CIK mismatch")
    gaap = payload["facts"].get("us-gaap", {})
    for metric, tags in config["metrics"].items():
        for priority, tag in enumerate(tags):
            for f in gaap.get(tag, {}).get("units", {}).get("USD", []):
                form = f["form"].removesuffix("/A")
                if form not in (company["annual"], company["interim"]):
                    continue
                end, filed = map(date.fromisoformat, (f["end"], f["filed"]))
                if not end <= filed <= cutoff:
                    continue
                start = date.fromisoformat(f["start"]) if f.get("start") else None
                days = (end - start).days + 1 if start else 0
                if metric == "inventory" and not start:
                    kind = "instant"
                elif 330 <= days <= 380:
                    kind = "annual"
                elif 75 <= days <= 105:
                    kind = "quarter"
                else:
                    continue
                years = config["detail_years" if kind == "quarter" else "annual_years"]
                if end <= cutoff - relativedelta(years=years):
                    continue
                yield (
                    ticker,
                    metric,
                    kind,
                    start,
                    end,
                    filed,
                    f["val"],
                    "USD",
                    f["accn"],
                    f["form"],
                    tag,
                    priority,
                    f"https://data.sec.gov/api/xbrl/companyfacts/CIK{company['cik']}.json",
                )
