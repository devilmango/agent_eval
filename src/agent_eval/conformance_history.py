"""Append-only plugin conformance history and release trend summaries."""

from __future__ import annotations

from datetime import date, datetime, timezone
import fnmatch
from html import escape
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import yaml


class ConformanceHistoryError(ValueError):
    """Raised for malformed conformance reports or history files."""


def _check_statuses(row: dict[str, Any]) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for collection, prefix in ((row.get("checks", []), ""),
                               (row.get("fixture_cases", []), "fixture:")):
        if not isinstance(collection, list):
            raise ConformanceHistoryError("conformance checks and fixture_cases must be lists")
        for check in collection:
            if not isinstance(check, dict) or not isinstance(check.get("name"), str):
                raise ConformanceHistoryError("every conformance check needs a name")
            name = prefix + check["name"]
            status = check.get("status")
            if status not in {"passed", "failed", "skipped"}:
                status = "failed"
            if name in statuses:
                raise ConformanceHistoryError(f"duplicate conformance check name: {name}")
            statuses[name] = status
    return statuses


def _rows(report: dict[str, Any], plugin_version: str | None) -> list[dict[str, Any]]:
    plugin_type = report.get("plugin_type")
    plugin_name = report.get("plugin") or report.get("plugin_name")
    if plugin_type not in {"runner", "grader"} or not isinstance(plugin_name, str) or not plugin_name:
        raise ConformanceHistoryError("report needs plugin_type and plugin name")
    release = plugin_version or report.get("plugin_version") or "unknown"
    if not isinstance(release, str) or not release.strip():
        raise ConformanceHistoryError("plugin version must be a non-empty string")
    targets = report.get("targets")
    if targets is None:
        targets = [{
            "name": report.get("target", "default"),
            "python_version": report.get("python_version"),
            "agent_eval_version": report.get("agent_eval_version"),
            "passed": report.get("passed") is True,
            "checks": report.get("checks", []),
            "fixture_cases": report.get("fixture_cases", []),
        }]
    if not isinstance(targets, list) or not targets:
        raise ConformanceHistoryError("report needs a non-empty target or targets list")
    rows = []
    for target in targets:
        if not isinstance(target, dict) or not isinstance(target.get("name"), str):
            raise ConformanceHistoryError("every conformance target needs a name")
        rows.append({
            "schema_version": 1,
            "run_id": str(uuid4()),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "plugin_type": plugin_type,
            "plugin": plugin_name,
            "plugin_version": release,
            "target": target["name"],
            "python_version": target.get("python_version"),
            "agent_eval_version": target.get("agent_eval_version"),
            "passed": target.get("passed") is True,
            "checks": _check_statuses(target),
        })
    return rows


def record_conformance_report(
    report_path: Path, store_path: Path, *, plugin_version: str | None = None,
    report_link: str | None = None,
) -> dict[str, Any]:
    """Append sanitized check outcomes from a conformance or matrix report."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConformanceHistoryError(f"could not read conformance report {report_path}: {exc}") from exc
    if not isinstance(report, dict):
        raise ConformanceHistoryError("conformance report must be a JSON object")
    rows = _rows(report, plugin_version)
    source_report = report_link if report_link is not None else report_path.name
    if not isinstance(source_report, str) or not source_report.strip():
        raise ConformanceHistoryError("report link must be a non-empty string")
    for row in rows:
        row["source_report"] = source_report
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with store_path.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise ConformanceHistoryError(f"could not append conformance history {store_path}: {exc}") from exc
    return {"store": str(store_path), "record_count": len(rows),
            "run_ids": [row["run_id"] for row in rows], "plugin_version": rows[0]["plugin_version"]}


def load_conformance_history(path: Path) -> list[dict[str, Any]]:
    """Read and validate append-only conformance history JSONL."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConformanceHistoryError(f"could not read conformance history {path}: {exc}") from exc
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConformanceHistoryError(f"invalid JSONL at {path}:{number}: {exc.msg}") from exc
        required = ("schema_version", "run_id", "plugin_type", "plugin", "plugin_version",
                    "target", "recorded_at", "checks")
        if not isinstance(row, dict) or any(field not in row for field in required):
            raise ConformanceHistoryError(f"invalid conformance history record at {path}:{number}")
        if row["schema_version"] != 1:
            raise ConformanceHistoryError(
                f"unsupported conformance history schema {row['schema_version']!r} at {path}:{number}"
            )
        if not isinstance(row["run_id"], str) or not row["run_id"]:
            raise ConformanceHistoryError(f"run_id must be a non-empty string at {path}:{number}")
        if row["plugin_type"] not in {"runner", "grader"}:
            raise ConformanceHistoryError(f"invalid plugin_type at {path}:{number}")
        if any(not isinstance(row[field], str) or not row[field] for field in
               ("plugin", "plugin_version", "target", "recorded_at")):
            raise ConformanceHistoryError(f"invalid release identity at {path}:{number}")
        try:
            datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise ConformanceHistoryError(f"recorded_at must be ISO-8601 at {path}:{number}") from exc
        if not isinstance(row.get("passed"), bool):
            raise ConformanceHistoryError(f"passed must be a boolean at {path}:{number}")
        if not isinstance(row["checks"], dict):
            raise ConformanceHistoryError(f"checks must be a mapping at {path}:{number}")
        if any(not isinstance(name, str) or not name for name in row["checks"]):
            raise ConformanceHistoryError(f"check names must be non-empty strings at {path}:{number}")
        if any(status not in {"passed", "failed", "skipped"} for status in row["checks"].values()):
            raise ConformanceHistoryError(f"invalid check status at {path}:{number}")
        rows.append(row)
    return rows


def merge_conformance_histories(input_paths: list[Path], output_path: Path) -> dict[str, Any]:
    """Merge compatible history files, removing exact duplicate run IDs."""
    if not input_paths:
        raise ConformanceHistoryError("merge needs at least one input history")
    unique: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for source in input_paths:
        for row in load_conformance_history(source):
            run_id = row["run_id"]
            previous = unique.get(run_id)
            if previous is None:
                unique[run_id] = row
            elif previous == row:
                duplicate_count += 1
            else:
                raise ConformanceHistoryError(
                    f"conflicting records share run_id {run_id!r} across conformance histories"
                )
    merged = sorted(unique.values(), key=lambda row: (row["recorded_at"], row["run_id"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_name = stream.name
            for row in merged:
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output_path)
    except OSError as exc:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        raise ConformanceHistoryError(f"could not write merged history {output_path}: {exc}") from exc
    return {"output": str(output_path), "input_count": len(input_paths),
            "merged_count": len(merged), "duplicates_removed": duplicate_count,
            "schema_version": 1}


def _load_gate_policy(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"default_severity": "error", "checks": {}, "exceptions": []}
    try:
        policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConformanceHistoryError(f"could not read conformance gate policy {path}: {exc}") from exc
    if not isinstance(policy, dict) or policy.get("schema_version", 1) != 1:
        raise ConformanceHistoryError("conformance gate policy must be a mapping with schema_version: 1")
    default = policy.get("default_severity", "error")
    checks = policy.get("checks", {})
    exceptions = policy.get("exceptions", [])
    if not isinstance(default, str) or default not in {"error", "warning", "ignore"}:
        raise ConformanceHistoryError("default_severity must be error, warning, or ignore")
    if not isinstance(checks, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        or value not in {"error", "warning", "ignore"}
        for key, value in checks.items()
    ):
        raise ConformanceHistoryError("checks must map check name patterns to error, warning, or ignore")
    if not isinstance(exceptions, list):
        raise ConformanceHistoryError("exceptions must be a list")
    for item in exceptions:
        if (not isinstance(item, dict) or not isinstance(item.get("check"), str)
                or not isinstance(item.get("reason"), str) or not item["reason"].strip()):
            raise ConformanceHistoryError("each exception needs a check pattern and non-empty reason")
        if item.get("expires") is not None:
            try:
                date.fromisoformat(str(item["expires"]))
            except ValueError as exc:
                raise ConformanceHistoryError("exception expires must use YYYY-MM-DD") from exc
    return {"default_severity": default, "checks": checks, "exceptions": exceptions}


def _release_check_states(rows: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        for name, status in row["checks"].items():
            grouped.setdefault((row["target"], name), []).append(status)
    states = {}
    for key, values in grouped.items():
        observed = set(values) & {"passed", "failed"}
        states[key] = ("intermittent" if len(observed) == 2 else
                       ("passing" if "passed" in observed else
                        ("failing" if "failed" in observed else "skipped")))
    return states


def compare_conformance_releases(
    rows: list[dict[str, Any]], *, plugin: str, baseline_version: str,
    candidate_version: str, target: str | None = None,
) -> dict[str, Any]:
    """Summarize check and runtime compatibility changes between two releases."""
    selected = [row for row in rows if row.get("plugin") == plugin
                and (target is None or row.get("target") == target)]
    baseline_rows = [row for row in selected if row.get("plugin_version") == baseline_version]
    candidate_rows = [row for row in selected if row.get("plugin_version") == candidate_version]
    if not baseline_rows:
        raise ConformanceHistoryError(f"baseline release {baseline_version!r} was not found for {plugin!r}")
    if not candidate_rows:
        raise ConformanceHistoryError(f"candidate release {candidate_version!r} was not found for {plugin!r}")
    before = _release_check_states(baseline_rows)
    after = _release_check_states(candidate_rows)
    new_failures = []
    fixed_failures = []
    changed_capabilities = []
    for target_name, check_name in sorted(set(before) | set(after)):
        baseline_status, candidate_status = before.get((target_name, check_name)), after.get((target_name, check_name))
        if baseline_status == candidate_status:
            continue
        change = {"target": target_name, "check": check_name,
                  "baseline_status": baseline_status, "candidate_status": candidate_status}
        changed_capabilities.append(change)
        baseline_failed = baseline_status in {"failing", "intermittent"}
        candidate_failed = candidate_status in {"failing", "intermittent"}
        if candidate_failed and not baseline_failed:
            new_failures.append(change)
        elif baseline_failed and candidate_status == "passing":
            fixed_failures.append(change)

    def runtime_versions(release_rows: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
        versions: dict[str, dict[str, set[str]]] = {}
        for row in release_rows:
            bucket = versions.setdefault(row["target"], {"python": set(), "agent_eval": set()})
            if row.get("python_version") is not None:
                bucket["python"].add(str(row["python_version"]))
            if row.get("agent_eval_version") is not None:
                bucket["agent_eval"].add(str(row["agent_eval_version"]))
        return {name: {key: sorted(values) for key, values in fields.items()}
                for name, fields in versions.items()}

    baseline_runtime = runtime_versions(baseline_rows)
    candidate_runtime = runtime_versions(candidate_rows)
    compatibility_differences = []
    for target_name in sorted(set(baseline_runtime) | set(candidate_runtime)):
        before_versions, after_versions = baseline_runtime.get(target_name), candidate_runtime.get(target_name)
        python_changed = (before_versions or {}).get("python", []) != (after_versions or {}).get("python", [])
        agent_eval_changed = ((before_versions or {}).get("agent_eval", [])
                              != (after_versions or {}).get("agent_eval", []))
        if python_changed or agent_eval_changed:
            compatibility_differences.append({
                "target": target_name,
                "baseline": before_versions,
                "candidate": after_versions,
                "python_changed": python_changed,
                "agent_eval_changed": agent_eval_changed,
                "target_added": before_versions is None,
                "target_removed": after_versions is None,
            })
    return {
        "schema_version": 1, "plugin": plugin,
        "baseline_version": baseline_version, "candidate_version": candidate_version,
        "baseline_run_count": len(baseline_rows), "candidate_run_count": len(candidate_rows),
        "new_failures": new_failures,
        "fixed_failures": fixed_failures,
        "changed_capabilities": changed_capabilities,
        "compatibility_differences": compatibility_differences,
        "summary": {
            "new_failure_count": len(new_failures), "fixed_failure_count": len(fixed_failures),
            "changed_capability_count": len(changed_capabilities),
            "compatibility_difference_count": len(compatibility_differences),
        },
    }


def text_conformance_release_comparison(report: dict[str, Any]) -> str:
    lines = [f"Conformance release comparison: {report['plugin']} "
             f"{report['baseline_version']} -> {report['candidate_version']}",
             f"New failures: {report['summary']['new_failure_count']}; "
             f"fixed: {report['summary']['fixed_failure_count']}; "
             f"changed checks: {report['summary']['changed_capability_count']}; "
             f"runtime differences: {report['summary']['compatibility_difference_count']}"]
    for title, key in (("New failures", "new_failures"), ("Fixed failures", "fixed_failures")):
        for item in report[key]:
            lines.append(f"  {title}: {item['target']} / {item['check']} "
                         f"({item['baseline_status'] or 'absent'} -> {item['candidate_status'] or 'absent'})")
    for item in report["changed_capabilities"]:
        if item not in report["new_failures"] and item not in report["fixed_failures"]:
            lines.append(f"  Changed: {item['target']} / {item['check']} "
                         f"({item['baseline_status'] or 'absent'} -> {item['candidate_status'] or 'absent'})")
    for item in report["compatibility_differences"]:
        before, after = item["baseline"] or {}, item["candidate"] or {}
        lines.append(f"  Runtime {item['target']}: Python {before.get('python', [])} -> "
                     f"{after.get('python', [])}; Agent Eval {before.get('agent_eval', [])} -> "
                     f"{after.get('agent_eval', [])}")
    return "\n".join(lines)


def _safe_report_href(value: Any) -> str | None:
    if (not isinstance(value, str) or not value.strip() or "\\" in value
            or any(ord(char) < 32 for char in value)):
        return None
    parsed = urlparse(value)
    if parsed.scheme:
        return value if parsed.scheme in {"http", "https"} and parsed.netloc else None
    if value.startswith("//"):
        return None
    return value


def html_conformance_trend_report(
    rows: list[dict[str, Any]], *, plugin: str | None = None, target: str | None = None,
    limit: int | None = None,
) -> str:
    """Render a standalone, filterable HTML timeline for recorded conformance checks."""
    if limit is not None and limit < 1:
        raise ConformanceHistoryError("dashboard limit must be positive")
    selected = [row for row in rows
                if (plugin is None or row.get("plugin") == plugin)
                and (target is None or row.get("target") == target)]
    selected.sort(key=lambda row: (str(row.get("recorded_at", "")), str(row.get("run_id", ""))))
    if limit is not None:
        selected = selected[-limit:]
    release_dates: dict[str, str] = {}
    for row in selected:
        version = str(row.get("plugin_version", "unknown"))
        release_dates[version] = max(release_dates.get(version, ""), str(row.get("recorded_at", "")))
    releases = sorted(release_dates, key=lambda version: (release_dates[version], version))
    grouped: dict[tuple[str, str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for row in selected:
        for check_name, status in row.get("checks", {}).items():
            key = (str(row.get("plugin_type", "")), str(row.get("plugin", "")),
                   str(row.get("target", "")), str(check_name))
            grouped.setdefault(key, {}).setdefault(str(row.get("plugin_version", "unknown")), []).append(
                row | {"_status": status}
            )
    series = []
    for (plugin_type, plugin_name, target_name, check_name), history in sorted(grouped.items()):
        release_cells = {}
        for version, runs in history.items():
            statuses = {run["_status"] for run in runs} & {"passed", "failed"}
            classification = ("intermittent" if len(statuses) == 2 else
                              ("passing" if "passed" in statuses else
                               ("failing" if "failed" in statuses else "skipped")))
            release_cells[version] = {
                "status": classification,
                "run_count": len(runs),
                "python": sorted({str(run["python_version"]) for run in runs
                                  if run.get("python_version") is not None}),
                "agent_eval": sorted({str(run["agent_eval_version"]) for run in runs
                                      if run.get("agent_eval_version") is not None}),
                "reports": sorted({href for run in runs
                                   if (href := _safe_report_href(run.get("source_report"))) is not None}),
            }
        series.append({"plugin_type": plugin_type, "plugin": plugin_name, "target": target_name,
                       "check": check_name, "releases": release_cells})
    plugins = sorted({row["plugin"] for row in series})
    targets = sorted({row["target"] for row in series})
    payload = {"releases": releases, "series": series}
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    serialized = (serialized.replace("&", "\\u0026").replace("<", "\\u003c")
                  .replace(">", "\\u003e").replace("\u2028", "\\u2028")
                  .replace("\u2029", "\\u2029"))
    plugin_options = ''.join(f'<option value="{escape(value, quote=True)}">{escape(value)}</option>'
                             for value in plugins)
    target_options = ''.join(f'<option value="{escape(value, quote=True)}">{escape(value)}</option>'
                             for value in targets)
    first_release = escape(releases[0], quote=True) if releases else ""
    last_release = escape(releases[-1], quote=True) if releases else ""
    release_options = ''.join(f'<option value="{escape(value, quote=True)}">{escape(value)}</option>'
                              for value in releases)
    document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Eval conformance history</title>
<style>
:root{{--ink:#17243a;--muted:#62718a;--line:#dce3ed;--panel:#fff;--canvas:#f4f7fb;--blue:#2359b5;}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--canvas);color:var(--ink);font:15px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1440px;margin:0 auto;padding:32px 24px}}h1{{margin:0 0 6px;font-size:clamp(1.5rem,3vw,2.1rem)}}.sub{{margin:0;color:var(--muted)}}
.controls,.summary,.table-wrap{{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:0 4px 16px #1e35500a}}
.controls{{display:flex;flex-wrap:wrap;gap:16px;padding:16px;margin:22px 0}}label{{display:grid;gap:6px;font-size:.82rem;font-weight:650;color:var(--muted)}}select{{min-width:150px;padding:9px 32px 9px 10px;border:1px solid var(--line);border-radius:7px;background:white;color:var(--ink);font:inherit}}
.summary{{display:flex;gap:12px;flex-wrap:wrap;padding:14px;margin-bottom:14px}}.metric{{min-width:130px;padding:8px 12px;border-radius:8px;background:#f4f7fb}}.metric strong{{display:block;font-size:1.35rem}}.metric span{{color:var(--muted);font-size:.8rem}}
.table-wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;min-width:760px}}th,td{{padding:11px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}}th{{position:sticky;top:0;background:#f8fafd;font-size:.77rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);z-index:1}}tbody tr:last-child td{{border-bottom:0}}.check{{font-weight:700;min-width:190px}}.target{{display:block;color:var(--muted);font-size:.78rem;font-weight:450;margin-top:3px}}
.status{{display:inline-block;padding:3px 8px;border-radius:99px;font-size:.75rem;font-weight:750;text-transform:uppercase;white-space:nowrap}}.passing{{background:#dff5e9;color:#17683d}}.failing{{background:#ffe3e2;color:#a32125}}.intermittent{{background:#fff0c9;color:#825500}}.skipped,.missing{{background:#e8edf4;color:#536279}}.runtime{{display:block;margin-top:5px;color:var(--muted);font-size:.73rem;white-space:nowrap}}.links{{display:flex;gap:8px;margin-top:5px;font-size:.75rem}}a{{color:var(--blue)}}.empty{{padding:24px;color:var(--muted);text-align:center}}
@media(max-width:700px){{main{{padding:22px 12px}}.controls{{gap:10px}}select{{min-width:130px}}}}
</style></head><body><main>
<h1>Conformance history</h1><p class="sub">Release-by-release contract outcomes, runtime compatibility, and source reports.</p>
<section class="controls" aria-label="History filters">
<label>Plugin<select id="pluginFilter"><option value="">All plugins</option>{plugin_options}</select></label>
<label>Target<select id="targetFilter"><option value="">All targets</option>{target_options}</select></label>
<label>From release<select id="fromRelease">{release_options}</select></label>
<label>Through release<select id="toRelease">{release_options}</select></label>
</section>
<section id="summary" class="summary" aria-live="polite"></section>
<div class="table-wrap"><table><thead id="tableHead"></thead><tbody id="tableBody"></tbody></table></div>
</main>
<script>
const historyData={serialized};
const filters=["pluginFilter","targetFilter","fromRelease","toRelease"].map(id=>document.getElementById(id));
if(historyData.releases.length){{document.getElementById("fromRelease").value="{first_release}";document.getElementById("toRelease").value="{last_release}";}}
function cell(tag,text,className){{const node=document.createElement(tag);if(text!==null)node.textContent=text;if(className)node.className=className;return node;}}
function render(){{
 const plugin=document.getElementById("pluginFilter").value,target=document.getElementById("targetFilter").value;
 let series=historyData.series.filter(row=>(!plugin||row.plugin===plugin)&&(!target||row.target===target));
 const available=historyData.releases.filter(version=>series.some(row=>Object.prototype.hasOwnProperty.call(row.releases,version)));
 let start=document.getElementById("fromRelease").value,end=document.getElementById("toRelease").value;
 let left=Math.max(0,available.indexOf(start)),right=end?available.indexOf(end):available.length-1;
 if(right<0)right=available.length-1;if(left>right){{const tmp=left;left=right;right=tmp;}}
 const releases=available.slice(left,right+1);const head=document.getElementById("tableHead");head.replaceChildren();
 const header=document.createElement("tr");["Plugin / contract check","Target",...releases].forEach(value=>header.appendChild(cell("th",value)));head.appendChild(header);
 const body=document.getElementById("tableBody");body.replaceChildren();let failing=0,intermittent=0,visibleCells=0;
 for(const row of series){{const tr=document.createElement("tr");const identity=cell("td",row.check,"check");identity.appendChild(cell("span",row.plugin_type,"target"));tr.appendChild(identity);tr.appendChild(cell("td",row.target));
  for(const version of releases){{const td=document.createElement("td"),item=row.releases[version];if(!item){{td.appendChild(cell("span","not recorded","status missing"));tr.appendChild(td);continue;}}
   visibleCells++;if(item.status==="failing")failing++;if(item.status==="intermittent")intermittent++;
   td.appendChild(cell("span",item.status,"status "+item.status));td.appendChild(cell("span",`${{item.run_count}} run(s)`,"runtime"));
   const python=item.python.length?item.python.join(", "):"unknown",agent=item.agent_eval.length?item.agent_eval.join(", "):"unknown";
   td.appendChild(cell("span",`Python ${{python}} · Agent Eval ${{agent}}`,"runtime"));
   if(item.reports.length){{const links=cell("span",null,"links");item.reports.forEach((href,index)=>{{const link=cell("a",item.reports.length>1?`report ${{index+1}}`:"source report");link.href=href;link.target="_blank";link.rel="noopener noreferrer";links.appendChild(link);}});td.appendChild(links);}}
   tr.appendChild(td);
  }}body.appendChild(tr);
 }}
 const summary=document.getElementById("summary");summary.replaceChildren();
 [["Checks",series.length],["Release columns",releases.length],["Failing cells",failing],["Intermittent cells",intermittent]].forEach(([name,value])=>{{const metric=cell("div",null,"metric");metric.appendChild(cell("strong",String(value)));metric.appendChild(cell("span",name));summary.appendChild(metric);}});
 if(!series.length||!releases.length){{const tr=document.createElement("tr"),td=cell("td","No conformance records match these filters.","empty");td.colSpan=2+releases.length;tr.appendChild(td);body.appendChild(tr);}}
}}
filters.forEach(filter=>filter.addEventListener("change",render));render();
</script></body></html>'''
    return document


def evaluate_conformance_gate(
    rows: list[dict[str, Any]], *, plugin: str, baseline_version: str,
    candidate_version: str | None = None, target: str | None = None,
    policy_path: Path | None = None, today: date | None = None,
) -> dict[str, Any]:
    """Compare candidate release checks with a baseline and apply severities/exceptions."""
    policy = _load_gate_policy(policy_path)
    candidates = [row for row in rows if row.get("plugin") == plugin
                  and (target is None or row.get("target") == target)]
    if not candidates:
        raise ConformanceHistoryError(f"no conformance history found for plugin {plugin!r}")
    if candidate_version is None:
        candidate_version = max(candidates, key=lambda row: str(row.get("recorded_at", "")))["plugin_version"]
    if candidate_version == baseline_version:
        raise ConformanceHistoryError("candidate version must differ from the baseline version")
    baseline_rows = [row for row in candidates if row.get("plugin_version") == baseline_version]
    candidate_rows = [row for row in candidates if row.get("plugin_version") == candidate_version]
    if not baseline_rows:
        raise ConformanceHistoryError(f"baseline release {baseline_version!r} was not found for {plugin!r}")
    if not candidate_rows:
        raise ConformanceHistoryError(f"candidate release {candidate_version!r} was not found for {plugin!r}")
    before = _release_check_states(baseline_rows)
    after = _release_check_states(candidate_rows)
    exception_date = today or datetime.now(timezone.utc).date()

    def severity_for(check_name: str) -> str:
        matched = [(pattern, value) for pattern, value in policy["checks"].items()
                   if fnmatch.fnmatchcase(check_name, pattern)]
        if not matched:
            return policy["default_severity"]
        return sorted(matched, key=lambda item: (item[0] != check_name, -len(item[0]), item[0]))[0][1]

    findings = []
    for target_name, check_name in sorted(set(before) | set(after)):
        previous, current = before.get((target_name, check_name)), after.get((target_name, check_name))
        kind = None
        if previous in {"passing", "intermittent"} and current is None:
            kind = "removed_check"
        elif current == "intermittent" and previous != "intermittent":
            kind = "became_intermittent"
        elif previous in {"passing", "intermittent"} and current == "failing":
            kind = "regression"
        elif previous == "passing" and current == "skipped":
            kind = "skipped_check"
        elif previous in {None, "skipped"} and current in {"failing", "intermittent"}:
            kind = "new_failure"
        if kind is None:
            continue
        severity = severity_for(check_name)
        exception = next((item for item in policy["exceptions"]
                          if fnmatch.fnmatchcase(check_name, item["check"])), None)
        exception_state = None
        if exception is not None:
            expires = date.fromisoformat(str(exception["expires"])) if exception.get("expires") else None
            if expires is None or expires >= exception_date:
                exception_state = "active"
            else:
                exception_state = "expired"
        disposition = "ignored" if severity == "ignore" else (
            "excepted" if exception_state == "active" else severity
        )
        findings.append({
            "target": target_name, "check": check_name, "kind": kind,
            "baseline_status": previous, "candidate_status": current,
            "severity": severity, "exception": exception_state,
            "exception_reason": exception.get("reason") if exception else None,
            "disposition": disposition,
        })
    errors = sum(item["disposition"] == "error" for item in findings)
    warnings = sum(item["disposition"] == "warning" for item in findings)
    return {
        "schema_version": 1, "plugin": plugin,
        "baseline_version": baseline_version, "candidate_version": candidate_version,
        "baseline_run_count": len(baseline_rows), "candidate_run_count": len(candidate_rows),
        "passed": errors == 0, "error_count": errors, "warning_count": warnings,
        "findings": findings,
    }


def conformance_trend_report(
    rows: list[dict[str, Any]], *, plugin: str | None = None,
    target: str | None = None, limit: int | None = None,
) -> dict[str, Any]:
    """Summarize check regressions and intermittent outcomes across releases."""
    if limit is not None and limit < 1:
        raise ConformanceHistoryError("trend limit must be positive")
    selected = [row for row in rows
                if (plugin is None or row.get("plugin") == plugin)
                and (target is None or row.get("target") == target)]
    selected.sort(key=lambda row: (str(row.get("recorded_at", "")), str(row.get("run_id", ""))))
    if limit is not None:
        selected = selected[-limit:]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in selected:
        checks = row.get("checks", {})
        if not isinstance(checks, dict):
            raise ConformanceHistoryError("history record checks must be a mapping")
        for check_name, status in checks.items():
            if status not in {"passed", "failed", "skipped"}:
                raise ConformanceHistoryError(f"invalid status for check {check_name!r}: {status!r}")
            key = (str(row.get("plugin_type", "")), str(row.get("plugin", "")),
                   str(row.get("target", "")), str(check_name))
            groups.setdefault(key, []).append(row | {"_status": status})
    checks_report = []
    for (plugin_type, plugin_name, target_name, check_name), history in sorted(groups.items()):
        statuses = [item["_status"] for item in history]
        has_pass = "passed" in statuses
        has_fail = "failed" in statuses
        intermittent = has_pass and has_fail
        first_regression = next((index for index, status in enumerate(statuses)
                                 if status == "failed" and "passed" in statuses[:index]), None)
        first_failed = next((index for index, status in enumerate(statuses) if status == "failed"), None)
        intermittent_since = next((index for index in range(1, len(statuses))
                                   if len(set(statuses[:index + 1]) & {"passed", "failed"}) == 2), None)
        checks_report.append({
            "plugin_type": plugin_type, "plugin": plugin_name, "target": target_name,
            "check": check_name,
            "current_status": statuses[-1],
            "classification": "intermittent" if intermittent else
                              ("failing" if has_fail else ("passing" if has_pass else "skipped")),
            "run_count": len(history),
            "first_failure_version": (history[first_failed].get("plugin_version") if first_failed is not None else None),
            "first_failure_at": (history[first_failed].get("recorded_at") if first_failed is not None else None),
            "first_regression_version": (history[first_regression].get("plugin_version")
                                         if first_regression is not None else None),
            "intermittent_since_version": (history[intermittent_since].get("plugin_version")
                                            if intermittent_since is not None else None),
            "history": [{"plugin_version": item.get("plugin_version"),
                         "recorded_at": item.get("recorded_at"), "status": item["_status"],
                         "run_id": item.get("run_id")} for item in history],
        })
    return {
        "schema_version": 1,
        "record_count": len(selected),
        "plugin_filter": plugin,
        "target_filter": target,
        "check_count": len(checks_report),
        "intermittent_count": sum(item["classification"] == "intermittent" for item in checks_report),
        "regression_count": sum(item["first_regression_version"] is not None for item in checks_report),
        "checks": checks_report,
    }


def text_conformance_trend_report(report: dict[str, Any]) -> str:
    lines = [f"Conformance history: {report['record_count']} run target(s), "
             f"{report['check_count']} check timeline(s)",
             f"Regressions: {report['regression_count']}; intermittent: {report['intermittent_count']}"]
    for item in report["checks"]:
        state = item["classification"].upper()
        label = f"{item['plugin']}@{item['target']} / {item['check']}"
        detail = f"current {item['current_status']} across {item['run_count']} run(s)"
        if item["first_regression_version"]:
            detail += f"; first regression at {item['first_regression_version']}"
        if item["intermittent_since_version"]:
            detail += f"; intermittent since {item['intermittent_since_version']}"
        lines.append(f"  {state:>11}  {label}: {detail}")
    return "\n".join(lines)
