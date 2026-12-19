"""Local SQLite telemetry. Scoring and gold data are deliberately separate."""
from collections import Counter
import csv
from datetime import datetime, timezone
import time


TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "cached_tokens")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def elapsed(start):
    return round(time.monotonic() - start, 6)


def action_error(kind, observation, exit_code):
    if exit_code:
        return "nonzero_exit"
    if kind == "LOCAL_DB_SQL" and observation.startswith("ERROR:"):
        # Match the SQLite diagnostic, not identifiers inside the echoed query.
        diagnostic = observation.rsplit("': ", 1)[-1].lower()
        for msg in ("no such column", "no such table", "no such function", "syntax error",
                    "ambiguous column", "database file not found", "interrupted"):
            if msg in diagnostic:
                return msg.replace(" ", "_")
        return "sql_error"
    if kind in ("CreateFile", "EditFile") and not observation.endswith("successfully."):
        return "file_error"
    return None


def reported(rows, key):
    values = [r[key] for r in rows if isinstance(r[key], int)]
    return sum(values) if values else None


class TaskStats:
    def __init__(self, task):
        self.ident = task["instance_id"]
        self.db = task["db"]
        self.requests = []
        self.actions = []
        self.steps = self.parse_failures = 0
        self.submit_rows = None
        self.reason = "runtime_error"

    def record_request(self, record):
        usage = record["usage"] or {}
        row = {key: value for key, value in record.items()
               if key not in ("request", "response", "usage", "error")}
        row.update(has_usage=record["usage"] is not None,
                   **{key: usage.get(key) for key in TOKENS[:3]},
                   reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        self.requests.append(row)

    def finish(self, started_at, start):
        req, act = self.requests, self.actions
        return dict(
            instance_id=self.ident, db=self.db, termination=self.reason,
            started_at=started_at, ended_at=utc_now(), elapsed_seconds=elapsed(start),
            steps=self.steps, parse_failures=self.parse_failures, submission_rows=self.submit_rows,
            requests=len(req), responses_with_usage=sum(r["has_usage"] for r in req),
            api_retries=sum(r["api_attempt"] > 1 for r in req),
            context_trims=sum(r["context_trim"] > 0 and r["api_attempt"] == 1 for r in req),
            request_errors=sum(bool(r["error_type"]) for r in req),
            length_stops=sum(r["finish_reason"] == "length" for r in req),
            request_seconds=round(sum(r["elapsed_seconds"] for r in req), 6),
            retry_wait_seconds=round(sum(r["retry_wait_seconds"] for r in req), 6),
            executed_actions=len(act), action_errors=sum(bool(a["error_type"]) for a in act),
            column_errors=sum(a["error_type"] == "no_such_column" for a in act),
            table_errors=sum(a["error_type"] == "no_such_table" for a in act),
            sql_actions=sum(a["action_type"] == "LOCAL_DB_SQL" for a in act),
            action_seconds=round(sum(a["elapsed_seconds"] for a in act), 6),
            observation_truncations=sum(a["truncated"] for a in act),
            **{key: reported(req, key) for key in TOKENS})


def export(output, stats, rows):
    folder = output / "analysis"
    folder.mkdir(exist_ok=True)
    for name, records in (
        ("tasks", rows),
        ("requests", [r for s in stats for r in s.requests]),
        ("actions", [r for s in stats for r in s.actions]),
    ):
        # Exclude untrusted text and large prompts from spreadsheet exports.
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            if records:
                writer = csv.DictWriter(stream, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
    keys = ("steps", "requests", "elapsed_seconds", "request_seconds", "action_seconds",
            "retry_wait_seconds", "api_retries", "context_trims", "request_errors",
            "length_stops", "parse_failures", "executed_actions", "sql_actions",
            "action_errors", "column_errors", "table_errors", "observation_truncations")
    totals = {key: round(sum(row[key] for row in rows), 6) for key in keys}
    tokens = {key: reported(rows, key) for key in TOKENS}
    # A failed HTTP attempt has no completion. For actual responses distinguish
    # missing counts from reported zero, including optional reasoning/cache fields.
    responses = [r for s in stats for r in s.requests if not r["error_type"]]
    missing = {k: sum(not isinstance(r[k], int) for r in responses) for k in TOKENS}
    means = {k: round(v / len(rows), 4) if rows and v is not None and not missing.get(k) else None
             for k, v in {**totals, **tokens}.items()}
    return {
        "responses_missing_tokens": missing,
        "responses_with_usage": sum(row["responses_with_usage"] for row in rows),
        "reported_tokens": {key: tokens[key] for key in TOKENS[:3]},
        "reported_token_details": {key: tokens[key] for key in TOKENS[3:]},
        "totals": totals,
        "mean_per_selected": means,
        "termination_counts": dict(Counter(row["termination"] for row in rows)),
        "action_error_counts": dict(Counter(a["error_type"] for s in stats
                                            for a in s.actions if a["error_type"])),
    }
