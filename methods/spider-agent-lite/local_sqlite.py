"""Host execution and request logging for the Spider-Agent-Lite SQLite action space."""
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import APIConnectionError, APIStatusError, OpenAI
from tqdm import tqdm

from spider_agent.agent.action import Bash, CreateFile, EditFile, LOCAL_DB_SQL, Terminate
from spider_agent.agent.agents import PromptAgent
from spider_agent.agent.sql_template import LOCAL_SQL_TEMPLATE
from sqlite_metrics import TaskStats, action_error, elapsed, export, utc_now
from task_runtime import TaskRuntime, build_runtime

DATA = Path(__file__).resolve().parents[2] / "spider2-lite"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


# Use the upstream query implementation, passing model data as values, never Python source.
SQL_SCRIPT = LOCAL_SQL_TEMPLATE.split("# Example usage")[0].format() + """
import json, sys
execute_sql(*json.load(sys.stdin))
"""

FILE_SCRIPT = """
import json, os, sys
from file_utils import is_file_valid
name, code, create = json.load(sys.stdin)
path = os.path.abspath(name)
if create and os.path.isfile(path):
    print(f"File {path} already exists.")
elif not create and not os.path.isfile(path):
    print(f"File {path} does not exist.")
else:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x" if create else "w") as stream:
        stream.write(code + "\\n")
    valid, error = is_file_valid(path)
    verb = "created and written" if create else "edited"
    print(f"File {name} {verb} successfully." if valid else
          f"Falied to validate file {name}, error: {error}")
"""


class LocalEnvironment:
    def __init__(self, task, runtime):
        self.task_config = dict(task, type="Local")
        self.runtime = runtime
        self.cwd = "/workspace"
        self.events = []
        self.step_number = 0

    def step(self, action):
        start = time.monotonic()
        event = dict(instance_id=self.task_config.get("instance_id"), step=self.step_number,
                     started_at=utc_now(), action_type=type(action).__name__, exit_code=None,
                     error_type=None)
        cwd = self.cwd
        done = isinstance(action, Terminate)
        try:
            if done:
                obs = "Terminate"
            elif isinstance(action, Bash):
                code, obs = self.runtime.execute(self.cwd, ["/bin/bash", "-c", action.code])
                event["exit_code"] = code
                if "venv" in action.code:
                    obs = ("Creating a new python environment is not allowed in the container. "
                           "You can use 'pip install' to install the required packages.")
                elif not code and action.code.strip().startswith("cd "):
                    dest = action.code.strip()[3:].split("&&", 1)[0].strip().strip("'\"")
                    self.cwd = os.path.normpath(os.path.join(self.cwd, dest))
                    obs = f"The command to change directory to {self.cwd} is executed successfully."
                obs = obs or "Command executed successfully. No output."
            elif isinstance(action, (LOCAL_DB_SQL, CreateFile, EditFile)):
                if isinstance(action, LOCAL_DB_SQL):
                    sql = action.code
                    if sql.startswith('""') and sql.endswith('""'):
                        sql = sql[2:-2]
                    script, values = SQL_SCRIPT, [action.file_path, sql, action.output]
                else:
                    script = FILE_SCRIPT
                    values = [action.filepath, action.code, isinstance(action, CreateFile)]
                code, obs = self.runtime.execute(
                    self.cwd, ["/bin/python", "-I", "-c", script], json.dumps(values))
                event["exit_code"] = code
                obs = obs or "SQL command executed successfully. No output."
            else:
                raise ValueError(f"Unsupported local action: {action}")
        except subprocess.TimeoutExpired:
            event["error_type"] = "timeout"
            obs = "Action execution time exceeded!"
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            obs = f"Error executing action: {exc}"
        event.update(elapsed_seconds=elapsed(start), observation_chars=len(obs), truncated=len(obs) > 40000)
        if not event["error_type"]:
            event["error_type"] = action_error(event["action_type"], obs, event["exit_code"])
        if len(obs) > 40000:
            obs = obs[:40000] + "\n[Observation too long, truncated; Try other commands to get the left part.]"
        self.events.append({**event, "action": str(action), "cwd": cwd, "observation": obs, "done": done})
        with (self.runtime.root.parent / "actions.jsonl").open("a") as stream:
            stream.write(json.dumps(self.events[-1], ensure_ascii=False) + "\n")
        return obs, done


def write_submission(workspace, answer, prediction):
    """Publish only validated regular CSVs or non-empty scalar answers."""
    value = answer.strip()
    if not value or value.upper() == "FAIL":
        raise ValueError("Empty or failed answer")
    tmp = prediction.with_suffix(".tmp")
    try:
        if value.lower().endswith(".csv"):
            relative = Path(value.removeprefix("/workspace/"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("CSV outside workspace")
            source = workspace
            for part in relative.parts:
                source = source / part
                if source.is_symlink():
                    raise ValueError("Symlinks cannot be submitted")
            if not source.is_file():
                raise ValueError("Missing or invalid CSV")
            with pd.read_csv(source, chunksize=10000) as rows:
                count = sum(len(chunk) for chunk in rows)
                if count == 0:
                    raise ValueError("CSV contains only a header")
            shutil.copyfile(source, tmp)
        else:
            with tmp.open("w", newline="") as stream:
                csv.writer(stream).writerows([["output"], [value]])
        tmp.replace(prediction)
        return count if value.lower().endswith(".csv") else 1
    finally:
        tmp.unlink(missing_ok=True)


def context_exceeded(exc):
    # vLLM may return a numeric code and identify the context error only in text.
    if exc.status_code not in (400, 413, 422):
        return False
    message = str(exc).lower()
    return (exc.code == "context_length_exceeded" or "context_length_exceeded" in message
            or "maximum context length" in message or "context length exceeded" in message)


def run_task(task, args, client, output, template, stats):
    start = time.monotonic()
    started_at = utc_now()
    try:
        execute_task(task, args, client, output, template, stats)
    except Exception as exc:
        ident = task["instance_id"]
        task_dir = output / "tasks" / ident
        task_dir.mkdir(exist_ok=True)
        (output / "predictions" / (ident + ".csv")).unlink(missing_ok=True)
        write_json(task_dir / "runtime_error.json", {"error": str(exc)})
        stats.reason = "runtime_error"
    row = stats.finish(started_at, start)
    write_json(output / "tasks" / stats.ident / "metrics.json", row)
    return row


def execute_task(task, args, client, output, template, stats):
    ident = task["instance_id"]
    task_dir = output / "tasks" / ident
    task_dir.mkdir(mode=0o700)
    runtime = TaskRuntime(template, task_dir / ".root")
    workspace = runtime.workspace
    requests = task_dir / "requests"
    requests.mkdir()
    database = workspace / (task["db"] + ".sqlite")

    def call_local(payload):
        step = len(agent.actions) + 1
        previous = stats.requests[-1] if stats.requests else None
        trim = previous["context_trim"] + 1 if previous and previous["step"] == step else 0
        env.step_number = step
        wait = 0
        # Retry the identical payload. Only PromptAgent may trim the history.
        for attempt in range(args.api_retries + 1):
            try:
                return call_once(payload, step, trim, attempt + 1, wait)
            except (APIConnectionError, APIStatusError) as exc:
                if attempt == args.api_retries:
                    raise
                delay = min(2 ** min(attempt, 6), 60)
                if isinstance(exc, APIStatusError):
                    if exc.status_code not in (408, 429) and not 500 <= exc.status_code < 600:
                        raise
                    try:
                        retry_after = float(exc.response.headers.get("Retry-After", "0"))
                    except ValueError:
                        retry_after = 0
                    delay = min(60, max(delay, retry_after))
                before = time.monotonic()
                time.sleep(delay)
                wait = elapsed(before)

    def call_once(payload, step, trim, attempt, wait):
        payload = dict(payload, stop=["Observation:", "\n\n\n\n", "\n \n \n"])
        extra = {}
        if args.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking == "true"}
        record = {"request": {**payload, **extra}, "response": None, "usage": None}
        number = len(stats.requests) + 1
        record.update(instance_id=ident, request_id=number, step=step, api_attempt=attempt,
                      context_trim=trim, retry_wait_seconds=wait, started_at=utc_now(),
                      finish_reason=None, error_type=None, http_status=None)
        path = requests / f"{number:03}.json"
        write_json(path, record)
        started = time.monotonic()
        try:
            completion = client.chat.completions.create(**payload, extra_body=extra)
            result = completion.model_dump(mode="json", exclude_unset=True)
            record.update(response=result, usage=result.get("usage"))
            record["finish_reason"] = result["choices"][0].get("finish_reason")
            message = result["choices"][0]["message"]
            text = message["content"] or ""
            return True, re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except APIStatusError as exc:
            record.update(error=str(exc), response=exc.response.text, http_status=exc.status_code,
                          error_type=type(exc).__name__)
            if context_exceeded(exc):
                record["error_type"] = "context_length_exceeded"
                return False, "context_length_exceeded"
            raise
        except Exception as exc:
            record.update(error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            record["elapsed_seconds"] = elapsed(started)
            stats.record_request(record)
            write_json(path, record)

    env = LocalEnvironment(task, runtime)
    agent = PromptAgent(model=args.model, max_tokens=args.max_tokens, top_p=None,
                        context_retries=args.context_retries,
                        temperature=args.temperature, max_memory_length=args.max_memory_length,
                        max_steps=args.max_steps, llm_call=call_local)
    agent.set_env_and_task(env)
    result = {"finished": False, "result": ""}
    status = "error"
    try:
        shutil.copyfile(DATA / "resource/databases/spider2-localdb" / database.name, database)
        if task["external_knowledge"]:
            shutil.copy(DATA / "resource/documents" / task["external_knowledge"], workspace)
        for path in workspace.iterdir():
            os.chown(path, runtime.uid, runtime.uid)
            path.chmod(0o600)
        stats.reason = "agent_error"
        done, answer = agent.run()
        result.update(finished=done, result=answer)
        prediction = output / "predictions" / (ident + ".csv")
        if not done:
            if answer == "ERROR: Repeated action":
                stats.reason = "repeated_action"
            elif agent.actions.count(None) > 3:
                stats.reason = "parse_limit"
            else:
                stats.reason = "step_limit"
        else:
            stats.reason = "invalid_submission"
        if not done or not answer.strip():
            raise ValueError("Agent did not terminate with an answer")
        stats.submit_rows = write_submission(workspace, answer, prediction)
        stats.reason = "submitted"
        status = "ok"
    except Exception as exc:
        result["error"] = str(exc)
        if stats.reason == "invalid_submission":
            if isinstance(exc, pd.errors.EmptyDataError):
                stats.reason = "empty_csv"
            elif str(exc) == "CSV contains only a header":
                stats.reason = "header_only"
                stats.submit_rows = 0
            elif str(exc) == "Missing or invalid CSV":
                stats.reason = "missing_csv"
        if stats.reason == "agent_error" and stats.requests:
            error = stats.requests[-1]["error_type"]
            if error:
                stats.reason = "context_limit" if error == "context_length_exceeded" else "api_error"
    finally:
        for request in stats.requests:
            index = request["step"] - 1
            parsed = agent.actions[index] if index < len(agent.actions) else None
            request["parsed_action"] = type(parsed).__name__ if parsed and not request["error_type"] else None
        stats.steps = len(agent.actions)
        stats.parse_failures = agent.actions.count(None)
        stats.actions = [{k: v for k, v in event.items() if k not in ("action", "observation", "cwd")}
                         for event in env.events]
        write_json(task_dir / "result.json", {
            **result, "status": status, "uid": runtime.uid, **agent.get_trajectory(),
            "executed_actions": env.events,
        })
        if database.is_symlink() or not database.is_dir():
            database.unlink(missing_ok=True)
        workspace.rename(task_dir / "workspace")
        shutil.rmtree(runtime.root)


def run_local(args):
    run_start = (utc_now(), time.monotonic())
    tasks = [t for line in (DATA / "spider2-lite.jsonl").read_text().splitlines()
             if (t := json.loads(line))["instance_id"].startswith("local")]
    if args.ids:
        unknown = set(args.ids) - {t["instance_id"] for t in tasks}
        if unknown:
            raise ValueError(f"Unknown SQLite IDs: {sorted(unknown)}")
        tasks = [t for t in tasks if t["instance_id"] in args.ids]
    if min(args.workers, args.max_tokens, args.timeout, args.max_steps) < 1:
        raise ValueError("workers, max_tokens, max_steps and timeout must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        template = Path(tmp) / "runtime"
        template.mkdir()
        build_runtime(template)
        TaskRuntime(template, Path(tmp) / "check").check()
        return run_batch(args, tasks, output, template, run_start)


def run_batch(args, tasks, output, template, run_start=None):
    started_at, start = run_start or (utc_now(), time.monotonic())
    output.mkdir(mode=0o700)
    (output / "predictions").mkdir()
    (output / "tasks").mkdir()
    base_url = os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
    config = vars(args).copy()
    config.pop("top_p", None)
    write_json(output / "config.json", {**config, "output_dir": str(output),
               "endpoint": base_url + "/chat/completions", "ids": [t["instance_id"] for t in tasks]})
    print(output, flush=True)
    with OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                timeout=args.timeout, max_retries=0) as client:
        with ThreadPoolExecutor(args.workers) as pool:
            stats = [TaskStats(t) for t in tasks]
            futures = [pool.submit(run_task, task, args, client, output, template, item)
                       for task, item in zip(tasks, stats)]
            results = {}
            for future in tqdm(as_completed(futures), total=len(tasks), desc="SQLite tasks", unit="task"):
                row = future.result()
                results[row["instance_id"]] = row
            rows = [results[item.ident] for item in stats]
    failed = [row["instance_id"] for row in rows if row["termination"] != "submitted"]
    metrics = export(output, stats, rows)
    summary = {
        **metrics, "started_at": started_at, "ended_at": utc_now(), "wall_seconds": elapsed(start),
        "selected": len(tasks),
        "predictions": len(list((output / "predictions").glob("*.csv"))),
        "successful_tasks": len(tasks) - len(failed),
        "failed_ids": failed,
    }
    write_json(output / "summary.json", summary)
    print(f"SQLite: {len(rows)} tasks, {summary['totals']['requests']} API requests, "
          f"{summary['reported_tokens']['total_tokens']} reported tokens, "
          f"{summary['wall_seconds']:.1f}s elapsed. Details: {output / 'analysis'}")
    return int(bool(failed))
