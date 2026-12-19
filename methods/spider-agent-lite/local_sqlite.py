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

    def step(self, action):
        event = {"action": str(action), "cwd": self.cwd}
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
            obs = "Action execution time exceeded!"
        except Exception as exc:
            obs = f"Error executing action: {exc}"
        if len(obs) > 40000:
            obs = obs[:40000] + "\n[Observation too long, truncated; Try other commands to get the left part.]"
        self.events.append({**event, "observation": obs, "done": done})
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
                if sum(len(chunk) for chunk in rows) == 0:
                    raise ValueError("CSV contains only a header")
            shutil.copyfile(source, tmp)
        else:
            with tmp.open("w", newline="") as stream:
                csv.writer(stream).writerows([["output"], [value]])
        tmp.replace(prediction)
    finally:
        tmp.unlink(missing_ok=True)


def context_exceeded(exc):
    # vLLM may return a numeric code and identify the context error only in text.
    if exc.status_code not in (400, 413, 422):
        return False
    message = str(exc).lower()
    return (exc.code == "context_length_exceeded" or "context_length_exceeded" in message
            or "maximum context length" in message or "context length exceeded" in message)


def run_task(task, args, client, output, template):
    ident = task["instance_id"]
    task_dir = output / "tasks" / ident
    task_dir.mkdir(mode=0o700)
    runtime = TaskRuntime(template, task_dir / ".root")
    workspace = runtime.workspace
    requests = task_dir / "requests"
    requests.mkdir()
    usages = []
    database = workspace / (task["db"] + ".sqlite")

    def call_local(payload):
        # Retry the identical payload. Only PromptAgent may trim the history.
        for attempt in range(args.api_retries + 1):
            try:
                return call_once(payload)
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
                time.sleep(delay)

    def call_once(payload):
        payload = dict(payload, stop=["Observation:", "\n\n\n\n", "\n \n \n"])
        extra = {}
        if args.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking == "true"}
        record = {"request": {**payload, **extra}, "response": None, "usage": None}
        path = requests / f"{len(usages) + 1:03}.json"
        write_json(path, record)
        started = time.monotonic()
        try:
            completion = client.chat.completions.create(**payload, extra_body=extra)
            result = completion.model_dump(mode="json", exclude_unset=True)
            record.update(response=result, usage=result.get("usage"))
            message = result["choices"][0]["message"]
            text = message["content"] or ""
            return True, re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except APIStatusError as exc:
            record.update(error=str(exc), response=exc.response.text)
            if context_exceeded(exc):
                return False, "context_length_exceeded"
            raise
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            usages.append(record["usage"])
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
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
        done, answer = agent.run()
        result.update(finished=done, result=answer)
        prediction = output / "predictions" / (ident + ".csv")
        if not done or not answer.strip():
            raise ValueError("Agent did not terminate with an answer")
        write_submission(workspace, answer, prediction)
        status = "ok"
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        write_json(task_dir / "result.json", {
            **result, "status": status, "uid": runtime.uid, **agent.get_trajectory(),
            "executed_actions": env.events,
        })
        if database.is_symlink() or not database.is_dir():
            database.unlink(missing_ok=True)
        workspace.rename(task_dir / "workspace")
        shutil.rmtree(runtime.root)
    return status, usages


def run_local(args):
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
        return run_batch(args, tasks, output, template)


def run_batch(args, tasks, output, template):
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
            futures = {pool.submit(run_task, task, args, client, output, template): task["instance_id"]
                       for task in tasks}
            results = {}
            for future in tqdm(as_completed(futures), total=len(tasks), desc="SQLite tasks", unit="task"):
                ident = futures[future]
                try:
                    results[ident] = future.result()
                except Exception as exc:
                    # A setup/cleanup error must not discard the other tasks' results.
                    task_dir = output / "tasks" / ident
                    task_dir.mkdir(exist_ok=True)
                    (output / "predictions" / (ident + ".csv")).unlink(missing_ok=True)
                    write_json(task_dir / "runtime_error.json", {"error": str(exc)})
                    results[ident] = ("error", [])
    usages = [usage for _, samples in results.values() for usage in samples if usage is not None]
    failed = [t["instance_id"] for t in tasks if results[t["instance_id"]][0] != "ok"]
    totals = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [u[key] for u in usages if isinstance(u.get(key), int)]
        totals[key] = sum(values) if values else None
    write_json(output / "summary.json", {
        "selected": len(tasks),
        "predictions": len(list((output / "predictions").glob("*.csv"))),
        "successful_tasks": len(tasks) - len(failed),
        "failed_ids": failed,
        "responses_with_usage": len(usages),
        "reported_tokens": totals,
    })
    return int(bool(failed))
