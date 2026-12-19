"""Exercise the local runtime and official evaluator without a live LLM."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx
import local_sqlite as local
from run import config


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class MetricsTests(unittest.TestCase):
    def test_run(self):
        with tempfile.TemporaryDirectory(dir=local.DATA.parent) as tmp:
            base = Path(tmp)
            output = base / "run"
            template = base / "template"
            template.mkdir()
            local.build_runtime(template)
            local.TaskRuntime(template, base / "check").check()
            with patch("sys.argv", ["run.py", "--local-executor", "--workers", "2", "--max_steps", "2"]):
                args = config()
            tasks = [dict(instance_id=i, question=q, db="log", external_knowledge=None)
                     for i, q in [("local017", "mock_success"), ("local002", "mock_fail")]]
            events = iter([429, 'LOCAL_DB_SQL(file_path="log.sqlite", command="SELECT missing", output="direct")',
                           400, 'Terminate(output="42")'])

            def complete(**payload):
                ok = "mock_success" in str(payload["messages"][0])
                action = next(events) if ok else "unparseable"
                if isinstance(action, int):
                    response = httpx.Response(action, request=httpx.Request("POST", "http://localhost"))
                    raise local.APIStatusError("maximum context length", response=response, body=None)
                result = MagicMock()
                result.model_dump.return_value = {
                    "choices": [{"finish_reason": "stop" if ok else "length",
                                 "message": {"content": "Action: " + action}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                              "completion_tokens_details": {"reasoning_tokens": 3}} if ok else None}
                return result

            with patch("local_sqlite.OpenAI") as client:
                client.return_value.__enter__.return_value.chat.completions.create.side_effect = complete
                self.assertEqual(local.run_batch(args, tasks, output, template), 1)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["termination_counts"], {"submitted": 1, "step_limit": 1})
            self.assertEqual(summary["action_error_counts"], {"no_such_column": 1})
            self.assertEqual(summary["reported_tokens"]["total_tokens"], 30)
            self.assertEqual(summary["reported_token_details"], {"reasoning_tokens": 6, "cached_tokens": None})
            self.assertEqual(summary["responses_missing_tokens"]["total_tokens"], 2)
            self.assertIsNone(summary["mean_per_selected"]["total_tokens"])
            self.assertEqual(summary["mean_per_selected"]["steps"], 2)
            self.assertEqual(summary["totals"]["requests"], 6)
            self.assertEqual(summary["totals"]["steps"], 4)
            self.assertEqual(summary["totals"]["length_stops"], 2)
            self.assertGreater(summary["wall_seconds"], 0)
            first, second = read_csv(output / "analysis/tasks.csv")
            self.assertEqual((first["api_retries"], first["context_trims"]), ("1", "1"))
            self.assertEqual((second["total_tokens"], second["parse_failures"]), ("", "2"))
            self.assertGreater(float(first["elapsed_seconds"]), float(first["request_seconds"]))
            calls = read_csv(output / "analysis/requests.csv")
            self.assertEqual([c["step"] for c in calls[:4]], ["1", "1", "2", "2"])
            self.assertEqual(calls[1]["parsed_action"], "LOCAL_DB_SQL")
            self.assertEqual(len(read_csv(output / "analysis/actions.csv")), 2)
            # Inject a known match only after inference, in this temporary fixture.
            shutil.copy(local.DATA / "evaluation_suite/gold/exec_result/local017_a.csv",
                        output / "predictions/local017.csv")
            subprocess.run(["bash", local.DATA.parent / "eval_spider-agent-lite_sqlite.sh", output], check=True)
            scored = read_csv(output / "evaluation/tasks.csv")
            self.assertEqual([(r["submitted"], r["correct"]) for r in scored], [("1", "1"), ("0", "0")])


if __name__ == "__main__":
    unittest.main()
