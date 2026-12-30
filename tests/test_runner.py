import json
import tempfile
import unittest
from pathlib import Path

from atlantica_amb.providers import FixedProvider
from atlantica_amb.runner import run_cases
from atlantica_amb.schema import EvalCase


def make_cases():
    return [
        EvalCase.from_dict(
            {
                "id": "a",
                "task": "translation",
                "language": "darija",
                "script": "arabic",
                "prompt": "Translate: peace",
                "reference": "salam",
                "checks": {"must_include": ["salam"], "min_similarity": 0.5},
            }
        ),
        EvalCase.from_dict(
            {
                "id": "b",
                "task": "generation",
                "language": "darija",
                "script": "arabic",
                "prompt": "Write a greeting.",
                "rubric": ["Natural Darija", "Friendly"],
            }
        ),
    ]


class FailIfCalledProvider:
    name = "fixed"
    model = "fixed-v1"

    def complete(self, case):
        raise AssertionError("provider should not be called when resuming")


class UsageProvider:
    name = "usage"
    model = "usage-v1"

    def complete(self, case):
        self.last_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        }
        self.last_cost_usd = 0.001
        return "salam"


class RunnerTests(unittest.TestCase):
    def test_run_writes_results_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["pass"], 1)
            self.assertEqual(summary["manual"], 1)
            self.assertEqual(summary["fail"], 0)
            self.assertEqual(summary["error"], 0)
            self.assertEqual(summary["pass_rate"], 1.0)

            results_path = Path(tmp) / "results.jsonl"
            rows = [
                json.loads(line)
                for line in results_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([row["case_id"] for row in rows], ["a", "b"])
            self.assertEqual(rows[0]["score"]["passed"], True)
            self.assertIsNone(rows[1]["score"]["passed"])
            self.assertTrue(rows[1]["score"]["manual_review_required"])

            summary_file = json.loads(
                (Path(tmp) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary_file["manual_cases"], ["b"])
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["case_ids"], ["a", "b"])

    def test_refuses_to_overwrite_without_resume_or_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = FixedProvider({"a": "salam", "b": "salam"})
            run_cases(make_cases(), provider, tmp)
            with self.assertRaises(FileExistsError):
                run_cases(make_cases(), provider, tmp)

    def test_resume_skips_completed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            summary = run_cases(
                make_cases(),
                FailIfCalledProvider(),
                tmp,
                resume=True,
            )
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["error"], 0)
            self.assertEqual(summary["pass"], 1)
            self.assertEqual(summary["manual"], 1)

    def test_resume_rejects_a_different_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
            )
            with self.assertRaises(ValueError):
                run_cases(
                    make_cases(),
                    FixedProvider({"a": "salam", "b": "salam"}, model="other-model"),
                    tmp,
                    resume=True,
                )

    def test_force_replaces_an_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_cases(
                make_cases(),
                FixedProvider({"a": "wrong", "b": "wrong"}),
                tmp,
            )
            summary = run_cases(
                make_cases(),
                FixedProvider({"a": "salam", "b": "salam"}),
                tmp,
                force=True,
            )
            self.assertEqual(summary["pass"], 1)
            rows = (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)

    def test_provider_error_is_recorded_and_run_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                make_cases(),
                FixedProvider({"b": "salam"}),  # no output for "a"
                tmp,
            )
            self.assertEqual(summary["error"], 1)
            self.assertEqual(summary["pass"], 0)
            self.assertEqual(summary["manual"], 1)
            self.assertEqual(summary["error_cases"][0]["case_id"], "a")
            rows = (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)

    def test_records_usage_and_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(make_cases()[:1], UsageProvider(), tmp)
            self.assertEqual(summary["total_cost_usd"], 0.001)
            self.assertEqual(summary["total_tokens"], 30)
            self.assertEqual(summary["prompt_tokens"], 10)
            self.assertEqual(summary["completion_tokens"], 20)
            row = json.loads(
                (Path(tmp) / "results.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(row["usage"]["total_tokens"], 30)
            self.assertEqual(row["cost_usd"], 0.001)

    def test_by_script_groups_by_actual_script(self):
        cases = [
            EvalCase.from_dict(
                {
                    "id": "s-ar",
                    "task": "translation",
                    "language": "darija",
                    "script": "arabic",
                    "prompt": "p1",
                    "reference": "salam",
                    "checks": {"must_include": ["salam"]},
                }
            ),
            EvalCase.from_dict(
                {
                    "id": "s-tif",
                    "task": "translation",
                    "language": "tamazight",
                    "script": "tifinagh",
                    "prompt": "p2",
                    "reference": "ⴰⵣⵓⵍ",
                    "checks": {"must_include": ["ⴰⵣⵓⵍ"]},
                }
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(
                cases,
                FixedProvider({"s-ar": "salam", "s-tif": "ⴰⵣⵓⵍ"}),
                tmp,
            )
            self.assertNotIn("unknown", summary["by_script"])
            self.assertEqual(summary["by_script"]["arabic"]["pass"], 1)
            self.assertEqual(summary["by_script"]["tifinagh"]["pass"], 1)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([row["script"] for row in rows], ["arabic", "tifinagh"])

    def test_resume_retry_errors_and_preserve_manifest_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = run_cases(
                make_cases(),
                FixedProvider({"b": "salam"}),  # case "a" errors
                tmp,
            )
            self.assertEqual(first["error"], 1)
            # Resume with a filtered subset and retry_errors=True:
            # case "a" is retried and succeeds, while manifest retains ["a", "b"].
            resumed = run_cases(
                make_cases()[:1],
                FixedProvider({"a": "salam"}),
                tmp,
                resume=True,
                retry_errors=True,
            )
            self.assertEqual(resumed["error"], 0)
            self.assertEqual(resumed["pass"], 1)
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["case_ids"], ["a", "b"])
            self.assertEqual(manifest["case_count"], 2)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            # No duplicate rows for retried case "a"
            self.assertEqual(sorted(row["case_id"] for row in rows), ["a", "b"])
            a_row = next(row for row in rows if row["case_id"] == "a")
            self.assertIsNone(a_row["error"])
            self.assertTrue(a_row["score"]["passed"])


class ResumeSafetyTests(unittest.TestCase):
    def test_resume_drops_a_half_written_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = FixedProvider({"a": "salam", "b": "salam"})
            run_cases(make_cases(), provider, tmp)
            path = Path(tmp) / "results.jsonl"
            data = path.read_bytes()
            for cut in (len(data) - 40, len(data) - 1):
                path.write_bytes(data[:cut])
                summary = run_cases(make_cases(), provider, tmp, resume=True)
                self.assertEqual(summary["total"], 2)
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["case_id"] for row in rows], ["a", "b"])

    def test_resume_still_rejects_a_broken_line_in_the_middle(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = FixedProvider({"a": "salam", "b": "salam"})
            run_cases(make_cases(), provider, tmp)
            path = Path(tmp) / "results.jsonl"
            path.write_text("{broken\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "results.jsonl:1"):
                run_cases(make_cases(), provider, tmp, resume=True)

    def test_resume_rejects_a_changed_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = FixedProvider({"a": "salam", "b": "salam"})
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text("one", encoding="utf-8")
            out = Path(tmp) / "run"
            run_cases(make_cases(), provider, out, dataset_path=dataset)
            run_cases(make_cases(), provider, out, dataset_path=dataset, resume=True)
            dataset.write_text("two", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                run_cases(make_cases(), provider, out, dataset_path=dataset, resume=True)

    def test_settings_are_recorded_and_compared_on_resume(self):
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider

        def provider(**overrides):
            options = {"model": "m", "base_url": "https://user:pw@x.example/v1?k=1", "api_key": "secret-key"}
            return OpenAICompatibleProvider(**{**options, **overrides})

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            OpenAICompatibleProvider, "complete", return_value="salam"
        ):
            run_cases(make_cases(), provider(max_tokens=99), tmp)
            text = (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("secret-key", text)
            self.assertNotIn("pw", text)
            settings = json.loads(text)["settings"]
            self.assertEqual(settings["base_url"], "https://x.example/v1")
            self.assertEqual((settings["temperature"], settings["max_tokens"]), (0.0, 99))

            run_cases(make_cases(), provider(max_tokens=99), tmp, resume=True)
            with self.assertRaisesRegex(ValueError, "max_tokens, temperature"):
                run_cases(make_cases(), provider(temperature=0.7), tmp, resume=True)


class _FakeHTTPResponse:
    def __init__(
        self,
        status: int = 200,
        body: bytes | str = b"",
        headers: dict[str, str] | None = None,
        will_close: bool = False,
    ) -> None:
        self.status = status
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self._headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.will_close = will_close

    def read(self) -> bytes:
        return self._body

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self._headers.get(name.lower(), default)


class RetryTests(unittest.TestCase):
    def _complete(self, *events, random_val: float = 1.0):
        """Run provider.complete() against scripted HTTP events; return answer and sleeps."""
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider

        ok_resp = _FakeHTTPResponse(
            200, json.dumps({"choices": [{"message": {"content": "salam"}}]})
        )
        queue = list(events) + [ok_resp]

        class _FakeConn:
            def __init__(self, host, port=None, timeout=None):
                self.closed = False

            def request(self, method, target, body=None, headers=None):
                item = queue.pop(0)
                if isinstance(item, BaseException):
                    raise item
                self._next_resp = item

            def getresponse(self):
                return self._next_resp

            def close(self):
                self.closed = True

        with (
            mock.patch("atlantica_amb.providers.http.client.HTTPConnection", _FakeConn),
            mock.patch("atlantica_amb.providers.random.random", return_value=random_val),
            mock.patch("atlantica_amb.providers.time.sleep") as sleep,
        ):
            answer = OpenAICompatibleProvider(model="m", base_url="http://x/v1").complete(make_cases()[0])
        return answer, [call.args[0] for call in sleep.call_args_list]

    def _http_error(self, retry_after: str | None = None, status: int = 429):
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        return _FakeHTTPResponse(status, "slow down", headers=headers)

    def test_retry_after_is_honoured_and_capped(self):
        self.assertEqual(self._complete(self._http_error("7")), ("salam", [7.0]))
        self.assertEqual(self._complete(self._http_error("9999")), ("salam", [120.0]))
        self.assertEqual(self._complete(self._http_error("soon")), ("salam", [1.0]))

    def test_retry_after_accepts_a_date(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime

        when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        _, waits = self._complete(self._http_error(when))
        self.assertTrue(25 < waits[0] <= 30, waits)

    def test_retry_backoff_applies_equal_jitter(self):
        # random() == 0.0 -> 0.5 * base; random() == 1.0 -> 1.0 * base
        _, low = self._complete(self._http_error(), self._http_error(), random_val=0.0)
        _, high = self._complete(self._http_error(), self._http_error(), random_val=1.0)
        self.assertEqual(low, [0.5, 1.0])
        self.assertEqual(high, [1.0, 2.0])

    def test_timeouts_are_retried_but_a_refused_connection_is_not(self):
        import http.client

        from atlantica_amb.providers import ProviderError

        self.assertEqual(
            self._complete(TimeoutError(), http.client.RemoteDisconnected("closed")),
            ("salam", [1.0, 2.0]),
        )
        with self.assertRaisesRegex(ProviderError, "timed out"):
            self._complete(TimeoutError(), TimeoutError(), TimeoutError())
        with self.assertRaisesRegex(ProviderError, "could not reach"):
            self._complete(ConnectionRefusedError("refused"))


class ReasoningAndExtraBodyTests(unittest.TestCase):
    def test_strip_reasoning_blocks(self) -> None:
        from atlantica_amb.providers import strip_reasoning

        self.assertEqual(strip_reasoning("<think>\nhmm\n</think>\n\nبغيت نمشي"), "بغيت نمشي")
        self.assertEqual(strip_reasoning("<|channel>thought\n<channel|>salam"), "salam")
        self.assertEqual(strip_reasoning("no reasoning here"), "no reasoning here")
        # Only a leading block is removed.
        self.assertEqual(strip_reasoning("a <think>x</think>"), "a <think>x</think>")
        # Truncated unclosed reasoning blocks are stripped too.
        self.assertEqual(strip_reasoning("<think>\ntruncated reasoning without close"), "")
        self.assertEqual(strip_reasoning("  <|channel>thought\ntruncated gemma"), "")

    def test_extra_body_and_user_agent_header(self) -> None:
        import json as _json
        from unittest import mock

        from atlantica_amb.providers import DEFAULT_USER_AGENT, OpenAICompatibleProvider
        from atlantica_amb.schema import EvalCase

        sent = {}
        headers = {}

        class _CaptureConn:
            def __init__(self, host, port=None, timeout=None):
                pass

            def request(self, method, target, body=None, headers=None):
                sent.update(_json.loads(body.decode()))
                if headers:
                    headers_out.update(headers)

            def getresponse(self):
                return _FakeHTTPResponse(
                    200, _json.dumps({"choices": [{"message": {"content": None}}]})
                )

            def close(self):
                pass

        headers_out = headers
        provider = OpenAICompatibleProvider(
            model="m", base_url="http://x/v1", max_tokens=5,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 999},
        )
        case = EvalCase.from_dict({"id": "c1", "task": "translation", "language": "darija",
                                   "prompt": "p", "reference": "r"})
        with mock.patch("atlantica_amb.providers.http.client.HTTPConnection", _CaptureConn):
            out = provider.complete(case)
        self.assertEqual(out, "")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent["max_tokens"], 5)
        self.assertEqual(headers.get("User-Agent"), DEFAULT_USER_AGENT)
        self.assertEqual(headers.get("Connection"), "keep-alive")

    def test_retries_on_transient_429_and_503(self) -> None:
        import json as _json
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider, ProviderError
        from atlantica_amb.schema import EvalCase

        case = EvalCase.from_dict(
            {
                "id": "c1",
                "task": "translation",
                "language": "darija",
                "prompt": "p",
                "reference": "r",
            }
        )

        calls = {"count": 0}
        sleeps: list[float] = []

        class _FlakyConn:
            def __init__(self, host, port=None, timeout=None):
                pass

            def request(self, method, target, body=None, headers=None):
                calls["count"] += 1

            def getresponse(self):
                if calls["count"] == 1:
                    return _FakeHTTPResponse(429, "rate limit")
                if calls["count"] == 2:
                    return _FakeHTTPResponse(503, "unavailable")
                return _FakeHTTPResponse(
                    200, _json.dumps({"choices": [{"message": {"content": "salam"}}]})
                )

            def close(self):
                pass

        provider = OpenAICompatibleProvider(
            model="m", base_url="http://x/v1", max_retries=2, retry_backoff_seconds=0.5
        )
        with (
            mock.patch("atlantica_amb.providers.http.client.HTTPConnection", _FlakyConn),
            mock.patch("atlantica_amb.providers.random.random", return_value=1.0),
            mock.patch("atlantica_amb.providers.time.sleep", sleeps.append),
        ):
            out = provider.complete(case)
        self.assertEqual(out, "salam")
        self.assertEqual(calls["count"], 3)
        self.assertEqual(sleeps, [0.5, 1.0])

        # Non-retryable 400 fails immediately without retrying.
        bad_calls = {"count": 0}

        class _BadConn:
            def __init__(self, host, port=None, timeout=None):
                pass

            def request(self, method, target, body=None, headers=None):
                bad_calls["count"] += 1

            def getresponse(self):
                return _FakeHTTPResponse(400, "bad")

            def close(self):
                pass

        provider.close()
        with (
            mock.patch("atlantica_amb.providers.http.client.HTTPConnection", _BadConn),
            mock.patch("atlantica_amb.providers.time.sleep"),
        ):
            with self.assertRaises(ProviderError):
                provider.complete(case)
        self.assertEqual(bad_calls["count"], 1)

    def test_keep_alive_reuses_and_closes_connection(self) -> None:
        from unittest import mock

        from atlantica_amb.providers import OpenAICompatibleProvider
        from atlantica_amb.schema import EvalCase

        created = []

        class _PoolConn:
            def __init__(self, host, port=None, timeout=None):
                self.requests = 0
                self.closed = False
                created.append(self)

            def request(self, method, target, body=None, headers=None):
                self.requests += 1

            def getresponse(self):
                return _FakeHTTPResponse(
                    200, json.dumps({"choices": [{"message": {"content": "ok"}}]})
                )

            def close(self):
                self.closed = True

        case = EvalCase.from_dict(
            {"id": "c1", "task": "translation", "language": "darija", "prompt": "p", "reference": "r"}
        )
        with mock.patch("atlantica_amb.providers.http.client.HTTPConnection", _PoolConn):
            with OpenAICompatibleProvider(model="m", base_url="http://x/v1") as provider:
                self.assertEqual(provider.complete(case), "ok")
                self.assertEqual(provider.complete(case), "ok")
                self.assertEqual(len(created), 1)
                self.assertEqual(created[0].requests, 2)
                self.assertFalse(created[0].closed)
        self.assertTrue(created[0].closed)

    def test_provider_error_redacts_urls(self) -> None:
        from atlantica_amb.providers import ProviderError, redact_urls, sanitize_url

        self.assertEqual(
            sanitize_url("https://user:secret@api.example.com/v1/chat?api_key=abc#frag"),
            "https://api.example.com/v1/chat",
        )
        self.assertEqual(sanitize_url("http://localhost:8000/v1"), "<redacted-internal-url>")
        self.assertEqual(sanitize_url("http://127.0.0.1:8000/v1"), "<redacted-internal-url>")
        self.assertEqual(sanitize_url("http://10.0.0.5:8000/v1"), "<redacted-internal-url>")
        self.assertEqual(sanitize_url("http://vllm.internal/v1"), "<redacted-internal-url>")

        err = ProviderError(
            "HTTP 500 from https://tok:pw@api.example.com/v1?key=123 and http://127.0.0.1:8000/v1."
        )
        msg = str(err)
        self.assertNotIn("tok", msg)
        self.assertNotIn("pw", msg)
        self.assertNotIn("key=123", msg)
        self.assertNotIn("127.0.0.1", msg)
        self.assertIn("https://api.example.com/v1", msg)
        self.assertIn("<redacted-internal-url>.", msg)
        self.assertEqual(redact_urls("plain message"), "plain message")


class HybridAndRescoreTests(unittest.TestCase):
    def test_hybrid_pass_rate_uses_auto_check_denominator(self) -> None:
        cases = [
            EvalCase.from_dict(
                {
                    "id": "h1",
                    "task": "translation",
                    "language": "tamazight",
                    "prompt": "p1",
                    "reference": "azul",
                    "rubric": ["Natural Tamazight"],
                    "checks": {"must_include": ["azul"]},
                }
            ),
            EvalCase.from_dict(
                {
                    "id": "h2",
                    "task": "translation",
                    "language": "tamazight",
                    "prompt": "p2",
                    "reference": "aman",
                    "rubric": ["Natural Tamazight"],
                    "checks": {"must_include": ["aman"]},
                }
            ),
            EvalCase.from_dict(
                {
                    "id": "h3",
                    "task": "generation",
                    "language": "tamazight",
                    "prompt": "p3",
                    "rubric": ["Open-ended rubric only"],
                }
            ),
        ]
        provider = FixedProvider({"h1": "azul", "h2": "wrong", "h3": "something"})
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_cases(cases, provider, tmp)
        # h1 passed auto-checks (but needs manual review), h2 failed auto-checks, h3 has no auto-checks.
        self.assertEqual(summary["pass"], 0)
        self.assertEqual(summary["fail"], 1)
        self.assertEqual(summary["manual"], 2)
        self.assertEqual(summary["auto_pass"], 1)
        self.assertEqual(summary["auto_total"], 2)
        self.assertEqual(summary["pass_rate"], 0.5)
        self.assertEqual(summary["by_task"]["translation"]["auto_pass"], 1)
        self.assertEqual(summary["by_task"]["translation"]["auto_total"], 2)
        self.assertEqual(summary["by_task"]["generation"]["auto_total"], 0)

    def test_filtered_resume_preserves_full_summary_and_manifest(self) -> None:
        cases = make_cases()
        ids = [c.id for c in cases]
        with tempfile.TemporaryDirectory() as tmp:
            first = run_cases(
                cases,
                FixedProvider({ids[0]: "salam", ids[1]: "nope"}),
                tmp,
            )
            self.assertEqual(first["total"], len(cases))

            # Resume with a filtered subset of only [cases[1]] (e.g. --task / --language / --limit)
            resumed = run_cases(
                [cases[1]],
                FixedProvider({ids[1]: "salam"}),
                tmp,
                resume=True,
            )
            self.assertEqual(resumed["total"], len(cases))
            manifest = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["case_ids"], ids)
            self.assertEqual(manifest["case_count"], len(cases))
            saved_summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_summary["total"], len(cases))

    def test_rescore_run_and_cli(self) -> None:
        from atlantica_amb.cli import main
        from atlantica_amb.runner import rescore_run

        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            case_raw = {
                "id": "c1",
                "task": "translation",
                "language": "darija",
                "prompt": "p",
                "reference": "salam",
                "checks": {"must_include": ["salam"]},
            }
            dataset.write_text(json.dumps(case_raw) + "\n", encoding="utf-8")

            run_dir = Path(tmp) / "run"
            from atlantica_amb.dataset import load_cases

            summary1 = run_cases(
                load_cases(dataset),
                FixedProvider({"c1": "marhaba"}),
                run_dir,
                dataset_path=dataset,
            )
            self.assertEqual(summary1["fail"], 1)
            self.assertEqual(summary1["pass"], 0)

            # Update dataset criteria so the saved raw output now passes on rescore.
            case_raw["checks"] = {"must_include": ["marhaba"]}
            dataset.write_text(json.dumps(case_raw) + "\n", encoding="utf-8")

            out_dir = Path(tmp) / "rescored"
            summary2 = rescore_run(run_dir, out_dir=out_dir)
            self.assertEqual(summary2["pass"], 1)
            self.assertEqual(summary2["fail"], 0)
            self.assertEqual(summary2["rescored_cases"], 1)
            # Original run directory untouched when --out is given.
            orig_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(orig_summary["fail"], 1)

            # In-place rescore via CLI.
            rc = main(["rescore", str(run_dir)])
            self.assertEqual(rc, 0)
            updated_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_summary["pass"], 1)
            self.assertEqual(updated_summary["fail"], 0)


class ConcurrencyTests(unittest.TestCase):
    def test_concurrent_run_matches_sequential(self) -> None:
        import tempfile

        from atlantica_amb.providers import MockProvider
        from atlantica_amb.runner import run_cases
        from atlantica_amb.schema import EvalCase

        cases = [EvalCase.from_dict({"id": f"c{i}", "task": "translation", "language": "darija",
                                     "prompt": f"p{i}", "reference": f"r{i}",
                                     "checks": {"must_include": [f"r{i}"]}}) for i in range(25)]
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            seq = run_cases(cases, MockProvider(), a)
            par = run_cases(cases, MockProvider(), b, concurrency=8, provider_factory=MockProvider)
            self.assertEqual(seq["pass"], par["pass"])
            self.assertEqual(seq["total"], par["total"])
            import json as _json
            with open(f"{b}/results.jsonl", encoding="utf-8") as handle:
                rows = [_json.loads(line) for line in handle]
            self.assertEqual(sorted(r["case_id"] for r in rows), sorted(c.id for c in cases))


if __name__ == "__main__":
    unittest.main()
