"""Reuse and explicit heading contracts, with invented input and no model calls."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev

ROOT = Path(ev.__file__).resolve().parent
PRE_SPLIT_SHA256 = "85f82b7a2789e910a5add896ea3e26e8809b109936df787e01479a569543f209"
NON_EQUIVALENT_SHA256 = "bfec7f7277045084295c6a3f5d32a8758af4c58c8dca04ca5ab100fe945f435c"


class Reuse(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key_path = self.root / "key.json"
        self.store = self.root / "store"
        self.store.mkdir()

    def invoke(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["evaluate.py", *map(str, argv)]), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = ev.main()
            except SystemExit as error:
                code = error.code
        return code, stdout.getvalue(), stderr.getvalue()

    def find(self, requested, stored, *extra):
        self.key_path.write_text(json.dumps({"reuse_key": requested}))
        manifest = self.store / "nested" / "arm.manifest.json"
        manifest.parent.mkdir(exist_ok=True)
        manifest.write_text(json.dumps({"label": "arm", "reuse_key": stored}))
        return manifest, self.invoke("find-reuse", "--key", self.key_path,
                                     "--store", self.store, *extra)

    def test_scorer_edit_preserves_generation_key(self):
        for name in ("evaluate.py", "generate.py"):
            if (ROOT / name).exists():
                shutil.copyfile(ROOT / name, self.root / name)
        server = self.root / "server"
        server.write_text(f"#!{sys.executable}\nprint('version: fake')\n")
        server.chmod(0o755)
        model, request = self.root / "model.gguf", self.root / "request.json"
        model.write_bytes(b"fake model")
        request.write_text(json.dumps({"label": "case", "maxTokens": 20, "grammar": None,
                                       "messages": [{"role": "user", "content": "Invented meeting"}]}))
        argv = [sys.executable, "-B", str(self.root / "evaluate.py"), "run", "--key-only",
                "--request-file", str(request), "--intent", "chat", "--server", str(server),
                "--model", str(model), "--label", "arm", "--out", str(self.root / "out"),
                "--n-ctx", "4096", "--batch", "512", "--swa-full", "off", "--temperature", "0.7",
                "--top-p", "0.8", "--top-k", "20", "--presence-penalty", "1.5"]
        before = json.loads(subprocess.check_output(argv, text=True))
        scorer = self.root / "evaluate.py"
        scorer.write_text(scorer.read_text() + "\n# A scoring-only no-op edit.\n")
        after = json.loads(subprocess.check_output(argv, text=True))
        self.assertEqual(before, after, "scorer edits must not invalidate stored generation")
        key = before["reuse_key"]
        self.assertIn("generation_code_sha256", key)
        self.assertNotIn("evaluate_py_sha256", key)
        self.assertEqual(before["schema_version"], 2)
        self.assertFalse((self.root / "out").exists(), "key-only must not start a run")
        generator = self.root / "generate.py"
        generator.write_text(generator.read_text() + "\n# A generation edit.\n")
        changed = json.loads(subprocess.check_output(argv, text=True))
        self.assertNotEqual(key["generation_code_sha256"], changed["reuse_key"]["generation_code_sha256"])
        # A future generation edit must not inherit the historical equivalence mapping.
        legacy = {name: value for name, value in key.items() if name != "generation_code_sha256"}
        legacy["evaluate_py_sha256"] = PRE_SPLIT_SHA256
        (self.store / "old.manifest.json").write_text(json.dumps({"reuse_key": legacy}))
        self.key_path.write_text(json.dumps(changed))
        found = subprocess.run([sys.executable, "-B", str(self.root / "evaluate.py"), "find-reuse",
                                "--key", str(self.key_path), "--store", str(self.store)],
                               capture_output=True, text=True)
        self.assertEqual((found.returncode, found.stdout, found.stderr), (1, "", ""))

    def test_find_exact_match_recursive_across_stores(self):
        key = {"generation_code_sha256": "a" * 64, "seed": 123}
        second = self.root / "second"
        second.mkdir()
        other = second / "other.manifest.json"
        other.write_text(json.dumps({"reuse_key": key}))
        manifest, result = self.find(key, key, "--store", second)
        self.assertEqual(result, (0, f"{manifest}\n{other}\n", ""))

    def test_find_no_match_checks_the_full_key(self):
        key = {"generation_code_sha256": "a" * 64, "sampler_settings": {"seed": 123}}
        _, result = self.find(key, {**key, "sampler_settings": {"seed": 124}})
        self.assertEqual(result, (1, "", ""))

    def test_find_legacy_equivalent_match_and_all_remaining_fields(self):
        table = getattr(ev, "LEGACY_GENERATION_EQUIVALENTS", {})
        self.assertIn(PRE_SPLIT_SHA256, table, "the current pre-split blob needs an audited mapping")
        key = {"generation_code_sha256": table[PRE_SPLIT_SHA256], "seed": 123}
        stored = {"evaluate_py_sha256": PRE_SPLIT_SHA256, "seed": 123}
        manifest, result = self.find(key, stored)
        self.assertEqual(result, (0, f"{manifest}\n", ""))
        for field, value in (("seed", 124), ("extra", None)):
            with self.subTest(field=field):
                _, result = self.find(key, {**stored, field: value})
                self.assertEqual(result, (1, "", ""))

    def test_find_refuses_non_equivalent_and_unknown_legacy_hashes(self):
        table = ev.LEGACY_GENERATION_EQUIVALENTS
        self.assertNotIn(NON_EQUIVALENT_SHA256, table)
        key = {"generation_code_sha256": table[PRE_SPLIT_SHA256], "seed": 123}
        for digest in (NON_EQUIVALENT_SHA256, "0" * 64):
            with self.subTest(digest=digest):
                _, result = self.find(key, {"evaluate_py_sha256": digest, "seed": 123})
                self.assertEqual(result, (1, "", ""))

    def test_legacy_mapping_is_pinned_and_checks_the_requesting_generation_hash(self):
        stored = {"evaluate_py_sha256": PRE_SPLIT_SHA256, "seed": 123}
        _, result = self.find({"generation_code_sha256": "0" * 64, "seed": 123}, stored)
        self.assertEqual(result, (1, "", ""))
        # Exact equality also works when the requested manifest uses the old schema.
        manifest, result = self.find(stored, stored)
        self.assertEqual(result, (0, f"{manifest}\n", ""))

    def test_generation_and_scorer_intent_metadata_agree(self):
        generator = sys.modules[ev.command_run.__module__]
        expected = {name: {key: value for key, value in spec.items() if key in ("kind", "legacy")}
                    for name, spec in ev.INTENTS.items()}
        self.assertEqual(generator.INTENTS, expected)

    def test_find_does_not_ignore_malformed_stored_manifests(self):
        key = {"generation_code_sha256": "a" * 64, "seed": 123}
        self.find(key, key)
        (self.store / "broken.manifest.json").write_text("not json")
        code, stdout, stderr = self.invoke("find-reuse", "--key", self.key_path, "--store", self.store)
        self.assertEqual((code, stdout), (2, ""))
        self.assertTrue(stderr)

    def test_find_errors_exit_two_without_stdout(self):
        for content in ("not json", "[]", '{"reuse_key": []}'):
            with self.subTest(content=content):
                self.key_path.write_text(content)
                code, stdout, stderr = self.invoke("find-reuse", "--key", self.key_path, "--store", self.store)
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertTrue(stderr)
        self.key_path.write_text('{"reuse_key": {"seed": 123}}')
        code, stdout, stderr = self.invoke("find-reuse", "--key", self.key_path,
                                           "--store", self.root / "missing")
        self.assertEqual((code, stdout), (2, ""))
        self.assertTrue(stderr)


class ExplicitHeadings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text('Use the sections "Overview" and "Key Points" in the recap.\n## Decoy\n')
        self.transcript = self.root / "transcript.txt"
        self.transcript.write_text("Das Team hat den Plan besprochen und wird die Ergebnisse morgen prüfen.")
        self.headings = self.root / "headings.json"
        self.results = self.root / "arm.runs.jsonl"

    def score(self, intent="summary", headings=("Overview", "Key Points"), *, translated=True,
              headings_file=True, content=None, file_intent=None):
        self.headings.write_text(json.dumps({"intent": file_intent or intent, "headings": list(headings)}))
        body = "## Overview\nDas Team hat den Plan besprochen.\n## Key Points\nWir werden morgen die Ergebnisse prüfen."
        if content is None:
            content = json.dumps({"title": "Besprechung", "recap_markdown": body, "user_todos": []}) if intent == "summary" else "# Besprechung\n" + body
        record = {"label": "arm", "intent": intent, "content": content, "finish": "stop",
                  "grammar": "on" if intent == "summary" else "off", "reasoning_chars": 0,
                  "transcript_sha256": ev._sha256_text(self.transcript.read_text())}
        self.results.write_text(json.dumps(record) + "\n")
        args = ev.build_parser().parse_args(["score", "--prompt-file", str(self.prompt),
                   "--transcript", str(self.transcript), str(self.results)])
        # Use the existing command seam so RED is a scoring assertion, not a missing-flag error.
        args.headings_file = str(self.headings) if headings_file else None
        args.translated_headings = translated
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(ev, "build_parser") as parser, \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            parser.return_value.parse_args.return_value = args
            code = ev.main()
        return code, json.loads(stdout.getvalue()) if stdout.getvalue() else None, stderr.getvalue()

    def test_explicit_english_headings_fail_and_translated_headings_pass(self):
        for intent in ("summary", "notes"):
            with self.subTest(intent=intent):
                code, output, _ = self.score(intent)
                self.assertEqual(code, 0)
                row = output["runs"][0]
                self.assertEqual(row["untranslated_headings"], ["Overview", "Key Points"])
                self.assertTrue(row["structurally_bad"])
                self.assertEqual(row["required_sections_source"], "headings_file")
                translated = self.results.read_text().replace("Overview", "Überblick").replace("Key Points", "Kernpunkte")
                content = json.loads(translated)["content"]
                code, output, _ = self.score(intent, content=content)
                row = output["runs"][0]
                self.assertEqual(row["untranslated_headings"], [])
                self.assertFalse(row["structurally_bad"])
                self.assertTrue(row["usable"])
                content = content.replace("Überblick", "overview").replace("Kernpunkte", "KEY POINTS")
                _, output, _ = self.score(intent, content=content)
                self.assertEqual(output["runs"][0]["untranslated_headings"], ["overview", "KEY POINTS"])

    def test_file_is_the_sole_required_section_source(self):
        for intent in ("summary", "notes"):
            with self.subTest(intent=intent):
                _, output, _ = self.score(intent, headings=("Overview", "Key Points", "Action Items"), translated=False)
                row = output["runs"][0]
                self.assertEqual(row["missing_sections"], ["Action Items"])
                self.assertEqual(row["required_sections_source"], "headings_file")
                if intent == "notes":
                    self.assertTrue(row["structurally_bad"])

    def test_intent_mismatch_exits_two(self):
        code, output, error = self.score(file_intent="notes")
        self.assertEqual((code, output), (2, None))
        self.assertIn("intent", error)
        self.assertIn("summary", error)
        self.assertIn("notes", error)

    def test_absent_flag_preserves_prompt_heading_checks(self):
        for intent in ("summary", "notes"):
            with self.subTest(intent=intent):
                _, output, _ = self.score(intent, headings_file=False)
                row = output["runs"][0]
                self.assertEqual(row["untranslated_headings"], [])
                self.assertFalse(row["structurally_bad"])
                if intent == "summary":
                    self.assertNotIn("required_sections_source", row)
                else:
                    self.assertEqual(row["required_sections_source"], "prompt")
                _, output, _ = self.score(intent, headings_file=False, translated=False)
                self.assertEqual(output["runs"][0]["missing_sections"], ["Decoy"])

    def test_translated_notes_require_the_explicit_section_count(self):
        content = "# Besprechung\n## Überblick\nDas Team wird den Plan morgen prüfen."
        _, output, _ = self.score("notes", content=content)
        self.assertTrue(output["runs"][0]["structurally_bad"])
        self.assertEqual(output["runs"][0]["untranslated_headings"], [])
        _, output, _ = self.score("notes", headings=(), content=content)
        self.assertFalse(output["runs"][0]["structurally_bad"])
        self.assertEqual(output["runs"][0]["required_sections_source"], "headings_file")

    def test_invalid_heading_contracts_exit_two(self):
        self.score()
        args = ev.build_parser().parse_args(["score", "--headings-file", str(self.headings),
                    "--prompt-file", str(self.prompt), "--transcript", str(self.transcript), str(self.results)])
        for contract in ([], {}, {"intent": "chat", "headings": []},
                         {"intent": "summary", "headings": "Overview"},
                         {"intent": "summary", "headings": [42]},
                         {"intent": "summary", "headings": [" "]},
                         {"intent": "summary", "headings": [], "extra": True}):
            with self.subTest(contract=contract):
                self.headings.write_text(json.dumps(contract))
                stderr = io.StringIO()
                with mock.patch.object(ev, "build_parser") as parser, contextlib.redirect_stderr(stderr):
                    parser.return_value.parse_args.return_value = args
                    self.assertEqual(ev.main(), 2)
                self.assertIn("--headings-file", stderr.getvalue())

    def test_headings_contract_also_applies_to_exact_requests(self):
        self.score()
        request = self.root / "request.json"
        messages = [{"role": "system", "content": self.prompt.read_text()},
                    {"role": "user", "content": self.transcript.read_text()}]
        request.write_text(json.dumps({"label": "case", "maxTokens": 100, "grammar": None, "messages": messages}))
        record = json.loads(self.results.read_text())
        record.update(input_mode="request_file", case_label="case", request_messages=messages,
                      prompt_sha256=ev._sha256_text(request.read_text()))
        self.results.write_text(json.dumps(record))
        args = ev.build_parser().parse_args(["score", "--headings-file", str(self.headings),
                    "--translated-headings", "--request-file", str(request), str(self.results)])
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(ev.command_score(args), 0)
        row = json.loads(stdout.getvalue())["runs"][0]
        self.assertEqual(row["untranslated_headings"], ["Overview", "Key Points"])
        self.assertTrue(row["structurally_bad"])
        # An empty contract must not fall back to the prompt's standalone Decoy.
        self.headings.write_text('{"intent": "summary", "headings": []}')
        args.translated_headings = False
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ev.command_score(args)
        self.assertEqual(json.loads(stdout.getvalue())["runs"][0]["missing_sections"], [])

    def test_headings_file_cli_flag(self):
        args = ev.build_parser().parse_args(["score", "--headings-file", str(self.headings), "arm.runs.jsonl"])
        self.assertEqual(args.headings_file, str(self.headings))


class ExpectLanguageHeadings(unittest.TestCase):
    PROMPT = ("Write the summary for the user and use these sections in the order that they are given.\n"
              "## Overview\n## Key Points\n")
    TRANSLATED = "## Überblick\nDas Team hat den Plan besprochen.\n## Kernpunkte\nWir prüfen morgen die Ergebnisse.\n"
    COPIED = "## Overview\nDas Team hat den Plan besprochen.\n## Kernpunkte\nWir prüfen morgen die Ergebnisse.\n"

    def untranslated(self, text, headings=None):
        return ev.check_output("chat", text, prompt=self.PROMPT, expect_language="de",
                               headings=headings)["untranslated_headings"]

    def test_translated_headings_pass_with_expect_language(self):
        self.assertEqual(self.untranslated(self.TRANSLATED), [])
        self.assertEqual(self.untranslated(self.TRANSLATED, ["Overview", "Key Points"]), [])

    def test_copied_heading_still_flagged_with_expect_language(self):
        self.assertEqual(self.untranslated(self.COPIED), ["Overview"])
        self.assertEqual(self.untranslated(self.COPIED, ["Overview", "Key Points"]), ["Overview"])

    def test_headings_file_entries_are_stripped(self):
        path = Path(tempfile.mkdtemp()) / "headings.json"
        self.addCleanup(shutil.rmtree, path.parent)
        path.write_text(json.dumps({"intent": "summary", "headings": [" Overview "]}), encoding="utf-8")
        self.assertEqual(ev._load_headings(str(path))["headings"], ["Overview"])


if __name__ == "__main__":
    unittest.main()
