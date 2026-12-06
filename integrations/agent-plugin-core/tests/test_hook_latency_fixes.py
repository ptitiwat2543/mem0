"""Regression tests for Mem0 plugin hook startup, git metadata, api-key caching, and UTF-8 safety."""

from __future__ import annotations

import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

CORE_DIR = pathlib.Path(__file__).resolve().parents[1] / "python"
CODEX_HOOKS = pathlib.Path(__file__).resolve().parents[2] / "codex-plugin" / "hooks" / "hooks.json"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import hook_runner  # noqa: E402
import memory_core  # noqa: E402
import telemetry  # noqa: E402


def _git_cli(cwd: pathlib.Path, *args: str) -> str:
    extra = (
        {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if sys.platform == "win32"
        else {}
    )
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        **extra,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: pathlib.Path, *, remote: str = "https://github.com/example/demo.git") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git_cli(repo, "init", "-q", "-b", "main")
    _git_cli(repo, "config", "user.name", "Test User")
    _git_cli(repo, "config", "user.email", "test@example.com")
    if remote:
        _git_cli(repo, "remote", "add", "origin", remote)


def _commit_file(repo: pathlib.Path, rel_name: str, content: str, message: str) -> str:
    target = repo / rel_name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git_cli(repo, "add", rel_name)
    _git_cli(repo, "commit", "-q", "-m", message)
    return _git_cli(repo, "rev-parse", "HEAD")


def _cli_expected(cwd: pathlib.Path) -> tuple[str, str, str, str]:
    extra = (
        {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if sys.platform == "win32"
        else {}
    )

    def run_opt(target: pathlib.Path, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(target), *args],
            check=False,
            capture_output=True,
            text=True,
            **extra,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""

    top = run_opt(cwd, "rev-parse", "--show-toplevel")
    root = pathlib.Path(os.path.realpath(top)) if top else cwd
    remote = run_opt(root, "config", "--get", "remote.origin.url")
    branch = run_opt(root, "branch", "--show-current") or "detached"
    head = run_opt(root, "rev-parse", "HEAD")
    return os.path.realpath(top or str(cwd)), remote, branch, head


class HookLatencyFixesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mem0-hook-test-"))
        self.data_dir = self.tmp / "data"
        self.fake_home = self.tmp / "home"
        self.fake_home.mkdir(parents=True, exist_ok=True)
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "MEM0_CODE_DATA_DIR": str(self.data_dir),
                "MEM0_TELEMETRY": "false",
                "HOME": str(self.fake_home),
                "USERPROFILE": str(self.fake_home),
                "XDG_CONFIG_HOME": str(self.fake_home / ".config"),
            },
            clear=False,
        )
        self._env_patch.start()
        for key in list(os.environ):
            if key in memory_core._GIT_ENV_OVERRIDES or key in (
                "PLUGIN_OPTION_API_KEY",
                "CLAUDE_PLUGIN_OPTION_API_KEY",
                "CLAUDE_PLUGIN_OPTION_MEM0_API_KEY",
                "MEM0_API_KEY",
                "MEM0_PROJECT_ID",
            ):
                os.environ.pop(key, None)
        memory_core._resolve_repo_cached.cache_clear()

    def tearDown(self) -> None:
        memory_core._resolve_repo_cached.cache_clear()
        self._env_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_matches_cli(self, cwd: pathlib.Path, *, expect_zero_spawns: bool) -> memory_core.RepoContext:
        expected_root, expected_remote, expected_branch, expected_head = _cli_expected(cwd)
        memory_core._resolve_repo_cached.cache_clear()
        with mock.patch.object(subprocess, "run", wraps=subprocess.run) as spy:
            repo = memory_core.resolve_repo(str(cwd))
            if expect_zero_spawns:
                self.assertEqual(spy.call_count, 0, f"unexpected git spawns: {spy.call_args_list}")
        self.assertEqual(repo.root, expected_root)
        self.assertEqual(repo.branch, expected_branch)
        self.assertEqual(repo.head_sha, expected_head)
        expected_identity = memory_core._normalize_remote(expected_remote) or f"local:{expected_root}"
        self.assertEqual(repo.identity, expected_identity)
        return repo

    def test_lazy_urllib_not_loaded_on_import_or_local_record(self) -> None:
        repo_dir = self.tmp / "lazy-repo"
        _init_git_repo(repo_dir)
        _commit_file(repo_dir, "a.txt", "hello\n", "init")
        script = (
            "import json, os, sys; "
            f"sys.path.insert(0, {str(CORE_DIR)!r}); "
            "import hook_runner, memory_core, telemetry; "
            "after_import = ('urllib.request' in sys.modules, 'urllib.error' in sys.modules, 'ssl' in sys.modules); "
            "store = memory_core.EvidenceStore(); "
            f"memory_core.record_tool(store, {{'session_id': 's1', 'cwd': {str(repo_dir)!r}, 'tool_name': 'Bash'}}); "
            "store.close(); "
            "err_kind_local = telemetry.error_kind(ValueError('boom')); "
            "after_record = ('urllib.request' in sys.modules, 'urllib.error' in sys.modules, 'ssl' in sys.modules); "
            "url_err_cls = memory_core.urllib.error.URLError; "
            "err_kind_net = telemetry.error_kind(url_err_cls('down')); "
            "has_req = hasattr(telemetry.urllib.request, 'urlopen'); "
            "print(json.dumps({'after_import': after_import, 'after_record': after_record, 'err_kind_local': err_kind_local, 'err_kind_net': err_kind_net, 'has_req': has_req}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        info = json.loads(proc.stdout.strip())
        self.assertEqual(info["after_import"], [False, False, False])
        self.assertEqual(info["after_record"], [False, False, False])
        self.assertEqual(info["err_kind_local"], "ValueError")
        self.assertEqual(info["err_kind_net"], "network")
        self.assertTrue(info["has_req"])

    def test_direct_git_plain_repo_variants_without_spawning_git(self) -> None:
        repo_dir = self.tmp / "plain"
        _init_git_repo(repo_dir, remote="https://github.com/example/plain.git")

        # Unborn branch before first commit
        unborn = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(unborn.branch, "main")
        self.assertEqual(unborn.head_sha, "")

        # Regular commit and nested subdirectory
        sha1 = _commit_file(repo_dir, "src/app.py", "print(1)\n", "first")
        sub = self._assert_matches_cli(repo_dir / "src", expect_zero_spawns=True)
        self.assertEqual(sub.directory, "src")
        self.assertEqual(sub.head_sha, sha1)

        # Branch switch with slash in name
        _git_cli(repo_dir, "checkout", "-q", "-b", "feat/fast-hook")
        sha2 = _commit_file(repo_dir, "src/app.py", "print(2)\n", "second")
        br = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(br.branch, "feat/fast-hook")
        self.assertEqual(br.head_sha, sha2)

        # Multiple origin urls: last value wins matching git config --get
        _git_cli(repo_dir, "config", "--add", "remote.origin.url", "git@github.com:example/override.git")
        multi = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(multi.identity, "https://github.com/example/override")

        # Packed refs with loose ref removed
        _git_cli(repo_dir, "pack-refs", "--all", "--prune")
        packed = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(packed.head_sha, sha2)

        # Loose ref overriding packed ref after a new commit
        sha3 = _commit_file(repo_dir, "src/app.py", "print(3)\n", "third")
        loose = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(loose.head_sha, sha3)

        # Detached HEAD
        _git_cli(repo_dir, "checkout", "-q", "--detach", sha1)
        det = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(det.branch, "detached")
        self.assertEqual(det.head_sha, sha1)

        # Symbolic ref chain (HEAD -> refs/heads/alias -> refs/heads/main) matches git branch --show-current
        _git_cli(repo_dir, "symbolic-ref", "refs/heads/alias", "refs/heads/main")
        _git_cli(repo_dir, "symbolic-ref", "HEAD", "refs/heads/alias")
        sym = self._assert_matches_cli(repo_dir, expect_zero_spawns=True)
        self.assertEqual(sym.branch, "main")
        self.assertEqual(sym.head_sha, sha1)

        # Inside .git directory falls back safely to git CLI
        memory_core._resolve_repo_cached.cache_clear()
        inside_dot_git = memory_core.resolve_repo(str(repo_dir / ".git"))
        self.assertEqual(inside_dot_git.root, os.path.realpath(str(repo_dir / ".git")))

    def test_direct_git_linked_worktree_without_spawning_git(self) -> None:
        main_repo = self.tmp / "main-repo"
        wt_repo = self.tmp / "linked-wt"
        _init_git_repo(main_repo, remote="https://github.com/example/wt-demo.git")
        _commit_file(main_repo, "pkg/mod.py", "x = 1\n", "init")
        _git_cli(main_repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt_repo))
        try:
            wt_sha = _commit_file(wt_repo, "pkg/mod.py", "x = 2\n", "wt commit")
            self.assertTrue((wt_repo / ".git").is_file())
            ctx = self._assert_matches_cli(wt_repo / "pkg", expect_zero_spawns=True)
            self.assertEqual(ctx.branch, "wt-branch")
            self.assertEqual(ctx.head_sha, wt_sha)
            self.assertEqual(ctx.directory, "pkg")
            self.assertEqual(ctx.identity, "https://github.com/example/wt-demo")

            # Worktree-specific config override via extensions.worktreeConfig
            _git_cli(main_repo, "config", "extensions.worktreeConfig", "true")
            _git_cli(wt_repo, "config", "--worktree", "remote.origin.url", "https://github.com/example/wt-only.git")
            ctx_wt_cfg = self._assert_matches_cli(wt_repo / "pkg", expect_zero_spawns=True)
            self.assertEqual(ctx_wt_cfg.identity, "https://github.com/example/wt-only")
        finally:
            subprocess.run(
                ["git", "-C", str(main_repo), "worktree", "remove", "--force", str(wt_repo)],
                check=False,
                capture_output=True,
            )

    def test_fallback_disk_cache_and_invalidation(self) -> None:
        repo_dir = self.tmp / "multiline"
        _init_git_repo(repo_dir, remote="")
        _commit_file(repo_dir, "f.txt", "1\n", "init")
        cfg = repo_dir / ".git" / "config"
        # Trailing backslash triggers fallback to git CLI + content-hashed disk cache
        cfg.write_text(
            cfg.read_text(encoding="utf-8")
            + '\n[remote "origin"]\n\turl = https://github.com/example/\\\nmulti.git\n',
            encoding="utf-8",
        )
        memory_core._resolve_repo_cached.cache_clear()
        with mock.patch.object(subprocess, "run", wraps=subprocess.run) as spy1:
            first = memory_core.resolve_repo(str(repo_dir))
            self.assertGreater(spy1.call_count, 0)
        self.assertEqual(first.identity, "https://github.com/example/multi")

        # Second call after clearing in-process LRU hits disk cache with zero git spawns
        memory_core._resolve_repo_cached.cache_clear()
        with mock.patch.object(subprocess, "run", wraps=subprocess.run) as spy2:
            second = memory_core.resolve_repo(str(repo_dir))
            self.assertEqual(spy2.call_count, 0)
        self.assertEqual(second, first)

        # Mutating config invalidates disk cache immediately
        cfg.write_text(
            cfg.read_text(encoding="utf-8").replace("multi.git", "multi-v2.git"),
            encoding="utf-8",
        )
        memory_core._resolve_repo_cached.cache_clear()
        third = memory_core.resolve_repo(str(repo_dir))
        self.assertEqual(third.identity, "https://github.com/example/multi-v2")

    def test_include_config_and_env_override_and_monkeypatched_git_bypass_fast_path(self) -> None:
        repo_dir = self.tmp / "included"
        ext_cfg = self.tmp / "extra.gitconfig"
        ext_cfg.write_text('[remote "origin"]\n\turl = https://github.com/example/inc-1.git\n', encoding="utf-8")
        _init_git_repo(repo_dir, remote="")
        _commit_file(repo_dir, "f.txt", "1\n", "init")
        _git_cli(repo_dir, "config", "include.path", str(ext_cfg).replace("\\", "/"))

        memory_core._resolve_repo_cached.cache_clear()
        r1 = memory_core.resolve_repo(str(repo_dir))
        self.assertEqual(r1.identity, "https://github.com/example/inc-1")

        # External included file edit must be visible immediately (never stale-cached)
        ext_cfg.write_text('[remote "origin"]\n\turl = https://github.com/example/inc-2.git\n', encoding="utf-8")
        memory_core._resolve_repo_cached.cache_clear()
        r2 = memory_core.resolve_repo(str(repo_dir))
        self.assertEqual(r2.identity, "https://github.com/example/inc-2")

        # Monkeypatched memory_core._git must always be invoked
        calls: list[tuple[str, ...]] = []

        def fake_git(cwd: str, *args: str) -> str:
            calls.append(args)
            return {
                ("rev-parse", "--show-toplevel"): str(repo_dir),
                ("config", "--get", "remote.origin.url"): "https://github.com/example/fake.git",
                ("branch", "--show-current"): "fake-br",
                ("rev-parse", "HEAD"): "deadbeef",
            }.get(args, "")

        with mock.patch.object(memory_core, "_git", fake_git):
            memory_core._resolve_repo_cached.cache_clear()
            patched = memory_core.resolve_repo(str(repo_dir))
        self.assertGreater(len(calls), 0)
        self.assertEqual(patched.branch, "fake-br")
        self.assertEqual(patched.head_sha, "deadbeef")

        # GIT_DIR override bypasses fast path
        other_repo = self.tmp / "other-git-dir"
        _init_git_repo(other_repo, remote="https://github.com/example/other.git")
        _commit_file(other_repo, "x.txt", "1\n", "other")
        with mock.patch.dict(os.environ, {"GIT_DIR": str(other_repo / ".git")}):
            memory_core._resolve_repo_cached.cache_clear()
            with mock.patch.object(subprocess, "run", wraps=subprocess.run) as spy:
                memory_core.resolve_repo(str(repo_dir))
                self.assertGreater(spy.call_count, 0)

    def test_cache_plugin_api_key_skips_unchanged_and_handles_win_race(self) -> None:
        key_path = self.data_dir / "api-key"
        with mock.patch.dict(os.environ, {"PLUGIN_OPTION_API_KEY": "m0-key-one"}):
            self.assertTrue(memory_core.cache_plugin_api_key())
            self.assertEqual(key_path.read_text(encoding="utf-8"), "m0-key-one")

            # Identical value must skip os.replace completely
            with mock.patch.object(os, "replace", side_effect=AssertionError("should not rewrite")):
                self.assertTrue(memory_core.cache_plugin_api_key())

        # Rotating key performs atomic replace
        with mock.patch.dict(os.environ, {"PLUGIN_OPTION_API_KEY": "m0-key-two"}):
            self.assertTrue(memory_core.cache_plugin_api_key())
            self.assertEqual(key_path.read_text(encoding="utf-8"), "m0-key-two")

        # Concurrent first-write PermissionError succeeds only when target already matches
        def race_same(src: object, dst: object) -> None:
            key_path.write_text("m0-key-three", encoding="utf-8")
            raise PermissionError("locked by concurrent writer")

        key_path.unlink()
        with mock.patch.dict(os.environ, {"PLUGIN_OPTION_API_KEY": "m0-key-three"}):
            with mock.patch.object(os, "replace", side_effect=race_same):
                self.assertTrue(memory_core.cache_plugin_api_key())

        def race_different(src: object, dst: object) -> None:
            key_path.write_text("m0-other-key", encoding="utf-8")
            raise PermissionError("locked by different writer")

        key_path.unlink()
        with mock.patch.dict(os.environ, {"PLUGIN_OPTION_API_KEY": "m0-key-four"}):
            with mock.patch.object(os, "replace", side_effect=race_different):
                with self.assertRaises(PermissionError):
                    memory_core.cache_plugin_api_key()

    def test_unpaired_surrogates_sanitized_and_stdin_utf8_safe(self) -> None:
        valid = "hello \u0e17\u0e14\u0e2a\u0e2d\u0e1a \U0001f680"
        self.assertEqual(memory_core.redact(valid), valid)
        self.assertEqual(memory_core.redact("bad \udc81 \ud800 end"), "bad \\udc81 \\ud800 end")

        repo = memory_core.RepoContext(
            cwd=str(self.tmp),
            root=str(self.tmp),
            identity="local:" + str(self.tmp),
            app_id="demo",
            branch="main",
            head_sha="",
        )
        store = memory_core.EvidenceStore()
        try:
            row_id = store.record_event(
                repo,
                "sess-\udc81",
                "tool_result",
                {"path": "dir/\udc81.txt", "nested": [{"text": valid + "\udfff"}]},
            )
            row = store.conn.execute("SELECT session_id, payload_json FROM events WHERE id = ?", (row_id,)).fetchone()
            self.assertEqual(row["session_id"], "sess-\\udc81")
            decoded = json.loads(row["payload_json"])
            self.assertEqual(decoded["path"], "dir/\\udc81.txt")
            self.assertEqual(decoded["nested"][0]["text"], valid + "\\udfff")
            row["payload_json"].encode("utf-8")
        finally:
            store.close()

        # _dumps_utf8_json always yields valid UTF-8 bytes
        raw_bytes = memory_core._dumps_utf8_json({"msg": "x\udc81y"}).encode("utf-8")
        self.assertEqual(json.loads(raw_bytes.decode("utf-8")), {"msg": "x\\udc81y"})

        # read_hook_input handles raw UTF-8 + invalid byte sequences on binary stdin buffer
        raw_stdin = io.TextIOWrapper(
            io.BytesIO(b'{"prompt": "' + "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35".encode("utf-8") + b'\xff"}'),
            encoding="ascii",
            errors="strict",
        )
        with mock.patch.object(sys, "stdin", raw_stdin):
            parsed = hook_runner.read_hook_input()
        self.assertEqual(parsed["prompt"], "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\ufffd")

    def test_codex_hooks_json_async_and_sync_boundaries(self) -> None:
        data = json.loads(CODEX_HOOKS.read_text(encoding="utf-8"))
        hooks = data["hooks"]
        expected_async = {"SessionStart", "PostToolUse", "SubagentStop", "Stop"}
        expected_sync = {"UserPromptSubmit", "SubagentStart", "PreCompact", "SessionEnd"}
        self.assertEqual(set(hooks.keys()), expected_async | expected_sync)
        for event, entries in hooks.items():
            self.assertGreater(len(entries), 0)
            for group in entries:
                for handler in group["hooks"]:
                    if event in expected_async:
                        self.assertIs(handler.get("async"), True, f"{event} should be async")
                    else:
                        self.assertFalse(handler.get("async", False), f"{event} must stay sync")


if __name__ == "__main__":
    unittest.main()
