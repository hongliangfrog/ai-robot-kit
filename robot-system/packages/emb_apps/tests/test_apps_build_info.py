"""迭代 v44：版本号一致性与构建信息。"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


def _version_of(pyproject: Path) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


class BuildInfoTest(unittest.TestCase):
    def test_all_package_versions_match_root(self) -> None:
        root_v = _version_of(ROOT / "pyproject.toml")
        self.assertTrue(root_v)
        bad = {
            p.parent.name: _version_of(p)
            for p in sorted((ROOT / "packages").glob("*/pyproject.toml"))
            if _version_of(p) and _version_of(p) != root_v
        }
        self.assertEqual(bad, {}, f"这些包的版本号与根目录 {root_v} 不一致")

    def test_build_info_fields_and_env_override(self) -> None:
        from emb_apps import build_info as bi

        bi.build_info.cache_clear()
        with mock.patch.dict(
            os.environ, {"EMB_GIT_COMMIT": "0123456789abcdef", "EMB_GIT_DIRTY": "1"}
        ):
            info = bi.build_info()
        bi.build_info.cache_clear()
        self.assertEqual(info["commit"], "0123456789ab")
        self.assertTrue(info["dirty"])
        self.assertTrue(info["version"])

    def test_git_commit_from_files(self) -> None:
        import tempfile

        from emb_apps.build_info import _git_commit

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"EMB_GIT_COMMIT": ""}),
        ):
            g = Path(tmp) / ".git"
            (g / "refs" / "heads").mkdir(parents=True)
            (g / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (g / "refs" / "heads" / "main").write_text("abcdef0123456789\n", encoding="utf-8")
            sub = Path(tmp) / "a" / "b"
            sub.mkdir(parents=True)
            self.assertEqual(_git_commit(sub), "abcdef012345")
            (g / "refs" / "heads" / "main").unlink()
            (g / "packed-refs").write_text(
                "# pack\nfedcba9876543210 refs/heads/main\n", encoding="utf-8"
            )
            self.assertEqual(_git_commit(sub), "fedcba987654")


if __name__ == "__main__":
    unittest.main()
