"""迭代 v33：错误码中英文覆盖一致（新增码漏写英文、或英文表里残留死条目时失败）。"""

from __future__ import annotations

import unittest

# 不需要英文翻译的码：Q-* 是确认 / 取消类提示，另有专门的短语表（i18n.PHRASES）
EXEMPT_PREFIXES = ("Q-",)


class I18nCoverageTest(unittest.TestCase):
    def test_every_code_has_english(self) -> None:
        from emb_apps.explain import catalog
        from emb_apps.i18n import EN_ERRORS

        codes = {str(c["code"]) for c in catalog()}
        missing = sorted(
            c for c in codes if c not in EN_ERRORS and not c.startswith(EXEMPT_PREFIXES)
        )
        self.assertEqual(missing, [], f"这些错误码缺英文（emb_apps/i18n.py EN_ERRORS）：{missing}")

    def test_no_dead_english_entries(self) -> None:
        from emb_apps.explain import catalog
        from emb_apps.i18n import EN_ERRORS

        codes = {str(c["code"]) for c in catalog()}
        dead = sorted(c for c in EN_ERRORS if c not in codes and not c.startswith(EXEMPT_PREFIXES))
        self.assertEqual(dead, [], f"EN_ERRORS 里有 explain.py 已经不存在的码：{dead}")


if __name__ == "__main__":
    unittest.main()
