"""迭代 v34：最小 schema 方言 → JSON Schema。"""

from __future__ import annotations

import json
import unittest


class SchemaExportTest(unittest.TestCase):
    def test_mapping(self) -> None:
        from emb_core.schema import to_json_schema

        s = {
            "type": "object",
            "additional": False,
            "required": ["a"],
            "properties": {
                "a": {
                    "type": "array",
                    "items": {"type": "number"},
                    "min_items": 2,
                    "max_items": 3,
                    "check": len,
                },
                "b": {"type": "object", "values": {"type": "string", "min_length": 1}},
                "c": {"enum": ["x", "y"]},
            },
        }
        j = to_json_schema(s)
        self.assertIs(j["additionalProperties"], False)
        self.assertEqual(j["required"], ["a"])
        self.assertEqual(j["properties"]["a"]["minItems"], 2)
        self.assertNotIn("check", j["properties"]["a"])
        self.assertEqual(
            j["properties"]["b"]["additionalProperties"], {"type": "string", "minLength": 1}
        )
        self.assertEqual(j["properties"]["c"]["enum"], ["x", "y"])
        json.dumps(j)  # 可序列化（没有残留 Python 函数）

    def test_nav_schema_serializable(self) -> None:
        from emb_core.schema import NAV, to_json_schema

        j = to_json_schema(NAV)
        self.assertIn("local_planner", j["properties"])
        self.assertIs(j["additionalProperties"], False)
        json.dumps(j, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
