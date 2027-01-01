#!/usr/bin/env python3
"""检查分层依赖规则和第三方隔离规则。

规则写在 tools/layers.yaml。只依赖标准库 + PyYAML，可在未执行 `make setup` 的环境中运行。

检查内容：
1. packages/<pkg>/src 下的代码只能 import 允许的本项目包。
2. 受限第三方模块只能在指定模块中 import。
3. 库代码（src）不能 import pytest。

用法：python3 tools/check_layers.py [--root DIR]
退出码：0 = 通过，1 = 有违规。
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Violation:
    file: Path
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.message}"


def module_name(src_root: Path, file: Path) -> str:
    rel = file.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imported_modules(tree: ast.AST) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.module, node.lineno))
    return found


def check(root: Path) -> list[Violation]:
    rules = yaml.safe_load((root / "tools" / "layers.yaml").read_text(encoding="utf-8"))
    allowed_pkgs: dict[str, list[str]] = rules["packages"]
    third_party: dict[str, list[str]] = rules.get("third_party", {})
    project_pkgs = set(allowed_pkgs)

    violations: list[Violation] = []
    for pkg_dir in sorted((root / "packages").iterdir()):
        src_root = pkg_dir / "src"
        if not src_root.is_dir():
            continue
        for file in sorted(src_root.rglob("*.py")):
            mod = module_name(src_root, file)
            owner = mod.split(".")[0]
            if owner not in allowed_pkgs:
                violations.append(Violation(file, 1, f"包 {owner} 未在 tools/layers.yaml 中登记"))
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
            for imported, line in imported_modules(tree):
                top = imported.split(".")[0]
                if top in project_pkgs and top != owner and top not in allowed_pkgs[owner]:
                    violations.append(
                        Violation(file, line, f"{owner} 不允许依赖 {top}（见 tools/layers.yaml）")
                    )
                if top in third_party:
                    allowed_mods = third_party[top]
                    if not any(mod == a or mod.startswith(a + ".") for a in allowed_mods):
                        violations.append(
                            Violation(
                                file,
                                line,
                                f"第三方模块 {top} 只能在 {allowed_mods} 中 import，当前模块 {mod}",
                            )
                        )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    violations = check(args.root)
    for v in violations:
        print(v)
    if violations:
        print(f"依赖规则检查失败：{len(violations)} 处违规")
        return 1
    print("依赖规则检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
