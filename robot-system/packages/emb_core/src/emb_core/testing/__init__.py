"""供其他包测试复用的工具：接口契约测试套件。

这里的代码只在测试中使用，但放在库里是为了让各包的测试都能 import。
不依赖 pytest（使用 unittest 断言），pytest 与 tools/run_tests.py 都能运行。
"""
