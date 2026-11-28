from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.analyzer.parser import ImportEdge, parse_repository


class CppParserTests(unittest.TestCase):
    def test_include_precedence_ambiguity_and_evidence(self) -> None:
        source = "Telegram/SourceFiles/ui/widget.cpp"
        files = {
            source: '''/* comments carry no dependencies
#include "unused.h"
*/
# include "local.h"
#include <feature/shared.hpp>
#include "../data/model.hxx"
#include "unique.hh"
#include <ambiguous.h>
#include <vector>
#include "local.h"
const char *example = R"cpp(
#include "unused.h"
)cpp";
int render(int size)
{
    return size;
}
''',
            "Telegram/SourceFiles/ui/local.h": "",
            "include/local.h": "",
            "include/feature/shared.hpp": "",
            "other/feature/shared.hpp": "",
            "Telegram/SourceFiles/data/model.hxx": "",
            "lib/detail/unique.hh": "",
            "lib/unused.h": "",
            "one/src/ambiguous.h": "",
            "two/include/ambiguous.h": "",
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path, body in files.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body)
            parsed = parse_repository(root)
        file = parsed.files[source]
        self.assertEqual((file.module, file.primary_symbol, file.primary_symbol_line),
                         ("cpp:ui", "render", 14))
        self.assertEqual(file.import_edges, [
            ImportEdge(source, "Telegram/SourceFiles/data/model.hxx", 6, "../data/model.hxx"),
            ImportEdge(source, "Telegram/SourceFiles/ui/local.h", 4, "local.h"),
            ImportEdge(source, "include/feature/shared.hpp", 5, "feature/shared.hpp"),
            ImportEdge(source, "lib/detail/unique.hh", 7, "unique.hh"),
        ])

    def test_primary_definitions(self) -> None:
        cases = {
            "a.c": ("int prototype();\nstatic int *run(void)\n{ return 0; }", "run", 2),
            "b.cc": ("namespace Example {\n}", "Example", 1),
            "c.cxx": ("struct Forward;\ntemplate<class T>\nclass Box final {};", "Box", 3),
            "d.h": ("// struct Wrong {};\ntypedef struct Item { int n; } Item;", "Item", 2),
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path, (body, _, _) in cases.items():
                (root / path).write_text(body)
            parsed = parse_repository(root)
            for path, (_, symbol, line) in cases.items():
                with self.subTest(path=path):
                    file = parsed.files[path]
                    self.assertEqual((file.language, file.primary_symbol, file.primary_symbol_line),
                                     ("cpp", symbol, line))
