"""Stage 2: Fast deterministic multi-language parsing for Java, TS/JS, Python and C/C++."""

from __future__ import annotations

import ast
import os
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".py": "python",
    **dict.fromkeys((".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hh", ".hxx"), "cpp"),
}

_CPP_ROOT_DIRS = {"SourceFiles", "src", "include"}

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "node_modules",
        ".git",
        "test",
        "tests",
        "dist",
        "build",
        "target",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".judge_cache",
        "reports",
        "repos",
    }
)

# Regex patterns for fast deterministic parsing
_JAVA_PACKAGE_RE = re.compile(r"^\s*package\s+([a-zA-Z0-9_.]+)\s*;", re.MULTILINE)
_JAVA_IMPORT_RE = re.compile(
    r"^\s*import\s+(?:static\s+)?([a-zA-Z0-9_.*]+)\s*;", re.MULTILINE
)
_JAVA_SYMBOL_RE = re.compile(
    r"^\s*(?:public\s+|protected\s+|private\s+|abstract\s+|final\s+)*"
    r"(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

_TS_JS_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]|"""
    r"""(?:require|import)\s*\(\s*['"]([^'"]+)['"]\s*\)""",
    re.MULTILINE,
)
_TS_JS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?"
    r"(?:class|interface|function|type|enum|const)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

_PY_FROM_IMPORT_RE = re.compile(
    r"^\s*from\s+(\.*[a-zA-Z0-9_.]*)\s+import\s+([a-zA-Z0-9_.,\s*]+)",
    re.MULTILINE,
)
_PY_IMPORT_RE = re.compile(r"^\s*import\s+([a-zA-Z0-9_.,\s]+)", re.MULTILINE)

# Consume quoted literals as units so comment markers inside them stay inert.
_CPP_LEX_RE = re.compile(
    r'//(?:\\\n|[^\n])*|/\*[\s\S]*?(?:\*/|\Z)|'
    r'R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"|'
    r'"(?:\\[\s\S]|[^"\\\n])*"|\'(?:\\[\s\S]|[^\'\\\n])*\''
)
_CPP_DIRECTIVE_RE = re.compile(r"^[ \t]*#(?:\\\n|[^\n])*", re.M)
_CPP_INCLUDE_RE = re.compile(r'#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>)')
_CPP_TYPE_RE = re.compile(
    r'(?:template\s*<[^;{}]*>\s*)?(?:inline\s+|typedef\s+)?'
    r'(?:class|struct|namespace)\s+([A-Za-z_]\w*)\s*(?=final\b|[:<]|$)'
)
_CPP_FUNCTION_RE = re.compile(
    r'(?:[\w:<>,*&~\s]+\s+|[\w:<>,\s]+[*&]\s*)?'
    r'([\w:~]+)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>,*&\s]+)?$'
)


@dataclass(frozen=True)
class ImportEdge:
    """Resolved internal dependency from a source file to a target file."""

    source: str
    target: str
    line: int
    raw_import: str


@dataclass
class ParsedFile:
    """Deterministic static facts extracted from a single source file."""

    file_path: str  # Relative POSIX path
    language: str
    module: str
    loc: int  # Non-empty lines of code
    total_lines: int  # Total lines on disk (1..total_lines)
    java_package: str | None = None
    primary_symbol: str | None = None
    primary_symbol_line: int = 1
    raw_imports: list[tuple[int, str]] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    import_edges: list[ImportEdge] = field(default_factory=list)


@dataclass
class ParseResult:
    """Collection of parsed files and resolved internal dependency edges."""

    root_path: Path
    files: dict[str, ParsedFile]  # Keyed by sorted relative POSIX file_path
    edges: list[ImportEdge]


def _is_excluded_dir(dirname: str) -> bool:
    """Check whether a directory name should be skipped during traversal."""
    lower = dirname.lower()
    if lower in EXCLUDED_DIRS or dirname.startswith("."):
        return True
    return False


def discover_source_files(root_path: Path) -> list[Path]:
    """Recursively scan supported source files in deterministic order."""
    discovered: list[tuple[str, Path]] = []
    root_resolved = root_path.resolve()

    if root_resolved.is_file():
        if root_resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [root_resolved]
        return []

    for dirpath, dirnames, filenames in os.walk(root_resolved, topdown=True):
        # Prune excluded directories in-place and sort for deterministic walk
        dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))

        rel_dir = Path(dirpath).relative_to(root_resolved)
        if any(_is_excluded_dir(part) for part in rel_dir.parts):
            continue

        for fname in sorted(filenames):
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            if fname.endswith(".min.js"):
                continue
            full_path = Path(dirpath) / fname
            rel_posix = full_path.relative_to(root_resolved).as_posix()
            discovered.append((rel_posix, full_path))

    discovered.sort(key=lambda item: item[0])
    return [item[1] for item in discovered]


def infer_module_name(rel_posix: str, java_package: str | None = None) -> str:
    """Extract a concise, human-meaningful top-level architectural module name."""
    parts = Path(rel_posix).parts

    if SUPPORTED_EXTENSIONS.get(Path(rel_posix).suffix.lower()) == "cpp":
        directories = parts[:-1]
        for i in reversed(range(len(directories))):
            if directories[i] in _CPP_ROOT_DIRS:
                domain = directories[i + 1] if i + 1 < len(directories) else "root"
                return f"cpp:{domain}"
        return f"cpp:{directories[0] if directories else 'root'}"

    # Java package-based domain extraction (e.g., de.tum.in.www1.artemis.exercise -> java:exercise)
    if java_package:
        pkg_parts = java_package.split(".")
        if "artemis" in pkg_parts:
            idx = pkg_parts.index("artemis")
            if idx + 1 < len(pkg_parts):
                return f"java:{pkg_parts[idx + 1]}"
        if len(pkg_parts) >= 4:
            return ".".join(pkg_parts[:4])
        return java_package

    # Common web/frontend layout: src/main/webapp/app/<domain>/...
    if "app" in parts:
        idx = parts.index("app")
        if idx + 1 < len(parts) - 1:
            return f"app:{parts[idx + 1]}"

    # Standard src/<module>/... layout
    if len(parts) >= 3 and parts[0] == "src":
        if parts[1] in ("main", "app") and len(parts) >= 4:
            return f"{parts[1]}/{parts[2]}"
        return f"src/{parts[1]}"

    if len(parts) >= 2:
        return parts[0]

    return "root"


def _count_loc(text: str) -> tuple[int, int]:
    """Return (non_blank_loc, total_lines)."""
    lines = text.splitlines()
    total_lines = max(len(lines), 1)
    loc = sum(1 for line in lines if line.strip())
    return loc, total_lines


def _extract_java_facts(
    text: str,
) -> tuple[str | None, str | None, int, list[tuple[int, str]]]:
    """Extract package, primary symbol, symbol line, and raw imports from Java source."""
    pkg_match = _JAVA_PACKAGE_RE.search(text)
    java_package = pkg_match.group(1) if pkg_match else None

    sym_match = _JAVA_SYMBOL_RE.search(text)
    if sym_match:
        primary_symbol = sym_match.group(1)
        primary_symbol_line = text.count("\n", 0, sym_match.start(1)) + 1
    else:
        primary_symbol = None
        primary_symbol_line = 1

    raw_imports: list[tuple[int, str]] = []
    for match in _JAVA_IMPORT_RE.finditer(text):
        line_no = text.count("\n", 0, match.start(1)) + 1
        raw_imports.append((line_no, match.group(1).strip()))

    return java_package, primary_symbol, primary_symbol_line, raw_imports


def _extract_ts_js_facts(
    text: str,
) -> tuple[str | None, int, list[tuple[int, str]]]:
    """Extract primary symbol, line, and raw module specifiers from TS/JS source."""
    sym_match = _TS_JS_SYMBOL_RE.search(text)
    if sym_match:
        primary_symbol = sym_match.group(1)
        primary_symbol_line = text.count("\n", 0, sym_match.start(1)) + 1
    else:
        primary_symbol = None
        primary_symbol_line = 1

    raw_imports: list[tuple[int, str]] = []
    for match in _TS_JS_IMPORT_RE.finditer(text):
        spec = match.group(1) or match.group(2)
        if spec:
            line_no = text.count("\n", 0, match.start(1) if match.group(1) else match.start(2)) + 1
            raw_imports.append((line_no, spec.strip()))

    return primary_symbol, primary_symbol_line, raw_imports


def _extract_cpp_facts(text: str) -> tuple[str | None, int, list[tuple[int, str]]]:
    """Extract literal includes and the first recognizable file-scope declaration."""
    def mask_literal(match: re.Match[str]) -> str:
        token = match[0]
        # Ordinary single-line quotes include the spelling of a quoted header.
        if token.startswith(('"', "'")) and "\n" not in token:
            return token
        return " " + "\n" * token.count("\n")

    code = _CPP_LEX_RE.sub(mask_literal, text)
    imports: list[tuple[int, str]] = []
    previous = 0
    line = 1

    def directive(match: re.Match[str]) -> str:
        nonlocal previous, line
        line += code.count("\n", previous, match.start())
        previous = match.start()
        include = _CPP_INCLUDE_RE.match(match[0].lstrip().replace("\\\n", ""))
        if include:
            imports.append((line, include[1] or include[2]))
        return "\n" * match[0].count("\n")

    declarations = _CPP_DIRECTIVE_RE.sub(directive, code)
    start = depth = 0
    for boundary in re.finditer(r'''("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|[;{}]''', declarations):
        if boundary[1]:
            continue
        if depth == 0 and boundary[0] == "{":
            chunk = declarations[start:boundary.start()]
            stripped = chunk.lstrip()
            symbol = _CPP_TYPE_RE.match(stripped)
            if symbol is None:
                symbol = _CPP_FUNCTION_RE.fullmatch(stripped.rstrip())
            if symbol:
                offset = start + len(chunk) - len(stripped) + symbol.start(1)
                return symbol[1], declarations.count("\n", 0, offset) + 1, imports
        if boundary[0] == "{":
            depth += 1
        elif boundary[0] == "}":
            depth = max(0, depth - 1)
        if depth == 0:
            start = boundary.end()
    return None, 1, imports


def _extract_python_facts(
    text: str,
) -> tuple[str | None, int, list[tuple[int, str]]]:
    """Extract primary symbol, line, and raw imports from Python source."""
    primary_symbol: str | None = None
    primary_symbol_line: int = 1
    raw_imports: list[tuple[int, str]] = []

    try:
        tree = ast.parse(text)
        for node in tree.body:
            if primary_symbol is None and isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                primary_symbol = node.name
                primary_symbol_line = getattr(node, "lineno", 1)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                line_no = getattr(node, "lineno", 1)
                for alias in node.names:
                    raw_imports.append((line_no, alias.name))
            elif isinstance(node, ast.ImportFrom):
                line_no = getattr(node, "lineno", 1)
                dots = "." * (node.level or 0)
                base_mod = node.module or ""
                for alias in node.names:
                    if alias.name == "*":
                        raw_imports.append((line_no, f"{dots}{base_mod}"))
                    elif base_mod:
                        raw_imports.append(
                            (line_no, f"{dots}{base_mod}.{alias.name}")
                        )
                        raw_imports.append((line_no, f"{dots}{base_mod}"))
                    else:
                        raw_imports.append((line_no, f"{dots}{alias.name}"))
    except SyntaxError:
        for match in _PY_FROM_IMPORT_RE.finditer(text):
            line_no = text.count("\n", 0, match.start(1)) + 1
            mod = match.group(1).strip()
            names = [n.strip().split()[0] for n in match.group(2).split(",") if n.strip()]
            for name in names:
                raw_imports.append((line_no, f"{mod}.{name}".strip(".")))
            if mod:
                raw_imports.append((line_no, mod))
        for match in _PY_IMPORT_RE.finditer(text):
            line_no = text.count("\n", 0, match.start(1)) + 1
            for part in match.group(1).split(","):
                name = part.strip().split()[0]
                if name:
                    raw_imports.append((line_no, name))

    return primary_symbol, primary_symbol_line, raw_imports


def _resolve_ts_js_import(
    source_rel: str,
    specifier: str,
    known_files: set[str],
    webapp_roots: list[str],
) -> str | None:
    """Deterministically resolve a TS/JS import specifier to a known repository file."""
    candidates_base: list[str] = []

    if specifier.startswith("."):
        source_dir = Path(source_rel).parent
        norm = Path(os.path.normpath(source_dir / specifier)).as_posix()
        candidates_base.append(norm)
    else:
        clean_spec = specifier.lstrip("@/")
        candidates_base.append(clean_spec)
        for root_prefix in webapp_roots:
            candidates_base.append(f"{root_prefix}/{clean_spec}".strip("/"))

    exts = ("", ".ts", ".tsx", ".js", "/index.ts", "/index.tsx", "/index.js")
    for base in candidates_base:
        if base.startswith(".."):
            continue
        for ext in exts:
            candidate = f"{base}{ext}"
            if candidate in known_files:
                return candidate
    return None


def parse_repository(root_path: str | Path) -> ParseResult:
    """Scan and parse all supported files in `root_path` and resolve internal imports."""
    root = Path(root_path).resolve()
    source_paths = discover_source_files(root)

    parsed_files: dict[str, ParsedFile] = {}

    # Lookup tables for cross-file resolution
    java_fqcn_to_file: dict[str, str] = {}
    java_pkg_to_files: dict[str, list[str]] = {}
    py_module_to_file: dict[str, str] = {}
    known_files: set[str] = set()
    cpp_files: set[str] = set()
    cpp_root_paths: dict[str, str | None] = {}
    cpp_suffixes: dict[str, str | None] = {}
    webapp_roots_set: set[str] = {"src", "src/main/webapp"}

    for full_path in source_paths:
        rel_posix = (
            full_path.name
            if root.is_file()
            else full_path.relative_to(root).as_posix()
        )
        known_files.add(rel_posix)
        ext = full_path.suffix.lower()
        language = SUPPORTED_EXTENSIONS[ext]

        try:
            text = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        loc, total_lines = _count_loc(text)
        java_pkg: str | None = None
        primary_sym: str | None = None
        sym_line: int = 1
        raw_imports: list[tuple[int, str]] = []

        if language == "java":
            java_pkg, primary_sym, sym_line, raw_imports = _extract_java_facts(text)
            class_name = full_path.stem
            if java_pkg:
                fqcn = f"{java_pkg}.{class_name}"
                java_fqcn_to_file[fqcn] = rel_posix
                java_pkg_to_files.setdefault(java_pkg, []).append(rel_posix)
        elif language in ("typescript", "javascript"):
            primary_sym, sym_line, raw_imports = _extract_ts_js_facts(text)
            if "/app/" in rel_posix:
                prefix = rel_posix.split("/app/", 1)[0]
                if prefix:
                    webapp_roots_set.add(prefix)
                    webapp_roots_set.add(f"{prefix}/app")
        elif language == "cpp":
            primary_sym, sym_line, raw_imports = _extract_cpp_facts(text)
            cpp_files.add(rel_posix)
            parts = rel_posix.split("/")
            for i in range(len(parts)):
                suffix = "/".join(parts[i:])
                cpp_suffixes[suffix] = None if suffix in cpp_suffixes else rel_posix
                if i == 0 or parts[i - 1] in _CPP_ROOT_DIRS:
                    cpp_root_paths[suffix] = None if suffix in cpp_root_paths else rel_posix
        elif language == "python":
            primary_sym, sym_line, raw_imports = _extract_python_facts(text)
            no_ext = rel_posix[:-3] if rel_posix.endswith(".py") else rel_posix
            dotted = no_ext.replace("/", ".")
            py_module_to_file[dotted] = rel_posix
            if dotted.endswith(".__init__"):
                pkg_dotted = dotted[: -len(".__init__")]
                if pkg_dotted:
                    py_module_to_file[pkg_dotted] = rel_posix
            if dotted.startswith("src."):
                short_dotted = dotted[4:]
                py_module_to_file.setdefault(short_dotted, rel_posix)
                if short_dotted.endswith(".__init__"):
                    short_pkg = short_dotted[: -len(".__init__")]
                    if short_pkg:
                        py_module_to_file.setdefault(short_pkg, rel_posix)

        if primary_sym is None:
            primary_sym = full_path.stem

        module_name = infer_module_name(rel_posix, java_package=java_pkg)

        parsed_files[rel_posix] = ParsedFile(
            file_path=rel_posix,
            language=language,
            module=module_name,
            loc=loc,
            total_lines=total_lines,
            java_package=java_pkg,
            primary_symbol=primary_sym,
            primary_symbol_line=sym_line,
            raw_imports=raw_imports,
        )

    webapp_roots = sorted(webapp_roots_set)
    all_edges: list[ImportEdge] = []

    # Second pass: deterministic internal dependency resolution
    for rel_posix in sorted(parsed_files):
        pfile = parsed_files[rel_posix]
        seen_targets: dict[str, ImportEdge] = {}

        if pfile.language == "java":
            for line_no, imp in pfile.raw_imports:
                if imp.endswith(".*"):
                    pkg = imp[:-2]
                    pkg_files = java_pkg_to_files.get(pkg, [])
                    if len(pkg_files) <= 15:
                        for target in pkg_files:
                            if target != rel_posix and target not in seen_targets:
                                seen_targets[target] = ImportEdge(
                                    source=rel_posix,
                                    target=target,
                                    line=line_no,
                                    raw_import=imp,
                                )
                else:
                    target = java_fqcn_to_file.get(imp)
                    if target is None and "." in imp:
                        parent_fqcn = imp.rsplit(".", 1)[0]
                        target = java_fqcn_to_file.get(parent_fqcn)
                    if target and target != rel_posix and target not in seen_targets:
                        seen_targets[target] = ImportEdge(
                            source=rel_posix,
                            target=target,
                            line=line_no,
                            raw_import=imp,
                        )

        elif pfile.language in ("typescript", "javascript"):
            for line_no, spec in pfile.raw_imports:
                target = _resolve_ts_js_import(
                    rel_posix, spec, known_files, webapp_roots
                )
                if target and target != rel_posix and target not in seen_targets:
                    seen_targets[target] = ImportEdge(
                        source=rel_posix,
                        target=target,
                        line=line_no,
                        raw_import=spec,
                    )

        elif pfile.language == "cpp":
            directory = posixpath.dirname(rel_posix)
            for line_no, spec in pfile.raw_imports:
                local = posixpath.normpath(posixpath.join(directory, spec))
                if local in cpp_files:
                    target = local
                else:
                    key = posixpath.normpath(spec)
                    target = cpp_root_paths.get(key, cpp_suffixes.get(key))
                if target and target != rel_posix and target not in seen_targets:
                    seen_targets[target] = ImportEdge(rel_posix, target, line_no, spec)

        elif pfile.language == "python":
            source_pkg_parts = Path(rel_posix).parent.parts
            for line_no, raw_mod in pfile.raw_imports:
                candidate_mod = raw_mod
                if raw_mod.startswith("."):
                    level = len(raw_mod) - len(raw_mod.lstrip("."))
                    remainder = raw_mod.lstrip(".")
                    up = max(len(source_pkg_parts) - (level - 1), 0)
                    base_parts = list(source_pkg_parts[:up])
                    if remainder:
                        base_parts.extend(remainder.split("."))
                    candidate_mod = ".".join(base_parts)

                target = py_module_to_file.get(candidate_mod)
                if target is None and "." in candidate_mod:
                    parent_mod = candidate_mod.rsplit(".", 1)[0]
                    target = py_module_to_file.get(parent_mod)
                if target and target != rel_posix and target not in seen_targets:
                    seen_targets[target] = ImportEdge(
                        source=rel_posix,
                        target=target,
                        line=line_no,
                        raw_import=raw_mod,
                    )

        sorted_targets = sorted(seen_targets)
        pfile.dependencies = sorted_targets
        pfile.import_edges = [seen_targets[t] for t in sorted_targets]
        all_edges.extend(pfile.import_edges)

    return ParseResult(
        root_path=root,
        files=parsed_files,
        edges=all_edges,
    )


def read_source_lines(root_path: str | Path, rel_path: str) -> list[str]:
    """Read a file's lines with the exact decoding/splitting used for `total_lines`.

    Line N of the file is `lines[N - 1]`. Returns [] if the file is unreadable.
    """
    try:
        text = (Path(root_path) / rel_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()
