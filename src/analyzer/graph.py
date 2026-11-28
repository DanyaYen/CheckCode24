"""Stage 3 & 5: Dependency graph, coupling, circular dependencies, and deterministic Risk Score.

Everything here is 100% deterministic: nodes and edges are inserted in sorted
order, cycle enumeration is bounded by count (never by wall-clock time), scores
are rounded, and all rankings use explicit tie-breakers.
"""

from __future__ import annotations

import math
from fnmatch import fnmatchcase
from dataclasses import asdict, dataclass, field
from itertools import islice
from typing import Any

import networkx as nx

from src.analyzer.parser import ParseResult
from src.analyzer.repo import RepoInfo

# Cycle search bounds: keep large repos (300k+ LOC) finishing in seconds.
MIN_CYCLE_LEN = 2
MAX_CYCLE_LEN = 5
MAX_CYCLES_PER_SCC = 200
MAX_CYCLES_TOTAL = 2000

# Risk Score weights (sum to 1.0). Each metric is log-normalized against the repo max.
RISK_WEIGHTS: dict[str, float] = {
    "fan_in": 0.30,
    "fan_out": 0.20,
    "churn": 0.20,
    "loc": 0.15,
    "cycles": 0.15,
}

DEFAULT_THRESHOLDS: dict[str, int] = {
    "high_churn_commits": 20,
    "high_fan_in": 15,
    "high_fan_out": 15,
    "max_file_loc": 600,
}


@dataclass(frozen=True)
class EdgeEvidence:
    """A single import edge with its exact source location."""

    source: str
    target: str
    line: int
    raw_import: str


@dataclass(frozen=True)
class Cycle:
    """A circular dependency, canonicalized to start at its smallest node."""

    nodes: tuple[str, ...]
    edges: tuple[EdgeEvidence, ...]

    @property
    def length(self) -> int:
        return len(self.nodes)


@dataclass
class NodeMetrics:
    """Deterministic per-file facts and Risk Score."""

    file_path: str
    module: str
    language: str
    primary_symbol: str | None
    primary_symbol_line: int
    line_start: int
    line_end: int
    fan_in: int
    fan_out: int
    loc: int
    churn: int
    cycles: int
    in_cyclic_component: bool
    risk_score: float = 0.0
    flags: list[str] = field(default_factory=list)

    @property
    def is_noise(self) -> bool:
        """Empty, isolated file (e.g. a blank `__init__.py`): hidden from graph and triage."""
        return self.loc == 0 and self.fan_in == 0 and self.fan_out == 0


@dataclass(frozen=True)
class Violation:
    """A concrete import edge that breaks a configured architecture rule."""

    source: str
    target: str
    line: int
    raw_import: str
    rule: str
    reason: str


@dataclass
class ModuleMetrics:
    """Aggregated facts for one architectural module."""

    name: str
    files: int
    loc: int
    avg_risk: float
    max_risk: float
    internal_edges: int
    fan_in: int  # File-level import edges from other modules into this one
    fan_out: int  # File-level import edges from this module to other modules
    in_cycle: bool  # Participates in a module-level (cross-module) cycle
    violations: int
    top_files: list[str]  # Up to 5 highest-risk files


@dataclass(frozen=True)
class ModuleEdge:
    """Weighted module-to-module dependency (count of file-level imports)."""

    source: str
    target: str
    weight: int
    cycle: bool  # Both ends are in the same cross-module cycle (strongly connected component)
    mutual: bool  # The reverse edge also exists: a direct 2-module cycle
    violations: int


@dataclass
class HealthScore:
    """Codebase-level 0-100 score and A-F grade with transparent components."""

    score: float
    grade: str
    components: dict[str, dict[str, float]]


@dataclass
class AnalysisResult:
    """Full Stage 3 + 5 output."""

    root_path: str
    commit_sha: str
    graph: nx.DiGraph
    findings: list[NodeMetrics]  # Sorted by (-risk_score, file_path)
    cycles: list[Cycle]  # Sorted by (length, nodes)
    cycle_search_truncated: bool
    cyclic_components: int
    modules: list[ModuleMetrics] = field(default_factory=list)  # Sorted by name
    module_edges: list[ModuleEdge] = field(default_factory=list)  # Sorted by (source, target)
    violations: list[Violation] = field(default_factory=list)  # Sorted by (source, target, rule)
    health: HealthScore | None = None

    @property
    def total_files(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def total_edges(self) -> int:
        return self.graph.number_of_edges()

    def to_dict(self, top_n: int | None = None) -> dict[str, Any]:
        """Export JSON-serializable analysis data (deterministic key and list order)."""
        findings = self.findings if top_n is None else self.findings[:top_n]
        return {
            "commit_sha": self.commit_sha,
            "root_path": self.root_path,
            "summary": {
                "files": self.total_files,
                "edges": self.total_edges,
                "total_loc": sum(f.loc for f in self.findings),
                "cycles_found": len(self.cycles),
                "cycle_search_truncated": self.cycle_search_truncated,
                "cyclic_components": self.cyclic_components,
                "risk_weights": dict(RISK_WEIGHTS),
                "modules": len(self.modules),
                "violations": len(self.violations),
            },
            "health": asdict(self.health) if self.health else None,
            "modules": [asdict(m) for m in self.modules],
            "module_edges": [asdict(e) for e in self.module_edges],
            "violations": [asdict(v) for v in self.violations],
            "findings": [asdict(f) for f in findings],
            "cycles": [
                {
                    "length": c.length,
                    "nodes": list(c.nodes),
                    "edges": [asdict(e) for e in c.edges],
                }
                for c in self.cycles
            ],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    "line": d["line"],
                    "raw_import": d["raw_import"],
                }
                for u, v, d in sorted(self.graph.edges(data=True), key=lambda e: (e[0], e[1]))
            ],
        }


def build_graph(parse_result: ParseResult) -> nx.DiGraph:
    """Stage 3: Build a directed graph of internal file dependencies (sorted insertion)."""
    graph: nx.DiGraph = nx.DiGraph()
    for path in sorted(parse_result.files):
        pf = parse_result.files[path]
        graph.add_node(
            path,
            module=pf.module,
            language=pf.language,
            loc=pf.loc,
            total_lines=pf.total_lines,
            primary_symbol=pf.primary_symbol,
            primary_symbol_line=pf.primary_symbol_line,
        )
    for edge in sorted(parse_result.edges, key=lambda e: (e.source, e.target)):
        if edge.source in graph and edge.target in graph and edge.source != edge.target:
            graph.add_edge(edge.source, edge.target, line=edge.line, raw_import=edge.raw_import)
    return graph


def _canonical_cycle(nodes: list[str]) -> tuple[str, ...]:
    """Rotate a cycle so it starts at its lexicographically smallest node."""
    pivot = nodes.index(min(nodes))
    return tuple(nodes[pivot:] + nodes[:pivot])


def find_cycles(
    graph: nx.DiGraph,
    min_len: int = MIN_CYCLE_LEN,
    max_len: int = MAX_CYCLE_LEN,
    per_scc_cap: int = MAX_CYCLES_PER_SCC,
    total_cap: int = MAX_CYCLES_TOTAL,
) -> tuple[list[Cycle], bool, list[set[str]]]:
    """Find bounded circular dependencies.

    Search runs per strongly connected component (sorted by smallest member), with
    a length bound and count caps so the cost stays bounded on huge, dense graphs.
    Returns (cycles sorted by (length, nodes), truncated flag, cyclic SCCs).
    """
    # networkx iterates internal sets during SCC/cycle search. String hashes are
    # randomized per process (PYTHONHASHSEED), so run the search on an integer-
    # relabeled copy (ints hash to themselves) built in sorted order, then map back.
    names = sorted(graph.nodes)
    index = {name: i for i, name in enumerate(names)}
    int_graph: nx.DiGraph = nx.DiGraph()
    int_graph.add_nodes_from(range(len(names)))
    int_graph.add_edges_from(sorted((index[u], index[v]) for u, v in graph.edges))

    int_sccs = [scc for scc in nx.strongly_connected_components(int_graph) if len(scc) >= min_len]
    int_sccs.sort(key=min)

    found: set[tuple[str, ...]] = set()
    truncated = False
    for scc in int_sccs:
        if len(found) >= total_cap:
            truncated = True
            break
        sub = nx.DiGraph()
        sub.add_nodes_from(sorted(scc))
        sub.add_edges_from(sorted(int_graph.subgraph(scc).edges))
        budget = min(per_scc_cap, total_cap - len(found))
        # Pull one extra item to detect truncation without enumerating everything.
        raw = list(islice(nx.simple_cycles(sub, length_bound=max_len), budget + 1))
        if len(raw) > budget:
            truncated = True
            raw = raw[:budget]
        for cyc in raw:
            if min_len <= len(cyc) <= max_len:
                found.add(_canonical_cycle([names[i] for i in cyc]))

    sccs = [{names[i] for i in scc} for scc in int_sccs]

    cycles: list[Cycle] = []
    for nodes in sorted(found, key=lambda c: (len(c), c)):
        edges = tuple(
            EdgeEvidence(
                source=u,
                target=v,
                line=graph.edges[u, v]["line"],
                raw_import=graph.edges[u, v]["raw_import"],
            )
            for u, v in zip(nodes, nodes[1:] + nodes[:1])
        )
        cycles.append(Cycle(nodes=nodes, edges=edges))
    return cycles, truncated, sccs


def _log_norm(value: int, max_value: int) -> float:
    """Log-scale normalize to [0, 1] so a single outlier doesn't flatten everyone else."""
    if max_value <= 0 or value <= 0:
        return 0.0
    return math.log1p(value) / math.log1p(max_value)


def _flags(m: NodeMetrics, thresholds: dict[str, int]) -> list[str]:
    """Deterministic rule hits explaining why a node is risky."""
    flags: list[str] = []
    if m.fan_in >= thresholds["high_fan_in"]:
        flags.append(f"fan_in {m.fan_in} >= {thresholds['high_fan_in']}")
    if m.fan_out >= thresholds["high_fan_out"]:
        flags.append(f"fan_out {m.fan_out} >= {thresholds['high_fan_out']}")
    if m.churn >= thresholds["high_churn_commits"]:
        flags.append(f"churn {m.churn} >= {thresholds['high_churn_commits']}")
    if m.loc >= thresholds["max_file_loc"]:
        flags.append(f"loc {m.loc} >= {thresholds['max_file_loc']}")
    if m.cycles > 0:
        flags.append(f"in {m.cycles} cycle(s)")
    elif m.in_cyclic_component:
        flags.append("in cyclic component")
    return flags


def compute_metrics(
    graph: nx.DiGraph,
    churn_by_file: dict[str, int],
    cycles: list[Cycle],
    cyclic_sccs: list[set[str]],
    thresholds: dict[str, int] | None = None,
) -> list[NodeMetrics]:
    """Stage 5: Per-node metrics, normalized 0–100 Risk Score, sorted by (-risk_score, file_path)."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    cycle_count: dict[str, int] = {}
    for cyc in cycles:
        for node in cyc.nodes:
            cycle_count[node] = cycle_count.get(node, 0) + 1
    cyclic_nodes: set[str] = set().union(*cyclic_sccs) if cyclic_sccs else set()

    metrics: list[NodeMetrics] = []
    for node in sorted(graph.nodes):
        data = graph.nodes[node]
        metrics.append(
            NodeMetrics(
                file_path=node,
                module=data["module"],
                language=data["language"],
                primary_symbol=data["primary_symbol"],
                primary_symbol_line=data["primary_symbol_line"],
                line_start=1,
                line_end=data["total_lines"],
                fan_in=graph.in_degree(node),
                fan_out=graph.out_degree(node),
                loc=data["loc"],
                churn=churn_by_file.get(node, 0),
                cycles=cycle_count.get(node, 0),
                in_cyclic_component=node in cyclic_nodes,
            )
        )

    if not metrics:
        return metrics

    maxima = {
        "fan_in": max(m.fan_in for m in metrics),
        "fan_out": max(m.fan_out for m in metrics),
        "churn": max(m.churn for m in metrics),
        "loc": max(m.loc for m in metrics),
        "cycles": max(m.cycles for m in metrics),
    }
    for m in metrics:
        score = sum(
            weight * _log_norm(getattr(m, key), maxima[key])
            for key, weight in RISK_WEIGHTS.items()
        )
        m.risk_score = round(100.0 * score, 2)
        m.flags = _flags(m, th)

    metrics.sort(key=lambda m: (-m.risk_score, m.file_path))
    return metrics


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    return []


def _matches(path: str, module: str, patterns: list[str]) -> bool:
    """Glob-match a file against patterns that may target its module name or its path."""
    return any(fnmatchcase(module, p) or fnmatchcase(path, p) for p in patterns)


def evaluate_rules(graph: nx.DiGraph, rules: dict[str, Any] | None) -> list[Violation]:
    """Check import edges against `forbidden_module_dependencies` and `layers` rules.

    forbidden_module_dependencies: [{name?, from, to, reason?}] where `from`/`to` are glob
      pattern(s) matched against the module name OR the file path.
    layers: ordered top -> bottom, [{name, paths}]; a file belongs to the first layer whose
      pattern matches. An import from a lower layer to a higher one is a violation.
    """
    rules = rules or {}
    forbidden = rules.get("forbidden_module_dependencies") or rules.get("boundaries") or []
    layers = rules.get("layers") or []
    if not forbidden and not layers:
        return []

    def layer_of(path: str, module: str) -> int | None:
        for idx, layer in enumerate(layers):
            if isinstance(layer, dict) and _matches(
                path, module, _as_list(layer.get("paths")) + _as_list(layer.get("modules"))
            ):
                return idx
        return None

    found: dict[tuple[str, str, str], Violation] = {}
    for u, v, d in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1])):
        mu, mv = graph.nodes[u]["module"], graph.nodes[v]["module"]
        for i, rule in enumerate(forbidden):
            if not isinstance(rule, dict):
                continue
            src, dst = _as_list(rule.get("from")), _as_list(rule.get("to"))
            if src and dst and _matches(u, mu, src) and _matches(v, mv, dst):
                name = str(rule.get("name") or f"{'|'.join(src)} -> {'|'.join(dst)}")
                reason = str(rule.get("reason") or "forbidden dependency")
                found[(u, v, name)] = Violation(u, v, d["line"], d["raw_import"], name, reason)
        if layers:
            lu, lv = layer_of(u, mu), layer_of(v, mv)
            if lu is not None and lv is not None and lu > lv:
                nu = str(layers[lu].get("name", lu))
                nv = str(layers[lv].get("name", lv))
                name = f"layer {nu} -> {nv}"
                found[(u, v, name)] = Violation(
                    u, v, d["line"], d["raw_import"], name,
                    f"lower layer '{nu}' must not depend on higher layer '{nv}'")
    return [found[k] for k in sorted(found)]


def build_module_graph(
    graph: nx.DiGraph, findings: list[NodeMetrics], violations: list[Violation]
) -> tuple[list[ModuleMetrics], list[ModuleEdge], int]:
    """Aggregate the file graph into modules. Returns (modules, module_edges, cross_edges)."""
    by_module: dict[str, list[NodeMetrics]] = {}
    for m in findings:
        if not m.is_noise:  # Empty isolated files would only dilute module averages.
            by_module.setdefault(m.module, []).append(m)

    weights: dict[tuple[str, str], int] = {}
    internal: dict[str, int] = {}
    fan_in: dict[str, int] = {}
    fan_out: dict[str, int] = {}
    for u, v in graph.edges:
        mu, mv = graph.nodes[u]["module"], graph.nodes[v]["module"]
        if mu == mv:
            internal[mu] = internal.get(mu, 0) + 1
        else:
            weights[(mu, mv)] = weights.get((mu, mv), 0) + 1
            fan_out[mu] = fan_out.get(mu, 0) + 1
            fan_in[mv] = fan_in.get(mv, 0) + 1

    mgraph: nx.DiGraph = nx.DiGraph()
    mgraph.add_nodes_from(sorted(by_module))
    mgraph.add_edges_from(sorted(weights))
    # Only membership is used, so set iteration order cannot affect the output.
    cyclic_of: dict[str, int] = {}
    for i, scc in enumerate(nx.strongly_connected_components(mgraph)):
        if len(scc) > 1:
            for name in scc:
                cyclic_of[name] = i

    viol_edges: dict[tuple[str, str], int] = {}
    viol_mod: dict[str, int] = {}
    for v in violations:
        key = (graph.nodes[v.source]["module"], graph.nodes[v.target]["module"])
        viol_edges[key] = viol_edges.get(key, 0) + 1
        viol_mod[key[0]] = viol_mod.get(key[0], 0) + 1

    modules: list[ModuleMetrics] = []
    for name in sorted(by_module):
        files = by_module[name]  # Already in (-risk, path) order
        modules.append(ModuleMetrics(
            name=name,
            files=len(files),
            loc=sum(f.loc for f in files),
            avg_risk=round(sum(f.risk_score for f in files) / len(files), 2),
            max_risk=max(f.risk_score for f in files),
            internal_edges=internal.get(name, 0),
            fan_in=fan_in.get(name, 0),
            fan_out=fan_out.get(name, 0),
            in_cycle=name in cyclic_of,
            violations=viol_mod.get(name, 0),
            top_files=[f.file_path for f in files[:5]],
        ))

    edges = [
        ModuleEdge(
            source=a, target=b, weight=w,
            cycle=a in cyclic_of and cyclic_of.get(a) == cyclic_of.get(b),
            mutual=(b, a) in weights,
            violations=viol_edges.get((a, b), 0),
        )
        for (a, b), w in sorted(weights.items())
    ]
    return modules, edges, sum(weights.values())


GRADES: tuple[tuple[float, str], ...] = ((85.0, "A"), (70.0, "B"), (55.0, "C"), (40.0, "D"))


def compute_health(
    findings: list[NodeMetrics],
    total_edges: int,
    cross_edges: int,
    modules: list[ModuleMetrics],
    violations: list[Violation],
    thresholds: dict[str, int],
) -> HealthScore:
    """Deterministic 0-100 health score: 100 minus five bounded penalties.

    cycles        30 * min(1, files_in_cyclic_components / files / 0.25)
    hotspots      25 * min(1, files_over_any_absolute_threshold / files / 0.20)
    module_cycles 20 * modules_in_cross_module_cycles / modules
    coupling      15 * max(0, (cross_module_edges / edges - 0.5) / 0.5)
    violations    10 * min(1, violating_edges / edges / 0.05)
    Grade: A >= 85, B >= 70, C >= 55, D >= 40, else F.
    """
    n = max(len(findings), 1)
    e = max(total_edges, 1)
    th = {**DEFAULT_THRESHOLDS, **thresholds}
    hot = sum(
        1 for m in findings
        if m.fan_in >= th["high_fan_in"] or m.fan_out >= th["high_fan_out"]
        or m.loc >= th["max_file_loc"] or m.churn >= th["high_churn_commits"]
    )
    cyclic = sum(1 for m in findings if m.in_cyclic_component)
    mods = max(len(modules), 1)
    ratios = {
        "cycles": cyclic / n,
        "hotspots": hot / n,
        "module_cycles": sum(1 for m in modules if m.in_cycle) / mods,
        "coupling": cross_edges / e if total_edges else 0.0,
        "violations": len({(v.source, v.target) for v in violations}) / e if total_edges else 0.0,
    }
    penalties = {
        "cycles": 30.0 * min(1.0, ratios["cycles"] / 0.25),
        "hotspots": 25.0 * min(1.0, ratios["hotspots"] / 0.20),
        "module_cycles": 20.0 * ratios["module_cycles"],
        "coupling": 15.0 * max(0.0, (ratios["coupling"] - 0.5) / 0.5),
        "violations": 10.0 * min(1.0, ratios["violations"] / 0.05),
    }
    score = round(max(0.0, 100.0 - sum(penalties.values())), 1)
    grade = next((g for cutoff, g in GRADES if score >= cutoff), "F")
    components = {
        k: {"ratio": round(ratios[k], 4), "penalty": round(penalties[k], 2)} for k in penalties
    }
    return HealthScore(score=score, grade=grade, components=components)


def analyze(
    parse_result: ParseResult,
    repo_info: RepoInfo,
    thresholds: dict[str, int] | None = None,
    rules: dict[str, Any] | None = None,
) -> AnalysisResult:
    """Run Stage 3 (graph, module graph) + Stage 5 (cycles, metrics, rules, health, ranking)."""
    graph = build_graph(parse_result)
    cycles, truncated, sccs = find_cycles(graph)
    findings = compute_metrics(graph, repo_info.churn_by_file, cycles, sccs, thresholds)

    violations = evaluate_rules(graph, rules)
    per_node: dict[str, list[str]] = {}
    for v in violations:
        per_node.setdefault(v.source, []).append(v.rule)
    for m in findings:
        for rule in sorted(set(per_node.get(m.file_path, []))):
            m.flags.append(f"architecture_violation: {rule}")

    modules, module_edges, cross = build_module_graph(graph, findings, violations)
    health = compute_health(
        findings, graph.number_of_edges(), cross, modules, violations, thresholds or {})
    return AnalysisResult(
        root_path=str(parse_result.root_path),
        commit_sha=repo_info.commit_sha,
        graph=graph,
        findings=findings,
        cycles=cycles,
        cycle_search_truncated=truncated,
        cyclic_components=len(sccs),
        modules=modules,
        module_edges=module_edges,
        violations=violations,
        health=health,
    )
