#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-dependency architecture linter, module boundary guard, and anti-bloat ratchet (ENH-006)."""

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_LIMITS = {"py_file": 400, "js_file": 400, "css_file": 500, "py_func": 60}
EXCLUDED_DIRS: Set[str] = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".worktrees", "dist", "build", "migrations", "tests", ".protocol_states",
}
JS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
JS_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
JS_IMPORT_RE = re.compile(
    r"""(?:(?:import|export)\s+(?:[^'"]*?\s+from\s+)?|import\s*\(\s*)['"]([^'"]+)['"]""",
    re.DOTALL,
)
TAB_ORCHESTRATORS: Set[str] = {"tab_manager.js"}
ROUTER_PREFIXES = ("app.routers", "gateway.app.routers", "app.quant_levels.router", "gateway.app.quant_levels.router")


def _posix_rel(path: Path, repo: Path) -> str:
    return path.resolve().relative_to(repo.resolve()).as_posix()


def _is_excluded(rel_parts: Tuple[str, ...]) -> bool:
    return any(part in EXCLUDED_DIRS or part.startswith(".worktree") for part in rel_parts)


def collect_files(repo: Path, explicit_files: Optional[List[str]] = None) -> List[Path]:
    repo_root = repo.resolve()
    if explicit_files:
        found = []
        for raw in explicit_files:
            p = (repo_root / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
            if not p.is_file() or p.suffix.lower() not in {".py", ".js", ".css"}:
                continue
            if not p.is_relative_to(repo_root):
                continue
            if _is_excluded(p.relative_to(repo_root).parts):
                continue
            found.append(p)
        return sorted(found)

    collected: List[Path] = []
    for p in repo_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".py", ".js", ".css"}:
            continue
        rel = p.relative_to(repo_root)
        if _is_excluded(rel.parts):
            continue
        if p.suffix.lower() in {".js", ".css"} and "frontend" in rel.parts and "src" not in rel.parts:
            continue
        collected.append(p)
    return sorted(collected)


def _iter_python_functions(tree: ast.AST, prefix: str = "") -> List[Tuple[str, int]]:
    results: List[Tuple[str, int]] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            results.extend(_iter_python_functions(node, f"{prefix}{node.name}."))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = getattr(node, "end_lineno", node.lineno)
            length = int(end_line) - int(node.lineno) + 1
            qual = f"{prefix}{node.name}"
            results.append((qual, length))
            results.extend(_iter_python_functions(node, f"{qual}."))
        else:
            results.extend(_iter_python_functions(node, prefix))
    return results


def _is_router_module(mod: str) -> bool:
    return any(mod == p or mod.startswith(f"{p}.") for p in ROUTER_PREFIXES)


def _find_router_violations(rel: str, tree: ast.AST) -> List[Dict[str, str]]:
    in_routers_dir = rel.startswith("gateway/app/routers/") and not rel.endswith("/__init__.py")
    if not (in_routers_dir or rel == "gateway/app/quant_levels/router.py"):
        return []
    violations: List[Dict[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_rel_sibling = in_routers_dir and (
                node.level == 1 or (node.level == 2 and (mod == "routers" or mod.startswith("routers.")))
            )
            if _is_router_module(mod) or is_rel_sibling:
                target = mod if mod else f"{'.' * node.level}{node.names[0].name}"
                violations.append({"file": rel, "rule": "router-to-router", "target": target})
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _is_router_module(alias.name):
                    violations.append({"file": rel, "rule": "router-to-router", "target": alias.name})
    return violations


def _find_tab_violations(rel: str, content: str) -> List[Dict[str, str]]:
    if not rel.startswith("frontend/src/tabs/") or not rel.endswith(".js"):
        return []
    subpath = rel[len("frontend/src/tabs/"):]
    if subpath in TAB_ORCHESTRATORS:
        return []
    cleaned = JS_LINE_COMMENT_RE.sub("", JS_BLOCK_COMMENT_RE.sub("", content))
    is_nested_slice = "/" in subpath
    slice_name = subpath.split("/", 1)[0] if is_nested_slice else ""
    violations: List[Dict[str, str]] = []
    for match in JS_IMPORT_RE.finditer(cleaned):
        spec = match.group(1).split("?", 1)[0]
        if is_nested_slice:
            if spec.startswith("../") and not spec.startswith("../../"):
                target_part = spec[len("../"):].split("/", 1)[0]
                if target_part != slice_name and target_part not in TAB_ORCHESTRATORS:
                    violations.append({"file": rel, "rule": "tab-to-tab", "target": spec})
            elif "/tabs/" in spec:
                violations.append({"file": rel, "rule": "tab-to-tab", "target": spec})
        elif (spec.startswith("./") and spec[2:] not in TAB_ORCHESTRATORS) or "/tabs/" in spec:
            violations.append({"file": rel, "rule": "tab-to-tab", "target": spec})
    return violations


def scan_repo(repo: Path, explicit_files: Optional[List[str]] = None) -> Dict[str, Any]:
    files = collect_files(repo, explicit_files)
    file_lines: Dict[str, int] = {}
    function_lines: Dict[str, int] = {}
    boundary_hits: List[Dict[str, str]] = []
    syntax_errors: List[str] = []
    js_files: List[Path] = []

    for path in files:
        rel = _posix_rel(path, repo)
        text = path.read_text(encoding="utf-8", errors="replace")
        file_lines[rel] = len(text.splitlines())
        suffix = path.suffix.lower()

        if suffix == ".py":
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError as exc:
                syntax_errors.append(f"{rel}:{exc.lineno}: Python syntax error: {exc.msg}")
                continue
            for qual, fn_len in _iter_python_functions(tree):
                key = f"{rel}::{qual}"
                function_lines[key] = max(function_lines.get(key, 0), fn_len)
            boundary_hits.extend(_find_router_violations(rel, tree))
        elif suffix == ".js":
            js_files.append(path)
            boundary_hits.extend(_find_tab_violations(rel, text))

    deduped = sorted({(b["file"], b["rule"], b["target"]) for b in boundary_hits})
    return {
        "files_scanned": len(files),
        "file_lines": file_lines,
        "function_lines": function_lines,
        "boundary_hits": [{"file": f, "rule": r, "target": t} for f, r, t in deduped],
        "syntax_errors": syntax_errors,
        "js_files": js_files,
    }


def _file_cap(rel: str, limits: Dict[str, int]) -> int:
    if rel.endswith(".py"):
        return limits["py_file"]
    return limits["js_file"] if rel.endswith(".js") else limits["css_file"]


def build_baseline(scan: Dict[str, Any], limits: Dict[str, int]) -> Dict[str, Any]:
    return {
        "version": 1,
        "limits": dict(limits),
        "file_lines": {r: c for r, c in sorted(scan["file_lines"].items()) if c > _file_cap(r, limits)},
        "function_lines": {k: c for k, c in sorted(scan["function_lines"].items()) if c > limits["py_func"]},
        "boundary_violations": scan["boundary_hits"],
    }


def load_baseline(repo: Path) -> Dict[str, Any]:
    baseline_path = repo / ".arch_baseline.json"
    if not baseline_path.exists():
        return {"version": 1, "limits": dict(DEFAULT_LIMITS), "file_lines": {}, "function_lines": {}, "boundary_violations": []}
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    limits = dict(DEFAULT_LIMITS)
    limits.update(data.get("limits", {}))
    return {
        "version": data.get("version", 1),
        "limits": limits,
        "file_lines": data.get("file_lines", {}),
        "function_lines": data.get("function_lines", {}),
        "boundary_violations": data.get("boundary_violations", []),
    }


def evaluate_ratchet(scan: Dict[str, Any], baseline: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    limits = baseline["limits"]
    base_files: Dict[str, int] = baseline["file_lines"]
    base_funcs: Dict[str, int] = baseline["function_lines"]
    base_bounds = {(b["file"], b["rule"], b["target"]) for b in baseline["boundary_violations"]}
    violations: List[str] = list(scan["syntax_errors"])
    shrink_hints: List[str] = []

    for rel, count in sorted(scan["file_lines"].items()):
        cap = _file_cap(rel, limits)
        if rel in base_files:
            if count > base_files[rel]:
                violations.append(f"[FILE-RATCHET] {rel}: {count} lines exceeds grandfathered baseline {base_files[rel]} (cap {cap})")
            elif count < base_files[rel]:
                shrink_hints.append(f"{rel}: shrank {base_files[rel]} -> {count} lines (run --generate-baseline to tighten)")
        elif count > cap:
            violations.append(f"[FILE-CAP] {rel}: {count} lines exceeds cap of {cap}")

    for key, count in sorted(scan["function_lines"].items()):
        cap = limits["py_func"]
        if key in base_funcs:
            if count > base_funcs[key]:
                violations.append(f"[FUNC-RATCHET] {key}: {count} lines exceeds grandfathered baseline {base_funcs[key]} (cap {cap})")
            elif count < base_funcs[key]:
                shrink_hints.append(f"{key}: shrank {base_funcs[key]} -> {count} lines")
        elif count > cap:
            violations.append(f"[FUNC-CAP] {key}: {count} lines exceeds cap of {cap}")

    for hit in scan["boundary_hits"]:
        if (hit["file"], hit["rule"], hit["target"]) not in base_bounds:
            violations.append(f"[BOUNDARY:{hit['rule']}] {hit['file']} must not import '{hit['target']}'")

    return violations, shrink_hints


def run_external_linters(repo: Path, js_files: List[Path]) -> Tuple[List[str], List[Dict[str, str]]]:
    violations: List[str] = []
    statuses: List[Dict[str, str]] = []

    ruff_bin = shutil.which("ruff")
    ruff_cfg = repo / "ruff.toml"
    if ruff_bin and ruff_cfg.exists():
        proc = subprocess.run(
            [ruff_bin, "check", "--config", str(ruff_cfg), "--no-cache", str(repo)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            violations.append(f"[RUFF] ruff check failed:\n{(proc.stdout + proc.stderr).strip()[:1200]}")
            statuses.append({"tool": "ruff", "status": "failed"})
        else:
            statuses.append({"tool": "ruff", "status": "passed"})
    else:
        statuses.append({"tool": "ruff", "status": "skipped", "reason": "not installed" if not ruff_bin else "no ruff.toml"})

    node_bin = shutil.which("node")
    if node_bin and js_files:
        node_failed = False
        for js_path in js_files:
            proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                node_failed = True
                violations.append(f"[NODE-CHECK] {_posix_rel(js_path, repo)}: {(proc.stderr or proc.stdout).strip()[:400]}")
        statuses.append({"tool": "node --check", "status": "failed" if node_failed else "passed"})
    elif js_files:
        statuses.append({"tool": "node --check", "status": "skipped", "reason": "node not installed"})

    return violations, statuses


def main() -> int:
    parser = argparse.ArgumentParser(description="Quant System Architecture Linter & Anti-Bloat Ratchet")
    parser.add_argument("--repo", default=".", help="Repository directory to lint")
    parser.add_argument("--files", nargs="*", default=None, help="Optional subset of relative file paths")
    parser.add_argument("--generate-baseline", action="store_true", help="Write .arch_baseline.json for the repo")
    parser.add_argument("--no-external", action="store_true", help="Skip optional ruff/node external checks")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    scan = scan_repo(repo, args.files)
    if args.generate_baseline:
        baseline = build_baseline(scan, DEFAULT_LIMITS)
        out_path = repo / ".arch_baseline.json"
        out_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {out_path} ({len(baseline['file_lines'])} files, {len(baseline['function_lines'])} funcs, {len(baseline['boundary_violations'])} boundaries)")
        return 0

    violations, shrink_hints = evaluate_ratchet(scan, load_baseline(repo))
    ext_statuses: List[Dict[str, str]] = []
    if not args.no_external:
        ext_violations, ext_statuses = run_external_linters(repo, scan["js_files"])
        violations.extend(ext_violations)

    passed = len(violations) == 0
    if args.json:
        print(json.dumps({
            "status": "passed" if passed else "failed",
            "repo": repo.name,
            "files_scanned": scan["files_scanned"],
            "violations_count": len(violations),
            "violations": violations,
            "shrink_hints_count": len(shrink_hints),
            "external_linters": ext_statuses,
        }, indent=2))
    else:
        for ext in ext_statuses:
            note = f" ({ext['reason']})" if ext.get("reason") else ""
            print(f"[LINTER] {ext['tool']}: {ext['status'].upper()}{note}")
        if passed:
            print(f"[PASS] arch_lint ({repo.name}): {scan['files_scanned']} files scanned, 0 violations.")
            if shrink_hints:
                print(f"[TIP] {len(shrink_hints)} grandfathered item(s) shrank — run --generate-baseline to tighten ratchet.")
        else:
            print(f"[FAIL] arch_lint ({repo.name}): {len(violations)} violation(s):")
            for v in violations:
                print(f"  - {v}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
