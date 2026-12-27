"""Build a self-contained Overleaf-ready LaTeX package from report/main.tex and results/.

Rewrites `../results/tables/` -> `tables/` and `../results/figures/` -> `figures/`,
copies only the referenced `.tex` tables, `.png` figures, and `references.bib`,
sanitizes any stray Unicode `±` or em-dash, verifies all refs/cites/paths/labels,
and optionally creates a local `.zip` archive ready for direct Overleaf upload.
"""

from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path


def _sanitize_table_tex(text: str) -> str:
    return text.replace("±", r"$\pm$")


def build_overleaf_bundle(
    report_dir: Path,
    results_dir: Path,
    out_dir: Path,
    make_zip: bool = False,
    zip_path: Path | None = None,
) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    main_tex = (report_dir / "main.tex").read_text(encoding="utf-8")
    bib_src = report_dir / "references.bib"
    shutil.copy2(bib_src, out_dir / "references.bib")

    # Copy referenced tables
    table_refs = sorted(set(re.findall(r"\\input\{\.\./results/tables/([^}]+)\}", main_tex)))
    copied_tables: list[Path] = []
    for rel in table_refs:
        src = results_dir / "tables" / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing LaTeX table referenced by main.tex: {src}")
        dst = out_dir / "tables" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(_sanitize_table_tex(src.read_text(encoding="utf-8")), encoding="utf-8")
        copied_tables.append(dst)

    # Copy referenced figures
    fig_refs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./results/figures/([^}]+)\}", main_tex)))
    for rel in fig_refs:
        src = results_dir / "figures" / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing figure referenced by main.tex: {src}")
        dst = out_dir / "figures" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Rewrite relative paths for standalone Overleaf project root
    rewritten = (
        main_tex.replace("../results/tables/", "tables/")
        .replace("../results/figures/", "figures/")
        .replace("—", "---")
    )
    (out_dir / "main.tex").write_text(rewritten, encoding="utf-8")

    # Verify self-contained package
    errors: list[str] = []
    if "../results/" in rewritten:
        errors.append("Remaining '../results/' path found in overleaf/main.tex")

    for inp in re.findall(r"\\input\{([^}]+)\}", rewritten):
        if not (out_dir / inp).is_file():
            errors.append(f"Missing bundled \\input target: {inp}")
    for img in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", rewritten):
        if not (out_dir / img).is_file():
            errors.append(f"Missing bundled \\includegraphics target: {img}")

    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", rewritten):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack[-1] != m.group(2):
            errors.append(f"Unmatched \\end{{{m.group(2)}}} in main.tex")
        else:
            stack.pop()
    if stack:
        errors.append(f"Unclosed environments in main.tex: {stack}")

    open_b = len(re.findall(r"(?<!\\)\{", rewritten))
    close_b = len(re.findall(r"(?<!\\)\}", rewritten))
    if open_b != close_b:
        errors.append(f"Unbalanced braces in main.tex: {{={open_b}, }}={close_b}")

    all_labels: dict[str, list[str]] = {}
    for lbl in re.findall(r"\\label\{([^}]+)\}", rewritten):
        all_labels.setdefault(lbl, []).append("main.tex")
    for tbl in copied_tables:
        t = tbl.read_text(encoding="utf-8")
        if "±" in t:
            errors.append(f"Unicode ± remaining in {tbl.name}")
        for m in re.finditer(r"\\caption\{([^}]*)\}", t):
            if re.search(r"(?<!\\)_", m.group(1)):
                errors.append(f"Unescaped '_' in caption of {tbl.name}: {m.group(1)!r}")
        for lbl in re.findall(r"\\label\{([^}]+)\}", t):
            all_labels.setdefault(lbl, []).append(tbl.name)

    dups = {k: v for k, v in all_labels.items() if len(v) > 1}
    if dups:
        errors.append(f"Duplicate labels: {dups}")

    for ref in re.findall(r"\\ref\{([^}]+)\}", rewritten):
        if ref not in all_labels:
            errors.append(f"Missing \\ref target: {ref}")

    bib = (out_dir / "references.bib").read_text(encoding="utf-8")
    bibkeys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    cites = {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", rewritten) for k in g.split(",")}
    missing_bib = sorted(cites - bibkeys)
    if missing_bib:
        errors.append(f"Missing BibTeX keys: {missing_bib}")

    non_ascii = sorted({ch for ch in rewritten if ord(ch) > 127})
    if non_ascii:
        errors.append(f"Non-ASCII chars in overleaf/main.tex: {non_ascii}")

    if errors:
        raise RuntimeError("Overleaf bundle validation failed:\n  - " + "\n  - ".join(errors))

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(
        f"Validated Overleaf bundle: {out_dir} "
        f"({len(copied_tables)} tables, {len(fig_refs)} figures, "
        f"{total_bytes / 1024 / 1024:.2f} MB)"
    )

    if make_zip:
        target_zip = zip_path or (report_dir / "Optical_Flow_Overleaf_Report.zip")
        with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(out_dir))
        print(f"Wrote Overleaf ZIP: {target_zip} ({target_zip.stat().st_size / 1024 / 1024:.2f} MB)")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained Overleaf-ready LaTeX bundle.")
    parser.add_argument("--report-dir", type=Path, default=Path("report"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("report/overleaf"))
    parser.add_argument("--zip", action="store_true", help="Also emit local gitignored .zip for Overleaf upload.")
    parser.add_argument("--zip-path", type=Path, default=None)
    args = parser.parse_args()
    build_overleaf_bundle(args.report_dir, args.results_dir, args.out_dir, make_zip=args.zip, zip_path=args.zip_path)


if __name__ == "__main__":
    main()
