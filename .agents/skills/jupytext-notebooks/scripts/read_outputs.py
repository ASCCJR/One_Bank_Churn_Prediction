#!/usr/bin/env python3
"""Lê saídas (e opcionalmente código) de notebooks .ipynb em formato limpo para IA.

Projetado para auditoria rápida de notebooks sem carregar JSON bruto nem imagens
em base64. Usa apenas biblioteca padrão do Python (compatível com `python`,
`py` ou `uv run python`).

Exemplos:
    uv run python .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebook.ipynb
    uv run python .agents/skills/jupytext-notebooks/scripts/read_outputs.py . --errors-only
    uv run python .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebook.ipynb --cell 2,5 --with-code
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

VISUAL_MIME_PREFIXES = (
    "image/",
    "application/vnd.plotly",
    "application/vnd.vegalite",
    "application/vnd.vega",
    "application/vnd.bokeh",
)

OPAQUE_TEXT_PLAIN_RE = re.compile(
    r"^\s*<(?:"
    r"Figure\b|"
    r"matplotlib\.|"
    r"Axes\w*\b|"
    r"IPython\.core\.display\.|"
    r"PIL\.|"
    r"plotly\.|"
    r"altair\.|"
    r"seaborn\.|"
    r"bokeh\.|"
    r"[\w.]+ .*at 0x[0-9a-fA-F]+"
    r")[^>]*>\s*$"
)


def join_nb_field(value: str | list[str] | None) -> str:
    """Converte campo de texto do nbformat (str ou list[str]) em str."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "".join(value)
    return str(value)


def clean_ansi(text: str) -> str:
    """Remove códigos de escape ANSI (cores de traceback do Colab/IPython)."""
    return ANSI_ESCAPE_RE.sub("", text)


def normalize_stream(text: str) -> str:
    """Limpa ANSI e resolve sobrescritas com '\\r' (ex.: barras de progresso tqdm)."""
    text = clean_ansi(text).replace("\r\n", "\n")
    normalized_lines: list[str] = []
    for line in text.split("\n"):
        if "\r" in line:
            parts = [part for part in line.split("\r") if part]
            normalized_lines.append(parts[-1] if parts else "")
        else:
            normalized_lines.append(line)
    return "\n".join(normalized_lines)


def is_opaque_repr(text: str) -> bool:
    """Detecta representações genéricas de objetos gráficos/display sem dados úteis."""
    stripped = text.strip()
    if not stripped:
        return True
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    return all(OPAQUE_TEXT_PLAIN_RE.match(line) is not None for line in lines)


def extract_heading(markdown_source: str) -> str | None:
    """Extrai o último título Markdown (#, ##, ...) de uma célula."""
    last_heading: str | None = None
    for line in markdown_source.splitlines():
        stripped = line.strip()
        if re.match(r"^#{1,6}\s+\S", stripped):
            last_heading = re.sub(r"^#{1,6}\s+", "", stripped).strip()
    return last_heading


def extract_cell_preview(code_source: str, max_len: int = 60) -> str:
    """Extrai a primeira linha informativa de uma célula de código para contexto."""
    fallback = ""
    for line in code_source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not fallback:
            fallback = stripped
        # Ignora linhas decorativas puras (# ====, # ----) e docstrings delimitadoras
        if re.match(r"^#\s*[=\-*─━_]{3,}\s*$", stripped) or stripped in ('"""', "'''"):
            continue
        preview = stripped
        break
    else:
        preview = fallback

    if len(preview) > max_len:
        return preview[: max_len - 3] + "..."
    return preview or "(vazia)"


def truncate_text(text: str, max_chars: int | None) -> str:
    """Trunca textos longos preservando início (60%) e fim (40%)."""
    if max_chars is None or len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.6)
    tail_len = max_chars - head_len
    omitted = text[head_len : len(text) - tail_len]
    omitted_lines = omitted.count("\n")
    marker = (
        f"\n\n... [TRUNCADO: {len(omitted)} caracteres / ~{omitted_lines} linhas "
        f"omitidos; use --full para ver tudo] ...\n\n"
    )
    return text[:head_len].rstrip() + marker + text[len(text) - tail_len :].lstrip()


def parse_cell_outputs(outputs: list[dict]) -> dict:
    """Extrai texto útil, erros e metadados visuais dos outputs de uma célula."""
    parts: list[str] = []
    visual_mimes: list[str] = []
    has_meaningful_text = False
    has_error = False

    for output in outputs:
        otype = output.get("output_type", "")

        if otype == "error":
            has_error = True
            has_meaningful_text = True
            ename = output.get("ename", "Error")
            evalue = clean_ansi(str(output.get("evalue", "")))
            parts.append(f"[ERRO] {ename}: {evalue}")
            traceback_lines = output.get("traceback")
            if traceback_lines:
                trace = clean_ansi("\n".join(traceback_lines))
                parts.append(trace)

        elif otype == "stream":
            stream_name = output.get("name", "stdout")
            raw_text = normalize_stream(join_nb_field(output.get("text"))).strip("\n")
            if raw_text.strip():
                has_meaningful_text = True
                if stream_name == "stderr":
                    parts.append(f"[stderr]\n{raw_text}")
                else:
                    parts.append(raw_text)

        elif otype in ("display_data", "execute_result") or "data" in output:
            data = output.get("data", {})
            if not isinstance(data, dict):
                continue

            found_visual = [
                mime
                for mime in data
                if any(mime.startswith(prefix) for prefix in VISUAL_MIME_PREFIXES)
            ]
            for mime in found_visual:
                if mime not in visual_mimes:
                    visual_mimes.append(mime)

            # 1) Prioriza text/markdown (ex.: IPython.display.Markdown)
            if "text/markdown" in data:
                md_text = clean_ansi(join_nb_field(data["text/markdown"])).strip()
                if md_text:
                    has_meaningful_text = True
                    parts.append(md_text)
                    continue

            # 2) Usa text/plain se tiver conteúdo útil (não apenas repr opaco)
            if "text/plain" in data:
                plain_text = clean_ansi(join_nb_field(data["text/plain"])).strip()
                if plain_text and not is_opaque_repr(plain_text):
                    has_meaningful_text = True
                    parts.append(plain_text)
                    continue

            # 3) HTML sem representação textual útil conta como saída visual/rica
            if "text/html" in data and not found_visual and "text/html" not in visual_mimes:
                visual_mimes.append("text/html")

    return {
        "text": "\n\n".join(parts).strip(),
        "visual_mimes": visual_mimes,
        "has_meaningful_text": has_meaningful_text,
        "has_error": has_error,
        "is_visual_only": bool(visual_mimes) and not has_meaningful_text,
    }


def read_notebook(
    notebook_path: Path,
    *,
    cell_filter: set[int] | None = None,
    errors_only: bool = False,
    with_code: bool = False,
    include_empty: bool = False,
    max_chars: int | None = 4000,
) -> int:
    """Imprime o resumo auditável de um arquivo .ipynb. Retorna quantidade de erros."""
    print("=" * 80)
    print(f"NOTEBOOK: {notebook_path}")
    print("=" * 80)

    try:
        with notebook_path.open(encoding="utf-8") as f:
            nb = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERRO] Falha ao ler {notebook_path}: {exc}")
        return 1

    cells = nb.get("cells", [])
    last_heading: str | None = None
    code_cells = 0
    cells_with_outputs = 0
    error_cells = 0
    visual_only_cells = 0
    printed_cells = 0

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        source = join_nb_field(cell.get("source"))

        if ctype == "markdown":
            heading = extract_heading(source)
            if heading:
                last_heading = heading
            continue

        if ctype != "code":
            continue

        code_cells += 1
        outputs = cell.get("outputs") or []
        parsed = parse_cell_outputs(outputs)

        if outputs:
            cells_with_outputs += 1
        if parsed["has_error"]:
            error_cells += 1
        if parsed["is_visual_only"]:
            visual_only_cells += 1

        if cell_filter is not None and idx not in cell_filter:
            continue
        if errors_only and not parsed["has_error"]:
            continue
        if not outputs and not include_empty and cell_filter is None:
            continue

        printed_cells += 1
        exec_count = cell.get("execution_count")
        exec_label = str(exec_count) if exec_count is not None else "-"
        preview = extract_cell_preview(source)
        context = f"{last_heading} :: {preview}" if last_heading else preview

        print(f"\n=== Célula {idx} [exec: {exec_label}] | {context} ===")

        if with_code:
            print("[CÓDIGO]")
            print(source.rstrip() if source.strip() else "(vazia)")
            print("[OUTPUT]")

        if not outputs:
            print("(sem output)")
            continue

        if parsed["visual_mimes"]:
            print(f"[Mídia: {', '.join(parsed['visual_mimes'])}]")

        if parsed["is_visual_only"]:
            print(
                "[AVISO] Célula gera saída visual sem descrição/tabela em texto.\n"
                "        -> Adicione descrição calculada (print/Markdown) e tabela "
                "resumida na mesma célula."
            )
        elif parsed["text"]:
            print(truncate_text(parsed["text"], max_chars))
        else:
            print("(output vazio)")

    if printed_cells == 0:
        if errors_only:
            print("\n(nenhum erro encontrado nas saídas salvas)")
        else:
            print("\n(nenhuma célula correspondente aos filtros com output salvo)")

    print(
        f"\n--- Resumo: {len(cells)} células "
        f"({code_cells} código, {cells_with_outputs} com output, "
        f"{error_cells} com erro, {visual_only_cells} visuais sem texto) ---"
    )
    return error_cells


def parse_cell_args(raw_values: list[str] | None) -> set[int] | None:
    """Converte argumentos --cell ('2,5', '3') em conjunto de índices inteiros."""
    if not raw_values:
        return None
    indices: set[int] = set()
    for raw in raw_values:
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            indices.add(int(token))
    return indices


def discover_notebooks(paths: list[str]) -> list[Path]:
    """Resolve arquivos .ipynb a partir de arquivos e/ou diretórios informados."""
    discovered: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for nb in sorted(path.rglob("*.ipynb")):
                if ".ipynb_checkpoints" in nb.parts:
                    continue
                discovered.append(nb)
        else:
            discovered.append(path)
    return discovered


def main(argv: list[str] | None = None) -> int:
    # Garante UTF-8 no console do Windows para acentos, setas e símbolos
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    parser = argparse.ArgumentParser(
        description="Lê saídas salvas de notebooks .ipynb em formato limpo para auditoria."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Caminho(s) de arquivo .ipynb ou diretório para busca recursiva.",
    )
    parser.add_argument(
        "--cell",
        action="append",
        help="Filtra índices específicos de célula (ex.: --cell 2,5 ou --cell 2 --cell 5).",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Mostra apenas células que produziram erro.",
    )
    parser.add_argument(
        "--with-code",
        action="store_true",
        help="Exibe também o código-fonte de cada célula listada.",
    )
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Inclui células de código mesmo sem outputs salvos.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=4000,
        help="Limite de caracteres por célula antes de truncar (padrão: 4000).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Desativa o truncamento de outputs longos.",
    )

    args = parser.parse_args(argv)

    try:
        cell_filter = parse_cell_args(args.cell)
    except ValueError as exc:
        parser.error(f"Índice inválido em --cell: {exc}")

    notebooks = discover_notebooks(args.paths)
    if not notebooks:
        print(f"Nenhum arquivo .ipynb encontrado em: {', '.join(args.paths)}")
        return 1

    max_chars = None if args.full else args.max_chars
    for idx, nb_path in enumerate(notebooks):
        if idx > 0:
            print()
        read_notebook(
            nb_path,
            cell_filter=cell_filter,
            errors_only=args.errors_only,
            with_code=args.with_code,
            include_empty=args.include_empty,
            max_chars=max_chars,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
