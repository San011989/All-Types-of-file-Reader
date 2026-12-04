"""Report helpers: compile exact tables, parse answer tables, CSV / Excel export.

Design rule: the LLM never types the numbers of a compiled report.
  * Tabular files (CSV / Excel / tables inside PPTX): the LLM only writes a small
    JSON *plan* (which table, columns, filters, grouping). This module runs the
    plan with pandas on the real stored data, so every value is exact.
  * Prose files (PDF / TXT / PPTX text): the LLM extracts records into JSON,
    instructed to copy values exactly, in batches that cover the whole file.
Works for English, Hindi (Devanagari) and Hinglish requests.
"""
import json
import os
import re
import zipfile
from datetime import datetime
from io import BytesIO

import pandas as pd

# ---------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


# ---------------------------------------------------------------------
# "Compile / report" intent detection (English + Hindi + Hinglish)
# ---------------------------------------------------------------------

_COMPILE_REGEX = [
    r"\bcompil", r"\bconsolidat", r"\btabulat", r"\bmerge\b", r"\bcombine\b",
    r"\b(all|entire|complete|full|whole)\s+(the\s+)?(data|records|rows|details|information)\b",
    r"\b(generate|make|create|prepare|build|give|need|want)\b.*\b(report|table|sheet)\b",
    r"\b(table|tabular|report)\s+(format|form)\b",
    r"\bin\s+(a\s+)?(table|tabular)\b", r"\bas\s+(a\s+)?table\b",
    r"\b(csv|excel|xlsx)\b", r"\bdownload\b", r"\bexport\b",
    r"\b(group|grouped)\s+by\b",
    r"\b(month|year|category|region|department|state|city|class|branch|student|"
    r"product|date|day|week|quarter)[- ]?wise\b",
    r"\b(sabhi|saara|sara|poora|pura|sab)\s+(data|records|details|jankari)\b",
    r"\b(report|table)\s+(banao|bana)\b",
]
_COMPILE_HINDI = [
    "संकलित", "संकलन", "सारा डेटा", "सारा डाटा", "सभी डेटा", "सभी डाटा",
    "पूरा डेटा", "पूरा डाटा", "समस्त", "कुल डेटा", "सभी जानकारी", "पूरी जानकारी",
    "सारी जानकारी", "रिपोर्ट", "तालिका", "टेबल", "सारणी", "एक्सेल", "सीएसवी",
    "डाउनलोड", "निर्यात", "एकत्र", "मर्ज",
]


def is_compile_query(question: str) -> bool:
    q = (question or "").lower()
    if any(re.search(p, q) for p in _COMPILE_REGEX):
        return True
    return any(k in question for k in _COMPILE_HINDI)


# ---------------------------------------------------------------------
# Number handling + export
# ---------------------------------------------------------------------

def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Turn all-numeric text columns into real numbers (so Excel can sum them).
    IDs with leading zeros, very long numbers and mixed columns stay text."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_numeric_dtype(s):
            continue
        text = s.astype(str).str.strip()
        filled = text[text != ""]
        if filled.empty:
            continue
        if filled.str.match(r"^0\d").any() or (filled.str.replace(r"\D", "", regex=True).str.len() > 15).any():
            continue
        num = _num(text)
        if num.loc[filled.index].notna().all():
            if (num.dropna() % 1 == 0).all():
                num = num.astype("Int64")
            out[col] = num
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^\w\-]+", "_", text, flags=re.UNICODE).strip("_")[:40] or "table"


def _sheet_name(title: str, used: set) -> str:
    base = re.sub(r"[\[\]:*?/\\]", " ", title).strip()[:31] or "Sheet"
    name, n = base, 2
    while name.lower() in used:
        suffix = f" ({n})"
        name = base[: 31 - len(suffix)] + suffix
        n += 1
    used.add(name.lower())
    return name


def to_excel_bytes(tables) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    buf, used = BytesIO(), set()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for title, df in tables:
            name = _sheet_name(title, used)
            out = coerce_numeric(df)
            out.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="DDEBF7")
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            for i, col in enumerate(out.columns, start=1):
                longest = max([len(str(col))] + [len(str(v)) for v in out[col].head(200)])
                ws.column_dimensions[get_column_letter(i)].width = min(60, longest + 2)
    return buf.getvalue()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    # utf-8-sig (BOM) so Excel shows Hindi / Unicode correctly
    return df.to_csv(index=False).encode("utf-8-sig")


def to_csv_zip_bytes(tables) -> bytes:
    buf, used = BytesIO(), set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for title, df in tables:
            name = _sheet_name(_slug(title), used)
            z.writestr(f"{name}.csv", to_csv_bytes(df))
    return buf.getvalue()


def file_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------
# Tables inside a Markdown answer -> DataFrames (for download buttons)
# ---------------------------------------------------------------------

def _cells(line: str) -> list:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [p.replace("\\|", "|").strip() for p in re.split(r"(?<!\\)\|", s)]


def _is_sep(line: str) -> bool:
    if not line.strip().startswith("|"):
        return False
    cells = _cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def _dedupe_headers(headers: list) -> list:
    seen, out = {}, []
    for i, h in enumerate(headers, start=1):
        h = h or f"Column {i}"
        if h in seen:
            seen[h] += 1
            h = f"{h} ({seen[h]})"
        else:
            seen[h] = 1
        out.append(h)
    return out


def extract_markdown_tables(text: str) -> list:
    """[(title, DataFrame)] for every Markdown table found in `text`."""
    lines = (text or "").splitlines()
    out, i, last_text = [], 0, ""
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("|") and i + 1 < len(lines) and _is_sep(lines[i + 1]):
            header = _cells(ln)
            rows, j = [], i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = _cells(lines[j])
                rows.append((cells + [""] * len(header))[: len(header)])
                j += 1
            title = re.sub(r"[*#_`]+", "", last_text).strip(" :-—") or f"Table {len(out) + 1}"
            out.append((title[:60], pd.DataFrame(rows, columns=_dedupe_headers(header), dtype=str)))
            i = j
            continue
        if ln:
            last_text = ln
        i += 1
    return out


# ---------------------------------------------------------------------
# Stored tables
# ---------------------------------------------------------------------

def load_stored_frames(directory: str) -> list:
    """[(title, DataFrame)] for every stored cleaned table (CSV / Excel / PPTX)."""
    if not os.path.isdir(directory):
        return []
    frames = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".csv"):
            continue
        try:
            df = pd.read_csv(os.path.join(directory, fname), dtype=str,
                             keep_default_na=False, encoding="utf-8-sig")
        except Exception:
            continue
        if df.empty:
            continue
        source, _, sheet = fname[:-4].partition("__")
        frames.append((f"{source} — {sheet}", df))
    return frames


# ---------------------------------------------------------------------
# Plan: the LLM chooses WHAT to compile, pandas does the compiling
# ---------------------------------------------------------------------

PLAN_PROMPT = """You turn a user's request (English, Hindi or Hinglish) into a JSON plan for compiling data from stored tables. Never calculate or invent values: the program runs your plan on the real data.

Available tables:
<<CATALOG>>

Document sources without tables (PDF / PPT / text): <<TEXT_SOURCES>>

User request: <<QUESTION>>

Return ONLY a JSON object (the word JSON is required):
{
 "compile": true,
 "scope": "tables" | "documents" | "both",
 "title": "short report title in the user's language",
 "documents": ["file names to extract records from, only if scope includes documents"],
 "tables": [
   {"index": 0,
    "columns": ["exact column names to keep"] or null for all columns,
    "filters": [{"column": "exact column name", "op": "eq|ne|contains|gt|gte|lt|lte|in", "value": "..."}],
    "sort_by": "exact column name or null", "ascending": true, "limit": null,
    "group_by": ["exact column names"],
    "metrics": [{"column": "exact column name", "func": "sum|mean|count|min|max"}]}
 ],
 "combine": false
}
Rules:
- If the request is only a plain question wanting a short answer, not a compilation / list / table / report, return {"compile": false}.
- If the user wants all / complete / compiled data: columns null, no filters, no group_by, include every relevant table.
- Column names must match the catalog exactly. Filter values must be written the way they appear in the data (translate Hindi words to the matching data values).
- Use group_by / metrics only when the user asks for totals, averages, counts, or a per-category summary.
- combine = true only if the user wants tables merged into one AND the chosen tables have identical columns."""


def build_catalog(frames, max_cols: int = 60) -> str:
    lines = []
    for i, (title, df) in enumerate(frames):
        lines.append(f"[{i}] {title} | {len(df)} rows | {len(df.columns)} columns")
        for col in list(df.columns)[:max_cols]:
            s = df[col].astype(str)
            uniq = s[s.str.strip() != ""].unique()
            sample = ", ".join(map(str, uniq[:6]))
            lines.append(f"    - {col}  (e.g. {sample[:80]})")
        if len(df.columns) > max_cols:
            lines.append(f"    ... and {len(df.columns) - max_cols} more columns")
    return "\n".join(lines) or "(none)"


def parse_json(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def make_plan(llm_json, question: str, frames, text_sources):
    prompt = (PLAN_PROMPT
              .replace("<<CATALOG>>", build_catalog(frames))
              .replace("<<TEXT_SOURCES>>", ", ".join(text_sources) or "(none)")
              .replace("<<QUESTION>>", question))
    try:
        plan = parse_json(llm_json(prompt))
    except Exception:
        plan = None
    return plan if isinstance(plan, dict) else None


def _cf(x) -> str:
    return " ".join(str(x).casefold().split())


def _resolve_col(df, name):
    if name in df.columns:
        return name
    low = {str(c).casefold().strip(): c for c in df.columns}
    return low.get(str(name).casefold().strip())


def _apply_filters(df, filters, notes):
    for f in filters or []:
        if not isinstance(f, dict):
            continue
        col = _resolve_col(df, f.get("column"))
        op, val = str(f.get("op", "eq")).lower(), f.get("value")
        if col is None:
            notes.append(f"Filter column not found: {f.get('column')}")
            continue
        s = df[col].astype(str)
        if op in ("gt", "gte", "lt", "lte"):
            try:
                v = float(str(val).replace(",", ""))
            except ValueError:
                notes.append(f"Filter value is not a number: {val}")
                continue
            n = _num(s)
            mask = {"gt": n > v, "gte": n >= v, "lt": n < v, "lte": n <= v}[op]
        elif op == "in":
            vals = {_cf(x) for x in (val if isinstance(val, list) else [val])}
            mask = s.map(_cf).isin(vals)
        elif op == "contains":
            mask = s.map(_cf).str.contains(re.escape(_cf(val)), regex=True)
        elif op == "ne":
            mask = s.map(_cf) != _cf(val)
        else:
            mask = s.map(_cf) == _cf(val)
        df = df[mask.fillna(False)]
    return df


def _aggregate(df, group_by, metrics):
    gcols = [c for c in (_resolve_col(df, g) for g in (group_by or [])) if c]
    specs = []
    for m in metrics or []:
        if not isinstance(m, dict):
            continue
        col, func = _resolve_col(df, m.get("column")), str(m.get("func", "sum")).lower()
        if col is not None and func in {"sum", "mean", "count", "min", "max"} and (col, func) not in specs:
            specs.append((col, func))
    if not specs:
        return df
    calc = df[gcols].copy() if gcols else pd.DataFrame(index=df.index)
    aggs = {}
    for col, func in specs:
        label = f"{func.capitalize()} of {col}"
        if func == "count":
            calc[label] = df[col].astype(str).str.strip().ne("").astype(int)
            aggs[label] = "sum"
        else:
            calc[label] = _num(df[col])
            aggs[label] = func
    if gcols:
        res = calc.groupby(gcols, sort=False).agg(aggs).reset_index()
    else:
        res = pd.DataFrame([{k: calc[k].agg(v) for k, v in aggs.items()}])
    for label in aggs:
        if label.startswith("Mean of"):
            res[label] = res[label].round(2)
    return res


def _sort(df, sort_by, ascending):
    col = _resolve_col(df, sort_by) if sort_by else None
    if col is None:
        return df
    if pd.api.types.is_numeric_dtype(df[col]):
        return df.sort_values(col, ascending=ascending)
    n = _num(df[col])
    if n.notna().mean() > 0.9:
        return df.iloc[n.argsort(kind="stable").to_numpy()[:: 1 if ascending else -1]]
    return df.sort_values(col, key=lambda s: s.astype(str).str.casefold(), ascending=ascending)


def apply_plan(frames, plan, notes: list) -> list:
    """Run the plan on the real tables. Returns [(title, DataFrame)]."""
    specs = (plan or {}).get("tables")
    if not specs:
        specs = [{"index": i} for i in range(len(frames))]
    results = []
    for spec in specs:
        try:
            idx = int(spec.get("index"))
            title, df = frames[idx]
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        before = len(df)
        df = _apply_filters(df, spec.get("filters"), notes)
        if spec.get("filters") and df.empty:
            notes.append(f"No rows matched the filters in {title}.")
        cols = spec.get("columns")
        if cols:
            keep = [c for c in (_resolve_col(df, c) for c in cols) if c]
            if keep:
                df = df[list(dict.fromkeys(keep))]
        if spec.get("metrics"):
            df = _aggregate(df, spec.get("group_by"), spec.get("metrics"))
        df = _sort(df, spec.get("sort_by"), bool(spec.get("ascending", True)))
        limit = spec.get("limit")
        if isinstance(limit, int) and limit > 0:
            df = df.head(limit)
        results.append((title if len(df) == before or spec.get("metrics") else f"{title} (filtered)",
                        df.reset_index(drop=True)))
    if (plan or {}).get("combine") and len(results) > 1:
        first_cols = list(results[0][1].columns)
        if all(list(d.columns) == first_cols for _, d in results):
            merged = pd.concat(
                [d.assign(Source=t) for t, d in results], ignore_index=True)
            results = [((plan or {}).get("title") or "Combined", merged)]
    return results


# ---------------------------------------------------------------------
# Prose documents (PDF / TXT / PPTX text) -> table, in batches
# ---------------------------------------------------------------------

EXTRACT_PROMPT = """You extract structured data from document text into ONE table. Return ONLY a JSON object (the word JSON is required):
{"title": "short title", "columns": ["..."], "rows": [["...", "..."]]}

Rules:
- Copy every value exactly as written in the text (numbers, names, dates, Hindi or English): no rounding, no translating, no guessing.
- One row per record or item. Use "" where a value is missing. Every row must have exactly as many values as columns.
- The text may repeat passages because of overlapping chunks: list each record only once.
- <<COLUMNS_RULE>>
- Include all records in this text that match the request. If there are none, return an empty rows list.

User request: <<QUESTION>>

Text:
<<TEXT>>"""


def extract_table_from_text(llm_json, question: str, batches: list, max_batches: int = 8):
    """Returns (title, DataFrame | None, truncated: bool)."""
    columns, rows, title = None, [], ""
    truncated = len(batches) > max_batches
    for batch in batches[:max_batches]:
        rule = ("Choose clear column names that fit the request." if columns is None
                else "Use EXACTLY these columns in this order: " + json.dumps(columns, ensure_ascii=False))
        prompt = (EXTRACT_PROMPT.replace("<<COLUMNS_RULE>>", rule)
                  .replace("<<QUESTION>>", question).replace("<<TEXT>>", batch))
        try:
            data = parse_json(llm_json(prompt))
        except Exception:
            data = None
        if not isinstance(data, dict):
            continue
        cols = data.get("columns") or columns
        if not cols:
            continue
        if columns is None:
            columns, title = [str(c) for c in cols], str(data.get("title") or "")
        for r in data.get("rows") or []:
            if isinstance(r, list):
                r = [("" if v is None else str(v)) for v in r]
                rows.append((r + [""] * len(columns))[: len(columns)])
    if not columns or not rows:
        return title, None, truncated
    df = pd.DataFrame(rows, columns=_dedupe_headers(columns), dtype=str).drop_duplicates()
    return title, df.reset_index(drop=True), truncated
