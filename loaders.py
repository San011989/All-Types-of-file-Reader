"""File loaders: turn PDF / CSV / Excel / TXT uploads into LangChain Documents.

Tabular files (CSV/Excel) are NOT chunked like prose. Splitting a table every
1000 characters cuts rows in half and separates values from their column
names, which is why answers were unreliable. Instead:

  * every row is rewritten as  "Column: value | Column: value ..."
  * rows are grouped into chunks of whole rows, each chunk repeating the
    file / sheet / column header so it is understandable on its own
  * one extra "schema" chunk per sheet describes columns, row count and
    simple statistics (used for summary-type questions)
"""
import os
import re
from io import BytesIO

import pandas as pd
from langchain_core.documents import Document

TABULAR_EXTS = {".csv", ".xlsx", ".xls"}
TEXT_EXTS = {".txt", ".md"}
PPTX_EXTS = {".pptx"}
SUPPORTED_EXTS = ["pdf", "csv", "xlsx", "xls", "txt", "md", "pptx", "ppt"]

# Max characters of row text per chunk (whole rows only).
ROW_CHUNK_CHARS = 1500


def get_ext(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


# ---------------------------------------------------------------------
# Tabular
# ---------------------------------------------------------------------

def _read_csv(data: bytes) -> pd.DataFrame:
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            # sep=None + python engine -> auto-detects , ; \t |
            return pd.read_csv(
                BytesIO(data), sep=None, engine="python",
                encoding=encoding, dtype=str, keep_default_na=False, header=None,
            )
        except Exception as error:  # try next encoding / fail at the end
            last_error = error
    raise ValueError(f"Could not read CSV file: {last_error}")


def _read_excel(data: bytes, ext: str) -> dict:
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    return pd.read_excel(
        BytesIO(data), sheet_name=None, engine=engine,
        dtype=str, keep_default_na=False, header=None,
    )


def _norm(value) -> str:
    """Single-line, stripped text ('Name\n(123)' -> 'Name (123)')."""
    text = " ".join(str(value).split())
    return "" if text in ("nan", "NaT", "None") else text


def _promote_header(raw: pd.DataFrame):
    """Find the real header row (spreadsheets often have blank rows or a title
    above it). Returns (dataframe_with_header, title_text)."""
    raw = raw.apply(lambda col: col.map(_norm))
    raw = raw.loc[~(raw == "").all(axis=1)].reset_index(drop=True)
    raw = raw.loc[:, ~(raw == "").all(axis=0)]
    if raw.empty:
        return raw, ""

    counts = (raw != "").sum(axis=1)
    window = counts.iloc[:30]
    needed = max(2, int(0.6 * window.max() + 0.999))
    header_idx = next((i for i, c in window.items() if c >= needed), 0)

    title = " ".join(
        " ".join(v for v in raw.iloc[i].tolist() if v) for i in range(header_idx)
    ).strip()

    names, seen = [], {}
    for i, v in enumerate(raw.iloc[header_idx].tolist()):
        name = v or f"Column {i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
        names.append(name)

    body = raw.iloc[header_idx + 1:].copy()
    body.columns = names
    return body.reset_index(drop=True), title


def _schema_text(df: pd.DataFrame, source: str, sheet: str, title: str = "") -> str:
    first = df.columns[0]
    is_total = df[first].str.lower().str.match(r"^(grand\s+)?total\b")
    stats_df = df.loc[~is_total]
    lines = [
        f"TABLE OVERVIEW AND SCHEMA",
        f"File: {source}",
        f"Sheet: {sheet}",
        *([f"Sheet title: {title}"] if title else []),
        f"Total rows: {len(df)}",
        f"Total columns: {len(df.columns)}",
        f"Column names: {', '.join(df.columns)}",
        "",
        "Column details:",
    ]
    for col in df.columns:
        series = stats_df[col]
        non_empty = series[series != ""]
        if len(non_empty) == 0:
            lines.append(f"- {col}: no values (all empty)")
            continue
        numeric = pd.to_numeric(non_empty.str.replace(",", "", regex=False),
                                errors="coerce")
        if len(non_empty) and numeric.notna().mean() > 0.9:
            lines.append(
                f"- {col} (numeric): min={numeric.min():g}, max={numeric.max():g}, "
                f"mean={numeric.mean():.4g}, sum={numeric.sum():.6g}, "
                f"missing={len(series) - len(non_empty)}"
            )
        else:
            uniques = non_empty.unique()
            if len(uniques) <= 15:
                shown = ", ".join(map(str, uniques))
                lines.append(f"- {col} (text, {len(uniques)} unique values): {shown}")
            else:
                sample = ", ".join(map(str, uniques[:5]))
                lines.append(
                    f"- {col} (text, {len(uniques)} unique values), e.g. {sample}"
                )
    return "\n".join(lines)


def _dataframe_to_documents(df: pd.DataFrame, source: str, sheet: str) -> list:
    df, title = _promote_header(df)
    if df.empty:
        return []

    docs = []
    header = (
        f"File: {source} | Sheet: {sheet} | "
        + (f"Title: {title} | " if title else "")
        + f"Columns: {', '.join(df.columns)}"
    )

    # 1) schema / overview chunk (also returned for "summarize" questions)
    docs.append(Document(
        page_content=_schema_text(df, source, sheet, title),
        metadata={"source": source, "sheet": sheet, "type": "overview"},
    ))

    # 2) row chunks made of whole rows
    buffer, buffer_len, start_row = [], 0, 1

    def flush(end_row):
        nonlocal buffer, buffer_len
        if buffer:
            docs.append(Document(
                page_content=f"{header} | Rows {start_row}-{end_row}\n" + "\n".join(buffer),
                metadata={
                    "source": source, "sheet": sheet, "type": "table_rows",
                    "row_start": start_row, "row_end": end_row,
                },
            ))
        buffer, buffer_len = [], 0

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        parts = [f"{col}: {val}" for col, val in zip(df.columns, row) if val != ""]
        line = f"Row {idx} | " + " | ".join(parts)
        if buffer and buffer_len + len(line) > ROW_CHUNK_CHARS:
            flush(idx - 1)
            start_row = idx
        buffer.append(line)
        buffer_len += len(line) + 1
    flush(len(df))
    return docs


def _read_frames(data: bytes, filename: str) -> dict:
    ext = get_ext(filename)
    if ext == ".csv":
        return {"CSV": _read_csv(data)}
    try:
        return _read_excel(data, ext)
    except ImportError as error:
        raise RuntimeError(
            "Reading this Excel format needs 'openpyxl' (.xlsx) or "
            "'xlrd' (.xls). Add them to requirements.txt."
        ) from error


def load_tabular(data: bytes, filename: str) -> list:
    docs = []
    for sheet, df in _read_frames(data, filename).items():
        docs.extend(_dataframe_to_documents(df, filename, str(sheet)))
    return docs


def load_tables(data: bytes, filename: str) -> dict:
    """{sheet_name: cleaned DataFrame with the real header row}"""
    out = {}
    for sheet, df in _read_frames(data, filename).items():
        clean, _title = _promote_header(df)
        if not clean.empty:
            out[str(sheet)] = clean
    return out


# ---------------------------------------------------------------------
# Stored copies of the cleaned tables (used to show the data directly)
# ---------------------------------------------------------------------

TABLE_SEP = "@@"   # between file name and sheet name (old versions used "__")


def split_table_name(fname: str):
    """'<file>@@<sheet>.csv' -> (file, sheet); understands the old '__' naming too."""
    stem = fname[:-4] if fname.endswith(".csv") else fname
    if TABLE_SEP in stem:
        source, _, sheet = stem.partition(TABLE_SEP)
    else:
        source, _, sheet = stem.partition("__")
    return source, sheet


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def save_tables(directory: str, source: str, frames: dict):
    os.makedirs(directory, exist_ok=True)
    delete_tables(directory, source)
    for sheet, df in frames.items():
        path = os.path.join(directory, f"{_safe(source)}{TABLE_SEP}{_safe(sheet)}.csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")


def delete_tables(directory: str, source: str):
    if not os.path.isdir(directory):
        return
    prefixes = (f"{_safe(source)}{TABLE_SEP}", f"{_safe(source)}__")
    for fname in os.listdir(directory):
        if fname.startswith(prefixes):
            os.remove(os.path.join(directory, fname))


def tables_to_markdown(directory: str, limit: int = 50) -> str:
    """Markdown preview (first `limit` rows) of every stored table."""
    if not os.path.isdir(directory):
        return ""
    parts = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(directory, fname), dtype=str,
                         keep_default_na=False, encoding="utf-8-sig")
        source, sheet = split_table_name(fname)
        shown = df.head(limit)
        esc = lambda v: str(v).replace("|", "\\|")
        lines = [
            f"**{source}** — sheet **{sheet}** "
            f"(showing {len(shown)} of {len(df)} rows)",
            "",
            "| " + " | ".join(esc(c) for c in df.columns) + " |",
            "| " + " | ".join("---" for _ in df.columns) + " |",
        ]
        for row in shown.itertuples(index=False):
            lines.append("| " + " | ".join(esc(v) for v in row) + " |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------

def load_text(data: bytes, filename: str) -> list:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": filename})]


# ---------------------------------------------------------------------
# PowerPoint (.pptx)
# ---------------------------------------------------------------------

PPTX_OCR_MAX_IMAGES = 30   # OCR of pictures inside slides (needs Tesseract)


def _is_group(shape, group_type) -> bool:
    try:
        return shape.shape_type == group_type
    except NotImplementedError:
        return False


def _walk_shapes(shapes, group_type):
    for sh in sorted(shapes, key=lambda s: (s.top or 0, s.left or 0)):
        if _is_group(sh, group_type):
            yield from _walk_shapes(sh.shapes, group_type)
        else:
            yield sh


_NUMLIKE = re.compile(r"^[+-]?[\d.,]+\s*(%|[LlKk])?$")


def _pptx_table_frame(tbl):
    """PowerPoint table -> (banner_title, DataFrame). Handles a banner row, two-level
    (merged) headers such as 'BCG' over 'HMIS % / U-WIN %', merged data cells and
    key/value tables without a header row."""
    nrows, ncols = len(tbl.rows), len(tbl.columns)
    grid = [[_norm(tbl.cell(r, c).text) for c in range(ncols)] for r in range(nrows)]

    def spans(r, c):
        cell = tbl.cell(r, c)
        return (cell.span_width, cell.span_height) if cell.is_merge_origin else (1, 1)

    title, start = "", 0
    if nrows > 1 and ncols > 1 and tbl.cell(0, 0).is_merge_origin and spans(0, 0)[0] == ncols:
        title, start = grid[0][0], 1
    if nrows - start <= 0:
        return title, pd.DataFrame()

    two_level = (nrows - start >= 3 and
                 any(max(spans(start, c)) > 1 for c in range(ncols)))
    if two_level:
        top, cur = [], ""
        for c in range(ncols):
            if not tbl.cell(start, c).is_spanned:
                cur = grid[start][c]
            top.append(cur)
        names = []
        for c in range(ncols):
            t, sub = top[c], grid[start + 1][c]
            if not sub or sub == t:
                names.append(t)
            elif not t or t.lower() in ("month", "months", "period", "date", "year"):
                names.append(sub)
            else:
                names.append(f"{t} - {sub}")
        hdr_rows = 2
    else:
        row0 = grid[start]
        second = [grid[r][1] for r in range(start, nrows) if ncols == 2 and grid[r][1]]
        key_value = ncols == 2 and bool(second) and all(re.search(r"\d", v) for v in second)
        if any(_NUMLIKE.match(v) for v in row0 if v) or key_value:
            names = ["Item", "Value"] if ncols == 2 else [f"Column {i + 1}" for i in range(ncols)]
            hdr_rows = 0
        else:
            names, hdr_rows = list(row0), 1

    seen, final = {}, []
    for i, name in enumerate(names):
        name = name or f"Column {i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
        final.append(name)

    body = []
    for r in range(start + hdr_rows, nrows):
        row = []
        for c in range(ncols):
            cell = tbl.cell(r, c)
            value = grid[r][c]
            if not value and cell.is_spanned:      # merged cell: repeat the merged value
                try:
                    value = _norm(cell.merge_origin.text)
                except Exception:
                    pass
            row.append(value)
        if any(row):
            body.append(row)
    return title, pd.DataFrame(body, columns=final, dtype=str)


def _slide_label(slide, group_type, title):
    label = title
    if not label:
        for sh in _walk_shapes(slide.shapes, group_type):
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                text = " ".join(sh.text_frame.text.split())
                if text:
                    label = text
                    break
    label = re.sub(r"[^\w\s\-%&+.,/]", "", label)
    return label[:40].strip()


def _table_text(clean: pd.DataFrame) -> str:
    lines = []
    for idx, row in enumerate(clean.itertuples(index=False), start=1):
        parts = [f"{c}: {v}" for c, v in zip(clean.columns, row) if v != ""]
        lines.append(f"Row {idx} | " + " | ".join(parts))
    return "\n".join(lines)


def load_pptx(data: bytes, filename: str):
    """Returns (documents_one_per_slide, {table_name: DataFrame}).
    Reads slide text, tables, chart data, speaker notes and (if Tesseract is
    installed) text inside pictures. Tables and charts are also returned as
    DataFrames so they can be compiled / downloaded exactly."""
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError as error:
        raise RuntimeError(
            "Reading PowerPoint files needs 'python-pptx'. Add it to requirements.txt."
        ) from error

    prs = Presentation(BytesIO(data))
    docs, frames, ocr_used = [], {}, 0

    for n, slide in enumerate(prs.slides, start=1):
        title = ""
        try:
            if slide.shapes.title is not None:
                title = _norm(slide.shapes.title.text)
        except Exception:
            pass
        parts, t_no, c_no = [], 0, 0
        base = f"Slide {n}"
        try:
            short = _slide_label(slide, MSO_SHAPE_TYPE.GROUP, title)
            if short:
                base += f" {short}"
        except Exception:
            pass

        for sh in _walk_shapes(slide.shapes, MSO_SHAPE_TYPE.GROUP):
            try:
                if getattr(sh, "has_table", False) and sh.has_table:
                    t_no += 1
                    banner, clean = _pptx_table_frame(sh.table)
                    if not clean.empty:
                        name = f"{base} - Table {t_no}" + (f" ({banner[:30]})" if banner else "")
                        frames[name] = clean
                        parts.append(f"Table {t_no}" + (f" ({banner})" if banner else "") + ":\n"
                                     + _table_text(clean))
                elif getattr(sh, "has_chart", False) and sh.has_chart:
                    c_no += 1
                    plot = sh.chart.plots[0]
                    cats = [_norm(c) for c in plot.categories]
                    data_cols = {"Category": cats}
                    for s in plot.series:
                        data_cols[_norm(s.name) or f"Series {len(data_cols)}"] = [
                            "" if v is None else str(v) for v in s.values]
                    chart_df = pd.DataFrame(data_cols, dtype=str)
                    frames[f"{base} - Chart {c_no}"] = chart_df
                    parts.append(f"Chart {c_no}:\n" + _table_text(chart_df))
                elif sh.has_text_frame:
                    text = "\n".join(
                        " ".join(p.text.split()) for p in sh.text_frame.paragraphs
                        if p.text.strip())
                    if text and text != title:
                        parts.append(text)
                elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE and ocr_used < PPTX_OCR_MAX_IMAGES:
                    width, height = sh.image.size
                    if width >= 200 and height >= 100:
                        ocr_used += 1
                        import pytesseract
                        from PIL import Image
                        text = pytesseract.image_to_string(Image.open(BytesIO(sh.image.blob))).strip()
                        if len(text) > 10:
                            parts.append("(Text inside image) " + " ".join(text.split()))
            except Exception:
                continue  # one unreadable shape must not break the slide

        try:
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append("Speaker notes: " + notes)
        except Exception:
            pass

        body = "\n".join(parts).strip()
        if not title and not body:
            continue
        content = f"Slide {n}" + (f" - {title}" if title else "") + ("\n" + body if body else "")
        docs.append(Document(page_content=content,
                             metadata={"source": filename, "page": n - 1, "unit": "Slide"}))
    return docs, frames