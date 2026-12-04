import os
import shutil
import tempfile
import re
import difflib
import unicodedata
import pandas as pd
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import fitz
import pdfplumber
import pytesseract
from PIL import Image

from loaders import (SUPPORTED_EXTS, TABULAR_EXTS, TEXT_EXTS, get_ext, load_tabular, load_tables,
                     load_text, save_tables, delete_tables, tables_to_markdown, load_pptx)
from reports import (is_chart_query, is_forecast_query, data_gate, make_chart, forecast_table,
                     has_devanagari, is_compile_query, extract_markdown_tables, load_stored_frames,
                     make_plan, apply_plan, extract_table_from_text, to_excel_bytes, to_csv_bytes,
                     to_csv_zip_bytes, file_stamp)

if not shutil.which("tesseract"):
    default_tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.isfile(default_tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = default_tesseract_path

load_dotenv()

# On Render this points at the persistent disk (see render.yaml).
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
# New collection name: uses COSINE distance (the old default was L2, which made
# the relevance threshold meaningless). Old data in "langchain" is simply ignored.
COLLECTION_NAME = "doc_qa_cosine"
# Cleaned copies of CSV/Excel tables (used for "show me the data").
TABLES_DIR = os.getenv("TABLES_DIR", "./tables")

st.set_page_config(page_title="AI-POWERED DOCUMENT ANALYZER", page_icon="📖", layout="wide")

st.markdown(
    """
    <style>
    .main-title {text-align:center; font-size:40px; font-weight:bold; margin-bottom:5px;}
    .subtitle {text-align:center; font-size:18px; color:gray; margin-bottom:30px;}
    </style>
    <div class="main-title">📖 AI-POWERED DOCUMENT ANALYZER AND INTELLIGENCE SYSTEM</div>
    <div class="subtitle">Ask questions strictly based on your uploaded PDF, CSV, Excel or text files.</div>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not configured.")
    st.info("Locally: create a .env file with OPENAI_API_KEY=... \n\n"
            "On Render: add it under Environment.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# VECTOR STORE / LLM
# =========================================================

@st.cache_resource
def load_vectorstore():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


try:
    vectorstore = load_vectorstore()
except Exception as e:
    st.error(f"Failed to load Chroma vector database at '{CHROMA_DIR}'.")
    st.exception(e)
    st.stop()


def get_llm(temp: float):
    return ChatOpenAI(model="gpt-4o-mini", temperature=temp)


def count_chunks() -> int:
    try:
        return vectorstore._collection.count()
    except Exception:
        return 0


def list_indexed_sources() -> dict:
    """{source_name: number_of_chunks}"""
    try:
        metas = vectorstore._collection.get(include=["metadatas"])["metadatas"]
    except Exception:
        return {}
    sources = {}
    for m in metas:
        name = (m or {}).get("source", "Unknown")
        sources[name] = sources.get(name, 0) + 1
    return sources


def delete_source(name: str):
    vectorstore._collection.delete(where={"source": name})
    delete_tables(TABLES_DIR, name)


# =========================================================
# PROMPTS
# =========================================================

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a careful QA assistant. Answer using ONLY the context below.

Rules:
1. Use facts from the context. Quote numbers, names and dates exactly as written.
2. The context may contain table rows written as "Column: value | Column: value".
   Each line starting with "Row N" is one record. Read columns carefully.
3. A "TABLE OVERVIEW AND SCHEMA" block contains column names, row counts and
   statistics for the WHOLE table; the row chunks only show some rows.
   For questions about totals/averages/counts, use the schema statistics when
   they apply. If the answer would need rows that are not in the context,
   say that only part of the data was retrieved instead of guessing.
4. If the document mentions the topic but gives no full definition, explain
   what it does say.
5. If the context has nothing relevant, reply exactly:
   "I cannot answer this question based on the provided document."
6. Mention the source file (and page / sheet) when it helps.
7. The user may write commands instead of questions ("show", "list", "summarize"). Treat them as requests: if the context holds the requested data, present it (rows as a Markdown table) instead of refusing.
8. LANGUAGE: reply in the language of the user's question. Hindi (Devanagari) question -> Hindi answer; Hinglish (Hindi in English letters) -> Hinglish. The context may be in another language: translate your explanation, but keep names, numbers, dates, IDs and column headers exactly as in the source.
9. FORMAT: start with the direct answer. When the answer has several records, values or columns, give ONE clean Markdown table (header row, one row per record, no merged cells, no blank rows) so it can be exported. Add a one-line note with the number of rows shown. Do not use Markdown headings (#, ##): use a bold line if a title is needed. Keep prose short; do not repeat the question or add outside knowledge.
10. COMPLETENESS: never drop, merge or round rows or values that are in the context. If the context holds only part of the data needed for a full list or report, say so and suggest asking "compile all the data" so the complete stored table is used.

Context:
{context}"""),
    ("human", "{question}"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's last message as ONE standalone search query, using the "
     "chat history to resolve pronouns and references. Do not answer it. "
     "If it is already standalone, return it unchanged. Keep the SAME language and script as the "
     "user's message (Hindi stays Hindi).\n\nChat history:\n{history}"),
    ("human", "{question}"),
])


# =========================================================
# FILE EXTRACTION
# =========================================================

def extract_pdf_documents(file_path, source_name):
    documents = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and text.strip():
                documents.append(Document(page_content=text,
                                          metadata={"source": source_name, "page": i}))
    if documents:
        return documents

    # scanned PDF -> OCR
    try:
        with fitz.open(file_path) as pdf:
            for i, page in enumerate(pdf):
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                text = pytesseract.image_to_string(Image.open(BytesIO(pixmap.tobytes("png"))))
                if text and text.strip():
                    documents.append(Document(page_content=text.strip(),
                                              metadata={"source": source_name, "page": i, "ocr": True}))
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError("This PDF looks scanned and the Tesseract OCR engine is not installed.") from error
    return documents


def chunk_prose(documents, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for n, chunk in enumerate(chunks):
        meta = chunk.metadata
        label = f"[Source: {meta.get('source')}"
        if meta.get("page") is not None:
            label += f", {meta.get('unit', 'Page')} {meta['page'] + 1}"
        label += "]"
        # context header makes each chunk self-explanatory for embedding + LLM
        chunk.page_content = f"{label}\n{chunk.page_content}"
        meta["type"] = "text"
        meta["chunk_index"] = n
    return chunks


def build_overview_document(documents, source_name):
    sample = "\n\n".join(d.page_content for d in documents[:5])[:8000]
    outline = ""
    if documents and (documents[0].metadata or {}).get("unit") == "Slide":
        titles = [d.page_content.splitlines()[0][:90] for d in documents[:150]]
        outline = (f"This is a PowerPoint with {len(documents)} slides. Slide outline:\n"
                   + "\n".join(titles) + "\n\n")
    prompt = ("Provide a comprehensive overview of what this document contains, including "
              "its main topics, subject, key themes, and the kind of data (tables, charts) it holds, "
              "based on this outline and these initial pages:\n\n" + outline + sample)
    text = get_llm(0.0).invoke(prompt).content
    return Document(
        page_content=f"DOCUMENT OVERVIEW AND SUMMARY:\nFile Name: {source_name}\n\n{text}",
        metadata={"source": source_name, "type": "overview"},
    )


def process_file(name: str, data: bytes, chunk_size: int, chunk_overlap: int, progress=None):
    ext = get_ext(name)
    tables = {}

    if ext == ".ppt":
        raise ValueError("The old .ppt format is not supported. Open it in PowerPoint, "
                         "choose File > Save As > .pptx, and upload the .pptx file.")
    if ext in TABULAR_EXTS:
        chunks = load_tabular(data, name)          # already row-aware chunks + schema
        tables = load_tables(data, name)
    elif ext in TEXT_EXTS:
        docs = load_text(data, name)
        chunks = chunk_prose(docs, chunk_size, chunk_overlap) if docs else []
        if chunks:
            chunks.append(build_overview_document(docs, name))
    elif ext == ".pptx":
        docs, tables = load_pptx(data, name)       # slide text + notes + tables + charts
        chunks = chunk_prose(docs, chunk_size, chunk_overlap) if docs else []
        if chunks:
            chunks.append(build_overview_document(docs, name))
    elif ext == ".pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            docs = extract_pdf_documents(tmp_path, name)
        finally:
            os.remove(tmp_path)
        chunks = chunk_prose(docs, chunk_size, chunk_overlap) if docs else []
        if chunks:
            chunks.append(build_overview_document(docs, name))
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if not chunks:
        raise ValueError("No readable content found in this file.")

    # replace the previous version of the same file, keep other files
    delete_source(name)
    if tables:
        save_tables(TABLES_DIR, name, tables)

    batch = 100
    for start in range(0, len(chunks), batch):
        vectorstore.add_documents(chunks[start:start + batch])
        if progress:
            progress.progress(min(1.0, (start + batch) / len(chunks)))
    return len(chunks)


# =========================================================
# RETRIEVAL
# =========================================================

# gpt-4o-mini accepts 128k tokens. Hindi / table text costs ~1 token per 1-3 characters,
# so the context is capped in characters to stay far below the limit.
MAX_CONTEXT_CHARS = 90000      # whole context sent to the model
MAX_DOC_CHARS = 8000           # one chunk (a wide table's schema can be huge)


def format_documents(docs, max_chars=MAX_CONTEXT_CHARS):
    out, used, omitted = [], 0, 0
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata or {}
        where = f"Source: {m.get('source', 'Unknown')}"
        if m.get("page") is not None:
            where += f", {m.get('unit', 'Page')}: {m['page'] + 1}"
        if m.get("sheet"):
            where += f", Sheet: {m['sheet']}"
        if m.get("row_start"):
            where += f", Rows: {m['row_start']}-{m['row_end']}"
        content = doc.page_content
        if len(content) > MAX_DOC_CHARS:
            content = content[:MAX_DOC_CHARS] + "\n[... chunk shortened to fit the model limit ...]"
        block = f"Document {i}\n{where}\nContent:\n{content}"
        if used + len(block) > max_chars:
            omitted += 1
            continue
        out.append(block)
        used += len(block)
    if omitted:
        out.append(f"[{omitted} more chunk(s) left out to fit the model limit. "
                   "Tell the user the answer may be partial and suggest a more specific question.]")
    return "\n\n".join(out)


def is_overview_query(question: str) -> bool:
    keys = ["summarize", "summary", "overview", "what is in", "what is inside",
            "what is the document about", "what is this file", "what does the file",
            "about the document", "about this document", "describe the file",
            "what columns", "which columns", "how many rows", "how many columns",
            "show me the data", "show the data", "show data", "show me data",
            "what data", "preview", "list all", "what is in the file",
            # Hindi / Hinglish
            "सारांश", "के बारे में", "डेटा दिखाओ", "डेटा दिखाइए", "कितनी पंक्ति", "कितने कॉलम",
            "कौन से कॉलम", "कौन-से कॉलम", "सभी सूची", "saransh", "kitni rows", "kitne columns"]
    q = question.lower()
    if any(k in q for k in keys):
        return True
    patterns = [
        r"\bwhat('?s| is| are)?\s+(there\s+)?(in|inside)\b",
        r"\bwhat does (it|this|the)\b.*\b(contain|have|include|say|cover)",
        r"\bcontents?\b",
        r"\b(tell|explain|describe|brief|give)\b.*\b(document|file|ppt|presentation|slides?|deck|sheet|pdf)\b",
        r"\babout (this|the) (document|file|ppt|presentation|deck|pdf|sheet)\b",
        r"\bwhat('?s| is) (this|the) (document|file|ppt|presentation|deck|pdf)\b",
        r"में क्या", r"क्या लिखा", r"क्या-क्या", r"दस्तावेज़ के बारे", r"डॉक्यूमेंट के बारे",
    ]
    return any(re.search(p, q) for p in patterns)


def is_show_data_query(question: str) -> bool:
    q = question.lower().strip(" ?.!")
    words = q.split()
    verbs = ("show", "display", "print", "view", "see", "preview",
             "दिखाओ", "दिखाइए", "दिखाएं", "दिखाये", "दिखा", "देखें", "dikhao", "dikhaiye")
    nouns = ("data", "table", "rows", "file", "sheet", "content", "contents", "records",
             "डेटा", "डाटा", "तालिका", "टेबल", "फाइल", "शीट", "रिकॉर्ड", "पंक्तियां", "कंटेंट")
    return (len(words) <= 6 and any(v in words for v in verbs)
            and any(n in words for n in nouns))


def get_overview_docs():
    try:
        res = vectorstore.get(where={"type": "overview"})
        return [Document(page_content=t, metadata=(res["metadatas"][i] or {}))
                for i, t in enumerate(res.get("documents") or [])]
    except Exception:
        return []


def retrieve(question, k, threshold):
    """`question` can be one query or a list (e.g. Hindi + its English translation)."""
    queries = [question] if isinstance(question, str) else list(question)
    best = {}
    for q in queries:
        for d, sc in vectorstore.similarity_search_with_score(q, k=k):
            if d.page_content not in best or sc < best[d.page_content][1]:
                best[d.page_content] = (d, sc)
    results = sorted(best.values(), key=lambda x: x[1])
    docs = [d for d, sc in results if sc <= threshold][:k + len(queries) - 1]
    if not docs:
        # Nothing was close enough (vague question such as "show me the data").
        # Hand the 3 nearest chunks to the LLM; its prompt still makes it answer
        # "cannot answer" if they are irrelevant.
        docs = [d for d, _ in results[:3]]
    return docs, [round(float(sc), 3) for _, sc in results]


def translate_to_english(question):
    """Hindi question -> English search query (documents are often English)."""
    try:
        text = get_llm(0.0).invoke(
            "Translate this search query into English. Output only the translation:\n" + question).content
        return text.strip()
    except Exception:
        return ""


def condense_question(question, temp):
    history = [m for m in st.session_state.messages[:-1]][-6:]
    if not history:
        return question
    text = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history)
    try:
        chain = CONDENSE_PROMPT | get_llm(0.0) | StrOutputParser()
        return chain.invoke({"history": text, "question": question}).strip() or question
    except Exception:
        return question




def extract_participant_query(question: str):
    """
    Extract participant names only when a specific person is requested.
    Generic queries such as 'show me the data' must not be treated
    as participant-specific requests.
    """

    q = " ".join(question.strip().split())

    patterns = [
        r"^(?:please\s+)?(?:show|display|give|find|list|filter|view)\s+"
        r"(?:me\s+)?only\s+(.+?)\s+"
        r"(?:data|records|rows|scores|marks)[?.!]*$",

        r"^(?:please\s+)?(?:show|display|give|find|list|filter|view)\s+"
        r"(?:me\s+)?(.+?)\s+"
        r"(?:data|records|rows|scores|marks)\s+only[?.!]*$",

        r"^(?:please\s+)?(?:show|display|give|find|list|filter|view)\s+"
        r"(?:me\s+)?(.+?)\s+"
        r"(?:data|records|rows|scores|marks)[?.!]*$",
    ]

    for pattern in patterns:
        match = re.match(pattern, q, flags=re.IGNORECASE)

        if match:
            name = match.group(1).strip(" '\"")

            # Remove generic words that are not participant names.
            generic_words = {
                "the", "all", "complete", "entire",
                "full", "overall", "this", "these"
            }

            if name.casefold() in generic_words:
                return None

            name = re.sub(
                r"^only\s+", "", name,
                flags=re.IGNORECASE
            ).strip()

            return name if name else None

    return None



def _normalise_name(value: str) -> str:
    # keep letters, digits and combining marks of ANY script (Hindi matras included)
    text = "".join(
        ch if unicodedata.category(ch)[0] in "LNM" else " " for ch in str(value).casefold())
    return " ".join(text.split())


def _find_participant_column(columns, requested_name):
    """Match a participant header, allowing minor spelling differences."""
    requested = _normalise_name(requested_name)
    if not requested:
        return None

    best_col, best_score = None, 0.0
    requested_tokens = set(requested.split())

    for col in columns:
        header = str(col)
        # Ignore student ID in parentheses when comparing names.
        name_only = re.sub(r"\s*\([^)]*\)\s*$", "", header)
        candidate = _normalise_name(name_only)
        candidate_tokens = set(candidate.split())

        ratio = difflib.SequenceMatcher(None, requested, candidate).ratio()
        if requested_tokens and candidate_tokens:
            overlap = len(requested_tokens & candidate_tokens) / len(requested_tokens)
            score = max(ratio, overlap)
        else:
            score = ratio

        if score > best_score:
            best_col, best_score = col, score

    # 0.70 tolerates common variants such as Bharat/Bharath,
    # while still requiring a reasonably close participant name.
    return best_col if best_score >= 0.70 else None



def _markdown_table(df):
    """
    Convert DataFrame into a Markdown table.
    Compatible with newer Pandas versions.
    """

    safe = df.fillna("").astype(str).copy()

    # Escape special Markdown characters.
    for col in safe.columns:
        safe[col] = safe[col].str.replace(
            "|", r"\|", regex=False
        ).str.replace(
            "\n", " ", regex=False
        )

    headers = list(safe.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in safe.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(lines)



def get_participant_data(requested_name: str):
    """Read stored table CSVs and return only the topic column + matched participant."""
    if not os.path.isdir(TABLES_DIR):
        return "", None

    sections = []
    matched_header = None

    for filename in sorted(os.listdir(TABLES_DIR)):
        if not filename.lower().endswith(".csv"):
            continue

        filepath = os.path.join(TABLES_DIR, filename)
        try:
            df = pd.read_csv(
                filepath, dtype=str, keep_default_na=False, encoding="utf-8-sig"
            )
        except Exception:
            continue

        if df.empty or len(df.columns) < 2:
            continue

        participant_col = _find_participant_column(df.columns[1:], requested_name)
        if participant_col is None:
            continue

        # Keep the assessment-topic column and exactly one participant column.
        filtered = df[[df.columns[0], participant_col]]
        matched_header = str(participant_col)

        source, _, sheet = filename[:-4].partition("__")
        sections.append(
            f"**{source} — sheet {sheet}**\n\n"
            f"Participant: **{participant_col}**\n\n"
            f"{_markdown_table(filtered)}"
        )

    return "\n\n".join(sections), matched_header


def llm_json(prompt: str) -> str:
    """LLM call that must return a JSON object (used for plans / extraction)."""
    llm = get_llm(0.0).bind(response_format={"type": "json_object"})
    return llm.invoke(prompt).content


def get_text_batches(source_names, batch_chars=30000):
    """All stored prose chunks of the given files, in reading order, in batches."""
    pieces = []
    for name in source_names:
        try:
            res = vectorstore._collection.get(where={"source": name},
                                              include=["documents", "metadatas"])
        except Exception:
            continue
        items = [(m or {}, d) for m, d in zip(res["metadatas"], res["documents"])
                 if (m or {}).get("type") == "text"]
        items.sort(key=lambda x: (x[0].get("page") or 0, x[0].get("chunk_index") or 0))
        pieces.extend(d for _, d in items)
    batches, current = [], ""
    for p in pieces:
        if current and len(current) + len(p) > batch_chars:
            batches.append(current)
            current = ""
        current += p + "\n\n"
    if current.strip():
        batches.append(current)
    return batches


def file_contents_summary(max_lines=150):
    """Deterministic outline of every file: first line of each slide / page.
    Needs no LLM and works for files that were indexed before this feature existed."""
    try:
        res = vectorstore._collection.get(include=["documents", "metadatas"])
    except Exception:
        return ""
    by_src = {}
    for doc, m in zip(res["documents"], res["metadatas"]):
        m = m or {}
        if m.get("type") != "text" or m.get("page") is None:
            continue
        pages = by_src.setdefault(m.get("source", "Unknown"), {})
        if m["page"] in pages:
            continue
        lines = [l.strip() for l in doc.splitlines() if l.strip()]
        if lines and lines[0].startswith("[Source:"):
            lines = lines[1:]
        unit = m.get("unit", "Page")
        pages[m["page"]] = (unit, " ".join(lines)[:90] if lines else "(no text)")
    out, used = [], 0
    for src, pages in by_src.items():
        unit = next(iter(pages.values()))[0].lower() + "s"
        out.append(f"FILE CONTENTS - {src}: {len(pages)} {unit}")
        for page in sorted(pages):
            if used >= max_lines:
                out.append("... (outline shortened)")
                break
            u, text = pages[page]
            out.append(f"- {text}" if text.startswith(u) else f"- {u} {page + 1}: {text}")
            used += 1
    return "\n".join(out)


def stored_tables_summary(max_tables=60):
    """Deterministic list of the tables found in the files (CSV / Excel / PPT tables)."""
    frames = load_stored_frames(TABLES_DIR)
    if not frames:
        return ""
    lines = [f"STORED TABLES IN THE UPLOADED FILES ({len(frames)} tables). "
             "Ask 'compile all the data' to get any of them in full."]
    for title, df in frames[:max_tables]:
        cols = ", ".join(map(str, list(df.columns)[:12]))
        more = f" (+{len(df.columns) - 12} more)" if len(df.columns) > 12 else ""
        lines.append(f"- {title}: {len(df)} rows; columns: {cols}{more}")
    if len(frames) > max_tables:
        lines.append(f"... and {len(frames) - max_tables} more tables")
    return "\n".join(lines)


def compile_report(question, frames=None):
    """Data requests (compile / lookup / chart / forecast) -> exact tables from the
    stored file tables. The LLM only writes a plan; pandas produces every value."""
    if frames is None:
        frames = load_stored_frames(TABLES_DIR)
    sources = list_indexed_sources()
    text_sources = [n for n in sources if get_ext(n) not in TABULAR_EXTS]
    if not frames and not text_sources:
        return None

    hindi = has_devanagari(question)
    plan = make_plan(llm_json, question, frames, text_sources) or {}
    if plan.get("compile") is False:
        return None                      # a plain question -> normal answer path

    scope = plan.get("scope") or ("tables" if frames else "documents")
    if scope == "tables" and not frames:
        scope = "documents"
    if scope == "documents" and not text_sources and frames:
        scope = "tables"

    tables, notes = [], []
    if scope in ("tables", "both") and frames:
        tables += apply_plan(frames, plan, notes)
    if scope in ("documents", "both") and text_sources:
        names = [n for n in (plan.get("documents") or []) if n in sources] or text_sources
        batches = get_text_batches(names)
        if batches:
            title, df, truncated = extract_table_from_text(llm_json, question, batches)
            if df is not None:
                tables.append((title or "Extracted data", df))
            if truncated:
                notes.append("The file is very long: only the first part was compiled."
                             if not hindi else "फ़ाइल बहुत बड़ी है: केवल शुरुआती हिस्सा संकलित हुआ।")
    if not any(not df.empty for _, df in tables):
        if not notes:
            return None
        # the plan found nothing: say so plainly (e.g. a district that is not in the file)
        text = ("No matching data found in the uploaded file(s).\n\n" if not hindi
                else "अपलोड की गई फ़ाइल में मेल खाता डेटा नहीं मिला।\n\n")
        return {"answer": text + "\n".join(f"- {n}" for n in dict.fromkeys(notes)),
                "source_type": "📑 Exact data lookup", "documents": [], "scores": [],
                "query": question, "tables": []}
    tables = [(t, df) for t, df in tables if not df.empty] or tables

    chart = None
    forecast_spec = plan.get("forecast")
    if is_forecast_query(question) or forecast_spec:
        periods = forecast_spec.get("periods", 3) if isinstance(forecast_spec, dict) else 3
        found = None
        for cand_title, cand_df in list(tables) + list(frames):
            result = forecast_table(cand_df, periods)
            if result:
                found = (cand_title,) + result
                break
        if found:
            tables = [(f"Forecast - {found[0]}", found[1])]
            chart = found[2]
            notes.append(found[3])
        else:
            notes.append("No month-wise series (Apr-26, May-26 ...) was found for this request, "
                         "so a forecast cannot be made from this file.")
    elif is_chart_query(question) or plan.get("chart"):
        chart = make_chart(tables[0][1], plan.get("chart"))
        if chart is None:
            notes.append("This data has no numeric columns that can be plotted.")

    title = plan.get("title") or ("Compiled report" if not hindi else "संकलित रिपोर्ट")
    head = f"### {title}" if not hindi else f"### {title}"
    lines = [head, ""]
    for t, df in tables:
        lines.append(f"- **{t}** — {len(df)} " + ("rows" if not hindi else "पंक्तियाँ")
                     + f" × {len(df.columns)} " + ("columns" if not hindi else "कॉलम"))
    lines.append("")
    lines.append("Values are copied from your file; use the buttons below to download as CSV / Excel."
                 if not hindi else
                 "मान सीधे आपकी फ़ाइल से लिए गए हैं; नीचे दिए बटन से CSV / Excel डाउनलोड करें।")
    for n in dict.fromkeys(notes):
        lines.append(f"\n⚠️ {n}")
    return {
        "answer": "\n".join(lines),
        "source_type": "📑 Compiled report (exact data)",
        "documents": [], "scores": [], "query": question,
        "tables": tables, "show_tables": True, "chart": chart,
    }


def generate_answer(question, k, threshold, temp):
    # STEP 1: Handle participant-specific Excel/CSV requests BEFORE
    # the generic "show data" preview logic.
    participant_name = extract_participant_query(question)

    if participant_name:
        filtered_data, matched_header = get_participant_data(participant_name)

        if filtered_data:
            return {
                "answer": filtered_data,
                "source_type": f"📊 Filtered participant data — {matched_header}",
                "documents": [],
                "scores": [],
                "query": question,
                "tables": extract_markdown_tables(filtered_data),
            }

        return {
            "answer": (
                f"No matching participant column was found for **{participant_name}**. "
                "Please check the spelling. You can also use the exact participant "
                "name shown in the Excel column heading."
            ),
            "source_type": "⚠️ Participant not found",
            "documents": [],
            "scores": [],
            "query": question,
        }

    # STEP 1b: "compile all the data" / report requests -> exact tables + downloads.
    stored_frames = load_stored_frames(TABLES_DIR)

    # "isse chart plot kar sakte ho?" -> chart the table of the previous answer
    if is_chart_query(question) and not data_gate(question, stored_frames):
        for prev in reversed(st.session_state.messages[:-1]):
            prev_tables = [(t, d) for t, d in (prev.get("tables") or []) if not d.empty]
            if prev.get("role") == "assistant" and prev_tables:
                chart = make_chart(prev_tables[0][1])
                if chart:
                    return {"answer": f"Chart of the previous result: **{prev_tables[0][0]}**",
                            "source_type": "📈 Chart from previous result", "documents": [],
                            "scores": [], "query": question, "tables": [], "chart": chart}
                break

    if (is_compile_query(question) or is_chart_query(question) or is_forecast_query(question)
            or data_gate(question, stored_frames)):
        compiled = compile_report(question, stored_frames)
        if compiled:
            return compiled

    # STEP 2: Show the complete table only for a general data-preview request.
    if is_show_data_query(question):
        preview = tables_to_markdown(TABLES_DIR, limit=50)
        if preview:
            return {
                "answer": preview,
                "source_type": "📊 Table preview (stored file)",
                "documents": [],
                "scores": [],
                "query": question,
                "tables": load_stored_frames(TABLES_DIR),   # full tables for download
            }

    # STEP 3: Normal RAG retrieval for other questions.
    search_query = condense_question(question, temp)
    queries = [search_query]
    if has_devanagari(search_query):
        english = translate_to_english(search_query)
        if english:
            queries.append(english)
    docs, scores = retrieve(queries, k, threshold)

    # Vague question ("what is there in document"): nothing was close enough, so the
    # fallback chunks are random. Use the file overviews instead of refusing.
    weak = bool(scores) and min(scores) > threshold
    if weak:
        docs = []
    overview_mode = weak or is_overview_query(question)
    fallback_text = ""
    if overview_mode:
        overview = get_overview_docs()
        # Only the files the search actually touched (all files if nothing matched),
        # each overview capped, so many / wide files cannot flood the context.
        touched = {(d.metadata or {}).get("source") for d in docs}
        overview = [d for d in overview if (d.metadata or {}).get("source") in touched] or overview
        total, trimmed = 0, []
        for d in overview:
            if total >= 30000:
                break
            text = d.page_content[:6000]
            total += len(text)
            trimmed.append(Document(page_content=text, metadata=d.metadata))
        overview = trimmed
        table_summary = stored_tables_summary()
        contents = file_contents_summary()
        if contents:
            overview.append(Document(page_content=contents,
                                     metadata={"source": "file outline", "type": "overview"}))
        fallback_text = "\n\n".join(p for p in (contents, table_summary) if p)
        if table_summary:
            overview.append(Document(page_content=table_summary,
                                     metadata={"source": "stored tables", "type": "overview"}))
        seen = {d.page_content for d in overview}
        docs = overview + [d for d in docs if d.page_content not in seen]

    if not docs:
        return {
            "answer": "I cannot answer this question based on the provided document.",
            "source_type": "⚠️ No Relevant Context Found",
            "documents": [],
            "scores": scores,
            "query": search_query,
        }

    chain = RAG_PROMPT | get_llm(temp) | StrOutputParser()
    try:
        answer = chain.invoke({"context": format_documents(docs), "question": question})
    except Exception as error:
        if "context length" not in str(error).lower() and "maximum context" not in str(error).lower():
            raise
        # still too long (e.g. very dense Hindi text): retry with a much smaller context
        answer = chain.invoke({"context": format_documents(docs, max_chars=30000),
                               "question": question})
    if overview_mode and fallback_text and "cannot answer this question" in answer.lower():
        # the model refused although the files exist: show the outline directly
        answer = "Here is what the uploaded file(s) contain:\n\n```\n" + fallback_text + "\n```"
    return {
        "answer": answer,
        "source_type": "📚 RAG — Uploaded Documents",
        "documents": docs,
        "scores": scores,
        "query": search_query,
        "tables": extract_markdown_tables(answer),
    }


# =========================================================
# RESULT TABLES + DOWNLOAD BUTTONS
# =========================================================

def render_chart(chart):
    if chart and chart.get("data") is not None and not chart["data"].empty:
        (st.line_chart if chart.get("type") == "line" else st.bar_chart)(chart["data"])


def render_result_tables(tables, key, show=False):
    """Optionally show tables (interactive), then CSV / Excel download buttons."""
    if not tables:
        return
    if show:
        for title, df in tables:
            st.markdown(f"**{title}**")
            st.dataframe(df, hide_index=True)
    stamp = file_stamp()
    c1, c2, _ = st.columns([1, 1, 2])
    if len(tables) == 1:
        c1.download_button("⬇️ Download CSV", to_csv_bytes(tables[0][1]),
                           file_name=f"report_{stamp}.csv", mime="text/csv", key=f"csv_{key}")
    else:
        c1.download_button("⬇️ Download CSV (zip)", to_csv_zip_bytes(tables),
                           file_name=f"report_{stamp}_csv.zip", mime="application/zip", key=f"csv_{key}")
    c2.download_button("⬇️ Download Excel", to_excel_bytes(tables),
                       file_name=f"report_{stamp}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"xlsx_{key}")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.header("📄 Upload & Database")

    uploaded_files = st.file_uploader(
        "Upload PDF, CSV, Excel, PowerPoint (.pptx) or text files",
        type=SUPPORTED_EXTS,
        accept_multiple_files=True,
    )

    with st.expander("Chunking settings (PDF / text only)"):
        chunk_size = st.slider("Chunk size (characters)", 500, 2500, 1200, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)
        st.caption("CSV/Excel are always split by whole rows, with the column header repeated.")

    if uploaded_files and st.button("Process and Add to Database", use_container_width=True):
        for f in uploaded_files:
            bar = st.progress(0.0, text=f"Processing {f.name}...")
            try:
                n = process_file(f.name, f.getvalue(), chunk_size, min(chunk_overlap, chunk_size // 2), bar)
                st.success(f"{f.name}: stored {n} chunks")
            except Exception as e:
                st.error(f"{f.name}: {e}")
            finally:
                bar.empty()
        st.session_state.messages = []
        st.rerun()

    st.subheader("Indexed files")
    sources = list_indexed_sources()
    if not sources:
        st.info("Nothing indexed yet.")
    for src, n in sources.items():
        c1, c2 = st.columns([4, 1])
        c1.write(f"**{src}** — {n} chunks")
        if c2.button("🗑️", key=f"del_{src}", help=f"Remove {src}"):
            delete_source(src)
            st.rerun()

    if st.button("🗑️ Clean Database", use_container_width=True):
        try:
            vectorstore.delete_collection()
            shutil.rmtree(TABLES_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.session_state.messages = []
            st.rerun()
        except Exception as e:
            st.error(f"Error cleaning database: {e}")

    st.divider()
    st.header("⚙️ Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

    st.caption("App build: 2026-12-04-d (pptx tables, charts, forecast)")
    st.header("📚 RAG Settings")
    top_k = st.slider("Chunks to retrieve", 1, 20, 8, 1)
    relevance_threshold = st.slider(
        "Max cosine distance", 0.1, 1.5, 0.8, 0.05,
        help="Chunks farther than this are ignored. Lower = stricter. "
             "Raise it if you get 'cannot answer' too often.")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# =========================================================
# CHAT
# =========================================================

for msg_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "source_type" in message:
            st.caption(message["source_type"])
        if message["role"] == "assistant" and message.get("tables"):
            render_result_tables(message["tables"], msg_index, message.get("show_tables", False))
        if message["role"] == "assistant" and message.get("chart"):
            render_chart(message["chart"])

ready = count_chunks() > 0
if not ready:
    st.info("💡 Upload a file and click 'Process and Add to Database' to enable chat.")

query = st.chat_input(
    "Ask a question about your documents..." if ready else "🔒 Process a file first...",
    disabled=not ready,
)

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("🔎 Searching documents..."):
            try:
                result = generate_answer(query, top_k, relevance_threshold, temperature)
                st.caption(result["source_type"])
                st.markdown(result["answer"])
                result_tables = result.get("tables") or []
                msg_index = len(st.session_state.messages)   # index this reply will have
                render_result_tables(result_tables, msg_index, result.get("show_tables", False))
                render_chart(result.get("chart"))

                with st.expander("🛠️ Debug Info & Retrieved Chunks"):
                    st.write(f"**Search query used:** {result['query']}")
                    st.write(f"**Distances of top results:** {result['scores']}")
                    st.write(f"**Threshold:** {relevance_threshold} — "
                             f"**{len(result['documents'])}** chunk(s) used")
                    for i, doc in enumerate(result["documents"], start=1):
                        m = doc.metadata or {}
                        st.markdown(f"**Chunk {i}** — {m.get('source')} "
                                    f"{('· sheet ' + m['sheet']) if m.get('sheet') else ''} "
                                    f"{('· page ' + str(m['page'] + 1)) if m.get('page') is not None else ''}")
                        st.text(doc.page_content)

                st.session_state.messages.append({
                    "role": "assistant", "content": result["answer"],
                    "source_type": result["source_type"],
                    "tables": result_tables, "show_tables": result.get("show_tables", False),
                    "chart": result.get("chart")})
            except Exception as e:
                st.error("An error occurred while generating the answer.")
                st.exception(e)