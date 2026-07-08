"""멀티유저/멀티세션 RAG 챗봇 — Supabase 기반 사용자·세션·벡터 저장."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-ada-002"
BATCH_SIZE = 10
PBKDF2_ITERATIONS = 100_000

CONFIG_KEYS = ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY")


# ---------------------------------------------------------------------------
# Logging (Streamlit Cloud safe)
# ---------------------------------------------------------------------------
def _probe_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except (PermissionError, OSError):
        return False


def _resolve_log_dir() -> Path | None:
    candidates = [
        LOG_DIR,
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for candidate in candidates:
        if _probe_writable_dir(candidate):
            return candidate
    return None


def _setup_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    log_dir = _resolve_log_dir()
    if log_dir is not None:
        try:
            log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            fh = logging.FileHandler(log_dir / log_name, encoding="utf-8")
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except (PermissionError, OSError):
            pass

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""

APP_CSS = """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
"""


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def get_config_value(key: str) -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, "").strip()


def check_config_keys() -> list[str]:
    return [name for name in CONFIG_KEYS if not get_config_value(name)]


def get_supabase_client() -> Client | None:
    url = get_config_value("SUPABASE_URL")
    key = get_config_value("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def get_llm() -> ChatOpenAI:
    api_key = get_config_value("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return ChatOpenAI(model=MODEL_NAME, temperature=0.7, api_key=api_key)


def get_embeddings() -> OpenAIEmbeddings:
    api_key = get_config_value("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


def get_current_user_id() -> str:
    user = st.session_state.get("logged_in_user")
    if not user or not user.get("id"):
        raise ValueError("로그인이 필요합니다.")
    return user["id"]


# ---------------------------------------------------------------------------
# Password hashing (PBKDF2-SHA256)
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split("$", 1)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return secrets.compare_digest(digest.hex(), expected)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""

    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def generate_session_title(llm: ChatOpenAI, first_q: str, first_a: str) -> str:
    prompt = (
        "다음 첫 번째 질문과 답변을 바탕으로, 이 대화 세션을 대표하는 짧은 제목을 한국어로 하나만 작성하세요.\n"
        "15자 이내, 따옴표나 설명 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{first_q[:500]}\n\n[답변]\n{first_a[:500]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = (getattr(out, "content", str(out)) or "").strip().strip('"\'')
        return title[:50] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session title generation failed: %s", exc)
        return first_q[:30] or "새 세션"


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def register_user(sb: Client, login_id: str, password: str) -> dict[str, str]:
    login_id = login_id.strip()
    if not login_id:
        raise ValueError("아이디를 입력해 주세요.")
    if len(password) < 4:
        raise ValueError("비밀번호는 4자 이상이어야 합니다.")

    existing = sb.table("user").select("id").eq("login_id", login_id).limit(1).execute()
    if existing.data:
        raise ValueError("이미 사용 중인 아이디입니다.")

    resp = (
        sb.table("user")
        .insert({"login_id": login_id, "password_hash": hash_password(password)})
        .execute()
    )
    row = resp.data[0]
    return {"id": row["id"], "login_id": row["login_id"]}


def login_user(sb: Client, login_id: str, password: str) -> dict[str, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        raise ValueError("아이디와 비밀번호를 입력해 주세요.")

    resp = (
        sb.table("user")
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not resp.data:
        raise ValueError("아이디 또는 비밀번호가 올바르지 않습니다.")

    row = resp.data[0]
    if not verify_password(password, row["password_hash"]):
        raise ValueError("아이디 또는 비밀번호가 올바르지 않습니다.")

    return {"id": row["id"], "login_id": row["login_id"]}


def logout_user() -> None:
    st.session_state.logged_in_user = None
    _reset_screen()
    st.session_state.selected_session_id = None
    st.session_state.last_loaded_session_id = None
    st.session_state.session_list = []


# ---------------------------------------------------------------------------
# Supabase operations (user-scoped)
# ---------------------------------------------------------------------------
def _is_missing_table_error(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "PGRST205" in msg
        or '"user"' in msg
        or "chat_sessions" in msg
        and "schema cache" in msg
    )


def check_db_tables(sb: Client) -> bool:
    try:
        sb.table("user").select("id").limit(1).execute()
        sb.table("chat_sessions").select("id").limit(1).execute()
        return True
    except Exception as exc:  # noqa: BLE001
        if _is_missing_table_error(exc):
            st.error(
                "Supabase에 필요한 테이블이 없습니다. "
                "Supabase SQL Editor에서 `multiusers-ref.sql`을 실행해 주세요."
            )
            st.code(str(REPO_ROOT / "9.MultiService" / "code" / "multiusers-ref.sql"))
        else:
            st.error(f"DB 연결 확인 실패: {exc}")
        return False


def fetch_all_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    resp = (
        sb.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return resp.data or []


def fetch_session_messages(sb: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    resp = (
        sb.table("chat_messages")
        .select("role, content")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    return [{"role": m["role"], "content": m["content"]} for m in (resp.data or [])]


def fetch_session_file_names(sb: Client, user_id: str, session_id: str) -> list[str]:
    resp = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({row["file_name"] for row in (resp.data or []) if row.get("file_name")})
    return names


def save_messages_to_session(
    sb: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    sb.table("chat_messages").delete().eq("user_id", user_id).eq("session_id", session_id).execute()
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": m["role"],
            "content": m["content"],
        }
        for m in messages
    ]
    sb.table("chat_messages").insert(rows).execute()


def update_session_timestamp(sb: Client, user_id: str, session_id: str) -> None:
    sb.table("chat_sessions").update({"updated_at": datetime.utcnow().isoformat()}).eq(
        "user_id", user_id
    ).eq("id", session_id).execute()


def insert_new_session(sb: Client, user_id: str, title: str) -> str:
    resp = sb.table("chat_sessions").insert({"user_id": user_id, "title": title}).execute()
    return resp.data[0]["id"]


def delete_session(sb: Client, user_id: str, session_id: str) -> None:
    sb.table("chat_sessions").delete().eq("user_id", user_id).eq("id", session_id).execute()


def copy_vector_documents(
    sb: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    resp = (
        sb.table("vector_documents")
        .select("file_name, content, embedding, metadata")
        .eq("user_id", user_id)
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return
    new_rows = [
        {
            "user_id": user_id,
            "session_id": target_session_id,
            "file_name": r["file_name"],
            "content": r["content"],
            "embedding": r["embedding"],
            "metadata": r.get("metadata") or {},
        }
        for r in rows
    ]
    for i in range(0, len(new_rows), BATCH_SIZE):
        sb.table("vector_documents").insert(new_rows[i : i + BATCH_SIZE]).execute()


def store_documents_for_session(
    sb: Client,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
) -> list[str]:
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed_names: list[str] = []

    for uf in uploaded_files:
        file_name = uf.name
        suffix = Path(file_name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        for doc in docs:
            doc.metadata["file_name"] = file_name

        splits = splitter.split_documents(docs)
        if not splits:
            continue

        processed_names.append(file_name)
        texts = [s.page_content for s in splits]
        vectors = embeddings.embed_documents(texts)

        rows = []
        for split, vec in zip(splits, vectors):
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "file_name": file_name,
                    "content": split.page_content,
                    "embedding": vec,
                    "metadata": dict(split.metadata),
                }
            )

        for i in range(0, len(rows), BATCH_SIZE):
            sb.table("vector_documents").insert(rows[i : i + BATCH_SIZE]).execute()

    return processed_names


def search_vectors_rpc(
    sb: Client,
    user_id: str,
    session_id: str,
    query: str,
    k: int = 10,
) -> list[Document]:
    embeddings = get_embeddings()
    query_vec = embeddings.embed_query(query)

    try:
        resp = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_vec,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in resp.data or []:
            docs.append(
                Document(
                    page_content=row["content"],
                    metadata={
                        "file_name": row.get("file_name", ""),
                        "session_id": row.get("session_id", ""),
                        **(row.get("metadata") or {}),
                    },
                )
            )
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC search failed, falling back: %s", exc)
        return _fallback_vector_search(sb, user_id, session_id, query, k)


def _fallback_vector_search(
    sb: Client,
    user_id: str,
    session_id: str,
    query: str,
    k: int,
) -> list[Document]:
    del query
    resp = (
        sb.table("vector_documents")
        .select("file_name, content, metadata")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .limit(k * 3)
        .execute()
    )
    docs = [
        Document(
            page_content=r["content"],
            metadata={"file_name": r.get("file_name", ""), **(r.get("metadata") or {})},
        )
        for r in (resp.data or [])
    ]
    return docs[:k]


def auto_save_session(sb: Client, user_id: str) -> None:
    session_id = st.session_state.get("current_session_id")
    if not session_id:
        return
    save_messages_to_session(sb, user_id, session_id, st.session_state.chat_history)
    update_session_timestamp(sb, user_id, session_id)


def create_and_save_new_session(sb: Client, user_id: str, llm: ChatOpenAI) -> str:
    history = st.session_state.chat_history
    title = "새 세션"
    if len(history) >= 2:
        first_q = next((m["content"] for m in history if m["role"] == "user"), "")
        first_a = next((m["content"] for m in history if m["role"] == "assistant"), "")
        if first_q and first_a:
            title = generate_session_title(llm, first_q, first_a)

    new_id = insert_new_session(sb, user_id, title)
    save_messages_to_session(sb, user_id, new_id, history)

    current_id = st.session_state.get("current_session_id")
    if current_id:
        copy_vector_documents(sb, user_id, current_id, new_id)
    elif st.session_state.get("pending_vector_session_id"):
        copy_vector_documents(
            sb, user_id, st.session_state.pending_vector_session_id, new_id
        )

    return new_id


def load_session_into_state(sb: Client, user_id: str, session_id: str) -> None:
    messages = fetch_session_messages(sb, user_id, session_id)
    file_names = fetch_session_file_names(sb, user_id, session_id)
    st.session_state.current_session_id = session_id
    st.session_state.chat_history = messages
    st.session_state.processed_file_names = file_names
    st.session_state.selected_session_id = session_id


def ensure_working_session(sb: Client, user_id: str, llm: ChatOpenAI) -> None:
    history = st.session_state.chat_history
    has_exchange = any(m["role"] == "user" for m in history) and any(
        m["role"] == "assistant" for m in history
    )

    session_id = st.session_state.get("current_session_id")
    if session_id:
        auto_save_session(sb, user_id)
        if has_exchange:
            sessions = {s["id"]: s for s in fetch_all_sessions(sb, user_id)}
            current = sessions.get(session_id)
            if current and current.get("title") in ("임시 세션", "새 세션"):
                first_q = next((m["content"] for m in history if m["role"] == "user"), "")
                first_a = next((m["content"] for m in history if m["role"] == "assistant"), "")
                if first_q and first_a:
                    title = generate_session_title(llm, first_q, first_a)
                    sb.table("chat_sessions").update({"title": title}).eq(
                        "user_id", user_id
                    ).eq("id", session_id).execute()
        return

    if not has_exchange and not st.session_state.processed_file_names:
        return

    title = "새 세션"
    if has_exchange:
        first_q = next((m["content"] for m in history if m["role"] == "user"), "")
        first_a = next((m["content"] for m in history if m["role"] == "assistant"), "")
        if first_q and first_a:
            title = generate_session_title(llm, first_q, first_a)

    new_id = insert_new_session(sb, user_id, title)
    save_messages_to_session(sb, user_id, new_id, history)
    st.session_state.current_session_id = new_id
    st.session_state.selected_session_id = new_id

    pending = st.session_state.get("pending_vector_session_id")
    if pending and pending != new_id:
        copy_vector_documents(sb, user_id, pending, new_id)
        sb.table("chat_sessions").delete().eq("user_id", user_id).eq("id", pending).execute()
        st.session_state.pending_vector_session_id = None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults: dict[str, Any] = {
        "logged_in_user": None,
        "chat_history": [],
        "processed_file_names": [],
        "current_session_id": None,
        "selected_session_id": None,
        "session_list": [],
        "pending_vector_session_id": None,
        "last_loaded_session_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_screen() -> None:
    st.session_state.chat_history = []
    st.session_state.processed_file_names = []
    st.session_state.current_session_id = None
    st.session_state.pending_vector_session_id = None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _render_header(title_html: str) -> None:
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(title_html, unsafe_allow_html=True)
    with c3:
        st.empty()


def render_auth_screen(sb: Client) -> None:
    _render_header(
        """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
"""
    )

    st.markdown("<br>", unsafe_allow_html=True)
    _, center, _ = st.columns([1, 2, 1])
    with center:
        tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

        with tab_login:
            login_id = st.text_input("아이디", key="login_id_input")
            login_pw = st.text_input("비밀번호", type="password", key="login_pw_input")
            if st.button("로그인", use_container_width=True, key="login_btn"):
                try:
                    user = login_user(sb, login_id, login_pw)
                    st.session_state.logged_in_user = user
                    _reset_screen()
                    st.session_state.selected_session_id = None
                    st.session_state.last_loaded_session_id = None
                    st.session_state.session_list = []
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        with tab_signup:
            signup_id = st.text_input("아이디", key="signup_id_input")
            signup_pw = st.text_input("비밀번호", type="password", key="signup_pw_input")
            signup_pw2 = st.text_input("비밀번호 확인", type="password", key="signup_pw2_input")
            if st.button("회원가입", use_container_width=True, key="signup_btn"):
                if signup_pw != signup_pw2:
                    st.error("비밀번호가 일치하지 않습니다.")
                else:
                    try:
                        user = register_user(sb, signup_id, signup_pw)
                        st.session_state.logged_in_user = user
                        _reset_screen()
                        st.session_state.selected_session_id = None
                        st.session_state.last_loaded_session_id = None
                        st.session_state.session_list = []
                        st.success("회원가입이 완료되었습니다. 대시보드로 이동합니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))


def render_dashboard(sb: Client) -> None:
    user = st.session_state.logged_in_user
    user_id = user["id"]
    login_id = user["login_id"]

    _render_header(
        """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
"""
    )

    try:
        st.session_state.session_list = fetch_all_sessions(sb, user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("세션 목록 로드 실패: %s", exc)
        st.warning(f"세션 목록을 불러오지 못했습니다: {exc}")

    with st.sidebar:
        st.markdown(f"**로그인:** `{login_id}`")
        if st.button("로그아웃", use_container_width=True):
            logout_user()
            st.rerun()

        st.markdown("---")
        st.markdown("### 세션 관리")

        sessions = st.session_state.session_list
        session_options: dict[str, str] = {"(선택 안 함)": ""}
        for s in sessions:
            label = f"{s['title']} ({s['updated_at'][:10] if s.get('updated_at') else ''})"
            session_options[label] = s["id"]

        labels = list(session_options.keys())
        current_label = "(선택 안 함)"
        if st.session_state.selected_session_id:
            for lbl, sid in session_options.items():
                if sid == st.session_state.selected_session_id:
                    current_label = lbl
                    break

        selected_label = st.selectbox(
            "세션 선택",
            labels,
            index=labels.index(current_label) if current_label in labels else 0,
            key="session_selectbox",
        )
        selected_id = session_options[selected_label]
        st.session_state.selected_session_id = selected_id or None

        if selected_id and selected_id != st.session_state.get("last_loaded_session_id"):
            try:
                load_session_into_state(sb, user_id, selected_id)
                st.session_state.last_loaded_session_id = selected_id
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"세션 자동 로드 실패: {exc}")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("세션저장", use_container_width=True):
                try:
                    llm = get_llm()
                    new_id = create_and_save_new_session(sb, user_id, llm)
                    st.session_state.current_session_id = new_id
                    st.session_state.selected_session_id = new_id
                    st.session_state.last_loaded_session_id = new_id
                    st.session_state.session_list = fetch_all_sessions(sb, user_id)
                    st.success("새 세션이 저장되었습니다.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"세션 저장 실패: {exc}")

        with col2:
            if st.button("세션로드", use_container_width=True):
                if not selected_id:
                    st.warning("로드할 세션을 선택해 주세요.")
                else:
                    try:
                        load_session_into_state(sb, user_id, selected_id)
                        st.session_state.last_loaded_session_id = selected_id
                        st.success("세션을 불러왔습니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"세션 로드 실패: {exc}")

        col3, col4 = st.columns(2)
        with col3:
            if st.button("세션삭제", use_container_width=True):
                target = st.session_state.selected_session_id or st.session_state.current_session_id
                if not target:
                    st.warning("삭제할 세션이 없습니다.")
                else:
                    try:
                        delete_session(sb, user_id, target)
                        if st.session_state.current_session_id == target:
                            _reset_screen()
                        st.session_state.selected_session_id = None
                        st.session_state.last_loaded_session_id = None
                        st.session_state.session_list = fetch_all_sessions(sb, user_id)
                        st.success("세션이 삭제되었습니다.")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"세션 삭제 실패: {exc}")

        with col4:
            if st.button("화면초기화", use_container_width=True):
                _reset_screen()
                st.session_state.selected_session_id = None
                st.session_state.last_loaded_session_id = None
                st.rerun()

        if st.button("vectordb", use_container_width=True):
            sid = st.session_state.current_session_id or st.session_state.selected_session_id
            if not sid:
                st.warning("활성 세션이 없습니다.")
            else:
                try:
                    names = fetch_session_file_names(sb, user_id, sid)
                    if names:
                        st.markdown("**Vector DB 파일 목록**")
                        for n in names:
                            st.text(f"- {n}")
                    else:
                        st.info("Vector DB에 저장된 파일이 없습니다.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Vector DB 조회 실패: {exc}")

        st.markdown("---")
        st.markdown(f"**모델:** {MODEL_NAME}")

        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    sid = st.session_state.current_session_id
                    if not sid:
                        sid = str(uuid.uuid4())
                        sb.table("chat_sessions").insert(
                            {"id": sid, "user_id": user_id, "title": "임시 세션"}
                        ).execute()
                        st.session_state.pending_vector_session_id = sid
                    store_documents_for_session(sb, user_id, sid, list(uploads))
                    names = fetch_session_file_names(sb, user_id, sid)
                    st.session_state.processed_file_names = names
                    if not st.session_state.current_session_id:
                        st.session_state.current_session_id = sid
                    llm = get_llm()
                    ensure_working_session(sb, user_id, llm)
                    st.session_state.session_list = fetch_all_sessions(sb, user_id)
                    st.success("PDF 처리 및 자동 저장이 완료되었습니다.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_file_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_file_names:
                st.text(f"- {name}")

        sid = st.session_state.current_session_id
        st.text(
            f"현재 세션: {sid[:8] + '...' if sid else '없음'}\n"
            f"대화 수: {len(st.session_state.chat_history)}\n"
            f"저장된 세션: {len(st.session_state.session_list)}개"
        )

    if not st.session_state.chat_history:
        st.markdown(
            """
### 환영합니다!

PDF를 업로드하고 질문을 입력하면 RAG 기반 답변을 받을 수 있습니다.
사이드바에서 세션을 저장·로드·삭제할 수 있습니다.
"""
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            llm = get_llm()
            sid = st.session_state.current_session_id

            if sid and st.session_state.processed_file_names:
                mem_txt = _format_memory_block(st.session_state.chat_history[:-1])
                docs = search_vectors_rpc(sb, user_id, sid, user_input, k=10)
                context = "\n\n".join(d.page_content for d in docs)
                messages = _build_rag_messages(user_input, context, mem_txt)
            else:
                mem_txt = _format_memory_block(st.session_state.chat_history[:-1])
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                messages = [SystemMessage(content=sys), HumanMessage(content=user_input)]

            acc = ""
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", "") or ""
                if piece:
                    acc += piece
                    placeholder.markdown(remove_separators(acc) + "▌")
            full_answer = remove_separators(acc)
            placeholder.markdown(full_answer)

            follow = _generate_followup_section(llm, user_input, full_answer)
            if follow:
                full_answer += follow
                placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})

    try:
        llm = get_llm()
        ensure_working_session(sb, user_id, llm)
        st.session_state.session_list = fetch_all_sessions(sb, user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("자동 저장 실패: %s", exc)


def main() -> None:
    st.set_page_config(
        page_title="숭실대학교 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    _init_session()
    st.markdown(APP_CSS, unsafe_allow_html=True)

    missing = check_config_keys()
    if missing:
        st.error(
            "다음 설정 키가 누락되었습니다: " + ", ".join(missing)
        )
        st.info(
            "로컬: `fintech/.env`에 설정하세요. "
            f"Streamlit Cloud: Secrets에 설정하세요.\n\n`.env` 경로: `{ENV_PATH}`"
        )
        return

    sb = get_supabase_client()
    if sb is None:
        st.error("Supabase 클라이언트를 초기화할 수 없습니다.")
        return

    if not check_db_tables(sb):
        return

    if st.session_state.get("logged_in_user"):
        render_dashboard(sb)
    else:
        render_auth_screen(sb)


if __name__ == "__main__":
    main()
