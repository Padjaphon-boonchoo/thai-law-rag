"""Streamlit chat app: ask about Thai laws, get the matching sections and (with a Gemini key) an answer."""

import streamlit as st

from thai_law_rag.config import LAWS
from thai_law_rag.generate import api_key, stream_answer
from thai_law_rag.retrieve import Hit, Retriever, load_retriever, section_label

st.set_page_config(page_title="ถามกฎหมายใกล้ตัว", page_icon="⚖️", layout="centered")

EXAMPLES = [
    "บริษัทจะเก็บข้อมูลส่วนตัวของเราโดยไม่ขอความยินยอมได้ไหม",
    "หอพักเก็บค่าเช่าล่วงหน้าได้มากสุดกี่เดือน",
    "โพสต์ข่าวปลอมลงโซเชียล ผิด พ.ร.บ.คอมพิวเตอร์ไหม",
    "ขายเหล้าให้เด็กอายุ 18 ได้ไหม โทษเท่าไร",
]
METHOD_LABELS = {
    "dense": "ความหมาย (EmbeddingGemma) แนะนำ",
    "hybrid": "Hybrid: ความหมาย + คำสำคัญ",
    "bm25": "คำสำคัญ (BM25)",
}


@st.cache_resource(show_spinner="กำลังโหลดตัวบทและโมเดลค้นหา…")
def get_retriever() -> tuple[Retriever, str | None]:
    # Returns (retriever, error). If the embedding model can't be loaded (no internet on first
    # run, Hugging Face down), the app keeps working with keyword search only.
    return load_retriever()


def secret_key() -> str | None:
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:  # no secrets.toml, e.g. a fresh local clone
        return None


def show_sources(hits: list[Hit], expanded: bool = False) -> None:
    for h in hits:
        with st.expander(f"{h.rank}. {section_label(h.section)}", expanded=expanded):
            if h.section.chapter:
                st.caption(h.section.chapter)
            st.markdown(h.section.text.replace("\n", "  \n"))


with st.sidebar:
    st.header("ตั้งค่า")
    laws = st.multiselect(
        "ค้นในกฎหมาย",
        options=[law.slug for law in LAWS],
        format_func=lambda slug: next(law.short for law in LAWS if law.slug == slug),
        placeholder="ทุกฉบับ",
    )
    method = st.radio("วิธีค้นหา", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    k = st.slider("จำนวนมาตราที่ใช้", 3, 10, 5)
    user_key = st.text_input("Gemini API key (ไม่บังคับ)", type="password", help="ใช้เฉพาะใน session นี้ ไม่ถูกบันทึก")
    key = user_key or secret_key() or api_key()
    if key:
        st.success("โหมดถาม-ตอบ: Gemini สรุปคำตอบจากมาตราที่ค้นพบ")
    else:
        st.info("โหมดค้นหา: แสดงมาตราที่เกี่ยวข้อง ใส่ Gemini API key เพื่อให้สรุปคำตอบ")
    st.caption(
        "ตัวบทจาก [วิกิซอร์ซ](https://th.wikisource.org) (กฎหมายไม่มีลิขสิทธิ์ตามมาตรา 7 พ.ร.บ.ลิขสิทธิ์) · "
        "[source code](https://github.com/Padjaphon-boonchoo/thai-law-rag)"
    )

st.title("⚖️ ถามกฎหมายใกล้ตัว")
st.caption(
    "ถามเป็นภาษาพูดได้เลย ระบบจะค้นมาตราที่เกี่ยวข้องจาก PDPA, พ.ร.บ.คอมพิวเตอร์, พ.ร.บ.หอพัก, "
    "พ.ร.บ.ทารุณกรรมสัตว์, พ.ร.บ.ควบคุมเครื่องดื่มแอลกอฮอล์ และ พ.ร.บ.ความเท่าเทียมระหว่างเพศ  \n"
    "**ข้อมูลเพื่อการศึกษา ไม่ใช่คำปรึกษาทางกฎหมาย** และอาจไม่รวมกฎหมายลูกหรือการแก้ไขล่าสุด"
)

retriever, dense_error = get_retriever()
if dense_error:
    st.warning(f"โหลดโมเดลค้นหาเชิงความหมายไม่สำเร็จ ใช้การค้นหาด้วยคำสำคัญ (BM25) แทน ({dense_error})")
    method = "bm25"
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("content"):
            st.markdown(msg["content"])
        if msg.get("hits"):
            if msg.get("content"):
                st.caption("มาตราที่ใช้ตอบ")
            show_sources(msg["hits"])

question = st.chat_input("เช่น เจ้าของหอคืนเงินประกันช้า ทำอะไรได้บ้าง")
if not st.session_state.messages and not question:
    st.write("ลองถาม:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, use_container_width=True):
            question = example

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    hits = retriever.search(question, k=k, method=method, laws=laws or None)
    with st.chat_message("assistant"):
        answer = ""
        if not hits:
            answer = "ไม่พบมาตราที่เกี่ยวข้อง ลองเลือกกฎหมายในแถบด้านข้างให้กว้างขึ้น"
            st.markdown(answer)
        elif key:
            try:
                answer = st.write_stream(stream_answer(question, hits, key))
            except Exception as exc:  # bad key, quota used up, network: fall back to the sources
                st.warning(f"เรียก Gemini ไม่สำเร็จ แสดงเฉพาะมาตราที่ค้นพบแทน ({type(exc).__name__}: {exc})")
            st.caption("มาตราที่ใช้ตอบ")
        show_sources(hits, expanded=not key)
    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
