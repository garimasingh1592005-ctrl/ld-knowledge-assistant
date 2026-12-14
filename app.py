import streamlit as st
from rag import Retriever, load_chunks, answer, recommend

st.set_page_config(page_title="L&D Knowledge Assistant", page_icon="🎓")
st.title("🎓 L&D Knowledge Assistant")
st.caption("Context-aware RAG prototype. Answers come only from the knowledge base.")

@st.cache_resource
def get_retriever():
    return Retriever(load_chunks("kb"))

r = get_retriever()

with st.sidebar:
    st.header("Your profile")
    role = st.selectbox("Role", ["Operator", "Technician", "Supervisor", "Engineer"])
    level = st.selectbox("Experience", ["Junior", "Mid", "Senior"])
    gaps = st.multiselect("Skill gaps", ["safety", "equipment", "quality",
                                         "mentoring", "training", "knowledge transfer"])
    profile = {"role": role, "level": level, "skill_gaps": gaps}
    recs = recommend(r, profile)
    if recs:
        st.subheader("Recommended for you")
        for c in recs:
            st.write(f"• {c['title']}")

if "history" not in st.session_state:
    st.session_state.history = []
for who, text in st.session_state.history:
    st.chat_message(who).write(text)

if q := st.chat_input("Ask an L&D question..."):
    st.chat_message("user").write(q)
    out = answer(q, r, profile)
    with st.chat_message("assistant"):
        st.write(out["text"])
        if out["sources"]:
            st.caption("Sources: " + ", ".join(out["sources"]))
    st.session_state.history += [("user", q), ("assistant", out["text"])]
