# app.py — interface Streamlit du tuteur d'anglais
import json
import streamlit as st
from chatbot import LanguageTutor, LEVEL_INFO_FR
from translation_service import Translator

st.set_page_config(page_title="English Tutor", page_icon="🎓", layout="centered")
TRANSLATOR_VERSION = "3"


with open("config.json", encoding="utf-8") as f:
    cfg = json.load(f)


@st.cache_resource
def load_translator(version):
    """Include the version in Streamlit's resource cache key."""
    return Translator(cfg.get("translator_model"), cfg.get("translator_fr_en_model"))


@st.cache_resource(show_spinner="Chargement des modèles IA...")
def load_tutor(version):
    """Refresh the tutor when translation dependencies change."""
    return LanguageTutor(cfg["level_model"], cfg["gec_model"], cfg["chat_model"],
                         translator_model=cfg.get("translator_model"),
                         gec_prefix=cfg.get("gec_prefix"),
                         translator_fr_en_model=cfg.get("translator_fr_en_model"))


# ---------------- Barre latérale ----------------
with st.sidebar:
    st.title("🎓 English Tutor")
    st.caption("Apprends l'anglais en discutant. Écris en anglais, je te corrige et je te réponds.")
    target = st.selectbox("Niveau des réponses du chatbot",
                          ["Auto (mon niveau)", "A1", "A2", "B1", "B2"])
    show_fix = st.toggle("Afficher les corrections", value=True)
    show_fr = st.toggle("Traduire les réponses en français", value=False)
    show_level = st.toggle("Afficher mon niveau estimé", value=True)
    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.levels = []
        st.rerun()
    with st.expander("🔁 Traducteur FR ↔ EN"):
        st.caption("Choisis le sens de traduction et saisis ton texte.")
        st.caption(f"Version du traducteur : {TRANSLATOR_VERSION}")
        direction = st.radio("Sens", ["FR → EN", "EN → FR"], horizontal=True)
        with st.form("translation_form"):
            text_in = st.text_area("Texte à traduire", height=90, key="tr_input")
            submitted = st.form_submit_button("Traduire")
        if submitted:
            st.session_state.pop("translation_result", None)
            if not text_in.strip():
                st.warning("Saisis un texte à traduire.")
            else:
                try:
                    with st.spinner("Traduction..."):
                        code = "fr-en" if direction == "FR → EN" else "en-fr"
                        res = load_translator(TRANSLATOR_VERSION).translate(text_in, code)
                    st.session_state.translation_result = (direction, res)
                except Exception as exc:
                    st.error(f"Impossible de charger ou d’utiliser le modèle de traduction. {exc}")
        if "translation_result" in st.session_state:
            result_direction, res = st.session_state.translation_result
            st.caption(f"Dernière traduction · {result_direction}")
            st.success(res)
    st.divider()
    st.caption("Modèles : DistilBERT (niveau) · flan-t5-small (grammaire) · DialoGPT-small (conversation) · opus-mt-en-fr et opus-mt-fr-en (traduction)")

# ---------------- État de la conversation ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.history = []
    st.session_state.levels = []

st.header("💬 Conversation")
if not st.session_state.messages:
    st.info("Dis bonjour en anglais ! Par exemple : *Hello, my name is Karim. I like football.*")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("details"):
            with st.expander("Détails"):
                st.markdown(m["details"])

# ---------------- Nouveau message ----------------
user_msg = st.chat_input("Écris ton message en anglais...")
if user_msg:
    tutor = load_tutor(TRANSLATOR_VERSION)
    st.session_state.messages.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Je réfléchis..."):
            tgt = "auto" if target.startswith("Auto") else target
            out = tutor.respond(user_msg, st.session_state.history, tgt, translate=show_fr)

        st.markdown(out["reply"])
        details = []
        if show_fix:
            if out["changed"]:
                details.append("✏️ **Version corrigée :** " + out["corrected"])
                details += ["- " + c for c in out["changes"]]
            else:
                details.append("✅ Ta phrase est correcte !")
        if show_level:
            details.append("📊 **Niveau estimé :** " + out["user_level"] + " — " + LEVEL_INFO_FR.get(out["user_level"], ""))
        if show_fr and out["reply_fr"]:
            details.append("🇫🇷 **Traduction :** " + out["reply_fr"])
        if show_fr and out.get("translation_error"):
            details.append("Traduction indisponible. " + out["translation_error"])
        text = "\n\n".join(details)
        if text:
            with st.expander("Détails", expanded=out["changed"]):
                st.markdown(text)

    st.session_state.messages.append({"role": "assistant", "content": out["reply"], "details": text})
    st.session_state.history.append((out["corrected"], out["reply"]))
    st.session_state.levels.append(out["user_level"])

# ---------------- Progression ----------------
if st.session_state.get("levels"):
    st.divider()
    st.subheader("📈 Ma progression")
    st.caption("Niveau estimé pour chacun de tes messages")
    order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
    st.line_chart([order.get(l, 0) for l in st.session_state.levels])
