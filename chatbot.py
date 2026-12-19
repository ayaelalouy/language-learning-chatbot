# chatbot.py — pipeline du tuteur d'anglais (utilisé par le notebook ET par Streamlit)
import re
import difflib
import torch
import torch.nn.functional as F
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          AutoModelForSeq2SeqLM, AutoModelForCausalLM)

DEFAULT_GEC_PREFIX = "Fix grammatical errors in this sentence: "

LEVEL_INFO_FR = {
    "A1": "Débutant : phrases très simples et vocabulaire de base.",
    "A2": "Élémentaire : phrases courtes sur des sujets familiers.",
    "B1": "Intermédiaire : tu te débrouilles dans la plupart des situations.",
    "B2": "Intermédiaire avancé : tu t'exprimes avec aisance sur des sujets variés.",
}


def detokenize(text):
    text = re.sub(r"\s+([.,!?;:%])", r"\1", str(text))
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


class LanguageTutor:
    def __init__(self, level_model, gec_model, chat_model, translator_model=None,
                 gec_prefix=None, device=None, translator_fr_en_model=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gec_prefix = gec_prefix or DEFAULT_GEC_PREFIX

        # A. Classifieur de niveau
        self.lv_tok = AutoTokenizer.from_pretrained(level_model)
        self.lv = AutoModelForSequenceClassification.from_pretrained(level_model).to(self.device).eval()
        id2label = self.lv.config.id2label
        self.levels = [id2label[i] for i in range(len(id2label))]

        # B. Correcteur de grammaire
        self.gec_tok = AutoTokenizer.from_pretrained(gec_model)
        self.gec = AutoModelForSeq2SeqLM.from_pretrained(gec_model).to(self.device).eval()

        # C. Conversation
        self.ch_tok = AutoTokenizer.from_pretrained(chat_model)
        self.ch = AutoModelForCausalLM.from_pretrained(chat_model).to(self.device).eval()

        # D. Traductions EN->FR et FR->EN (chargées à la demande, pour économiser la mémoire)
        self.tr_name = translator_model
        self.tr_fr_en_name = translator_fr_en_model
        self._tr_cache = {}

    # ---------- A. niveau ----------
    @torch.no_grad()
    def level_probs(self, texts):
        enc = self.lv_tok(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=64).to(self.device)
        return F.softmax(self.lv(**enc).logits, dim=-1).cpu()

    def estimate_level(self, text):
        probs = self.level_probs([text])[0]
        best = int(torch.argmax(probs))
        return self.levels[best], {l: round(float(p), 3) for l, p in zip(self.levels, probs)}

    # ---------- B. grammaire ----------
    @torch.no_grad()
    def correct(self, text):
        enc = self.gec_tok(self.gec_prefix + text, return_tensors="pt",
                           truncation=True, max_length=128).to(self.device)
        out = self.gec.generate(**enc, max_new_tokens=128, num_beams=4)
        return self.gec_tok.decode(out[0], skip_special_tokens=True).strip()

    @staticmethod
    def list_changes(original, corrected):
        a, b = original.split(), corrected.split()
        changes = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
            old, new = " ".join(a[i1:i2]), " ".join(b[j1:j2])
            if tag == "replace":
                changes.append("« " + old + " » → « " + new + " »")
            elif tag == "delete":
                changes.append("« " + old + " » est en trop")
            elif tag == "insert":
                changes.append("il manque : « " + new + " »")
        return changes

    # ---------- D. traduction ----------
    def _translate(self, name, text):
        if not name:
            return None
        if name not in self._tr_cache:
            tok = AutoTokenizer.from_pretrained(name)
            mod = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval()
            self._tr_cache[name] = (tok, mod)
        tok, mod = self._tr_cache[name]
        enc = tok(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=128, num_beams=4)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    def translate(self, text):
        # anglais -> français
        return self._translate(self.tr_name, text)

    def translate_fr_en(self, text):
        # français -> anglais
        return self._translate(self.tr_fr_en_name, text)

    # ---------- C. conversation ----------
    @torch.no_grad()
    def generate_reply(self, history, user_text, target_level, n_candidates=6):
        eos = self.ch_tok.eos_token_id
        ids = []
        for u, b in history[-3:]:
            ids += self.ch_tok.encode(u) + [eos] + self.ch_tok.encode(b) + [eos]
        ids += self.ch_tok.encode(user_text) + [eos]
        ids = ids[-200:]
        inp = torch.tensor([ids]).to(self.device)
        out = self.ch.generate(inp, attention_mask=torch.ones_like(inp), do_sample=True,
                               top_p=0.9, temperature=0.8, max_new_tokens=40,
                               num_return_sequences=n_candidates, pad_token_id=eos)
        cands = [self.ch_tok.decode(o[inp.shape[1]:], skip_special_tokens=True).strip() for o in out]
        cands = [c for c in dict.fromkeys(cands)
                 if len(c.split()) >= 2 and c.lower() != user_text.lower()]
        if not cands:
            return "Sorry, could you say that again?", target_level
        probs = self.level_probs(cands)
        k = self.levels.index(target_level) if target_level in self.levels else 0
        best = int(torch.argmax(probs[:, k]))
        return cands[best], self.levels[int(torch.argmax(probs[best]))]

    # ---------- pipeline complet ----------
    def respond(self, user_msg, history, target_level="auto", translate=False):
        user_level, probs = self.estimate_level(user_msg)
        corrected = self.correct(user_msg)
        changed = corrected.strip() != user_msg.strip()
        changes = self.list_changes(user_msg, corrected) if changed else []
        target = user_level if target_level == "auto" else target_level
        reply, reply_level = self.generate_reply(history, corrected, target)
        result = {"user_level": user_level, "level_probs": probs, "corrected": corrected,
                  "changed": changed, "changes": changes, "reply": reply,
                  "reply_level": reply_level, "target_level": target, "reply_fr": None}
        if translate:
            result["reply_fr"] = self.translate(reply)
        return result
