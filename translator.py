"""Bidirectional translation with a separate model for each direction."""

DEFAULT_MODELS = {
    "en-fr": "Helsinki-NLP/opus-mt-en-fr",
    "fr-en": "Helsinki-NLP/opus-mt-fr-en",
}


def load_model(name, device):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    return (AutoTokenizer.from_pretrained(name),
            AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval())


class Translator:
    def __init__(self, en_fr=None, fr_en=None, device=None, loader=load_model):
        self.models = {"en-fr": en_fr or DEFAULT_MODELS["en-fr"],
                       "fr-en": fr_en or DEFAULT_MODELS["fr-en"]}
        self.device = device
        self.loader = loader
        self.cache = {}

    def translate(self, text, direction):
        if direction not in self.models:
            raise ValueError("Sens de traduction inconnu.")
        if not text.strip():
            return ""
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        name = self.models[direction]
        if name not in self.cache:
            self.cache[name] = self.loader(name, self.device)
        tokenizer, model = self.cache[name]
        import torch
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=512).to(self.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, num_beams=4)
        return tokenizer.decode(output[0], skip_special_tokens=True).strip()
