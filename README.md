# 🎓 English Tutor — chatbot d'apprentissage de l'anglais pour francophones

Mini-projet *Intelligence Artificielle Avancée* (IDD S3, Dr. Chaimae Ouazri).

L'apprenant écrit en anglais (niveaux A1 à B2). Le chatbot :
1. estime son **niveau CECRL** (DistilBERT fine-tuné) ;
2. **corrige** sa phrase et liste les changements (flan-t5-small fine-tuné) ;
3. **répond** à un niveau adapté (DialoGPT-small fine-tuné + re-classement par niveau) ;
4. **traduit** dans les deux sens (opus-mt-en-fr et opus-mt-fr-en) : réponses du chatbot en français, et aide FR → EN quand tu ne sais pas dire quelque chose en anglais.

## Lancer l'application
```bash
pip install -r requirements.txt
streamlit run app.py
```
`config.json` indique où charger les modèles (dossiers locaux ou dépôts Hugging Face Hub).

### Traduction dans les deux sens

Dans la barre latérale, ouvre **Traducteur FR ↔ EN**, choisis **EN → FR** ou **FR → EN**, puis clique sur **Traduire**. Chaque modèle est chargé à la première utilisation. Un accès à Hugging Face est nécessaire si le modèle n’est pas déjà en cache.

Pour traduire les réponses du chatbot, active **Traduire les réponses en français**. Les clés `translator_model` et `translator_fr_en_model` de `config.json` définissent les modèles EN → FR et FR → EN.

Les tests de routage se lancent avec `python -m unittest discover -s tests -v` et utilisent des modèles simulés.
## Structure
```
├── app.py                 # interface Streamlit
├── chatbot.py             # pipeline IA
├── config.json            # emplacement des modèles
├── requirements.txt
├── notebooks/             # notebook Colab complet (entraînement + évaluation)
├── report_assets/         # figures du rapport
├── results.json           # métriques
└── data/README.md         # sources des datasets et modèles
```

## Liens
- Application : - Application : https://language-learning-chatbot-8dvxx6eegva5rbzpo8ge4l.streamlit.app/
- Modèles : https://huggingface.co/ayaelalouyelamerany


## Limites
Les réponses du modèle de conversation peuvent être incohérentes ou hors sujet ; le niveau est estimé phrase par phrase ; les explications de correction sont des différences mot à mot, pas des règles de grammaire.
