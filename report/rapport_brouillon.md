# Rapport technique — English Tutor, chatbot d'apprentissage de l'anglais pour francophones

*Module : Intelligence Artificielle Avancée — IDD S3 — Dr. Chaimae Ouazri*  
*Groupe : (noms des membres)*

## 1. Introduction et problématique
Comment aider un apprenant francophone (niveaux A1 à B2) à pratiquer l'anglais écrit avec une IA qui le comprend, le corrige et lui répond à son niveau ? Nous avons conçu un chatbot reposant sur trois modèles fine-tunés (niveau CECRL, correction de grammaire, conversation) et un modèle de traduction pré-entraîné, déployé via Streamlit.

## 2. Présentation des datasets
| Module | Dataset | Source | Taille utilisée |
|---|---|---|---|
| Niveau | UniversalCEFR/cefr_sp_en | Hugging Face (CC BY-NC-SA 4.0) | 6423 / 803 / 803 (train/val/test) |
| Grammaire | grammarly/coedit (train), jhu-clsp/jfleg (test) | Hugging Face | 6000 exemples d'entraînement, 748 phrases de test |
| Conversation | daily_dialog | Hugging Face | 4000 dialogues d'entraînement |
| Traduction | Helsinki-NLP/opus-100 (en-fr) | Hugging Face | évaluation uniquement |

## 3. Prétraitement des données
Filtrage des niveaux A1–B2, détokenisation (recollage de la ponctuation et des contractions), suppression des doublons et des phrases vides, encodage des labels, découpage stratifié 80/10/10, tokenisation WordPiece (DistilBERT) et SentencePiece (T5), padding dynamique, troncature. Pour la conversation, chaque dialogue est transformé en une séquence `tour1<eos>tour2<eos>…`.

## 4. Architecture des modèles
- **A. DistilBERT** (distilbert-base-uncased) + couche de classification à 4 sorties, perte pondérée.
- **B. flan-t5-small** encodeur-décodeur, entrée = instruction + phrase, sortie = phrase corrigée.
- **C. DialoGPT-small** (GPT-2 pour le dialogue), génération par échantillonnage (top-p 0,9) de 6 candidats, re-classement par le classifieur de niveau.
- **D. opus-mt-en-fr et opus-mt-fr-en** (MarianMT), pré-entraînés, non fine-tunés.

## 5. Entraînement et paramètres
| Modèle | LR | Batch | Époques |
|---|---|---|---|
| DistilBERT | 2e-5 | 32 | 4 |
| flan-t5-small | 3e-4 | 16 | 2 |
| DialoGPT-small | 5e-5 | 8 | 1 |

Optimiseur AdamW, weight decay 0,01, graine 42, GPU Google Colab (T4).

## 6. Résultats et évaluation
### Classifieur de niveau (jeu de test)
| Modèle | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.5903 | 0.5059 | 0.5826 | 0.5300 |
| DistilBERT | 0.7111 | 0.6413 | 0.6936 | 0.6612 |

Accuracy à ±1 niveau : 1.0000. Figures : `report_assets/03_matrice_confusion_niveau.png`, `02_courbes_niveau.png`.

### Correcteur de grammaire
GLEU sur JFLEG : baseline « ne rien corriger » = 0.7876, modèle = 0.7992. BLEU sur CoEdIT (validation) : 46.9256 → 50.9939.

### Conversation
Perplexité sur DailyDialog (validation) : 165.3006 avant fine-tuning, 17.7001 après.

### Traduction
BLEU sur OPUS-100 (200 phrases) : EN→FR = 41.2187, FR→EN = 42.6020 (modèles pré-entraînés, non fine-tunés).

## 7. Présentation de l'interface
Interface Streamlit : conversation (`st.chat_message`, `st.chat_input`), choix du niveau des réponses, affichage des corrections et du niveau estimé, traduction française optionnelle, traducteur FR ↔ EN dans la barre latérale, courbe de progression du niveau. *(Ajouter des captures d'écran.)*

## 8. Limites et perspectives
**Limites :** le classifieur est entraîné sur des phrases de textes de référence et non sur des écrits d'apprenants ; le niveau est estimé phrase par phrase ; DialoGPT-small peut produire des réponses incohérentes ; les explications de correction sont des différences mot à mot ; modèles petits à cause des contraintes du GPU gratuit et du déploiement.
**Perspectives :** corpus d'apprenants francophones (UniversalCEFR), explications grammaticales en français, modèle de conversation plus grand ou à instructions, voix (reconnaissance et synthèse vocale), suivi de progression sur la durée.

## 9. Sources
Datasets : UniversalCEFR/cefr_sp_en ; grammarly/coedit ; jhu-clsp/jfleg ; daily_dialog ; Helsinki-NLP/opus-100. Modèles : distilbert-base-uncased ; google/flan-t5-small ; microsoft/DialoGPT-small ; Helsinki-NLP/opus-mt-en-fr (Hugging Face). Détails : `data/README.md`.
