# Sources des données et des modèles

## Datasets (Hugging Face)
| Usage | Dataset | Licence |
|---|---|---|
| Niveau CECRL | `UniversalCEFR/cefr_sp_en` (Imperial et al., 2025, arXiv 2506.01419 ; corpus d'origine CEFR-SP) | CC BY-NC-SA 4.0 |
| Correction de grammaire (entraînement) | `grammarly/coedit` (Raheja et al., 2023) | Apache-2.0 |
| Correction de grammaire (test) | `jhu-clsp/jfleg` (Napoles et al., 2017) | CC BY-NC-SA 4.0 |
| Conversation | `daily_dialog` (Li et al., 2017) | CC BY-NC-SA 4.0 |
| Évaluation traduction | `Helsinki-NLP/opus-100`, paire en-fr (Zhang et al., 2020 ; projet OPUS) | non précisée |

## Modèles pré-entraînés
- `distilbert-base-uncased` (Sanh et al., 2019)
- `google/flan-t5-small` (Chung et al., 2022)
- `microsoft/DialoGPT-small` (Zhang et al., 2020)
- `Helsinki-NLP/opus-mt-en-fr` et `Helsinki-NLP/opus-mt-fr-en` (Tiedemann & Thottingal, 2020) : utilisés sans fine-tuning

Les datasets ne sont pas copiés dans ce dépôt : ils sont téléchargés depuis Hugging Face par le notebook.
