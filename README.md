---
title: TicketPilot
emoji: 🎫
sdk: gradio
app_file: app.py
---

# TicketPilot: multilingual IT-support ticket triage

A prototype AI model that reads a support ticket (English or German), predicts the **team/queue** that should handle it and its **priority**, and only auto-routes when it is confident. Low-confidence tickets are escalated to a human.

**Live demo:** <add Hugging Face Space link>
**Models:** <add links to ticketpilot-queue and ticketpilot-priority>

## The business problem
Support and IT-operations outsourcing is being squeezed by AI: routine work shrinks and margins come under pressure, while the growth is in higher-value, AI-enabled services. Teams running 24x365 multilingual L1/L2 support need to handle more tickets with the same people and move staff to higher-value work. First-line triage (who should take this ticket, and how urgent is it) is repetitive, which makes it a natural place to automate safely with a human fallback.

## Approach
1. Data: public `Tobi-Bueck/customer-support-tickets` (English + German, CC BY-NC 4.0). Removed duplicate tickets to avoid train/test leakage.
2. Baseline: TF-IDF + Logistic Regression for queue prediction.
3. Models: fine-tuned `distilbert-base-multilingual-cased`, one model for queue and one for priority (3 epochs, T4 GPU).
4. Confidence gate: auto-route only when the top class probability passes a threshold; the curve shows the trade-off between share of tickets automated and accuracy on those tickets.

## Results (fill in from the notebook)
| Model | Queue accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | <fill> | <fill> |
| Multilingual DistilBERT | <fill> | <fill> |

Priority accuracy: <fill>. Accuracy by language: <fill>.

![confusion matrix](confusion_matrix.png)
![confidence gate](confidence_gate.png)

The "hours saved" figures in the notebook use assumed ticket volume and handling time. They are illustrations, not measured results.

## Limitations
- Trained on a public, partly synthetic-looking dataset, not on real company tickets; real data would need retraining and evaluation.
- Only English and German were trained. Other languages (for example Japanese) would need labelled data.
- Priority is much harder to predict than queue and should stay human-reviewed.
- The dataset licence is non-commercial.

## Run it
Open `train.ipynb` in Google Colab (GPU runtime) and run all cells. Then `pip install -r requirements.txt && python app.py`.
