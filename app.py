import gradio as gr
from transformers import pipeline

USER = "SuperNovaYash"
queue_clf = pipeline("text-classification", model=f"{USER}/ticketpilot-queue", top_k=None)
prio_clf = pipeline("text-classification", model=f"{USER}/ticketpilot-priority", top_k=None)

def triage(text, threshold):
    if not text.strip():
        return {}, {}, ""
    q = {r["label"]: float(r["score"]) for r in queue_clf(text[:2000])[0]}
    p = {r["label"]: float(r["score"]) for r in prio_clf(text[:2000])[0]}
    top_q, conf = max(q.items(), key=lambda kv: kv[1])
    if conf >= threshold:
        decision = f"AUTO-ROUTE to '{top_q}' (confidence {conf:.0%})"
    else:
        decision = f"ESCALATE TO A HUMAN AGENT (confidence only {conf:.0%}, best guess: '{top_q}')"
    return q, p, decision

demo = gr.Interface(
    fn=triage,
    inputs=[gr.Textbox(lines=6, label="Support ticket (English or German)"),
            gr.Slider(0.3, 0.95, value=0.7, step=0.05, label="Auto-route confidence threshold")],
    outputs=[gr.Label(num_top_classes=4, label="Predicted team (queue)"),
             gr.Label(num_top_classes=3, label="Predicted priority"),
             gr.Textbox(label="Decision")],
    title="TicketPilot: IT support ticket triage",
    description="Multilingual transformer that routes support tickets and escalates when unsure. "
                "Prototype trained on a public dataset, not on any company's data. Built by Yash Raj Mahto.",
    examples=[["Our VPN keeps disconnecting every hour and the whole team cannot reach the servers.", 0.7],
              ["Ich wurde doppelt abgerechnet, bitte erstatten Sie den Betrag.", 0.7],
              ["Could you send me pricing and a demo for your enterprise plan?", 0.7]],
)
demo.launch()
