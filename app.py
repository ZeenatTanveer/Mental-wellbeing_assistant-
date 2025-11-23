import os, json, requests
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from PyPDF2 import PdfReader
import gradio as gr

# -----------------------------
# CONFIG
# -----------------------------
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
API_KEY_ENV = os.environ.get("mind_API_key")  # read from Hugging Face Secrets
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_CHUNK = 800
TOP_K = 5

# ---------- Utility functions ----------
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join([p.extract_text() or "" for p in reader.pages])

def chunk_text(text: str, max_chars=MAX_CHUNK) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = (current + " " + para).strip()
        else:
            if current: chunks.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i+max_chars])
                current = ""
    if current: chunks.append(current)
    return chunks

def build_faiss_from_pdf(pdf_path: str, embed_model: SentenceTransformer) -> Tuple[faiss.IndexFlatIP, List[str]]:
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text, max_chars=MAX_CHUNK)
    embeddings = embed_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, chunks

def retrieve_relevant_chunks(index: faiss.IndexFlatIP, chunks: List[str], query_embedding, top_k=TOP_K):
    D, I = index.search(query_embedding, top_k)
    return [chunks[idx] for idx in I[0] if idx < len(chunks)]

# ---------- Groq API call ----------
def call_groq(prompt: str, system: str = None, max_tokens: int = 512, temperature: float = 0.2) -> str:
    api_key = API_KEY_ENV
    if not api_key:
        return "ERROR: Groq API key not found. Set the environment variable 'mind_API_key'."
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ]
    }
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, data=json.dumps(payload), timeout=60)
    except Exception as e:
        return f"ERROR contacting Groq endpoint: {e}"
    if resp.status_code not in (200, 201):
        return f"Groq API error: HTTP {resp.status_code}\nResponse: {resp.text}"
    try:
        data = resp.json()
        if "choices" in data and len(data["choices"]) > 0:
            choice = data["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                return choice["message"]["content"].strip()
            if "text" in choice:
                return choice["text"].strip()
        return json.dumps(data, indent=2)[:4000]
    except Exception as e:
        return f"ERROR parsing Groq response: {e}\nRaw: {resp.text}"

# ---------- Embedding model and FAISS ----------
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

pdf_path = "cbt.pdf"
if not os.path.exists(pdf_path):
    raise FileNotFoundError("cbt.pdf not found. Please upload cbt.pdf to the Space.")

index, chunks = build_faiss_from_pdf(pdf_path, embed_model)

# ---------- Questions & scale ----------
QUESTIONS = [
    "In the past 4 weeks, about how often did you feel tired out for no good reason?",
    "In the past 4 weeks, about how often did you feel nervous?",
    "In the past 4 weeks, about how often did you feel so nervous that nothing could calm you down?",
    "In the past 4 weeks, about how often did you feel hopeless?",
    "In the past 4 weeks, about how often did you feel restless or fidgety?",
    "In the past 4 weeks, about how often did you feel so restless you could not sit still?",
    "In the past 4 weeks, about how often did you feel depressed?",
    "In the past 4 weeks, about how often did you feel that everything was an effort?",
    "In the past 4 weeks, about how often did you feel so sad that nothing could cheer you up?",
    "In the past 4 weeks, about how often did you feel worthless?"
]
SCALE_LABELS = [
    "None of the time\t1",
    "A little of the time\t2",
    "Some of the time\t3",
    "Most of the time\t4",
    "All of the time\t5"
]
SCALE_MAP = {label: i+1 for i, label in enumerate(SCALE_LABELS)}

ASSESS_PROMPT_TEMPLATE = """
You are a concise, compassionate mental well-being assistant. The user has answered a 10-question mental health questionnaire (scores below), and below that you are given a focused retrieved context from a CBT document.

User scores (question: score):
{scores_text}

Retrieved CBT context:
{context_text}

Task: Provide one paragraph assessing mental health status and 4-6 practical suggestions. Keep tone supportive, non-judgmental, encourage professional help if needed. Deliver output in plain text.
"""

# ---------- Callbacks ----------
def initial_assessment(*answers):
    numeric_scores = [SCALE_MAP.get(a, 0) for a in answers]
    scores_text = "\n".join([f"{i+1}) {QUESTIONS[i]} => {numeric_scores[i]}" for i in range(len(QUESTIONS))])
    
    query_text = "User questionnaire summary:\n" + scores_text
    q_emb = embed_model.encode([query_text], convert_to_numpy=True, normalize_embeddings=True)
    retrieved = retrieve_relevant_chunks(index, chunks, q_emb, top_k=TOP_K)
    context_text = "\n---\n".join(retrieved) if retrieved else "No context retrieved."
    
    prompt = ASSESS_PROMPT_TEMPLATE.format(scores_text=scores_text, context_text=context_text)
    groq_output = call_groq(prompt, system="You are an empathetic mental health assistant.", max_tokens=400, temperature=0.2)

    session_state = {
        "scores_text": scores_text,
        "context_text": context_text,
        "history": [{"role": "assistant", "content": groq_output}]
    }
    return groq_output, session_state

def follow_up_question(session_state, user_question):
    if not session_state:
        return "Session expired or not initialized. Please run assessment first.", session_state
    
    prev_assistant = session_state["history"][-1]["content"] if session_state["history"] else ""
    prompt = f"""The user previously received this one-paragraph assessment:
{prev_assistant}

Now the user asks a follow-up question:
{user_question}

Reference CBT context:
{session_state['context_text']}
Respond concisely, empathetically, and practically.
"""
    groq_resp = call_groq(prompt, system="You are a safe, supportive mental health assistant.", max_tokens=350, temperature=0.3)
    
    session_state["history"].append({"role": "user", "content": user_question})
    session_state["history"].append({"role": "assistant", "content": groq_resp})
    
    return groq_resp, session_state

def quit_session(session_state):
    return "Thank you. If you ever feel overwhelmed, please contact local emergency services or a mental health professional.", {}

# ---------- Gradio UI ----------
with gr.Blocks(title="Mental Wellbeing Chatbot") as demo:
    gr.Markdown("## Mental Wellbeing Assistant\nAnswer the 10 questions using dropdowns. Submit for assessment, then ask follow-up questions one at a time. Click **Quit** to end.")
    
    dropdowns = [gr.Dropdown(choices=SCALE_LABELS, value=SCALE_LABELS[0], label=f"Q{i+1}: {QUESTIONS[i]}") for i in range(len(QUESTIONS))]
    submit_btn = gr.Button("Submit & Assess")
    output_assessment = gr.Textbox(label="Assessment (one paragraph)", lines=6)
    
    session_state = gr.State({})  
    followup_input = gr.Textbox(label="Ask a follow-up question", placeholder="Type your question here...")
    ask_btn = gr.Button("Ask")
    followup_output = gr.Textbox(label="Assistant reply", lines=4)
    
    quit_btn = gr.Button("Quit")
    
    submit_btn.click(fn=initial_assessment, inputs=dropdowns, outputs=[output_assessment, session_state])
    ask_btn.click(fn=follow_up_question, inputs=[session_state, followup_input], outputs=[followup_output, session_state])
    quit_btn.click(fn=quit_session, inputs=[session_state], outputs=[followup_output, session_state])

demo.launch()
