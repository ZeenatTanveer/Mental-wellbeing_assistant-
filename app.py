import os, json, math, textwrap, requests
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from PyPDF2 import PdfReader
from tqdm.auto import tqdm
import gradio as gr
import os

# -----------------------------
# CONFIG
# -----------------------------
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
API_KEY_ENV = os.environ.get("mind_API_key")   # read from Hugging Face Secrets
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # local embedding (sentence-transformers)
EMBED_DIM = 384  # embedding dim for all-MiniLM-L6-v2
FAISS_INDEX_FILE = "cbt_faiss.index"  # optional save path
MAX_CHUNK = 800  # approx characters per chunk
TOP_K = 5  # retrieval top-k

# ---------- Utility functions ----------
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n".join(pages)

def chunk_text(text: str, max_chars=MAX_CHUNK) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = (current + " " + para).strip()
        else:
            if current:
                chunks.append(current)
            # if single paragraph too big, break it further:
            if len(para) <= max_chars:
                current = para
            else:
                # hard split
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i+max_chars])
                current = ""
    if current:
        chunks.append(current)
    return chunks

# Build or load FAISS index from cbt.pdf
def build_faiss_from_pdf(pdf_path: str, embed_model: SentenceTransformer) -> Tuple[faiss.IndexFlatIP, List[str]]:
    print("Loading PDF and building FAISS index from:", pdf_path)
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text, max_chars=MAX_CHUNK)
    print(f"Extracted {len(chunks)} chunks from PDF.")
    # embed
    embeddings = embed_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine with normalized vectors
    index.add(embeddings)
    return index, chunks

def retrieve_relevant_chunks(index: faiss.IndexFlatIP, chunks: List[str], query_embedding, top_k=TOP_K):
    # query_embedding must be normalized numpy array shape (1, dim)
    D, I = index.search(query_embedding, top_k)
    results = []
    for idx in I[0]:
        if idx < len(chunks):
            results.append(chunks[idx])
    return results

# Groq LLM call wrapper (simple)
def call_groq(prompt: str, system: str = None, max_tokens: int = 512, temperature: float = 0.2) -> str:
    api_key = API_KEY_ENV
    if not api_key:
        return "ERROR: Groq API key not found. Set the environment variable 'mind_API_key'."
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # Generic payload - you may need to adjust the JSON keys/shape to your Groq account's required API shape.
    payload = {
        "model": "llama-3.3-70b-versatile",   # you may replace with any Groq model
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
        # show debug info
        return f"Groq API error: HTTP {resp.status_code}\nResponse: {resp.text}"
    try:
        data = resp.json()
        # Attempt to extract text from common shapes
        if "choices" in data and len(data["choices"])>0:
            # possible shape: {choices: [{message: {content: "..."}}]}
            choice = data["choices"][0]
            if isinstance(choice, dict):
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"].strip()
                if "text" in choice:
                    return choice["text"].strip()
            # fallback: entire json
        # fallback if different shape:
        return json.dumps(data, indent=2)[:4000]
    except Exception as e:
        return f"ERROR parsing Groq response: {e}\nRaw: {resp.text}"

# ---------- Prepare embedding model and FAISS ----------
print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

pdf_path = "cbt.pdf"
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"cbt.pdf not found in the current directory. Please upload cbt.pdf to Colab.")

index, chunks = build_faiss_from_pdf(pdf_path, embed_model)
print("FAISS index built. Ready.")

# ---------- Question definitions & UI scale ----------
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
SCALE_MAP = {
    "None of the time\t1": 1,
    "A little of the time\t2": 2,
    "Some of the time\t3": 3,
    "Most of the time\t4": 4,
    "All of the time\t5": 5
}

# ---------- Prompt assembly ----------
ASSESS_PROMPT_TEMPLATE = """
You are a concise, compassionate mental well-being assistant. The user has answered a 10-question mental health questionnaire (scores below), and below that you are given a focused retrieved context from a Cognitive Behavioral Therapy (CBT) document.

Task:
1) Provide a single paragraph summary (about 4-6 sentences) assessing the user's current mental health status based on the scores.
2) Then (in the same paragraph) provide 4-6 practical, evidence-informed ways the user can improve their mental health (short suggestions, actionable).
3) Keep tone supportive, non-judgmental, and encourage seeking professional help if symptoms are severe or worsening.

User scores (question: score):
{scores_text}

Retrieved CBT context (only the most relevant excerpts):
{context_text}

Use the context above to inform your suggestions. If the context conflicts or is insufficient, rely on best clinical-practice phrasing (be cautious and suggest seeking professional care when necessary). Deliver output in plain text (no JSON, no markdown). Keep it to one paragraph.
"""

# ---------- Gradio UI callbacks ----------
def initial_assessment(*answers):
    # answers is a tuple of the 10 selected labels
    # Map to numeric
    numeric_scores = [SCALE_MAP.get(a, 0) for a in answers]
    scores_text = "\n".join([f"{i+1}) {QUESTIONS[i]} => {numeric_scores[i]}" for i in range(len(QUESTIONS))])
    # Build a retrieval query: combine high-scoring questions emphasised
    high_idxs = [i for i,s in enumerate(numeric_scores) if s >= 4]
    # If none high, use the full score text as query
    query_text = "User questionnaire summary:\n" + scores_text
    # Get embedding for query
    import numpy as np
    q_emb = embed_model.encode([query_text], convert_to_numpy=True, normalize_embeddings=True)
    retrieved = retrieve_relevant_chunks(index, chunks, q_emb, top_k=TOP_K)
    context_text = "\n---\n".join(retrieved) if retrieved else "No context retrieved."
    prompt = ASSESS_PROMPT_TEMPLATE.format(scores_text=scores_text, context_text=context_text)
    system_msg = "You are an empathetic mental health assistant. Keep responses concise and safe."
    groq_output = call_groq(prompt, system=system_msg, max_tokens=400, temperature=0.2)
    # Prepare conversation memory for follow-ups (we'll return details to UI)
    session_state = {
        "scores_text": scores_text,
        "context_text": context_text,
        "history": [
            {"role": "assistant", "content": groq_output}
        ]
    }
    # return assessment + session_state (as json string)
    return groq_output, json.dumps(session_state)

def follow_up_question(session_state_json: str, user_question: str):
    # session_state_json: json string saved earlier
    if not session_state_json:
        return "Session expired or not initialized. Please run assessment first.", session_state_json
    state = json.loads(session_state_json)
    # Build prompt: include original context + previous assistant message + user question
    prev_assistant = state["history"][-1]["content"] if state["history"] else ""
    prompt = f"""The user previously received this one-paragraph assessment and suggestions:
{prev_assistant}

Now the user asks a follow-up question:
{user_question}

Provided reference CBT context:
{state['context_text']}

Respond concisely, empathetically, and with specific, practical steps or clarifications. If the user's question indicates serious risk (self-harm/harm to others), include a direct suggestion to seek emergency help and resources.
"""
    groq_resp = call_groq(prompt, system="You are a safe, supportive mental health assistant.", max_tokens=350, temperature=0.3)
    # append to history
    state["history"].append({"role": "user", "content": user_question})
    state["history"].append({"role": "assistant", "content": groq_resp})
    return groq_resp, json.dumps(state)

def quit_session(session_state_json: str):
    return "Thank you. If you ever feel overwhelmed, please contact local emergency services or a mental health professional.", "{}"

# ---------- Gradio interface ----------
with gr.Blocks(title="Mental Wellbeing Chatbot") as demo:
    gr.Markdown("## Mental Wellbeing Assistant\nAnswer the 10 questions below using the dropdowns. After submitting, you'll receive a one-paragraph assessment and suggestions. Then you can ask follow-up questions one-by-one. Click **Quit** to end the session.")
    # Create dropdowns
    dropdowns = [gr.Dropdown(choices=SCALE_LABELS, value=SCALE_LABELS[0], label=f"Q{i+1}") for i in range(len(QUESTIONS))]
    for i, dd in enumerate(dropdowns):
        dd.label = f"Q{i+1}: {QUESTIONS[i]}"
    submit_btn = gr.Button("Submit & Assess")
    output_assessment = gr.Textbox(label="Assessment (one paragraph)", lines=6)
    # Hidden state to store session JSON
    session_state = gr.Textbox(value="", visible=False)
    # Follow-up UI
    followup_input = gr.Textbox(label="Ask a follow-up question (one at a time)", placeholder="Type your question here...")
    ask_btn = gr.Button("Ask")
    followup_output = gr.Textbox(label="Assistant reply", lines=4)
    quit_btn = gr.Button("Quit")
    # Bind submit
    submit_btn.click(
        fn=initial_assessment,
        inputs=dropdowns,
        outputs=[output_assessment, session_state]
    )
    ask_btn.click(
        fn=follow_up_question,
        inputs=[session_state, followup_input],
        outputs=[followup_output, session_state]
    )
    quit_btn.click(
        fn=quit_session,
        inputs=[session_state],
        outputs=[followup_output, session_state]
    )

# Launch the Gradio app (in Colab use share=True if you want a public link)
demo.launch(share=False)