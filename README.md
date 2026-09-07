# Interactive Resume Agent

An AI assistant that chats **on your behalf** with potential employers, clients, or anyone visiting your site — using a resume (CV) as its only knowledge base. Built on function calling, so it does more than answer: it captures leads and logs the questions it could not answer.

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Space-yellow)](https://huggingface.co/spaces/EmirhanH/interactive-resume-agent)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5.49-F97316)](https://gradio.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**▶️ Try it live:** https://huggingface.co/spaces/EmirhanH/interactive-resume-agent — upload any resume PDF and talk to it.


![Interactive Resume Agent Demo](https://github.com/user-attachments/assets/4caba9c8-6141-4657-bde7-8fd92b607cf5)

## 🚀 Key Features

* **AI Persona:** The assistant embodies your professional persona and answers strictly from the CV it was given. Anything outside the document is not invented — it is refused and recorded.
* **Smart Tool Usage (Function Calling):**
  * **Contact Information Capture:** Collects the email address, name and conversation notes of visitors who want to get in touch (`record_user_details`).
  * **Unknown Question Logging:** Logs every question it could not answer (`record_unknown_question`) — a direct signal of what visitors actually ask and what the CV fails to cover.
* **Bring Your Own CV:** Visitors can upload their own PDF right in the UI. Resume state is isolated per session, so concurrent users never see each other's data.
* **Structured Logging:** Leads and unknown questions are written to stdout and to a `leads.jsonl` file, ready to be shipped to a real store.
* **Web Interface:** A clean chat UI powered by **Gradio**, deployed on Hugging Face Spaces free tier.

## ⚙️ How It Works

1. **Data Loading:** A resume PDF — uploaded by the visitor, or shipped as `me/cv.pdf` — is parsed to text with `pypdf`.
2. **System Prompt Engineering:** That text is embedded into a system prompt that defines the persona, forbids invention, and instructs the model to record what it cannot answer.
3. **User Interaction:** The visitor sends a message through the Gradio interface.
4. **AI Response & Tool Decision:** The model either answers from the CV or returns `finish_reason: tool_calls`, asking for one of the two tools.
5. **Tool Execution:** The corresponding Python function runs, the result is appended to the conversation, and the model is called again — capped at 6 rounds so a misbehaving model cannot loop forever.
6. **Final Response:** The model produces a context-aware answer (e.g. *"Thank you, I've recorded your details!"*).

```mermaid
flowchart TD
    A[Resume PDF] -->|pypdf| B[Session profile state]
    B --> C[System prompt: persona + grounding rules]
    D[User message] --> E[Agent loop]
    C --> E
    E -->|chat.completions with tools| F[Gemini 3.6 Flash<br/>OpenAI-compatible endpoint]
    F -->|finish_reason = tool_calls| G[Tool dispatcher]
    G --> H[record_user_details]
    G --> I[record_unknown_question]
    H --> J[(leads.jsonl + stdout)]
    I --> J
    G -->|tool results appended| E
    F -->|plain message| K[Answer to visitor]
```

## 🧠 Engineering Notes

The parts that were not obvious, written down because they cost real debugging time.

**Gemini 3.x requires thought signatures to be echoed back.**
Rebuilding the assistant message by hand (`id`, `name`, `arguments`) is the pattern most tutorials use, and it silently breaks tool calling on Gemini 3.x — the API returns `400: Function call is missing a thought_signature in functionCall parts`. The fix is to append the raw message instead of reconstructing it:

```python
messages.append(choice.message.model_dump(exclude_none=True))
```

`model_dump()` preserves provider-specific fields that a hand-rolled dict drops. Plain chat kept working throughout, so the failure only surfaces once a tool is actually invoked — worth testing explicitly rather than assuming a working chat means a working agent.

**Provider portability via the OpenAI-compatible endpoint.**
Gemini is called through `https://generativelanguage.googleapis.com/v1beta/openai/` with the `openai` SDK, so the same code runs against OpenAI, Groq or any OpenAI-compatible gateway by changing two environment variables. No provider SDK is hardcoded into the agent loop.

**ZeroGPU needs a GPU-decorated function even for a CPU-only app.**
On the Hugging Face free tier the app lands on ZeroGPU hardware, which refuses to start with `No @spaces.GPU function detected during startup`. A no-op decorated function satisfies the check without pretending the app needs a GPU. The import is guarded so local runs do not require the `spaces` package.

**Failure modes are handled, not crashed on.**
A missing API key, an unreadable or image-only PDF, and a failed model call each return a readable message instead of a stack trace in the chat window. CV text is truncated to 30k characters to keep the context bounded.

## 🛠️ Tech Stack

| Layer | Choice |
|---|---|
| **Language Model (LLM)** | Google Gemini 3.6 Flash via the OpenAI-compatible endpoint |
| **Agent loop** | Hand-rolled tool-calling loop (`openai` SDK), no framework |
| **Web UI** | Gradio 5 — `Blocks` + `ChatInterface`, per-session `gr.State` |
| **PDF Parsing** | `pypdf` |
| **Hosting** | Hugging Face Spaces (free tier) |

No agent framework, on purpose: the loop is about 30 lines and being able to see exactly what is sent to the model is the point of the project.

## 🚀 Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/EmirhanHasirci11/Interactive-Resume-AI-Agent.git
cd Interactive-Resume-AI-Agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root, or export the variables directly:

```env
GOOGLE_API_KEY="..."           # free key: https://aistudio.google.com/apikey
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | ✅ | — | Google AI Studio API key |
| `MODEL_NAME` | — | `gemini-3.6-flash` | Any model available on the configured endpoint |
| `PROFILE_NAME` | — | `Emirhan Hasirci` | Name used for the default profile |
| `LOG_PATH` | — | `leads.jsonl` | Where leads and unknown questions are written |

### 5. Run it

```bash
python app.py                  # http://127.0.0.1:7860
```

### 6. Personalize (optional)

The app works with no CV committed — visitors upload their own. To ship your resume as the built-in default, add it as `me/cv.pdf` and set `PROFILE_NAME` to your name.

### Deploy your own

Duplicate the [Space](https://huggingface.co/spaces/EmirhanH/interactive-resume-agent), then add `GOOGLE_API_KEY` under **Settings → Variables and secrets**. Nothing else is required.

## 📁 Project Structure

```
├── app.py                              # agent loop, tools, Gradio UI — the deployed app
├── requirements.txt
├── notebooks/
│   └── interactive_resume_agent.ipynb  # original prototype, worked out cell by cell
├── docs/demo.png
└── me/cv.pdf                           # optional: default resume
```

The notebook is kept on purpose: it is where the agent loop was figured out before being hardened into `app.py` and deployed. It uses the earlier setup (OpenAI + Pushover notifications); the deployed version moved to Gemini and structured logging. Read the notebook for the reasoning, read `app.py` for what actually runs.

## ⚠️ Limitations

* Logs are written to the container filesystem, which is ephemeral on Hugging Face Spaces — captured leads are lost on restart. Persisting them to a Hugging Face Dataset or an external store is the natural next step.
* The whole CV goes into the system prompt. That is the right call at resume scale; longer documents would need retrieval.
* Scanned, image-only PDFs are rejected rather than OCR'd.

## 📄 License

This project is licensed under the MIT License.

---

**Emirhan Hasirci** · [GitHub](https://github.com/EmirhanHasirci11) · [LinkedIn](https://www.linkedin.com/in/emirhan-hasirci)
