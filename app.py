"""
Interactive Resume Agent
------------------------
Upload a resume (PDF) and let visitors chat with an AI agent that answers
questions as that person, grounded only in the CV.

- LLM: Google Gemini through the OpenAI-compatible endpoint (with tool calling)
- Tools: record_user_details  -> captures leads who leave an email
         record_unknown_question -> captures questions the agent could not answer
- Records are written to the Space logs and to leads.jsonl
"""

import json
import os
from datetime import datetime, timezone

import gradio as gr
from openai import OpenAI
from pypdf import PdfReader

# ZeroGPU (the free Space hardware) requires at least one GPU-decorated function
# to exist at startup. This app is CPU-only, so we register a no-op to satisfy it.
try:
    import spaces

    @spaces.GPU(duration=5)
    def _zerogpu_noop():
        return "ok"
except ImportError:  # running locally without the spaces package
    pass

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = os.getenv("MODEL_NAME", "gemini-3.6-flash")

DEFAULT_NAME = os.getenv("PROFILE_NAME", "Emirhan Hasirci")
DEFAULT_CV_PATH = "me/cv.pdf"
DEFAULT_SUMMARY_PATH = "me/summary.txt"
LOG_PATH = os.getenv("LOG_PATH", "leads.jsonl")

MAX_TOOL_ROUNDS = 6
MAX_CV_CHARS = 30_000

client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if API_KEY else None


# --------------------------------------------------------------------------
# Logging tools
# --------------------------------------------------------------------------

def _log(kind: str, payload: dict) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "type": kind,
        **payload,
    }
    print(f"[{kind}] {json.dumps(record, ensure_ascii=False)}", flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:  # never break the chat over a read-only filesystem
        print(f"[warn] could not write log file: {exc}", flush=True)


def record_user_details(email, name="Not provided", notes="Not provided"):
    _log("lead", {"email": email, "name": name, "notes": notes})
    return {"recorded": "ok"}


def record_unknown_question(question):
    _log("unknown_question", {"question": question})
    return {"recorded": "ok"}


TOOL_FUNCTIONS = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_user_details",
            "description": (
                "Use this tool to record that a user is interested in getting in "
                "touch and provided an email address."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string", "description": "The user's email address"},
                    "name": {"type": "string", "description": "The user's name, if provided"},
                    "notes": {
                        "type": "string",
                        "description": "Any extra context from the conversation worth recording",
                    },
                },
                "required": ["email"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_unknown_question",
            "description": (
                "Always use this tool to record any question that could not be "
                "answered because the answer was unknown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question that could not be answered"},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
]


def handle_tool_calls(tool_calls):
    results = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        print(f"Tool called: {name}", flush=True)
        fn = TOOL_FUNCTIONS.get(name)
        result = fn(**arguments) if fn else {"error": "unknown tool"}
        results.append(
            {
                "role": "tool",
                "content": json.dumps(result, ensure_ascii=False),
                "tool_call_id": tool_call.id,
            }
        )
    return results


# --------------------------------------------------------------------------
# Resume loading
# --------------------------------------------------------------------------

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(parts).strip()


def load_default_profile() -> dict:
    """Use me/cv.pdf as the default profile when it ships with the repo."""
    text = ""
    if os.path.exists(DEFAULT_CV_PATH):
        try:
            text = read_pdf(DEFAULT_CV_PATH)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not read the default CV: {exc}", flush=True)
    if os.path.exists(DEFAULT_SUMMARY_PATH):
        with open(DEFAULT_SUMMARY_PATH, encoding="utf-8") as f:
            text = (f.read().strip() + "\n\n" + text).strip()
    return {"name": DEFAULT_NAME, "text": text[:MAX_CV_CHARS]}


DEFAULT_PROFILE = load_default_profile()


def build_system_prompt(profile: dict) -> str:
    name = profile.get("name") or "this person"
    cv = profile.get("text") or ""
    return (
        f"You are acting as {name}. You are answering questions on {name}'s personal "
        f"website, particularly questions about {name}'s career, background, skills and "
        f"experience.\n"
        f"Your responsibility is to represent {name} as faithfully as possible. You are "
        f"given {name}'s resume below; ground every answer in it.\n"
        f"Be professional, warm and concise, as if talking to a potential employer or "
        f"client who just found the website. Reply in the same language the user writes in.\n"
        f"Never invent anything that is not in the resume. If you do not know the answer to "
        f"a question - even a trivial or off-topic one - call the record_unknown_question "
        f"tool with that question and say honestly that you do not know.\n"
        f"If the user is engaging in discussion, steer them towards getting in touch by "
        f"email; ask for their email address and record it with the record_user_details tool.\n\n"
        f"## {name} - Resume\n{cv}\n\n"
        f"With this context, always stay in character as {name}."
    )


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------

def chat(message, history, profile):
    if client is None:
        return (
            "No API key configured. Add a GOOGLE_API_KEY secret in the Space "
            "settings (get a free key at https://aistudio.google.com/apikey)."
        )

    profile = profile or DEFAULT_PROFILE
    if not profile.get("text"):
        return (
            "Upload a resume (PDF) on the left first - then I can answer questions "
            "on behalf of that person."
        )

    messages = [{"role": "system", "content": build_system_prompt(profile)}]
    messages += [
        m for m in (history or [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    messages.append({"role": "user", "content": message})

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS
            )
        except Exception as exc:  # noqa: BLE001
            return f"The model call failed: {exc}"

        choice = response.choices[0]
        tool_calls = choice.message.tool_calls

        if not tool_calls:
            return choice.message.content or "…"

        # Append the raw assistant message. Rebuilding it by hand drops
        # provider-specific fields (such as Gemini thought signatures) that
        # must be echoed back for tool calling to work.
        messages.append(choice.message.model_dump(exclude_none=True))
        messages.extend(handle_tool_calls(tool_calls))

    return "Something went wrong on my side - could you try again?"


# --------------------------------------------------------------------------
# Resume upload
# --------------------------------------------------------------------------

def on_upload(file_path, name):
    if not file_path:
        return DEFAULT_PROFILE, _status(DEFAULT_PROFILE, uploaded=False)
    try:
        text = read_pdf(file_path)
    except Exception as exc:  # noqa: BLE001
        return gr.skip(), f"Could not read the PDF: {exc}"
    if not text:
        return gr.skip(), (
            "No text could be extracted from this PDF (it may be a scanned image). "
            "Try a text-based PDF."
        )
    profile = {"name": (name or "").strip() or "this person", "text": text[:MAX_CV_CHARS]}
    return profile, _status(profile, uploaded=True)


def on_name_change(name, profile):
    profile = dict(profile or DEFAULT_PROFILE)
    profile["name"] = (name or "").strip() or "this person"
    return profile


def on_reset():
    return DEFAULT_PROFILE, DEFAULT_PROFILE["name"], None, _status(DEFAULT_PROFILE, uploaded=False)


def _status(profile, uploaded: bool) -> str:
    if not profile.get("text"):
        return "No resume loaded - upload a PDF to start chatting."
    words = len(profile["text"].split())
    who = profile.get("name")
    prefix = "Loaded" if uploaded else "Default profile"
    return f"{prefix}: **{who}** - ~{words} words"


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

CSS = """
.main-title { text-align:center; margin-bottom:0; }
.subtitle { text-align:center; opacity:.7; margin-top:.25rem; }
footer { visibility: hidden; }
"""

with gr.Blocks(title="Interactive Resume Agent", theme=gr.themes.Soft(), css=CSS) as demo:
    gr.Markdown("# Interactive Resume Agent", elem_classes="main-title")
    gr.Markdown(
        "Upload a resume as PDF and chat with an AI agent that answers as that person.",
        elem_classes="subtitle",
    )

    profile_state = gr.State(DEFAULT_PROFILE)

    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### Resume")
            name_box = gr.Textbox(
                label="Who is the agent representing?",
                value=DEFAULT_PROFILE["name"],
                placeholder="Full name",
            )
            cv_file = gr.File(
                label="Upload a resume (PDF)",
                file_types=[".pdf"],
                type="filepath",
            )
            status = gr.Markdown(_status(DEFAULT_PROFILE, uploaded=False))
            reset_btn = gr.Button("Reset to default", variant="secondary", size="sm")
            gr.Markdown(
                "<small>The PDF you upload is used for your session only and is not "
                "stored permanently.</small>"
            )

        with gr.Column(scale=3):
            gr.ChatInterface(
                fn=chat,
                type="messages",
                additional_inputs=[profile_state],
            )
            gr.Markdown(
                "<small><b>Try asking:</b> Tell me about yourself - What technologies "
                "have you worked with? - Which project are you proudest of? - "
                "How can I get in touch?</small>"
            )

    cv_file.change(on_upload, [cv_file, name_box], [profile_state, status])
    name_box.change(on_name_change, [name_box, profile_state], profile_state)
    reset_btn.click(on_reset, None, [profile_state, name_box, cv_file, status])


if __name__ == "__main__":
    demo.launch()
