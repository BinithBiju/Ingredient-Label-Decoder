"""
Ingredient Label Decoder (phone version)
Take a photo of a food label and get a simple, colour-coded report.

Install:  pip install streamlit google-genai pillow
Run:      streamlit run app.py
Then open the "Network URL" on a phone connected to the same Wi-Fi.
"""
import base64
import hashlib
import html
import io
import os
import queue
import re
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageEnhance, ImageOps

# ──────────────────────────────────────────────────────────
# SETTINGS
# ──────────────────────────────────────────────────────────
# Paste your Gemini key between the quotes to run this on your own laptop.
# If you put the app online, leave this as it is and add GEMINI_API_KEY in
# Streamlit's "Secrets" box instead.
API_KEY = "PASTE-YOUR-KEY-HERE"

# (model, thinking level), tried in order. If one is slow, busy or has reached
# its limit, the app moves to the next one.
FAST_MODELS = [("gemini-3.5-flash-lite", "minimal"),
               ("gemini-3.6-flash", "minimal"),
               ("gemini-3.8-flash", "low")]
CAREFUL_MODELS = [("gemini-3.8-flash", "medium"),
                  ("gemini-3.6-flash", "low"),
                  ("gemini-3.5-flash-lite", "low")]

# Seconds to wait for the first words before trying the next model.
FAST_WAIT = 10
CAREFUL_WAIT = 30

# Optional: your free requests per day (RPD) from Google AI Studio, for example
# {"gemini-3.5-flash-lite": 100}. The app then shows how many are left.
DAILY_LIMITS = {}
USAGE_PAGE = "https://aistudio.google.com/rate-limit"

MAX_IMAGE_SIZE = 1600   # size sent to the AI
MAX_WORKING_SIZE = 4000  # size kept for cropping, so cropped text stays sharp
MAX_HISTORY = 10

ALLERGENS = ["Milk", "Gluten / wheat", "Peanuts", "Tree nuts", "Soy", "Egg",
             "Fish", "Shellfish", "Sesame", "Mustard"]

DISCLAIMER = (
    "This report is AI-generated and may contain mistakes. Always check the "
    "actual label, especially for allergies or medical conditions."
)

PROMPT = """
You are explaining a food label to an ordinary shopper. Use ONLY what is
visible in the photo.

Accuracy rules:
- If any text is blurry, cut off or unreadable, say so. Do not guess.
- If no ingredient list is visible, say that and stop.
- Clearly mention any allergens printed on the label.

Write plain text with no Markdown symbols (no ** or #). Put each of these
headings on its own line, with its content on the lines below:
PRODUCT NAME
TRAFFIC LIGHT SUMMARY (for example: 🟢 Safe: 5 | 🟡 Caution: 2 | 🔴 Avoid: 1)
INGREDIENT LIST (one per line, starting with ✅, ⚠️ or ❌, with a
reason of 8 words or fewer)
HEALTH VERDICT (2 short sentences)
SMART SWAPS (2 better alternatives, one short line each)
"""

ALLERGY_PROMPT = """
Also add the heading ALLERGY CHECK directly after PRODUCT NAME. Check the label
for: {allergens}. Write one line for each:
- ❌ if it is listed, or the label says it may be present
- ⚠️ if you did not see it, or the text is not fully readable
Never write that the product is safe for someone with an allergy.
"""

QUESTION_PROMPT = """
Answer this question about the food label in the photo in 2-4 simple sentences:
{question}

Use the photo and the report below. If the label does not show the answer, say
so. Do not guess, and do not give personal medical advice.

Report:
{report}
"""

HEADING = re.compile(
    r"^\W*(?:\d+\W+)?(PRODUCT NAME|TRAFFIC LIGHT SUMMARY|INGREDIENT LIST|ALLERGY CHECK|"
    r"(?:THE )?HEALTH VERDICT|SMART SWAPS)\b[\s:.\-]*(.*)$"
)

STYLE = """
<style>
.card {padding: 10px 14px; margin: 6px 0; border-radius: 10px;
       border-left: 6px solid; line-height: 1.45; overflow-wrap: anywhere;}
.safe   {border-color: #10b981; background: rgba(16, 185, 129, 0.15);}
.warn   {border-color: #f59e0b; background: rgba(245, 158, 11, 0.15);}
.danger {border-color: #ef4444; background: rgba(239, 68, 68, 0.15);}
.head   {color: #0ea5e9; font-size: 1.15rem; font-weight: 700; margin: 22px 0 6px;}
.plain  {margin: 6px 0; line-height: 1.5; overflow-wrap: anywhere;}
</style>
"""


# ──────────────────────────────────────────────────────────
# DRAG-TO-CROP BOX (a small web page shown inside the app)
# ──────────────────────────────────────────────────────────
CROPPER_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {margin: 0; padding-bottom: 6px; display: flow-root; font: 15px sans-serif; -webkit-user-select: none; user-select: none;}
  #area {position: relative; margin: 14px auto; touch-action: none; cursor: crosshair;}
  #photo {display: block; width: 100%; height: 100%; pointer-events: none;}
  #clip {position: absolute; inset: 0; overflow: hidden; pointer-events: none;}
  #box {position: absolute; box-sizing: border-box; border: 2px solid #0ea5e9;
        box-shadow: 0 0 0 4000px rgba(0, 0, 0, 0.6);}
  .dot {position: absolute; width: 22px; height: 22px; margin: -11px 0 0 -11px;
        border-radius: 50%; background: #0ea5e9; border: 3px solid white;
        box-sizing: border-box; pointer-events: none;}
  #bar {display: flex; justify-content: space-between; align-items: center; gap: 10px;}
  button {font: inherit; padding: 9px 14px; border-radius: 8px; color: inherit;
          border: 1px solid #0ea5e9; background: transparent; white-space: nowrap;}
</style></head><body>
<div id="area"><img id="photo" alt="Your photo"><div id="clip"><div id="box"></div></div>
  <div class="dot"></div><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
<div id="bar"><span id="tip"></span><button id="full">Use full photo</button></div>
<script>
const $ = id => document.getElementById(id), dots = document.querySelectorAll(".dot");
const MIN = 0.04, FULL = {l: 0, t: 0, r: 1, b: 1}, MAX_HEIGHT = 520;
let box = {...FULL}, drag = null, current = null;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const isFull = () => box.l <= 0 && box.t <= 0 && box.r >= 1 && box.b >= 1;
const send = (type, data) => parent.postMessage({isStreamlitMessage: true, type, ...data}, "*");
const save = () => send("streamlit:setComponentValue", {value: {...box}, dataType: "json"});

function draw() {
  const s = $("box").style;
  s.left = box.l * 100 + "%"; s.top = box.t * 100 + "%";
  s.width = (box.r - box.l) * 100 + "%"; s.height = (box.b - box.t) * 100 + "%";
  [[box.l, box.t], [box.r, box.t], [box.l, box.b], [box.r, box.b]].forEach(([x, y], i) => {
    dots[i].style.left = x * 100 + "%"; dots[i].style.top = y * 100 + "%";
  });
  $("tip").textContent = isFull() ? "Drag across the ingredient list" : "Drag corners to adjust, or the box to move it";
}
function layout() {
  const img = $("photo");
  if (!img.naturalWidth) return;
  const ratio = img.naturalWidth / img.naturalHeight;
  const width = Math.min(document.body.clientWidth - 28, MAX_HEIGHT * ratio);
  $("area").style.width = width + "px"; $("area").style.height = width / ratio + "px";
  draw();
  send("streamlit:setFrameHeight", {height: document.body.scrollHeight + 6});
}
function point(e) {
  const a = $("area").getBoundingClientRect();
  return {x: clamp((e.clientX - a.left) / a.width, 0, 1), y: clamp((e.clientY - a.top) / a.height, 0, 1), w: a.width, h: a.height};
}
$("area").onpointerdown = e => {
  if (drag) return;                       // ignore a second finger
  e.preventDefault();
  const p = point(e), near = 26;          // finger-sized grab area, in pixels
  const hit = (v, edge, size) => Math.abs(v - edge) * size < near;
  const inX = p.x > box.l - near / p.w && p.x < box.r + near / p.w;
  const inY = p.y > box.t - near / p.h && p.y < box.b + near / p.h;
  let L = hit(p.x, box.l, p.w) && inY, R = hit(p.x, box.r, p.w) && inY;
  let T = hit(p.y, box.t, p.h) && inX, B = hit(p.y, box.b, p.h) && inX;
  if (L && R) { L = p.x < (box.l + box.r) / 2; R = !L; }
  if (T && B) { T = p.y < (box.t + box.b) / 2; B = !T; }
  let mode = "new";
  if (isFull()) { if ((L || R) && (T || B)) mode = "size"; }  // corners only
  else if (L || R || T || B) mode = "size";
  else if (p.x > box.l && p.x < box.r && p.y > box.t && p.y < box.b) mode = "move";
  drag = {id: e.pointerId, mode, L, R, T, B, p, old: {...box}};
  $("area").setPointerCapture(e.pointerId);
};
$("area").onpointermove = e => {
  if (!drag || e.pointerId !== drag.id) return;
  const p = point(e), o = drag.old, dx = p.x - drag.p.x, dy = p.y - drag.p.y;
  if (drag.mode === "new") {
    if (Math.abs(dx) * p.w < 8 && Math.abs(dy) * p.h < 8) return;  // just a tap
    box = {l: Math.min(p.x, drag.p.x), r: Math.max(p.x, drag.p.x), t: Math.min(p.y, drag.p.y), b: Math.max(p.y, drag.p.y)};
  } else if (drag.mode === "move") {
    const mx = clamp(dx, -o.l, 1 - o.r), my = clamp(dy, -o.t, 1 - o.b);
    box = {l: o.l + mx, r: o.r + mx, t: o.t + my, b: o.b + my};
  } else {
    if (drag.L) box.l = clamp(o.l + dx, 0, o.r - MIN);
    if (drag.R) box.r = clamp(o.r + dx, o.l + MIN, 1);
    if (drag.T) box.t = clamp(o.t + dy, 0, o.b - MIN);
    if (drag.B) box.b = clamp(o.b + dy, o.t + MIN, 1);
  }
  draw();
};
function finish(e) {
  if (!drag || e.pointerId !== drag.id) return;
  const old = drag.old;
  if (e.type === "pointercancel" || box.r - box.l < MIN || box.b - box.t < MIN) box = old;
  drag = null; draw();
  if (["l", "t", "r", "b"].some(k => box[k] !== old[k])) save();
}
$("area").onpointerup = finish; $("area").onpointercancel = finish;
$("full").onclick = () => { box = {...FULL}; draw(); save(); };
$("photo").onload = layout; window.onresize = layout;
window.addEventListener("message", e => {
  if (!e.data || e.data.type !== "streamlit:render") return;
  if (e.data.theme && e.data.theme.textColor) document.body.style.color = e.data.theme.textColor;
  const image = e.data.args.image;
  if (image !== current) { current = image; box = {...FULL}; $("photo").src = image; }
});
send("streamlit:componentReady", {apiVersion: 1});
</script></body></html>
"""


def load_cropper():
    """Streamlit needs the page as a file, so write it to a temporary folder."""
    folder = Path(tempfile.gettempdir()) / "label_cropper"
    folder.mkdir(exist_ok=True)
    page = folder / "index.html"
    if not page.exists() or page.read_text(encoding="utf-8") != CROPPER_HTML:
        page.write_text(CROPPER_HTML, encoding="utf-8")
    return components.declare_component("label_cropper", path=str(folder))


cropper = load_cropper()


# ──────────────────────────────────────────────────────────
# IMAGE + AI LOGIC
# ──────────────────────────────────────────────────────────
def get_api_key():
    """Use the key above, or an environment variable, or Streamlit Secrets."""
    if API_KEY and API_KEY != "PASTE-YOUR-KEY-HERE":
        return API_KEY.strip()
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    try:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:  # no secrets file, or no key in it
        return ""


def open_photo(data):
    """Open the photo the right way up, on a white background."""
    with Image.open(io.BytesIO(data)) as source:
        source.draft("RGB", (MAX_WORKING_SIZE, MAX_WORKING_SIZE))  # faster JPEGs
        img = ImageOps.exif_transpose(source)
        img.thumbnail((MAX_WORKING_SIZE, MAX_WORKING_SIZE), Image.LANCZOS)
        img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(background, img).convert("RGB")


def crop_photo(img, area):
    """Crop using the box from the screen (each edge is a fraction, 0 to 1)."""
    if not area:
        return img
    width, height = img.size
    left = min(int(width * area["l"]), width - 1)
    top = min(int(height * area["t"]), height - 1)
    right = min(max(round(width * area["r"]), left + 1), width)
    bottom = min(max(round(height * area["b"]), top + 1), height)
    return img.crop((left, top, right, bottom))


def screen_copy(img):
    """A small copy of the photo, as text the crop box can display."""
    small = img.copy()
    small.thumbnail((1000, 1000))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_jpeg(img, enhance=False):
    """Shrink the final photo and return JPEG bytes, ready to upload."""
    img = img.copy()
    img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.LANCZOS)
    if enhance:
        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Sharpness(img).enhance(1.8)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def clean_report(text):
    """Remove Markdown symbols the AI may add by mistake."""
    return re.sub(r"\*\*|^#+\s*", "", text, flags=re.M).strip()


class Usage:
    """Counts what this app has used today. Google's free limits reset at
    midnight Pacific time, which is about 12:30-1:30 pm in India."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.models = None, {}

    def _model(self, name):
        today = datetime.now(timezone(timedelta(hours=-8))).date()
        if today != self.day:
            self.day, self.models = today, {}
        return self.models.setdefault(
            name, {"requests": 0, "tokens": 0, "limit_reached": False})

    def add(self, name, requests=0, tokens=0, limit_reached=None):
        with self.lock:
            entry = self._model(name)
            entry["requests"] += requests
            entry["tokens"] += tokens
            if limit_reached is not None:
                entry["limit_reached"] = limit_reached

    def today(self):
        with self.lock:
            self._model(FAST_MODELS[0][0])  # starts a new day if needed
            return {name: dict(entry) for name, entry in self.models.items()}


@st.cache_resource
def get_usage():
    """One shared counter for everyone using the app."""
    return Usage()


def stream_gemini(image_bytes, prompt, api_key, model, level, usage, events, stop):
    """Runs in the background and puts the answer into `events` as it arrives."""
    tokens = 0
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
        usage.add(model, requests=1)
        for chunk in client.models.generate_content_stream(
                model=model,
                contents=[types.Part.from_bytes(data=image_bytes,
                                                mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level=level))):
            details = getattr(chunk, "usage_metadata", None)
            tokens = getattr(details, "total_token_count", None) or tokens
            if chunk.text:
                events.put(("text", chunk.text))
            if stop.is_set():  # the app has moved on to another model
                break
        usage.add(model, tokens=tokens, limit_reached=False)
        events.put(("done", None))
    except Exception as exc:
        usage.add(model, tokens=tokens,
                  limit_reached=True if getattr(exc, "code", None) == 429 else None)
        events.put(("error", exc))


def ask_gemini(image_bytes, prompt, api_key, careful, on_update):
    """Return (answer, details), calling on_update(text, seconds) while waiting."""
    models = CAREFUL_MODELS if careful else FAST_MODELS
    max_wait = CAREFUL_WAIT if careful else FAST_WAIT
    usage, started, last_error = get_usage(), time.time(), None

    for number, (model, level) in enumerate(models, start=1):
        events, stop = queue.Queue(), threading.Event()
        threading.Thread(
            target=stream_gemini, daemon=True,
            args=(image_bytes, prompt, api_key, model, level, usage, events, stop),
        ).start()
        text, first_words, model_started = "", None, time.time()
        while True:
            try:
                kind, value = events.get(timeout=0.3)
            except queue.Empty:
                kind, value = "wait", None
            now = time.time()
            if kind == "text":
                text += value
                first_words = first_words or now - started
            elif kind == "done":
                if text.strip():
                    return clean_report(text), {
                        "model": model, "first": first_words, "total": now - started}
                last_error = RuntimeError(
                    "The AI gave an empty answer. Try a clearer photo.")
                break
            elif kind == "error":
                # 404 = not available, 429 = limit reached, 5xx = Google busy
                if getattr(value, "code", None) not in (404, 429, 500, 503, 504):
                    raise value
                last_error = value
                break
            if not text and number < len(models) and now - model_started > max_wait:
                stop.set()  # too slow, so try the next model
                break
            on_update(clean_report(text), now - started)
    raise last_error


def progress_percent(text, seconds, sections):
    """Before text arrives this is an estimate; after that it counts sections."""
    if not text:
        return min(10 + int(seconds * 3), 40)
    done = sum(1 for line in text.splitlines() if HEADING.match(line.strip()))
    return min(40 + int(55 * done / sections), 95)


def explain_error(exc):
    """Turn a technical error into a simple message."""
    code = getattr(exc, "code", None)
    if isinstance(exc, ImportError):
        return "The Gemini library is missing. Run: pip install google-genai"
    if code in (401, 403) or "API key" in str(exc):
        return "Google did not accept the API key. Check that it is copied fully."
    if code == 429:
        return ("The free usage limit is reached. Wait a minute and try again. If it "
                "still fails, the daily limit is used up. Open the menu at the top "
                "left to see your usage.")
    if code in (500, 503):
        return "Google's AI is busy. Wait a minute and try again."
    return f"The scan failed: {exc}"


# ──────────────────────────────────────────────────────────
# REPORT DISPLAY
# ──────────────────────────────────────────────────────────
def line_style(line):
    """Choose the colour for one line. Lines with several colours stay plain."""
    found = [
        style
        for style, icons in (("safe", "✅🟢"), ("warn", "⚠🟡"), ("danger", "❌🔴"))
        if any(icon in line for icon in icons)
    ]
    return f"card {found[0]}" if len(found) == 1 else "plain"


def report_html(report):
    parts = []
    for line in report.splitlines():
        line = line.strip()
        if not line:
            continue
        match = HEADING.match(line)
        if match:
            parts.append(f'<div class="head">{html.escape(match.group(1))}</div>')
            line = match.group(2).strip()
            if not line:
                continue
        parts.append(f'<div class="{line_style(line)}">{html.escape(line)}</div>')
    return STYLE + "".join(parts)


# ──────────────────────────────────────────────────────────
# SCREEN
# ──────────────────────────────────────────────────────────
def reset():
    """Clear the photo and report. The history stays."""
    st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1
    for name in ("report", "photo_id", "photo", "screen_copy", "sent_image", "answer"):
        st.session_state.pop(name, None)


def set_photo(photo):
    st.session_state.photo = photo
    st.session_state.screen_copy = screen_copy(photo)
    st.session_state.turns = st.session_state.get("turns", 0) + 1


def rotate():
    set_photo(st.session_state.photo.rotate(-90, expand=True))


def edit_photo(photo_id):
    """Drag-to-crop, rotate and enhance. Returns the finished photo."""
    st.markdown("**✂️ Drag across the photo to keep only the ingredient list**")
    area = cropper(image=st.session_state.screen_copy, default=None,
                   key=f"crop_{photo_id}_{st.session_state.turns}")
    st.button("↻ Rotate photo", on_click=rotate)
    enhance = st.checkbox("Make faded text clearer", key=f"en_{photo_id}")
    return crop_photo(st.session_state.photo, area), enhance


def run_analysis(image_bytes, api_key, allergens, careful):
    """Scan the label with a progress bar, showing the report as it arrives."""
    prompt, sections = PROMPT, 5
    if allergens:
        prompt += ALLERGY_PROMPT.format(allergens=", ".join(allergens))
        sections += 1
    bar = st.progress(5, text="Sending the photo...")
    live = st.empty()

    def update(text, seconds):
        message = "Writing your report" if text else "Reading the label"
        bar.progress(progress_percent(text, seconds, sections),
                     text=f"{message}... {int(seconds)}s")
        if text:
            live.markdown(report_html(text), unsafe_allow_html=True)

    try:
        report, details = ask_gemini(image_bytes, prompt, api_key, careful, update)
    except Exception as exc:
        st.error(explain_error(exc))
        return
    finally:
        bar.empty()
        live.empty()
    st.session_state.report = report
    st.session_state.details = details
    st.session_state.sent_image = image_bytes
    history = st.session_state.setdefault("history", [])
    history.insert(0, (time.strftime("Scan %H:%M:%S"), report))
    del history[MAX_HISTORY:]


def show_report(report, api_key):
    st.markdown(report_html(report), unsafe_allow_html=True)
    st.info(DISCLAIMER)
    details = st.session_state.get("details")
    if details:
        st.caption(f"⏱️ {details['total']:.0f}s in total, first words after "
                   f"{details['first']:.0f}s ({details['model']})")
    st.download_button("💾 Save report", f"{report}\n\n{DISCLAIMER}",
                       file_name="ingredient_report.txt")

    with st.form("question_form"):
        question = st.text_input("Ask a question about this label",
                                 placeholder="What is INS 330?")
        asked = st.form_submit_button("Ask")
    if asked and question.strip():
        st.session_state.pop("answer", None)
        prompt = QUESTION_PROMPT.format(question=question.strip(), report=report)
        with st.spinner("Finding the answer..."):
            try:
                st.session_state.answer, _ = ask_gemini(
                    st.session_state.sent_image, prompt, api_key, False,
                    lambda text, seconds: None)
            except Exception as exc:
                st.error(explain_error(exc))
    if st.session_state.get("answer"):
        st.success(st.session_state.answer)

    st.button("🔄 Scan another label", on_click=reset)


def show_history():
    history = st.session_state.get("history", [])
    if history:
        st.subheader("Recent scans")
        st.caption("These are cleared when you close or refresh the page.")
        for title, report in history:
            with st.expander(title):
                st.markdown(report_html(report), unsafe_allow_html=True)


def show_usage():
    """The side menu: what this app has used today."""
    models = get_usage().today()
    with st.sidebar:
        st.header("📊 Usage today")
        st.metric("Tokens used", f"{sum(m['tokens'] for m in models.values()):,}")
        st.metric("Requests sent", sum(m["requests"] for m in models.values()))
        for name, entry in models.items():
            limit = DAILY_LIMITS.get(name)
            if not entry["requests"] and not limit:
                continue
            st.markdown(f"**{name}**")
            if entry["limit_reached"]:
                st.error("Google says a limit is reached.")
            line = f"{entry['requests']} requests, {entry['tokens']:,} tokens"
            if limit:
                left = max(limit - entry["requests"], 0)
                st.progress(min(entry["requests"] / limit, 1.0))
                line += f", about {left} of {limit} requests left"
            st.caption(line)
        st.link_button("See my real limits in AI Studio", USAGE_PAGE)
        st.caption("This counts only this app, and restarts if the app sleeps or "
                   "reboots. Daily limits reset around 12:30-1:30 pm India time.")


def scan_screen(api_key):
    upload = st.file_uploader(
        "Take or choose a photo", type=["jpg", "jpeg", "png", "webp"],
        key=f"photo_{st.session_state.get('upload_id', 0)}")
    if upload is None:
        for name in ("report", "photo_id", "answer"):
            st.session_state.pop(name, None)
        return

    data = upload.getvalue()
    photo_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get("photo_id") != photo_id:  # a new photo
        try:
            set_photo(open_photo(data))
        except Exception:
            st.error("This photo could not be opened. Please try another one.")
            return
        st.session_state.photo_id = photo_id
        st.session_state.pop("report", None)
        st.session_state.pop("answer", None)

    final_photo, enhance = edit_photo(photo_id)
    allergens = st.multiselect("Check for allergens (optional)", ALLERGENS)
    careful = st.checkbox("Extra careful scan (slower)")

    if st.button("🔍 Start analysis", type="primary", disabled=not api_key):
        st.session_state.pop("report", None)
        st.session_state.pop("answer", None)
        run_analysis(to_jpeg(final_photo, enhance), api_key, allergens, careful)

    if st.session_state.get("report"):
        show_report(st.session_state.report, api_key)


def main():
    st.set_page_config(page_title="Ingredient Label Decoder", page_icon="🔍",
                       initial_sidebar_state="collapsed")
    st.title("🔍 Ingredient Label Decoder")
    st.write("Take a clear photo of the ingredient list on a food packet.")

    api_key = get_api_key()
    if not api_key:
        st.error("No API key found. Online: add GEMINI_API_KEY in Streamlit "
                 "Secrets. On a laptop: paste it in the API_KEY line in app.py.")
    scan_screen(api_key)
    show_history()
    show_usage()  # last, so it includes the scan that just finished


if __name__ == "__main__":
    main()
