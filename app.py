"""
Ingredient Label Decoder (phone version)
Take a photo of a food label and get a simple, colour-coded report.

Install:  pip install streamlit google-genai pillow
Run:      streamlit run app.py
Then open the "Network URL" on a phone connected to the same Wi-Fi.
"""
import hashlib
import html
import io
import os
import queue
import re
import threading
import time

import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

# ──────────────────────────────────────────────────────────
# SETTINGS
# ──────────────────────────────────────────────────────────
# Paste your Gemini key between the quotes to run this on your own laptop.
# If you put the app online, leave this as it is and add GEMINI_API_KEY in
# Streamlit's "Secrets" box instead.
API_KEY = "PASTE-YOUR-KEY-HERE"

# Tried in order. If one is unavailable or busy, the next one is used.
MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]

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
INGREDIENT LIST (one per line, starting with ✅, ⚠️ or ❌, with a short reason)
HEALTH VERDICT (2-3 simple sentences)
SMART SWAPS (2 better alternatives)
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


def crop_box(size, left_right, top_bottom):
    """Turn slider percentages into a crop box that is never empty."""
    width, height = size
    left = min(int(width * left_right[0] / 100), width - 1)
    top = min(int(height * top_bottom[0] / 100), height - 1)
    right = max(int(width * left_right[1] / 100), left + 1)
    bottom = max(int(height * top_bottom[1] / 100), top + 1)
    return left, top, right, bottom


def crop_preview(img, left_right, top_bottom):
    """Small preview: the part being removed is darkened."""
    small = img.copy()
    small.thumbnail((700, 700))
    box = crop_box(small.size, left_right, top_bottom)
    preview = ImageEnhance.Brightness(small).enhance(0.25)
    preview.paste(small.crop(box), box[:2])
    return preview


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


def stream_gemini(image_bytes, prompt, api_key, level, events):
    """Runs in the background and puts the answer into `events` as it arrives."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
        photo = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=level))
        last_error = None
        for model in MODELS:
            events.put(("start", model))  # clears any half-finished answer
            got_text = False
            try:
                for chunk in client.models.generate_content_stream(
                        model=model, contents=[photo, prompt], config=config):
                    if chunk.text:
                        got_text = True
                        events.put(("text", chunk.text))
            except Exception as exc:
                # 404 = not available, 429 = limit reached, 5xx = Google busy
                if getattr(exc, "code", None) in (404, 429, 500, 503):
                    last_error = exc
                    continue
                raise
            if got_text:
                events.put(("done", None))
                return
            last_error = RuntimeError("The AI gave an empty answer. Try a clearer photo.")
        raise last_error
    except Exception as exc:
        events.put(("error", exc))


def ask_gemini(image_bytes, prompt, api_key, level, on_update):
    """Get an answer, calling on_update(text_so_far, seconds) while waiting."""
    events = queue.Queue()
    threading.Thread(target=stream_gemini, daemon=True,
                     args=(image_bytes, prompt, api_key, level, events)).start()
    text, started = "", time.time()
    while True:
        try:
            kind, value = events.get(timeout=0.3)
        except queue.Empty:
            kind, value = "wait", None
        if kind == "start":
            text = ""
        elif kind == "text":
            text += value
        elif kind == "error":
            raise value
        elif kind == "done":
            return clean_report(text)
        on_update(clean_report(text), time.time() - started)


def progress_percent(text, seconds, sections):
    """Before text arrives this is an estimate; after that it counts sections."""
    if not text:
        return min(10 + int(seconds * 2), 40)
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
        return "The free usage limit is reached. Wait a while and try again."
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
    for name in ("report", "photo_id", "photo", "sent_image", "answer"):
        st.session_state.pop(name, None)


def rotate():
    st.session_state.photo = st.session_state.photo.rotate(-90, expand=True)


def edit_photo(photo_id):
    """Rotate, crop and enhance controls. Returns the finished photo."""
    photo = st.session_state.photo
    with st.expander("✂️ Crop and adjust", expanded=True):
        st.caption("Keep only the ingredient list. This is quicker to read "
                   "and gives better results.")
        left_right = st.slider("Left and right edges", 0, 100, (0, 100),
                               format="%d%%", key=f"lr_{photo_id}")
        top_bottom = st.slider("Top and bottom edges", 0, 100, (0, 100),
                               format="%d%%", key=f"tb_{photo_id}")
        st.button("↻ Rotate", on_click=rotate)
        enhance = st.checkbox("Make faded text clearer", key=f"en_{photo_id}")
    st.image(crop_preview(photo, left_right, top_bottom))
    return photo.crop(crop_box(photo.size, left_right, top_bottom)), enhance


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
        report = ask_gemini(image_bytes, prompt, api_key,
                            "medium" if careful else "low", update)
    except Exception as exc:
        st.error(explain_error(exc))
        return
    finally:
        bar.empty()
        live.empty()
    st.session_state.report = report
    st.session_state.sent_image = image_bytes
    history = st.session_state.setdefault("history", [])
    history.insert(0, (time.strftime("Scan %H:%M:%S"), report))
    del history[MAX_HISTORY:]


def show_report(report, api_key):
    st.markdown(report_html(report), unsafe_allow_html=True)
    st.info(DISCLAIMER)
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
                st.session_state.answer = ask_gemini(
                    st.session_state.sent_image, prompt, api_key, "low",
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
            st.session_state.photo = open_photo(data)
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
    st.set_page_config(page_title="Ingredient Label Decoder", page_icon="🔍")
    st.title("🔍 Ingredient Label Decoder")
    st.write("Take a clear photo of the ingredient list on a food packet.")

    api_key = get_api_key()
    if not api_key:
        st.error("No API key found. Online: add GEMINI_API_KEY in Streamlit "
                 "Secrets. On a laptop: paste it in the API_KEY line in app.py.")
    scan_screen(api_key)
    show_history()


if __name__ == "__main__":
    main()
