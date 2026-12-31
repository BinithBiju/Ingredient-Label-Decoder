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
import re

import streamlit as st
from PIL import Image, ImageOps

# ──────────────────────────────────────────────────────────
# SETTINGS
# ──────────────────────────────────────────────────────────
# Paste your Gemini key between the quotes to run this on your own laptop.
# If you put the app online, leave this as it is and add GEMINI_API_KEY in
# Streamlit's "Secrets" box instead.
API_KEY = "PASTE-YOUR-KEY-HERE"

# Tried in order. If one is unavailable or busy, the next one is used.
MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]

MAX_IMAGE_SIZE = 1600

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

HEADING = re.compile(
    r"^\W*(?:\d+\W+)?(PRODUCT NAME|TRAFFIC LIGHT SUMMARY|INGREDIENT LIST|"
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


def prepare_image(data):
    """Turn the photo the right way up, shrink it, and return JPEG bytes."""
    with Image.open(io.BytesIO(data)) as source:
        img = ImageOps.exif_transpose(source)
        img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.LANCZOS)
        img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    img = Image.alpha_composite(background, img).convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def clean_report(text):
    """Remove Markdown symbols the AI may add by mistake."""
    return re.sub(r"\*\*|^#+\s*", "", text, flags=re.M).strip()


def analyze_label(image_bytes, api_key):
    """Send the photo to Gemini and return the report text."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    photo = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
    last_error = None
    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model, contents=[photo, PROMPT])
        except Exception as exc:
            # 404 = model not available, 429 = limit reached, 5xx = Google busy
            if getattr(exc, "code", None) in (404, 429, 500, 503):
                last_error = exc
                continue
            raise
        if response.text:
            return clean_report(response.text)
        last_error = RuntimeError("The AI gave an empty answer. Try a clearer photo.")
    raise last_error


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
    st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1
    st.session_state.pop("report", None)
    st.session_state.pop("photo_id", None)


def main():
    st.set_page_config(page_title="Ingredient Label Decoder", page_icon="🔍")
    st.title("🔍 Ingredient Label Decoder")
    st.write("Take a clear photo of the ingredient list on a food packet.")

    api_key = get_api_key()
    if not api_key:
        st.error("No API key found. Open app.py and paste your Gemini key "
                 "in the API_KEY line near the top.")

    upload = st.file_uploader(
        "Take or choose a photo", type=["jpg", "jpeg", "png", "webp"],
        key=f"photo_{st.session_state.get('upload_id', 0)}")
    if upload is None:
        st.session_state.pop("report", None)
        return

    data = upload.getvalue()
    photo_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get("photo_id") != photo_id:
        st.session_state.photo_id = photo_id
        st.session_state.pop("report", None)  # new photo, so clear the old report

    try:
        image_bytes = prepare_image(data)
    except Exception:
        st.error("This photo could not be opened. Please try another one.")
        return
    st.image(image_bytes)

    if st.button("🔍 Start analysis", type="primary", disabled=not api_key):
        st.session_state.pop("report", None)
        with st.spinner("Reading the label..."):
            try:
                st.session_state.report = analyze_label(image_bytes, api_key)
            except Exception as exc:
                st.error(explain_error(exc))

    report = st.session_state.get("report")
    if report:
        st.markdown(report_html(report), unsafe_allow_html=True)
        st.info(DISCLAIMER)
        st.download_button("💾 Save report", f"{report}\n\n{DISCLAIMER}",
                           file_name="ingredient_report.txt")
        st.button("🔄 Scan another label", on_click=reset)


if __name__ == "__main__":
    main()
