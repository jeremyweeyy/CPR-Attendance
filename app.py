import base64, io, json, re

import cv2
import fitz
import numpy as np
import pandas as pd
import pytesseract
import requests
import streamlit as st

COLUMNS = ["Page", "Course Code", "Course Name", "Date", "Venue", "S/No", "Full Name",
           "Certificate Number", "NRIC/FIN", "CPE Points", "Theory 1st", "Theory 2nd",
           "Theory 3rd", "Prac 1st", "Prac 2nd", "Prac 3rd", "Result",
           "Status / Remarks", "Chief Instructor"]
MARKS = COLUMNS[10:18]
MODEL = "gemini-3.8-flash"


def render(page):
    pix = page.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def line_positions(mask, axis, min_length):
    idx = np.where((mask > 0).sum(axis=axis) > min_length)[0]
    groups = np.split(idx, np.where(np.diff(idx) > 4)[0] + 1)
    return [int(g.mean()) for g in groups if len(g)]


def find_table(img):
    """Return (column edges, row edges) of the attendance table."""
    ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = ink.shape
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 60), np.uint8))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((60, 1), np.uint8))
    return line_positions(vert, 0, h * 0.3), line_positions(horiz, 1, w * 0.4)


def read(img, psm=7):
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(img, config=f"--psm {psm}").strip()


def read_name(img):
    """Return the printed name, or '' for empty cells and stray pen strokes."""
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    data = pytesseract.image_to_data(big, config="--psm 7", output_type=pytesseract.Output.DICT)
    words = [(t.strip(" |_"), float(c)) for t, c in zip(data["text"], data["conf"]) if t.strip(" |_")]
    name = " ".join(t for t, _ in words)
    sure = words and sum(c for _, c in words) / len(words) >= 65
    return name if sure and re.search(r"[A-Za-z]{3}", name) else ""


def parse_sheet(img):
    xs, ys = find_table(img)
    # 14 edges = S/No, DC, Name, Sign, Theory x3, gap, Prac x3, Results, Remarks
    if len(xs) != 14:
        raise ValueError(f"table layout not recognised ({len(xs)} column lines, expected 14)")
    header = read(img[: ys[0], : int(img.shape[1] * 0.6)], psm=6)

    def field(label):
        m = re.search(label + r"\s*[:;]\s*(.+)", header, re.I)
        return m.group(1).strip() if m else ""

    course = {"Course Code": field("Course Code"), "Course Name": field("Course"),
              "Date": field("Date"), "Venue": field("Venue")}

    def cell(col, row):
        return img[ys[row] + 4: ys[row + 1] - 3, xs[col] + 5: xs[col + 1] - 4]

    rows, strips, chief, done = [], [], "", False
    for r in range(len(ys) - 1):
        if ys[r + 1] - ys[r] < 20:
            continue
        label = read(cell(1, r)).upper()
        if label in ("CI", "C1", "CL"):
            chief = read(cell(2, r))
            break
        if done:
            continue  # below the participant list; only looking for the CI row
        number = re.sub(r"\D", "", pytesseract.image_to_string(
            cv2.resize(cell(0, r), None, fx=3, fy=3),
            config="--psm 7 -c tessedit_char_whitelist=0123456789"))
        name = read_name(cell(2, r))
        if "last entry" in name.lower():
            done = True
            continue
        if not name or "full name" in name.lower():
            continue
        rows.append({"S/No": number or str(len(rows) + 1), "Full Name": name})
        # Marks only: no names or signatures. Label each strip with its row number.
        marks = img[ys[r]: ys[r + 1], xs[4]: xs[13]]
        tag = np.full((marks.shape[0], 90), 255, np.uint8)
        cv2.putText(tag, f"#{rows[-1]['S/No']}", (5, marks.shape[0] - 10), 0, 0.8, 0, 2)
        strips.append(np.hstack([tag, marks]))
    for row in rows:
        row.update(course, **{"Chief Instructor": chief})
    return rows, np.vstack(strips) if strips else None


def read_marks(strip, key):
    prompt = (
        "Each row starts with a row number tag (#n). Columns after it: Theory 1st, 2nd, 3rd, "
        "an empty gap, Practical 1st, 2nd, 3rd, Results, Remarks. Return a JSON array with one "
        f"object per row, keys: \"S/No\", {', '.join(json.dumps(m) for m in MARKS)}. "
        "Result is whichever of C or NYC is circled. Write a dash mark as '-'. A long line struck "
        "across the practical columns means '-' in all three. Use '' if empty and '?' if unsure. "
        "Never guess.")
    png = cv2.imencode(".png", strip)[1].tobytes()
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        headers={"x-goog-api-key": key}, timeout=120,
        json={"contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png).decode()}}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}})
    response.raise_for_status()
    text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return {str(item.get("S/No", "")).lstrip("#"): item for item in json.loads(text)}


def main():
    st.set_page_config(page_title="Course Attendance Extractor", layout="wide")
    st.title("Course Attendance Extractor")
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key = ""
    if not key:
        st.warning("No Gemini key found, so handwritten columns will be blank.")
    uploads = st.file_uploader("Upload attendance PDFs", type="pdf", accept_multiple_files=True)

    if uploads and st.button("Extract data", type="primary"):
        records, images, problems = [], [], []
        for upload in uploads:
            with fitz.open(stream=upload.getvalue(), filetype="pdf") as doc:
                for number, page in enumerate(doc, 1):
                    where = f"{upload.name} page {number}"
                    try:
                        rows, strip = parse_sheet(render(page))
                        if strip is None:
                            raise ValueError("no participants found")
                    except Exception as exc:
                        problems.append(f"{where}: {exc}")
                        continue
                    marks = {}
                    if key:
                        try:
                            marks = read_marks(strip, key)
                        except Exception as exc:
                            problems.append(f"{where}: handwriting not read ({exc})")
                    for row in rows:
                        found = marks.get(row["S/No"], {})
                        record = dict.fromkeys(COLUMNS, "")
                        record.update(row, Page=number)
                        record.update({m: str(found.get(m, "")) for m in MARKS})
                        records.append(record)
                    images.append((where, strip))
        st.session_state.update(records=records, images=images, problems=problems)

    for problem in st.session_state.get("problems", []):
        st.error(problem)
    if st.session_state.get("records"):
        st.info("Check every row, especially '?' and blanks, before downloading.")
        df = st.data_editor(pd.DataFrame(st.session_state["records"], columns=COLUMNS),
                            hide_index=True, num_rows="dynamic")
        counts = df.groupby("Page")["Result"].apply(lambda s: int((s == "C").sum()))
        for page, total in counts.items():
            st.write(f"Page {page}: **{total}** marked C. Compare with the sheet's total passed.")
        out = io.BytesIO()
        df.to_excel(out, index=False)
        st.download_button("Download Excel", out.getvalue(), "attendance.xlsx")
        for where, strip in st.session_state["images"]:
            with st.expander(f"Marks image: {where}"):
                st.image(strip)


if __name__ == "__main__":
    main()
