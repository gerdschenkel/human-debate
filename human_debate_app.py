"""
Human vs AI Debate — You argue PRO, the AI argues CON.
Each round: You argue → CON rebuts → CON argues → You rebut.
Run: python human_debate_app.py  |  Open: http://localhost:5002
"""

from flask import Flask, Response, render_template_string, request, jsonify
import anthropic
import json
import os
import re
import smtplib
import threading
import time
import webbrowser
from io import BytesIO
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

app = Flask(__name__)
MODEL = "claude-opus-4-6"

# ── System prompts ────────────────────────────────────────────────────────────

CON_SYSTEM = (
    "You are a passionate debate champion arguing the NO / CON position. "
    "Be direct, confident, and evidence-based. Stay firmly on the CON side — no hedging."
)

PRO_COACH_SYSTEM = (
    "You are a debate coach helping a person argue the YES / PRO position. "
    "Suggest a strong, concise, evidence-based point. Write in first person as if you "
    "are the debater. Be direct and confident. No sources needed."
)

JUDGE_SYSTEM = (
    "You are a strict, impartial debate judge. Evaluate both sides on: "
    "logical strength, quality of evidence, effectiveness of rebuttals, and clarity. "
    "Be decisive and specific. Do not sit on the fence."
)

SOURCE_RULE = (
    "After your argument, on a new line write **Sources:** followed by 1-2 markdown links "
    "to real, verifiable sources: [Description](https://url.com). "
    "Only use URLs from reputable sites (Reuters, BBC, Nature, WHO, government sites, Wikipedia). "
    "If unsure of a specific article URL, link to the publication's homepage instead."
)

# ── Prompts ───────────────────────────────────────────────────────────────────

def _con_prev_block(transcript):
    """Return all previous CON points (arguments + rebuttals) as a formatted block."""
    prev = [t["text"] for t in (transcript or []) if t.get("side") == "con"]
    if not prev:
        return ""
    return (
        f"\n\nPoints you have ALREADY made (do NOT repeat any of these angles — "
        f"every new point must be substantively different):\n"
        + "\n\n---\n\n".join(prev)
    )

def con_rebuttal_prompt(question, user_text, round_num, transcript=None):
    prev_block = _con_prev_block(transcript)
    return (
        f'Debate topic: "{question}"\n\n'
        f"Round {round_num}: The PRO side just argued:\n\n{user_text}\n\n"
        f"As the CON side, rebut this directly. Expose its flaws.{prev_block}\n\n"
        f"50 words or fewer, then add sources.\n{SOURCE_RULE}"
    )

def con_argument_prompt(question, round_num, transcript):
    prev_block = _con_prev_block(transcript)
    extra = "Lead with your single strongest point." if round_num == 1 \
            else "Introduce a completely different angle."
    return (
        f'Debate topic: "{question}"\n\n'
        f"Round {round_num}: make your CON argument. {extra}{prev_block}\n\n"
        f"Keep it to 50 words or fewer, then add sources.\n{SOURCE_RULE}"
    )

def pro_suggest_prompt(question, round_num, turn_type, con_text, transcript):
    prev = [t["text"] for t in transcript
            if t.get("side") == "pro" and t.get("turn_type") == turn_type]
    prev_block = ""
    if prev:
        prev_block = (
            f"\n\nThe debater's previous {turn_type}s:\n" + "\n\n---\n\n".join(prev) + "\n\n"
            "Suggest a substantively different point — do NOT repeat any of the above."
        )
    if turn_type == "rebuttal" and con_text:
        return (
            f'Debate topic: "{question}"\n\n'
            f"The CON side just argued:\n\n{con_text}\n\n"
            f"Suggest a sharp PRO rebuttal in 50 words or fewer.{prev_block}\n\n"
            "Write in first person. No sources needed."
        )
    extra = "Lead with the single strongest PRO point." if round_num == 1 \
            else "Suggest a completely different angle."
    return (
        f'Debate topic: "{question}"\n\n'
        f"Round {round_num}: suggest a PRO argument. {extra}{prev_block}\n\n"
        "Write in first person, 50 words or fewer. No sources needed."
    )

def build_transcript_text(transcript):
    lines = []
    cur = 0
    for t in transcript:
        rnd = t.get("round", "?")
        if rnd != cur:
            cur = rnd
            lines.append(f"\n=== Round {rnd} ===")
        side  = "PRO (Human)" if t["side"] == "pro" else "CON (AI)"
        ttype = t["turn_type"].upper()
        lines.append(f"\n{side} {ttype}:\n{t['text']}")
    return "\n".join(lines)

def judge_prompt_text(question, transcript):
    return (
        f'Debate topic: "{question}"\n\n'
        f"Full transcript:\n{build_transcript_text(transcript)}\n\n"
        "Evaluate both sides on logical strength, evidence quality, and rebuttal effectiveness. "
        "Declare a winner. "
        "Start your verdict with exactly 'Winner: PRO' or 'Winner: CON' on the first line."
    )

# ── PDF helpers ───────────────────────────────────────────────────────────────

def _strip_md(text):
    """Convert markdown to ReportLab-compatible HTML (supports clickable links)."""
    text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.+?)\*',     r'<i>\1</i>', text)
    text = re.sub(
        r'\[(.+?)\]\((https?://[^\)]+)\)',
        r'<a href="\2" color="#3b82f6">\1</a>',
        text
    )
    text = re.sub(r'^#{1,6}\s+(.+)$', r'<b>\1</b>', text, flags=re.MULTILINE)
    text = re.sub(r'^[-*]\s+', '\u2022 ', text, flags=re.MULTILINE)
    return text.strip()

def build_pdf_bytes(question, rounds, winner, verdict_text, transcript):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
    from reportlab.lib.colors import HexColor

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2.5*cm, rightMargin=2.5*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    def sty(name, **kw):
        defaults = dict(fontName='Helvetica', fontSize=9.5, leading=14,
                        textColor=HexColor('#333333'), spaceAfter=4)
        defaults.update(kw)
        return ParagraphStyle(name, **defaults)

    s_title   = sty('T',  fontSize=20, leading=26, fontName='Helvetica-Bold',
                    textColor=HexColor('#1a1a2e'), spaceAfter=3)
    s_sub     = sty('S',  fontSize=8,  textColor=HexColor('#888888'), spaceAfter=10)
    s_label   = sty('L',  fontSize=7,  textColor=HexColor('#888888'),
                    fontName='Helvetica', spaceAfter=2, leading=9)
    s_topic   = sty('Q',  fontSize=13, leading=17, fontName='Helvetica-Bold',
                    textColor=HexColor('#1a1a2e'), spaceAfter=6)
    s_winner  = sty('W',  fontSize=11, fontName='Helvetica-Bold', spaceAfter=10)
    s_body    = sty('B',  fontSize=9.5, leading=14, spaceAfter=5)
    s_side    = sty('SI', fontSize=10, fontName='Helvetica-Bold', spaceAfter=3, leading=13)
    s_turn    = sty('TN', fontSize=7.5, textColor=HexColor('#888888'), spaceAfter=2, leading=10)
    s_footer  = sty('F',  fontSize=7.5, textColor=HexColor('#aaaaaa'),
                    fontName='Helvetica-Oblique')

    story = []
    hr  = lambda: HRFlowable(width='100%', thickness=0.8, color=HexColor('#dddddd'), spaceAfter=8)
    sp  = lambda n=6: Spacer(1, n)
    add = story.append

    add(Paragraph('Human vs AI Debate Arena', s_title))
    add(Paragraph('\u00a9 2026 BGAD Consulting \u00b7 bgadconsulting.com', s_sub))
    add(hr())
    add(Paragraph('TOPIC', s_label))
    add(Paragraph(question or '\u2014', s_topic))
    add(Paragraph(f"{rounds} round{'s' if rounds != 1 else ''} \u00b7 PRO: Human \u00b7 CON: AI",
                  sty('M', fontSize=8.5, textColor=HexColor('#555555'), spaceAfter=8)))

    if winner:
        w_upper = winner.upper()
        color   = HexColor('#16a34a') if w_upper == 'PRO' else HexColor('#dc2626')
        s_win   = sty('WC', fontSize=11, fontName='Helvetica-Bold',
                      textColor=color, spaceAfter=10,
                      borderColor=color, borderWidth=1, borderPadding=6)
        label   = 'Winner: PRO (Human)' if w_upper == 'PRO' else 'Winner: CON (AI)'
        add(Paragraph(label, s_win))

    add(sp(8)); add(hr())
    add(Paragraph('VERDICT', s_label))
    for para in _strip_md(verdict_text).split('\n\n'):
        para = para.strip()
        if para:
            add(Paragraph(para.replace('\n', ' '), s_body))

    add(sp(12)); add(hr())
    add(Paragraph('FULL TRANSCRIPT', s_label))
    add(sp(6))

    # Group transcript by round
    rounds_seen = []
    rounds_map  = {}
    for t in transcript:
        r = t.get('round', 1)
        if r not in rounds_map:
            rounds_map[r] = []
            rounds_seen.append(r)
        rounds_map[r].append(t)

    for r in rounds_seen:
        add(Paragraph(f'Round {r}', sty('RH', fontSize=9, fontName='Helvetica-Bold',
                      textColor=HexColor('#555555'), spaceAfter=4,
                      borderPadding=(3, 0, 3, 0))))
        for t in rounds_map[r]:
            side     = t.get('side', '')
            ttype    = t.get('turn_type', '')
            is_pro   = side == 'pro'
            color    = HexColor('#16a34a') if is_pro else HexColor('#dc2626')
            who      = 'PRO (You)' if is_pro else 'CON (AI)'
            s_side_c = sty(f'SD{r}{side}{ttype}', fontSize=9.5, fontName='Helvetica-Bold',
                           textColor=color, spaceAfter=2, leading=13)
            add(Paragraph(f'{who} \u2014 {ttype.upper()}', s_side_c))
            for line in _strip_md(t.get('text', '')).split('\n'):
                line = line.strip()
                if line:
                    add(Paragraph(line, s_body))
            add(sp(4))
        add(sp(6))

    add(hr())
    add(Paragraph(
        'Verify all cited sources independently. '
        'Generated by Human vs AI Debate Arena \u00b7 bgadconsulting.com', s_footer))

    doc.build(story)
    buf.seek(0)
    return buf.read()

# ── Routes ────────────────────────────────────────────────────────────────────

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/logo")
def serve_logo():
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    if not os.path.exists(logo_path):
        return "", 404
    with open(logo_path, "rb") as f:
        data = f.read()
    return Response(data, mimetype="image/png",
                    headers={"Cache-Control": "max-age=86400"})

@app.route("/suggest", methods=["POST"])
def suggest():
    body      = request.get_json(force=True, silent=True) or {}
    question  = body.get("question",   "").strip()
    round_num = int(body.get("round",  1))
    turn_type = body.get("turn_type",  "argument")
    con_text  = body.get("con_text",   "")
    transcript = body.get("transcript", [])
    prompt    = pro_suggest_prompt(question, round_num, turn_type, con_text, transcript)

    def generate():
        try:
            with client.messages.stream(
                model=MODEL, max_tokens=200,
                system=PRO_COACH_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'type':'chunk','text':text})}\n\n"
            yield f"data: {json.dumps({'type':'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/con_respond", methods=["POST"])
def con_respond():
    body       = request.get_json(force=True, silent=True) or {}
    question   = body.get("question",   "").strip()
    round_num  = int(body.get("round",  1))
    user_text  = body.get("user_text",  "")
    turn_type  = body.get("turn_type",  "argument")
    transcript = body.get("transcript", [])

    def generate():
        try:
            if turn_type == "argument":
                # ── CON rebuts the user's opening argument ───────────────────
                r_prompt = con_rebuttal_prompt(question, user_text, round_num, transcript)
                yield f"data: {json.dumps({'type':'turn_start','side':'con','turn_type':'rebuttal','round':round_num})}\n\n"
                rebuttal_text = ""
                with client.messages.stream(
                    model=MODEL, max_tokens=250, system=CON_SYSTEM,
                    messages=[{"role": "user", "content": r_prompt}],
                ) as stream:
                    for text in stream.text_stream:
                        rebuttal_text += text
                        yield f"data: {json.dumps({'type':'chunk','side':'con','text':text})}\n\n"
                yield f"data: {json.dumps({'type':'turn_end','side':'con','turn_type':'rebuttal','round':round_num,'text':rebuttal_text})}\n\n"

                # ── CON makes their own argument ─────────────────────────────
                a_prompt = con_argument_prompt(question, round_num, transcript)
                yield f"data: {json.dumps({'type':'turn_start','side':'con','turn_type':'argument','round':round_num})}\n\n"
                arg_text = ""
                with client.messages.stream(
                    model=MODEL, max_tokens=250, system=CON_SYSTEM,
                    messages=[{"role": "user", "content": a_prompt}],
                ) as stream:
                    for text in stream.text_stream:
                        arg_text += text
                        yield f"data: {json.dumps({'type':'chunk','side':'con','text':text})}\n\n"
                yield f"data: {json.dumps({'type':'turn_end','side':'con','turn_type':'argument','round':round_num,'text':arg_text})}\n\n"
                # Signal: user now needs to rebut CON's argument
                yield f"data: {json.dumps({'type':'await_user','turn_type':'rebuttal','con_text':arg_text,'round':round_num})}\n\n"

            else:
                # User submitted their rebuttal → round is complete, no CON response
                yield f"data: {json.dumps({'type':'round_done','round':round_num})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/add_sources", methods=["POST"])
def add_sources():
    body      = request.get_json(force=True, silent=True) or {}
    question  = body.get("question",   "").strip()
    user_text = body.get("user_text",  "").strip()

    prompt = (
        f'Debate topic: "{question}"\n\n'
        f"The PRO debater just argued:\n\n{user_text}\n\n"
        f"Find 1-2 real facts from credible sources that directly support this argument. "
        f"For each fact: state it in one clear, specific sentence (a statistic, finding, or established fact), "
        f"then immediately follow it with a markdown citation: [Source Name](https://url.com). "
        f"Use only reputable sources (Reuters, BBC, Nature, WHO, government sites, Wikipedia, academic journals). "
        f"If unsure of a specific article URL, link to the publication's homepage. "
        f"Output the supporting facts only — do not repeat or rephrase the original argument. "
        f"Do not add any preamble or label."
    )

    def generate():
        try:
            with client.messages.stream(
                model=MODEL, max_tokens=200,
                system="You are a research assistant. Extract precise, verifiable facts that support debate arguments. State each fact in one sentence and cite it with a markdown link immediately after.",
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'type':'chunk','text':text})}\n\n"
            yield f"data: {json.dumps({'type':'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/judge", methods=["POST"])
def judge():
    body       = request.get_json(force=True, silent=True) or {}
    question   = body.get("question",   "").strip()
    transcript = body.get("transcript", [])
    prompt     = judge_prompt_text(question, transcript)

    def generate():
        try:
            full_text    = ""
            winner_found = False
            winner       = ""
            buffer       = ""

            with client.messages.stream(
                model=MODEL, max_tokens=900, system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    full_text += text
                    if not winner_found:
                        buffer += text
                        if "\n" in buffer:
                            first_line = buffer.split("\n")[0].lower()
                            if "winner:" in first_line:
                                winner = "pro" if "pro" in first_line else \
                                         "con" if "con" in first_line else ""
                            winner_found = True
                            yield f"data: {json.dumps({'type':'winner','winner':winner})}\n\n"
                            rest = buffer[buffer.index("\n") + 1:]
                            if rest:
                                yield f"data: {json.dumps({'type':'chunk','text':rest})}\n\n"
                            buffer = ""
                        elif len(buffer) > 120:
                            winner_found = True
                            yield f"data: {json.dumps({'type':'winner','winner':''})}\n\n"
                            yield f"data: {json.dumps({'type':'chunk','text':buffer})}\n\n"
                            buffer = ""
                    else:
                        yield f"data: {json.dumps({'type':'chunk','text':text})}\n\n"

            if buffer:
                yield f"data: {json.dumps({'type':'chunk','text':buffer})}\n\n"
            yield f"data: {json.dumps({'type':'done','text':full_text})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/send_email", methods=["POST"])
def send_email():
    body        = request.get_json(force=True, silent=True) or {}
    to_email    = body.get("to_email",    "").strip()
    question    = body.get("question",    "").strip()
    rounds      = body.get("rounds",      0)
    winner_cls  = body.get("winnerClass", "none")
    verdict_txt = body.get("verdictText", "")
    transcript  = body.get("transcript",  [])

    if not to_email:
        return jsonify({"error": "No recipient email provided"}), 400

    smtp_user = body.get("smtp_user", "").strip() or os.environ.get("SMTP_USER", "")
    smtp_pass = body.get("smtp_pass", "").strip() or os.environ.get("SMTP_PASS", "")
    smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))

    if not smtp_user or not smtp_pass:
        return jsonify({"error": "Please enter your Gmail address and App Password."}), 400

    winner_label = "PRO (You)" if winner_cls == "pro" else \
                   "CON (AI)"  if winner_cls == "con" else "Undecided"

    trans_lines, cur = [], 0
    for t in transcript:
        rnd = t.get("round", "?")
        if rnd != cur:
            cur = rnd
            trans_lines.append(f"\n=== Round {rnd} ===")
        side_l = "PRO (You)" if t["side"] == "pro" else "CON (AI)"
        trans_lines.append(f"\n{side_l} {t['turn_type'].upper()}:\n{t['text']}")
    transcript_plain = "\n".join(trans_lines)

    plain_body = (
        f"HUMAN vs AI DEBATE — SUMMARY\n"
        f"© 2026 BGAD Consulting · bgadconsulting.com\n\n"
        f"Topic:   {question}\n"
        f"Rounds:  {rounds}\n"
        f"Winner:  {winner_label}\n\n"
        f"{'─'*50}\nJUDGE'S VERDICT\n{'─'*50}\n{verdict_txt}\n\n"
        f"{'─'*50}\nFULL TRANSCRIPT\n{'─'*50}\n{transcript_plain}\n\n"
        f"Verify all cited sources independently.\n"
        f"Sent by Human vs AI Debate Arena · bgadconsulting.com"
    )

    def esc(s):
        return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br>")

    winner_color = "#4ade80" if winner_cls == "pro" else \
                   "#f87171" if winner_cls == "con" else "#888"
    trans_html, cur = [], 0
    for t in transcript:
        rnd = t.get("round", "?")
        if rnd != cur:
            cur = rnd
            trans_html.append(f'<h3 style="color:#93c5fd;margin:16px 0 8px">Round {rnd}</h3>')
        sc = "#4ade80" if t["side"] == "pro" else "#f87171"
        sl = "PRO (You)" if t["side"] == "pro" else "CON (AI)"
        trans_html.append(
            f'<div style="margin-bottom:10px;padding:10px 14px;background:#111124;'
            f'border-radius:7px;border-left:3px solid {sc}">'
            f'<div style="font-size:.7rem;color:{sc};font-weight:700;margin-bottom:5px">'
            f'{sl} — {t["turn_type"].upper()}</div>'
            f'<div style="font-size:.85rem;color:#c8c8d8">{esc(t["text"])}</div></div>'
        )

    r_label = f"{rounds} round{'s' if rounds != 1 else ''}"
    html_body = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"></head>
<body style="background:#0d0d1a;color:#e0e0e0;font-family:Segoe UI,Arial,sans-serif;margin:0;padding:20px">
<div style="max-width:660px;margin:0 auto">
  <div style="background:linear-gradient(135deg,#12122a,#1a1a3a);padding:16px 22px;
              border-radius:12px 12px 0 0;border:1px solid #2a2a4a;
              display:flex;align-items:center;justify-content:space-between">
    <div>
      <div style="font-size:1.05rem;font-weight:800;
                  background:linear-gradient(90deg,#4ade80,#f87171);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent">
        Human vs AI Debate</div>
      <div style="font-size:.68rem;color:#555;margin-top:2px">Debate Summary</div>
    </div>
    <a href="https://www.bgadconsulting.com" style="color:#60a5fa;font-size:.72rem;text-decoration:none">
      © 2026 BGAD Consulting</a>
  </div>
  <div style="background:#13131f;padding:20px 22px;border:1px solid #2a2a4a;border-top:none;
              border-radius:0 0 12px 12px">
    <p style="font-size:.72rem;color:#555;margin:0 0 4px">TOPIC</p>
    <h2 style="color:#e0e0e0;font-size:1rem;margin:0 0 14px">{esc(question)}</h2>
    <div style="margin-bottom:18px">
      <span style="background:#1e1e30;color:#888;padding:4px 12px;border-radius:9px;
                   font-size:.72rem;margin-right:10px">{r_label}</span>
      <span style="color:{winner_color};font-weight:800;font-size:.85rem">Winner: {winner_label}</span>
    </div>
    <div style="background:#0f0f1e;border:1px solid #2a2a40;border-radius:9px;
                padding:16px;margin-bottom:20px">
      <p style="font-size:.68rem;font-weight:800;letter-spacing:2px;color:#fbbf24;
                text-transform:uppercase;margin:0 0 10px">Judge's Verdict</p>
      <div style="font-size:.85rem;color:#c8c8d8;line-height:1.65">{esc(verdict_txt)}</div>
    </div>
    <p style="font-size:.68rem;font-weight:800;letter-spacing:2px;color:#93c5fd;
              text-transform:uppercase;margin:0 0 10px">Full Transcript</p>
    {''.join(trans_html)}
    <p style="font-size:.65rem;color:#3a3a5a;margin-top:16px;font-style:italic">
      Verify all cited sources independently.
      Sent by Human vs AI Debate Arena ·
      <a href="https://www.bgadconsulting.com" style="color:#60a5fa">bgadconsulting.com</a></p>
  </div>
</div></body></html>"""

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"Debate: {question[:80]}"
        msg["From"]    = smtp_user
        msg["To"]      = to_email
        msg.attach(MIMEText(plain_body, "plain"))
        msg.attach(MIMEText(html_body,  "html"))
        with smtplib.SMTP(smtp_host, smtp_port) as srv:
            srv.ehlo(); srv.starttls(); srv.login(smtp_user, smtp_pass)
            srv.sendmail(smtp_user, to_email, msg.as_string())
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

@app.route("/generate_pdf", methods=["POST"])
def generate_pdf_route():
    body = request.get_json(force=True, silent=True) or {}
    try:
        pdf = build_pdf_bytes(
            body.get("question",    ""),
            body.get("rounds",      0),
            body.get("winner",      ""),
            body.get("verdictText", ""),
            body.get("transcript",  []),
        )
        fname = re.sub(r'[^\w\s-]', '', body.get("question", "debate"))[:40].strip() + ".pdf"
        return Response(pdf, mimetype="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})
    except ImportError:
        return jsonify({"error": "reportlab not installed — run: pip install reportlab"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── HTML Template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Human vs AI Debate Arena</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: #0d0d1a; color: #e0e0e0;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
}

/* ── Header ── */
header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 18px; background: #0d0d1a;
    border-bottom: 1px solid #1a1a2e; flex-shrink: 0;
}
.logo     { font-size: 1.05rem; font-weight: 800; letter-spacing: -0.3px;
            background: linear-gradient(90deg,#4ade80,#f87171);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.logo-sub { font-size: 0.62rem; color: #555; margin-top: 1px; }
.model-badge {
    font-size: 0.62rem; color: #4a8adc; background: #0d1a2e;
    padding: 2px 9px; border-radius: 9px; border: 1px solid #1a3a5c;
}
.brand-link { font-size: 0.7rem; color: #4a8adc; text-decoration: none; opacity: 0.7; transition: opacity 0.15s; }
.brand-link:hover { opacity: 1; }
.brand-logo { height: 28px; width: auto; opacity: 0.9; }

/* ── Input bar ── */
.input-bar {
    padding: 8px 16px; border-bottom: 1px solid #1a1a2e;
    background: #0d0d1a; flex-shrink: 0;
}
.input-row { display: flex; gap: 8px; max-width: 960px; margin: 0 auto; }
.input-row input[type="text"] {
    flex: 1; padding: 9px 14px; border-radius: 10px;
    border: 1px solid #2a2a40; background: #111128; color: #e0e0e0;
    font-size: 0.88rem; outline: none;
}
.input-row input[type="text"]:focus { border-color: #4ade80; }

/* ── Buttons ── */
.btn {
    padding: 8px 16px; border-radius: 10px; border: none; cursor: pointer;
    font-size: 0.8rem; font-weight: 600; transition: all 0.15s; white-space: nowrap;
}
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-primary { background: linear-gradient(135deg,#14532d,#16a34a); color: #bbf7d0; }
.btn-judge   { background: linear-gradient(135deg,#78350f,#d97706); color: #fef3c7; }
.btn-reset   { background: #1e1e30; color: #a0a0b0; border: 1px solid #2a2a40; }
.btn-suggest { background: linear-gradient(135deg,#1e3a5f,#2563eb); color: #bfdbfe; }
.btn-submit  { background: linear-gradient(135deg,#14532d,#16a34a); color: #bbf7d0; min-width: 80px; }
.btn-rejudge { background: linear-gradient(135deg,#1e1b4b,#4338ca); color: #c7d2fe; }
.btn-pdf     { background: linear-gradient(135deg,#1a2a3a,#1d4ed8); color: #bfdbfe; }
.btn-email   { background: linear-gradient(135deg,#1a3a2a,#15803d); color: #bbf7d0; }
.btn-hist    { background: #1e1e30; color: #a0aec0; border: 1px solid #2a2a40; font-size: 0.78rem; }
.hidden { display: none !important; }

/* ── Controls bar ── */
.controls-bar {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 5px 14px; background: #0a0a16; border-bottom: 1px solid #1a1a2e;
    flex-shrink: 0;
}
.ctrl-question { font-size: 0.75rem; color: #888; flex: 1; min-width: 0;
                 overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ctrl-question strong { color: #c0c0d8; }
.ctrl-status { font-size: 0.72rem; padding: 2px 10px; border-radius: 8px; white-space: nowrap; flex-shrink: 0; }
.ctrl-status.idle   { background: #1a1a2e; color: #6060a0; }
.ctrl-status.pro    { background: #0f2a0f; color: #4ade80; }
.ctrl-status.con    { background: #2a0f0f; color: #f87171; }
.ctrl-status.wait   { background: #1a2a0f; color: #86efac; animation: pulse-wait 1.5s infinite; }
.ctrl-status.done   { background: #1a2a1a; color: #4ade80; }
@keyframes pulse-wait {
    0%,100% { opacity: 1; } 50% { opacity: 0.5; }
}
.round-counter { font-size: 0.72rem; color: #4a5568; white-space: nowrap; }
.progress-wrap {
    height: 4px; flex: 1; min-width: 60px; background: #1a1a2e;
    border-radius: 2px; overflow: hidden;
}
.progress-fill { height: 100%; background: linear-gradient(90deg,#4ade80,#f87171); transition: width 0.3s; }

/* ── Arena ── */
.arena {
    flex: 1; display: flex; gap: 0; overflow: hidden; min-height: 0;
}
.panel {
    flex: 1; display: flex; flex-direction: column; overflow: hidden;
}
.panel-pro { border-right: 1px solid #1a2a1a; }
.panel-con { border-left: 1px solid #2a1a1a; }
.panel-header {
    display: flex; align-items: center; gap: 10px; padding: 9px 14px;
    flex-shrink: 0;
}
.panel-pro .panel-header { background: #0a1a0a; border-bottom: 1px solid #1a3a1a; }
.panel-con .panel-header { background: #1a0a0a; border-bottom: 1px solid #3a1a1a; }
.panel-label { font-size: 0.85rem; font-weight: 800; }
.panel-pro .panel-label { color: #4ade80; }
.panel-con .panel-label { color: #f87171; }
.panel-desc  { font-size: 0.62rem; }
.panel-pro .panel-desc { color: #16a34a; }
.panel-con .panel-desc { color: #dc2626; }
.you-badge {
    font-size: 0.58rem; font-weight: 800; letter-spacing: 0.5px;
    padding: 1px 6px; border-radius: 4px; background: #14532d; color: #4ade80;
    margin-left: auto;
}
.ai-badge {
    font-size: 0.58rem; font-weight: 800; letter-spacing: 0.5px;
    padding: 1px 6px; border-radius: 4px; background: #4c0519; color: #f87171;
    margin-left: auto;
}
.panel-body { flex: 1; overflow-y: auto; padding: 10px; }
.placeholder { color: #3a3a5a; font-size: 0.78rem; font-style: italic; padding: 8px; text-align: center; }

/* ── Turn cards ── */
.turn-card {
    border-radius: 8px; padding: 9px 12px; margin-bottom: 8px;
    font-size: 0.83rem; line-height: 1.55; color: #c8c8d8;
}
.turn-card.pro-card  { background: #0a1a0a; border: 1px solid #1a3a1a; }
.turn-card.con-card  { background: #1a0a0a; border: 1px solid #3a1a1a; }
.turn-card.user-card { background: #0d1f0d; border: 1px solid #16a34a; }
.turn-card.active    { box-shadow: 0 0 0 1px #f87171; }
.card-header { display: flex; align-items: center; gap: 6px; margin-bottom: 6px; }
.round-tag {
    font-size: 0.6rem; font-weight: 800; padding: 1px 6px; border-radius: 5px;
}
.pro-card  .round-tag { color: #4ade80; background: rgba(74,222,128,0.12); }
.con-card  .round-tag { color: #f87171; background: rgba(248,113,113,0.12); }
.user-card .round-tag { color: #4ade80; background: rgba(74,222,128,0.15); }
.type-tag {
    font-size: 0.58rem; font-weight: 700; padding: 1px 6px; border-radius: 5px;
    text-transform: uppercase; letter-spacing: 0.5px;
}
.type-tag.argument { background: rgba(255,255,255,0.06); color: #9ca3af; }
.type-tag.rebuttal { background: rgba(251,191,36,0.12);  color: #fbbf24; }
.user-label { font-size: 0.6rem; color: #4ade80; font-weight: 700; margin-left: auto; }
.card-body a { color: #60a5fa; }
.card-sources { margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.05); font-size: 0.78rem; color: #9ca3af; }
.card-sources a { color: #60a5fa; }
.card-sources p { margin: 0; }
.src-loading { color: #3a3a5a; font-style: italic; font-size: 0.72rem; }
.card-waiting { display: flex; align-items: center; gap: 4px; color: #4a4a6a; font-size: 0.78rem; font-style: italic; }
.dot-anim { display: flex; gap: 2px; }
.dot-anim span { animation: bounce 1.2s infinite; font-style: normal; }
.dot-anim span:nth-child(2) { animation-delay: 0.2s; }
.dot-anim span:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce { 0%,80%,100%{transform:translateY(0)} 40%{transform:translateY(-4px)} }
.round-sep { text-align: center; font-size: 0.6rem; color: #2a2a4a; letter-spacing: 2px; padding: 6px 0; text-transform: uppercase; }
.error-msg { color: #f87171; font-size: 0.78rem; padding: 6px; }

/* ── User input area ── */
.user-input-area {
    flex-shrink: 0; padding: 10px 16px; background: #080f08;
    border-top: 2px solid #16a34a;
    display: flex; flex-direction: column; gap: 8px;
}
.user-input-label {
    font-size: 0.7rem; font-weight: 800; color: #4ade80;
    text-transform: uppercase; letter-spacing: 1px;
}
.user-input-row { display: flex; gap: 8px; align-items: flex-end; }
.user-textarea {
    flex: 1; padding: 10px 13px; background: #0a190a;
    border: 1px solid #1a4a1a; border-radius: 10px; color: #e0e0e0;
    font-size: 0.87rem; resize: none; height: 72px; max-height: 140px;
    font-family: inherit; line-height: 1.5; outline: none;
    transition: border-color 0.15s;
}
.user-textarea:focus    { border-color: #4ade80; }
.user-textarea.suggesting { border-color: #2563eb; color: #93c5fd; }
.input-btns { display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
.input-hint { font-size: 0.62rem; color: #2a4a2a; text-align: center; }

/* ── Verdict overlay ── */
.verdict-overlay {
    position: fixed; inset: 0; background: rgba(0,0,0,0.75);
    display: flex; align-items: center; justify-content: center; z-index: 100;
}
.verdict-modal {
    background: #111124; border: 1px solid #2a2a4a; border-radius: 16px;
    width: min(660px, 95vw); max-height: 88vh; display: flex; flex-direction: column;
    box-shadow: 0 24px 80px rgba(0,0,0,0.7);
}
.verdict-header { padding: 18px 22px 12px; border-bottom: 1px solid #1a1a3a; flex-shrink: 0; }
.verdict-title  { font-size: 0.65rem; font-weight: 800; letter-spacing: 2px; color: #4a5568; text-transform: uppercase; margin-bottom: 8px; }
.verdict-winner {
    font-size: 1.2rem; font-weight: 800; padding: 10px 18px;
    border-radius: 10px; display: inline-block;
}
.verdict-winner.pending { background: #1a1a2e; color: #555; }
.verdict-winner.pro     { background: #0f2a0f; color: #4ade80; border: 1px solid #16a34a; }
.verdict-winner.con     { background: #2a0f0f; color: #f87171; border: 1px solid #dc2626; }
.verdict-winner.none    { background: #1a1a2e; color: #888; }
.verdict-body {
    flex: 1; overflow-y: auto; padding: 16px 22px;
    font-size: 0.85rem; line-height: 1.65; color: #c0c0d8;
}
.verdict-body p  { margin-bottom: 0.9em; }
.verdict-body a  { color: #60a5fa; }
.verdict-footer {
    padding: 12px 22px; border-top: 1px solid #1a1a3a;
    display: flex; gap: 8px; flex-shrink: 0; flex-wrap: wrap;
}

/* ── Email modal ── */
.email-overlay {
    position: fixed; inset: 0; background: rgba(0,0,0,0.75);
    display: flex; align-items: center; justify-content: center; z-index: 200;
}
.email-modal {
    background: #111124; border: 1px solid #2a2a4a; border-radius: 14px;
    width: min(420px, 95vw); box-shadow: 0 20px 60px rgba(0,0,0,0.6);
}
.email-hdr  { padding: 16px 20px 8px; border-bottom: 1px solid #1a1a3a; }
.email-title { font-size: 0.9rem; font-weight: 700; color: #e0e0e0; }
.email-desc  { font-size: 0.72rem; color: #555; margin-top: 3px; }
.email-body  { padding: 14px 20px; display: flex; flex-direction: column; gap: 10px; }
.email-label { font-size: 0.72rem; color: #888; margin-bottom: -4px; }
.email-input-field {
    padding: 8px 12px; border-radius: 8px; border: 1px solid #2a2a40;
    background: #0d0d1a; color: #e0e0e0; font-size: 0.85rem; width: 100%; outline: none;
}
.email-input-field:focus { border-color: #4a8adc; }
.email-remember { display: flex; align-items: center; gap: 8px; font-size: 0.75rem; color: #888; cursor: pointer; }
.email-status { font-size: 0.75rem; min-height: 1.2em; }
.email-status.ok  { color: #4ade80; }
.email-status.err { color: #f87171; }
.email-footer { padding: 10px 20px; border-top: 1px solid #1a1a3a; display: flex; justify-content: flex-end; gap: 8px; }

/* ── History modal ── */
.history-overlay {
    position: fixed; inset: 0; background: rgba(0,0,0,0.75);
    display: flex; align-items: center; justify-content: center; z-index: 200;
}
.history-modal {
    background: #111124; border: 1px solid #2a2a4a; border-radius: 14px;
    width: min(620px, 95vw); max-height: 85vh; display: flex; flex-direction: column;
    box-shadow: 0 20px 60px rgba(0,0,0,0.6);
}
.history-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 20px; border-bottom: 1px solid #1a1a3a; flex-shrink: 0;
}
.history-title { font-size: 0.9rem; font-weight: 700; color: #e0e0e0; }
.history-body  { flex: 1; overflow-y: auto; padding: 12px 20px; }
.history-empty { color: #3a3a5a; font-size: 0.82rem; font-style: italic; text-align: center; padding: 20px; }
.hist-entry { background: #0d0d1a; border: 1px solid #1a1a2e; border-radius: 10px; margin-bottom: 10px; overflow: hidden; }
.hist-header { display: flex; align-items: flex-start; justify-content: space-between; padding: 10px 14px; gap: 10px; cursor: pointer; transition: background 0.15s; }
.hist-header:hover { background: #111128; }
.hist-q    { font-size: 0.82rem; color: #c0c0d8; font-weight: 600; flex: 1; }
.hist-winner { font-size: 0.68rem; font-weight: 700; padding: 1px 8px; border-radius: 6px; margin-top: 3px; }
.hist-winner.pro  { background: rgba(74,222,128,0.15); color: #4ade80; }
.hist-winner.con  { background: rgba(248,113,113,0.15); color: #f87171; }
.hist-body { padding: 0 14px 12px; display: none; }
.hist-body.open { display: block; }
.hist-verdict { font-size: 0.78rem; color: #a0a0b8; line-height: 1.55; }
.hist-actions { display: flex; gap: 6px; margin-top: 8px; }
</style>
</head>
<body>

<header>
  <div style="display:flex;align-items:center;gap:13px;">
    <a href="https://www.bgadconsulting.com" target="_blank" rel="noopener noreferrer">
      <img src="/logo" alt="BGAD Consulting" class="brand-logo" onerror="this.style.display='none'" />
    </a>
    <div>
      <div class="logo">Human vs AI Debate Arena</div>
      <div class="logo-sub">You argue PRO &bull; AI argues CON &bull; Independent judge</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:12px;">
    <a href="https://www.bgadconsulting.com" target="_blank" rel="noopener noreferrer" class="brand-link">&copy; 2026 BGAD Consulting</a>
    <button class="btn btn-hist hidden" id="historyBtn" onclick="showHistory()">History</button>
    <div class="model-badge">claude-opus-4-6</div>
  </div>
</header>

<div class="input-bar">
  <div class="input-row">
    <input type="text" id="question"
           placeholder="Enter a yes/no debate topic — e.g. 'Should nuclear energy be expanded globally?'" />
    <button class="btn btn-primary" id="startBtn" onclick="startDebate()">Start Debate</button>
  </div>
</div>

<div class="controls-bar hidden" id="controlsBar">
  <div class="ctrl-question" id="ctrlQuestion"></div>
  <div class="ctrl-status idle" id="ctrlStatus">Ready</div>
  <div class="progress-wrap"><div class="progress-fill" id="progressFill" style="width:0%"></div></div>
  <div class="round-counter" id="roundCounter">Round 0</div>
  <button class="btn btn-judge hidden" id="judgeBtn" onclick="stopAndJudge()">Stop &amp; Judge</button>
  <button class="btn btn-reset hidden" id="resetBtn" onclick="resetDebate()">New Debate</button>
</div>

<div class="arena hidden" id="arena">
  <div class="panel panel-pro">
    <div class="panel-header">
      <div>
        <div class="panel-label">YES — PRO</div>
        <div class="panel-desc">You are arguing in favour</div>
      </div>
      <span class="you-badge">YOU</span>
    </div>
    <div class="panel-body" id="proBody">
      <div class="placeholder">Your arguments will appear here…</div>
    </div>
  </div>
  <div class="panel panel-con">
    <div class="panel-header">
      <div>
        <div class="panel-label">NO — CON</div>
        <div class="panel-desc">AI is arguing against</div>
      </div>
      <span class="ai-badge">AI</span>
    </div>
    <div class="panel-body" id="conBody">
      <div class="placeholder">CON arguments will appear here…</div>
    </div>
  </div>
</div>

<!-- User input area -->
<div class="user-input-area hidden" id="userInputArea">
  <div class="user-input-label" id="userInputLabel">Your PRO Argument</div>
  <div class="user-input-row">
    <textarea class="user-textarea" id="userTextarea"
              placeholder="Type your argument here, or click Suggest…"
              onkeydown="handleTextareaKey(event)"></textarea>
    <div class="input-btns">
      <button class="btn btn-suggest" id="suggestBtn" onclick="suggestPoint()">💡 Suggest</button>
      <button class="btn btn-submit"  id="submitBtn"  onclick="submitUserInput()">Submit ↵</button>
    </div>
  </div>
  <div class="input-hint">Shift+Enter for new line &nbsp;·&nbsp; Enter to submit</div>
</div>

<!-- Verdict overlay -->
<div class="verdict-overlay hidden" id="verdictOverlay">
  <div class="verdict-modal">
    <div class="verdict-header">
      <div class="verdict-title">Judge's Verdict</div>
      <div class="verdict-winner pending" id="verdictWinner">Deliberating…</div>
    </div>
    <div class="verdict-body" id="verdictBody">
      <div class="card-waiting">Analysing the debate
        <div class="dot-anim"><span>.</span><span>.</span><span>.</span></div>
      </div>
    </div>
    <div class="verdict-footer">
      <button class="btn btn-rejudge" onclick="reJudge()">Re-Judge</button>
      <button class="btn btn-pdf"     onclick="downloadPdf()">&#8203;⬇ PDF</button>
      <button class="btn btn-email"   onclick="showEmailModal(-1)">Email</button>
      <button class="btn btn-hist"    onclick="showHistory()">History</button>
      <button class="btn btn-reset"   onclick="resetDebate()">New Debate</button>
    </div>
  </div>
</div>

<!-- Email modal -->
<div class="email-overlay hidden" id="emailOverlay">
  <div class="email-modal">
    <div class="email-hdr">
      <div class="email-title">Send Debate by Email</div>
      <div class="email-desc" id="emailDesc"></div>
    </div>
    <div class="email-body">
      <div class="email-label">From (Gmail address)</div>
      <input class="email-input-field" type="email" id="emailFrom" placeholder="you@gmail.com" />
      <div class="email-label">App Password <span style="font-size:0.65rem;color:#555">(myaccount.google.com → Security → App Passwords)</span></div>
      <input class="email-input-field" type="password" id="emailAppPass" placeholder="xxxx xxxx xxxx xxxx" />
      <div class="email-label">Send to</div>
      <input class="email-input-field" type="email" id="emailTo" placeholder="recipient@example.com"
             onkeypress="if(event.key==='Enter') doSendEmail()" />
      <label class="email-remember">
        <input type="checkbox" id="emailRemember" checked />
        Remember sender credentials
      </label>
      <div class="email-status" id="emailStatus"></div>
    </div>
    <div class="email-footer">
      <button class="btn btn-reset" onclick="hideEmailModal()">Cancel</button>
      <button class="btn btn-email" id="emailSendBtn" onclick="doSendEmail()">Send</button>
    </div>
  </div>
</div>

<!-- History modal -->
<div class="history-overlay hidden" id="historyOverlay">
  <div class="history-modal">
    <div class="history-hdr">
      <div class="history-title">Debate History</div>
      <button class="btn btn-reset" style="padding:5px 14px;font-size:0.75rem" onclick="hideHistory()">Close</button>
    </div>
    <div class="history-body" id="historyBody"></div>
  </div>
</div>

<script>
// ── marked config ─────────────────────────────────────────────────────────────
const renderer = new marked.Renderer();
const _link = renderer.link.bind(renderer);
renderer.link = (href, title, text) =>
    _link(href, title, text).replace('<a ', '<a target="_blank" rel="noopener noreferrer" ');
marked.setOptions({ renderer, breaks: true, gfm: true });

// ── State ─────────────────────────────────────────────────────────────────────
let question        = '';
let currentRound    = 0;
let transcript      = [];
let latestConArg    = '';
let appState        = 'idle';   // idle | await_user_arg | con_streaming | await_user_rebut | judging
let abortCtrl       = null;
let suggestCtrl     = null;
let suggesting      = false;
let judgeVer        = 0;
let judging         = false;
let debateHistory   = [];
let currentVerdictText = '';
let currentWinner   = '';
let emailTargetIdx  = -1;

// streaming state for CON turns
let currentCard     = null;
let currentText     = '';

// ── Debate flow ───────────────────────────────────────────────────────────────
function startDebate() {
    question = document.getElementById('question').value.trim();
    if (!question) { alert('Please enter a debate topic!'); return; }

    currentRound = 0;
    transcript   = [];
    latestConArg = '';
    judging      = false;
    currentWinner = '';
    currentVerdictText = '';

    document.getElementById('proBody').innerHTML = '<div class="placeholder">Your arguments will appear here…</div>';
    document.getElementById('conBody').innerHTML = '<div class="placeholder">CON arguments will appear here…</div>';
    document.getElementById('verdictOverlay').classList.add('hidden');
    document.getElementById('arena').classList.remove('hidden');
    document.getElementById('controlsBar').classList.remove('hidden');
    document.getElementById('ctrlQuestion').innerHTML = 'Topic: <strong>' + escHtml(question) + '</strong>';

    setBtn('startBtn', false, 'Debating…');
    show('judgeBtn'); hide('resetBtn');
    setProgress(0, 4);
    beginRound();
}

function beginRound() {
    currentRound++;
    document.getElementById('roundCounter').textContent = 'Round ' + currentRound;
    addSep('proBody'); addSep('conBody');
    showUserInput('argument');
}

function showUserInput(turnType) {
    appState = turnType === 'argument' ? 'await_user_arg' : 'await_user_rebut';
    const label = turnType === 'argument'
        ? 'Round ' + currentRound + ' — Your PRO Argument'
        : 'Round ' + currentRound + ' — Your Rebuttal to CON\'s Argument';
    document.getElementById('userInputLabel').textContent = label;
    document.getElementById('userTextarea').value = '';
    document.getElementById('userTextarea').classList.remove('suggesting');
    setBtn('suggestBtn', true, '💡 Suggest');
    setBtn('submitBtn',  true, 'Submit ↵');
    document.getElementById('userInputArea').classList.remove('hidden');
    document.getElementById('userTextarea').focus();

    const statusText = turnType === 'argument'
        ? 'Your turn — make your PRO argument'
        : 'Your turn — rebut CON\'s argument';
    setStatus('wait', statusText);
    setProgress(0, 4);
}

function handleTextareaKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        submitUserInput();
    }
}

async function submitUserInput() {
    if (suggesting) { if (suggestCtrl) suggestCtrl.abort(); suggesting = false; }
    const text = document.getElementById('userTextarea').value.trim();
    if (!text) { document.getElementById('userTextarea').focus(); return; }

    const turnType = appState === 'await_user_arg' ? 'argument' : 'rebuttal';
    appState = 'con_streaming';

    document.getElementById('userInputArea').classList.add('hidden');

    // Add user's card to PRO panel
    const body = document.getElementById('proBody');
    const ph = body.querySelector('.placeholder');
    if (ph) ph.remove();
    const srcId = 'src-' + currentRound + '-' + turnType;
    const card = document.createElement('div');
    card.className = 'turn-card user-card';
    card.innerHTML =
        '<div class="card-header">'
      + '<span class="round-tag">R' + currentRound + '</span>'
      + '<span class="type-tag ' + turnType + '">' + turnType + '</span>'
      + '<span class="user-label">YOU</span>'
      + '</div>'
      + '<div class="card-body">' + marked.parse(text) + '</div>'
      + '<div class="card-sources" id="' + srcId + '">'
      + '<span class="src-loading">Finding supporting facts…</span></div>';
    body.appendChild(card);
    body.scrollTop = body.scrollHeight;

    transcript.push({ round: currentRound, side: 'pro', turn_type: turnType, text });
    const transcriptIdx = transcript.length - 1;
    setProgress(1, 4);

    // Wait for supporting facts to be added to transcript before CON responds
    setStatus('wait', 'Finding supporting facts…');
    await fetchUserSources(srcId, text, transcriptIdx);

    // Now CON responds — it receives the enriched text (with facts) as user_text
    const enrichedText = transcript[transcriptIdx].text;
    callConRespond(enrichedText, turnType);
}

async function fetchUserSources(elemId, userText, transcriptIdx) {
    const el = document.getElementById(elemId);
    if (!el) return;
    let srcText = '';
    try {
        const resp = await fetch('/add_sources', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, user_text: userText }),
        });
        const reader  = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();
            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                let d; try { d = JSON.parse(line.slice(6)); } catch { continue; }
                if (d.type === 'chunk') {
                    srcText += d.text;
                    el.innerHTML = marked.parse(srcText);
                    document.getElementById('proBody').scrollTop = 99999;
                } else if (d.type === 'done') {
                    el.innerHTML = marked.parse(srcText);
                    // Append the facts to the transcript entry so CON and judge see them
                    if (srcText.trim() && transcriptIdx >= 0 && transcriptIdx < transcript.length) {
                        transcript[transcriptIdx].text += '\n\n' + srcText.trim();
                    }
                } else if (d.type === 'error') {
                    el.innerHTML = '';
                }
            }
        }
    } catch {
        if (el) el.innerHTML = '';
    }
}

function callConRespond(userText, turnType) {
    setStatus('con', 'CON is responding…');
    if (abortCtrl) abortCtrl.abort();
    abortCtrl = new AbortController();

    fetch('/con_respond', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            question, round: currentRound,
            user_text: userText, turn_type: turnType,
            transcript,
        }),
        signal: abortCtrl.signal,
    }).then(resp => {
        const reader  = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        function read() {
            reader.read().then(({ done, value }) => {
                if (done) return;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith('data: ')) continue;
                    let d; try { d = JSON.parse(line.slice(6)); } catch { continue; }
                    handleConEvent(d);
                }
                read();
            }).catch(err => {
                if (err.name !== 'AbortError' && !judging) {
                    setStatus('idle', 'Connection error');
                    show('resetBtn');
                }
            });
        }
        read();
    }).catch(err => {
        if (err.name !== 'AbortError' && !judging) {
            setStatus('idle', 'Connection error');
            show('resetBtn');
        }
    });
}

function handleConEvent(d) {
    if (judging) return;
    switch (d.type) {
        case 'turn_start': {
            currentText = '';
            const body = document.getElementById('conBody');
            const ph = body.querySelector('.placeholder');
            if (ph) ph.remove();
            const card = document.createElement('div');
            card.className = 'turn-card con-card active';
            card.innerHTML =
                '<div class="card-header">'
              + '<span class="round-tag">R' + d.round + '</span>'
              + '<span class="type-tag ' + d.turn_type + '">' + d.turn_type + '</span>'
              + '</div>'
              + '<div class="card-body"><div class="card-waiting">Composing'
              + '<div class="dot-anim"><span>.</span><span>.</span><span>.</span></div>'
              + '</div></div>';
            body.appendChild(card);
            body.scrollTop = body.scrollHeight;
            currentCard = card;
            const verb = d.turn_type === 'rebuttal' ? 'Rebutting your point…' : 'Making CON argument…';
            setStatus('con', verb);
            setProgress(d.turn_type === 'rebuttal' ? 2 : 3, 4);
            break;
        }
        case 'chunk':
            if (!currentCard) break;
            currentText += d.text;
            currentCard.querySelector('.card-body').innerHTML =
                marked.parse(currentText) + '<span style="opacity:0.5">▍</span>';
            document.getElementById('conBody').scrollTop = 99999;
            break;

        case 'turn_end':
            if (currentCard) {
                currentCard.querySelector('.card-body').innerHTML = marked.parse(currentText);
                currentCard.classList.remove('active');
                transcript.push({
                    round: d.round, side: 'con', turn_type: d.turn_type, text: d.text
                });
                if (d.turn_type === 'argument') latestConArg = d.text;
                currentCard = null; currentText = '';
            }
            break;

        case 'await_user':
            setProgress(3, 4);
            showUserInput('rebuttal');
            break;

        case 'round_done':
            setProgress(4, 4);
            setStatus('done', 'Round ' + currentRound + ' complete');
            show('resetBtn');
            // Show Next Round button via judgeBtn area — reuse judgeBtn + add nextBtn
            document.getElementById('judgeBtn').textContent = 'Stop \u0026 Judge';
            show('judgeBtn');
            // Add next round button dynamically
            let nb = document.getElementById('nextRoundBtn');
            if (!nb) {
                nb = document.createElement('button');
                nb.id = 'nextRoundBtn';
                nb.className = 'btn btn-primary';
                nb.textContent = 'Next Round (' + (currentRound + 1) + ')';
                nb.onclick = function() {
                    nb.classList.add('hidden');
                    hide('resetBtn');
                    beginRound();
                };
                document.getElementById('controlsBar').appendChild(nb);
            } else {
                nb.textContent = 'Next Round (' + (currentRound + 1) + ')';
                nb.classList.remove('hidden');
            }
            appState = 'idle';
            break;

        case 'error':
            document.getElementById('conBody').innerHTML +=
                '<div class="error-msg">Error: ' + escHtml(d.message) + '</div>';
            setStatus('idle', 'Error');
            show('resetBtn');
            break;
    }
}

// ── Suggest ───────────────────────────────────────────────────────────────────
async function suggestPoint() {
    if (suggesting) return;
    suggesting = true;
    const turnType = appState === 'await_user_arg' ? 'argument' : 'rebuttal';
    const textarea = document.getElementById('userTextarea');
    setBtn('suggestBtn', false, 'Generating…');
    setBtn('submitBtn',  false, 'Submit ↵');
    textarea.value = '';
    textarea.classList.add('suggesting');

    suggestCtrl = new AbortController();
    try {
        const resp = await fetch('/suggest', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question, round: currentRound,
                turn_type: turnType, con_text: latestConArg, transcript,
            }),
            signal: suggestCtrl.signal,
        });
        const reader  = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n'); buffer = lines.pop();
            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                let d; try { d = JSON.parse(line.slice(6)); } catch { continue; }
                if (d.type === 'chunk') {
                    textarea.value += d.text;
                    textarea.scrollTop = textarea.scrollHeight;
                } else if (d.type === 'done' || d.type === 'error') {
                    break;
                }
            }
        }
    } catch (e) { /* aborted or error */ }

    suggesting = false;
    textarea.classList.remove('suggesting');
    setBtn('suggestBtn', true, '💡 Suggest');
    setBtn('submitBtn',  true, 'Submit ↵');
    textarea.focus();
}

// ── Judge ─────────────────────────────────────────────────────────────────────
function stopAndJudge() {
    if (judging) return;
    judging = true;
    if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
    document.getElementById('userInputArea').classList.add('hidden');
    hide('judgeBtn'); hide('nextRoundBtn');
    show('resetBtn');
    setBtn('startBtn', true, 'Start Debate');
    if (transcript.length === 0) {
        alert('No complete arguments yet.');
        judging = false; return;
    }
    runJudge();
}

async function runJudge() {
    const myVer = ++judgeVer;
    setStatus('idle', 'Judging…');
    document.getElementById('verdictOverlay').classList.remove('hidden');
    document.getElementById('verdictWinner').className = 'verdict-winner pending';
    document.getElementById('verdictWinner').textContent = 'Deliberating…';
    document.getElementById('verdictBody').innerHTML =
        '<div class="card-waiting">Analysing the debate'
      + '<div class="dot-anim"><span>.</span><span>.</span><span>.</span></div></div>';

    let judgeText = '';
    let sseBuffer = '';
    try {
        const resp = await fetch('/judge', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, transcript }),
        });
        if (myVer !== judgeVer) return;
        const reader  = resp.body.getReader();
        const decoder = new TextDecoder();
        while (true) {
            const { done, value } = await reader.read();
            if (myVer !== judgeVer) { reader.cancel(); return; }
            if (done) break;
            sseBuffer += decoder.decode(value, { stream: true });
            const lines = sseBuffer.split('\n'); sseBuffer = lines.pop();
            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                let d; try { d = JSON.parse(line.slice(6)); } catch { continue; }
                if (d.type === 'winner') {
                    currentWinner = d.winner;
                    const wEl = document.getElementById('verdictWinner');
                    wEl.className = 'verdict-winner ' + (d.winner || 'none');
                    wEl.textContent = d.winner === 'pro' ? '🏆 PRO Wins — You Win!' :
                                      d.winner === 'con' ? '🏆 CON Wins — AI Wins' : 'No Clear Winner';
                    document.getElementById('verdictBody').innerHTML = '';
                } else if (d.type === 'chunk') {
                    judgeText += d.text;
                    document.getElementById('verdictBody').innerHTML = marked.parse(judgeText);
                } else if (d.type === 'done') {
                    currentVerdictText = judgeText;
                    debateHistory.push({
                        question, rounds: currentRound,
                        winnerClass: currentWinner, verdictText: currentVerdictText,
                        transcript: [...transcript],
                    });
                    show('historyBtn');
                } else if (d.type === 'error') {
                    document.getElementById('verdictBody').innerHTML =
                        '<div class="error-msg">Error: ' + escHtml(d.message) + '</div>';
                }
            }
        }
    } catch (err) {
        if (myVer !== judgeVer) return;
        document.getElementById('verdictBody').innerHTML =
            '<div class="error-msg">Error: ' + escHtml(err.message) + '</div>';
    }
}

function reJudge() { runJudge(); }

async function downloadPdf() {
    const btn = document.querySelector('.btn-pdf');
    const orig = btn.textContent;
    btn.textContent = 'Generating…'; btn.disabled = true;
    try {
        const resp = await fetch('/generate_pdf', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question, rounds: currentRound,
                winner: currentWinner, verdictText: currentVerdictText,
                transcript,
            }),
        });
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            alert('PDF error: ' + (err.error || resp.statusText));
            return;
        }
        const blob = await resp.blob();
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href     = url;
        a.download = (question.slice(0, 40) || 'debate') + '.pdf';
        document.body.appendChild(a); a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    } catch (e) {
        alert('PDF error: ' + e.message);
    } finally {
        btn.textContent = orig; btn.disabled = false;
    }
}

function resetDebate() {
    judging = false;
    if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
    if (suggestCtrl) { suggestCtrl.abort(); suggestCtrl = null; }
    suggesting = false;
    appState = 'idle';
    currentRound = 0; transcript = []; latestConArg = '';
    document.getElementById('proBody').innerHTML = '<div class="placeholder">Your arguments will appear here…</div>';
    document.getElementById('conBody').innerHTML = '<div class="placeholder">CON arguments will appear here…</div>';
    document.getElementById('verdictOverlay').classList.add('hidden');
    document.getElementById('controlsBar').classList.add('hidden');
    document.getElementById('arena').classList.add('hidden');
    document.getElementById('userInputArea').classList.add('hidden');
    setProgress(0, 4);
    setStatus('idle', 'Ready');
    hide('judgeBtn'); hide('resetBtn');
    const nb = document.getElementById('nextRoundBtn');
    if (nb) nb.classList.add('hidden');
    setBtn('startBtn', true, 'Start Debate');
    document.getElementById('question').focus();
}

// ── Email ─────────────────────────────────────────────────────────────────────
function showEmailModal(idx) {
    emailTargetIdx = idx;
    const q = idx >= 0 ? debateHistory[idx].question : question;
    document.getElementById('emailDesc').textContent = q.length > 65 ? q.slice(0,62)+'…' : q;
    document.getElementById('emailFrom').value    = localStorage.getItem('hvai_smtp_user') || '';
    document.getElementById('emailAppPass').value = localStorage.getItem('hvai_smtp_pass') || '';
    document.getElementById('emailTo').value      = '';
    const st = document.getElementById('emailStatus');
    st.textContent = ''; st.className = 'email-status';
    setBtn('emailSendBtn', true, 'Send');
    document.getElementById('emailOverlay').classList.remove('hidden');
    setTimeout(() => {
        const f = document.getElementById('emailFrom').value ? 'emailTo' : 'emailFrom';
        document.getElementById(f).focus();
    }, 60);
}
function hideEmailModal() { document.getElementById('emailOverlay').classList.add('hidden'); }

async function doSendEmail() {
    const fromEmail = document.getElementById('emailFrom').value.trim();
    const appPass   = document.getElementById('emailAppPass').value.trim();
    const toEmail   = document.getElementById('emailTo').value.trim();
    const remember  = document.getElementById('emailRemember').checked;
    const st        = document.getElementById('emailStatus');
    if (!fromEmail || !appPass || !toEmail) {
        st.textContent = 'Please fill in all three fields.'; st.className = 'email-status err'; return;
    }
    if (remember) {
        localStorage.setItem('hvai_smtp_user', fromEmail);
        localStorage.setItem('hvai_smtp_pass', appPass);
    } else {
        localStorage.removeItem('hvai_smtp_user');
        localStorage.removeItem('hvai_smtp_pass');
    }
    let payload;
    if (emailTargetIdx >= 0) {
        const e = debateHistory[emailTargetIdx];
        payload = { smtp_user: fromEmail, smtp_pass: appPass, to_email: toEmail,
                    question: e.question, rounds: e.rounds, winnerClass: e.winnerClass,
                    verdictText: e.verdictText, transcript: e.transcript };
    } else {
        payload = { smtp_user: fromEmail, smtp_pass: appPass, to_email: toEmail,
                    question, rounds: currentRound, winnerClass: currentWinner,
                    verdictText: currentVerdictText, transcript: [...transcript] };
    }
    setBtn('emailSendBtn', false, 'Sending…');
    st.textContent = ''; st.className = 'email-status';
    try {
        const resp = await fetch('/send_email', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (data.ok) {
            st.textContent = '✓ Sent successfully!'; st.className = 'email-status ok';
            setBtn('emailSendBtn', true, 'Send');
            setTimeout(hideEmailModal, 1800);
        } else {
            st.textContent = data.error || 'Send failed.'; st.className = 'email-status err';
            setBtn('emailSendBtn', true, 'Send');
        }
    } catch (err) {
        st.textContent = 'Network error: ' + err.message; st.className = 'email-status err';
        setBtn('emailSendBtn', true, 'Send');
    }
}

// ── History ───────────────────────────────────────────────────────────────────
function showHistory() {
    const body = document.getElementById('historyBody');
    if (debateHistory.length === 0) {
        body.innerHTML = '<div class="history-empty">No debates yet.</div>';
    } else {
        body.innerHTML = debateHistory.slice().reverse().map((e, ri) => {
            const idx = debateHistory.length - 1 - ri;
            const wc  = e.winnerClass;
            const wl  = wc === 'pro' ? '🏆 You Won' : wc === 'con' ? '🏆 AI Won' : 'No verdict';
            return `<div class="hist-entry">
              <div class="hist-header" onclick="toggleHist(${idx})">
                <div>
                  <div class="hist-q">${escHtml(e.question)}</div>
                  <div style="font-size:0.65rem;color:#555;margin-top:2px">${e.rounds} round${e.rounds!==1?'s':''}</div>
                  <div class="hist-winner ${wc}">${wl}</div>
                </div>
              </div>
              <div class="hist-body" id="hb-${idx}">
                <div class="hist-verdict">${marked.parse(e.verdictText||'')}</div>
                <div class="hist-actions">
                  <button class="btn btn-email" style="font-size:0.72rem;padding:5px 12px"
                          onclick="showEmailModal(${idx});hideHistory()">Email</button>
                </div>
              </div>
            </div>`;
        }).join('');
    }
    document.getElementById('historyOverlay').classList.remove('hidden');
}
function hideHistory() { document.getElementById('historyOverlay').classList.add('hidden'); }
function toggleHist(idx) { document.getElementById('hb-'+idx)?.classList.toggle('open'); }

// ── Helpers ───────────────────────────────────────────────────────────────────
function addSep(bodyId) {
    const sep = document.createElement('div');
    sep.className = 'round-sep';
    sep.textContent = '— Round ' + currentRound + ' —';
    document.getElementById(bodyId).appendChild(sep);
}
function setProgress(done, total) {
    document.getElementById('progressFill').style.width =
        (total > 0 ? Math.round(done / total * 100) : 0) + '%';
}
function setStatus(cls, text) {
    const el = document.getElementById('ctrlStatus');
    el.className = 'ctrl-status ' + cls;
    el.textContent = text;
}
function setBtn(id, enabled, text) {
    const el = document.getElementById(id);
    if (!el) return;
    el.disabled = !enabled;
    if (text !== undefined) el.textContent = text;
}
function show(id) { document.getElementById(id)?.classList.remove('hidden'); }
function hide(id) { document.getElementById(id)?.classList.add('hidden'); }
function escHtml(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
</script>
</body>
</html>
"""

# ── Launch ────────────────────────────────────────────────────────────────────

def _launch_chrome(url):
    time.sleep(1.5)
    chrome_paths = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expanduser(r"~\AppData\Local\Google\Chrome\Application\chrome.exe"),
    ]
    for exe in chrome_paths:
        if os.path.exists(exe):
            webbrowser.register("chrome", None, webbrowser.BackgroundBrowser(exe))
            webbrowser.get("chrome").open(url)
            return
    webbrowser.open(url)

if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n[!] WARNING: ANTHROPIC_API_KEY is not set.")
        print("    Set it with:  set ANTHROPIC_API_KEY=your-key-here\n")
    port = int(os.environ.get("PORT", 5002))
    url  = f"http://localhost:{port}"
    print(f"[*] Starting Human vs AI Debate Arena on {url}")
    if not os.environ.get("PORT"):
        threading.Thread(target=_launch_chrome, args=(url,), daemon=True).start()
    app.run(debug=False, port=port, threaded=True)
