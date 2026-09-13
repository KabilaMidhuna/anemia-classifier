"""
report_generator.py  Generate PDF reports for anemia predictions
"""

import os, io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

W, H = A4

# Color palette
NAVY    = colors.HexColor("#0f172a")
TEAL    = colors.HexColor("#0d9488")
TEAL_LT = colors.HexColor("#ccfbf1")
RED     = colors.HexColor("#ef4444")
AMBER   = colors.HexColor("#f59e0b")
GREEN   = colors.HexColor("#22c55e")
GRAY    = colors.HexColor("#64748b")
LGRAY   = colors.HexColor("#f1f5f9")
WHITE   = colors.white

SEVERITY_COLORS = {
    "Normal":   colors.HexColor("#22c55e"),
    "Mild":     colors.HexColor("#f59e0b"),
    "Moderate": colors.HexColor("#f97316"),
    "Severe":   colors.HexColor("#ef4444"),
}
RISK_COLORS = {
    "Low":    colors.HexColor("#22c55e"),
    "Medium": colors.HexColor("#f59e0b"),
    "High":   colors.HexColor("#ef4444"),
}


def _style(name, **kwargs):
    base = getSampleStyleSheet()
    ns = ParagraphStyle(name, parent=base["Normal"], **kwargs)
    return ns


def generate_report(result: dict, patient_name: str = "Patient") -> bytes:
    """Generate a PDF report and return as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=15*mm, bottomMargin=15*mm)

    story = []
    now   = datetime.now().strftime("%B %d, %Y  %H:%M")

    # Patient profile from result dict
    patient = result.get("patient", {})
    p_name   = patient.get("name",   patient_name) or patient_name
    p_age    = patient.get("age",    "")
    p_gender = patient.get("gender", "")
    p_blood  = patient.get("blood",  "")

    # Header
    title_style = _style("Title", fontSize=22, textColor=WHITE,
                         fontName="Helvetica-Bold", alignment=TA_CENTER, spaceAfter=4)
    sub_style   = _style("Sub",   fontSize=10, textColor=TEAL_LT,
                         fontName="Helvetica", alignment=TA_CENTER)

    header_data = [
        [Paragraph("Anemia Type Classifier", title_style)],
        [Paragraph("Clinical Diagnostic Report", sub_style)],
        [Paragraph(f"Generated: {now}", sub_style)],
    ]
    header_tbl = Table(header_data, colWidths=[170*mm])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), NAVY),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 12),
        ("RIGHTPADDING",  (0,0), (-1,-1), 12),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 10))

    # ── Patient Info Card ─────────────────────────────────────────
    def section_title(text):
        s = _style(f"sec_{text[:10]}", fontSize=12, textColor=WHITE,
                   fontName="Helvetica-Bold", leftIndent=6)
        t = Table([[Paragraph(text, s)]], colWidths=[170*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), TEAL),
            ("TOPPADDING",    (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
            ("LEFTPADDING",   (0,0), (-1,-1), 10),
            ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ]))
        return t

    cell_n = _style("cdn", fontSize=9, fontName="Helvetica")
    cell_h = _style("cdh", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE)

    story.append(section_title("Patient Information"))
    story.append(Spacer(1, 4))

    pi_label = _style("pil", fontSize=9, fontName="Helvetica-Bold", textColor=GRAY)
    pi_value = _style("piv", fontSize=10, fontName="Helvetica", textColor=NAVY)

    pi_rows = [[
        Paragraph("Name", pi_label),
        Paragraph("Age", pi_label),
        Paragraph("Gender", pi_label),
        Paragraph("Blood Group", pi_label),
    ],[
        Paragraph(p_name   or "-", pi_value),
        Paragraph(str(p_age) + " yrs" if p_age else "-", pi_value),
        Paragraph(p_gender or "-", pi_value),
        Paragraph(p_blood  or "-", pi_value),
    ]]
    pi_tbl = Table(pi_rows, colWidths=[55*mm, 30*mm, 45*mm, 40*mm])
    pi_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), LGRAY),
        ("BACKGROUND",    (0,1), (-1,1), WHITE),
        ("BOX",           (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("INNERGRID",     (0,0), (-1,-1), 0.3, colors.HexColor("#e2e8f0")),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 10),
    ]))
    story.append(pi_tbl)
    story.append(Spacer(1, 10))

    # Summary cards
    anemia_type = result["anemia_type"]
    confidence  = result["confidence"]
    severity    = result["severity"]["level"]
    risk_cat    = result["risk"]["category"]
    risk_score  = result["risk"]["score"]

    sev_color  = SEVERITY_COLORS.get(severity, GRAY)
    risk_color = RISK_COLORS.get(risk_cat, GRAY)

    def card(label, value, bg=LGRAY, txt_color=NAVY):
        lbl = _style(f"lbl_{label}", fontSize=8, textColor=GRAY,
                     fontName="Helvetica", alignment=TA_CENTER)
        val = _style(f"val_{label}", fontSize=13, textColor=txt_color,
                     fontName="Helvetica-Bold", alignment=TA_CENTER)
        t = Table([[Paragraph(label, lbl)], [Paragraph(value, val)]], colWidths=[40*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), bg),
            ("TOPPADDING",    (0,0), (-1,-1), 8),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
            ("LEFTPADDING",   (0,0), (-1,-1), 4),
            ("RIGHTPADDING",  (0,0), (-1,-1), 4),
            ("BOX",           (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ]))
        return t

    cards = Table([[
        card("DIAGNOSIS",  anemia_type,      TEAL_LT, TEAL),
        card("CONFIDENCE", f"{confidence}%", LGRAY),
        card("SEVERITY",   severity,         colors.HexColor("#fef9c3") if severity=="Mild" else LGRAY, sev_color),
        card("RISK SCORE", f"{risk_score}/100", LGRAY, risk_color),
    ]], colWidths=[43*mm]*4, hAlign="CENTER")
    cards.setStyle(TableStyle([
        ("LEFTPADDING",  (0,0), (-1,-1), 2),
        ("RIGHTPADDING", (0,0), (-1,-1), 2)
    ]))
    story.append(cards)
    story.append(Spacer(1, 10))

    # Input Data
    story.append(section_title("Input Clinical Data"))
    story.append(Spacer(1, 4))

    inp = result.get("input_data", {})
    feat_labels = {
        "WBC":"WBC (K/uL)", "LYMp":"LYMp (%)", "NEUTp":"NEUTp (%)",
        "LYMn":"LYMn (K/uL)", "NEUTn":"NEUTn (K/uL)", "RBC":"RBC (M/uL)",
        "HGB":"HGB - Hemoglobin (g/dL)", "HCT":"HCT - Hematocrit (%)",
        "MCV":"MCV (fL)", "MCH":"MCH (pg)", "MCHC":"MCHC (g/dL)",
        "PLT":"PLT - Platelets (K/uL)", "PDW":"PDW (fL)", "PCT":"PCT (%)"
    }
    NORMAL_RANGES = {
        "WBC":(4.5,11.0),"LYMp":(20,40),"NEUTp":(50,70),
        "LYMn":(1.0,4.8),"NEUTn":(1.8,7.7),"RBC":(4.5,5.9),
        "HGB":(13,17),"HCT":(38,52),"MCV":(80,100),
        "MCH":(27,33),"MCHC":(32,36),"PLT":(150,400),
        "PDW":(9,17),"PCT":(0.1,0.5)
    }

    data_rows = [[
        Paragraph("Parameter", cell_h),
        Paragraph("Value", cell_h),
        Paragraph("Normal Range", cell_h),
        Paragraph("Status", cell_h),
    ]]
    for feat, label in feat_labels.items():
        val = inp.get(feat, None)
        lo, hi = NORMAL_RANGES.get(feat, (None, None))
        if val is not None and lo is not None:
            if float(val) < lo or float(val) > hi:
                status = "Abnormal"
                sc = colors.HexColor("#fef2f2")
            else:
                status = "Normal"
                sc = colors.HexColor("#f0fdf4")
            nr = f"{lo}-{hi}"
        else:
            status = "-"
            sc = WHITE
            nr = "-"
        data_rows.append([
            Paragraph(label, cell_n),
            Paragraph(str(round(val, 2)) if val is not None else "-", cell_n),
            Paragraph(nr, cell_n),
            Paragraph(status, cell_n),
        ])

    tbl = Table(data_rows, colWidths=[70*mm, 28*mm, 33*mm, 34*mm])
    ts  = TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), TEAL),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LGRAY]),
        ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#cbd5e1")),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
    ])
    for i, row in enumerate(data_rows[1:], 1):
        if "Abnormal" in str(row[3]):
            ts.add("BACKGROUND", (0,i), (-1,i), colors.HexColor("#fef2f2"))
    tbl.setStyle(ts)
    story.append(tbl)
    story.append(Spacer(1, 10))

    # Probability breakdown
    story.append(section_title("Classification Probabilities"))
    story.append(Spacer(1, 4))

    all_p     = result.get("all_probabilities", {})
    prob_rows = [[Paragraph("Anemia Type", cell_h), Paragraph("Probability (%)", cell_h)]]
    for atype, prob in sorted(all_p.items(), key=lambda x: x[1], reverse=True):
        bar = "|" * int(prob / 5) + "." * (20 - int(prob / 5))
        prob_rows.append([
            Paragraph(atype, cell_n),
            Paragraph(f"{prob:.1f}%  {bar}", cell_n)
        ])

    ptbl = Table(prob_rows, colWidths=[80*mm, 90*mm])
    ptbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), TEAL),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LGRAY]),
        ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#cbd5e1")),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
    ]))
    story.append(ptbl)
    story.append(Spacer(1, 10))

    # Key contributing factors
    story.append(section_title("Key Contributing Factors"))
    story.append(Spacer(1, 4))

    expls = result.get("explanations", [])
    if expls:
        exp_rows = [[
            Paragraph("Feature", cell_h),
            Paragraph("Value", cell_h),
            Paragraph("Normal Range", cell_h),
            Paragraph("Direction", cell_h),
            Paragraph("Impact", cell_h),
        ]]
        for e in expls:
            exp_rows.append([
                Paragraph(e["feature"], cell_n),
                Paragraph(str(e["value"]), cell_n),
                Paragraph(e["normal"], cell_n),
                Paragraph(e["direction"], cell_n),
                Paragraph(f"{e['weight']:.1f}", cell_n),
            ])
        etbl = Table(exp_rows, colWidths=[28*mm,28*mm,32*mm,45*mm,22*mm])
        etbl.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0), TEAL),
            ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LGRAY]),
            ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#cbd5e1")),
            ("TOPPADDING",    (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ]))
        story.append(etbl)
    story.append(Spacer(1, 10))

    # Diet suggestions
    story.append(section_title("Diet & Nutritional Recommendations"))
    story.append(Spacer(1, 4))

    diet   = result.get("diet", {})
    body_s = _style("body", fontSize=9, fontName="Helvetica", leading=14)
    bold_s = _style("bold", fontSize=9, fontName="Helvetica-Bold", leading=14)

    story.append(Paragraph(diet.get("summary", ""), body_s))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Recommended Foods:", bold_s))
    for item in diet.get("foods", []):
        story.append(Paragraph(f"  - {item}", body_s))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Foods to Avoid:", bold_s))
    for item in diet.get("avoid", []):
        story.append(Paragraph(f"  - {item}", body_s))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Supplements:", bold_s))
    story.append(Paragraph(f"  {diet.get('supplements','')}", body_s))
    story.append(Spacer(1, 10))

    # Disclaimer

    doc.build(story)
    return buf.getvalue()
