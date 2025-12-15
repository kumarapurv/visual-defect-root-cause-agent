from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
import os

def create_manual():
    os.makedirs("data/technical_manuals", exist_ok=True)
    path = "data/technical_manuals/IPC_Standard_SOP.pdf"
    c = canvas.Canvas(path, pagesize=letter)
    width, height = letter

    # Header
    c.setFont("Helvetica-Bold", 24)
    c.drawString(50, height - 50, "KLA-9000: Wafer & PCB Defect Standards")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 70, "Internal Process Control Document - Rev 4.2")
    c.line(50, height - 80, 550, height - 80)

    y = height - 120
    
    # The content that our RAG agent will "retrieve" later
    defects = [
        {
            "title": "1. Open Circuit (Code: OPN-01)",
            "desc": "Discontinuity in the copper trace preventing electrical flow.",
            "cause": "Over-etching during the chemical bath process or photomask contamination.",
            "action": "Check Etch Rate in Tank 4. Inspect photomask for dust particles."
        },
        {
            "title": "2. Short Circuit (Code: SHT-02)",
            "desc": "Unintended connection between two copper traces.",
            "cause": "Under-etching (copper not fully removed) or solder bridging during reflow.",
            "action": "Increase etch duration by 10%. Check reflow temperature profile."
        },
        {
            "title": "3. Mousebite (Code: MSB-03)",
            "desc": "Semi-circular bite marks along the trace edge.",
            "cause": "Excessive acid concentration or bubbles trapped in the photoresist.",
            "action": "Degas the acid bath. Verify photoresist lamination pressure."
        },
        {
            "title": "4. Spurious Copper (Code: SPC-04)",
            "desc": "Isolated islands of copper that should have been etched away.",
            "cause": "Incomplete developing of the photoresist.",
            "action": "Clean developer nozzles. Refresh developer solution."
        },
        {
            "title": "5. Pin-hole (Code: PNH-05)",
            "desc": "Small voids or holes inside a copper pad or trace.",
            "cause": "Outgassing from the substrate or particulate contamination.",
            "action": "Bake PCB prior to plating to remove moisture. Check cleanroom filter status."
        }
    ]

    for d in defects:
        c.setFont("Helvetica-Bold", 14)
        c.setFillColor(colors.darkblue)
        c.drawString(50, y, d["title"])
        y -= 20
        
        c.setFont("Helvetica", 12)
        c.setFillColor(colors.black)
        c.drawString(70, y, f"Description: {d['desc']}")
        y -= 20
        c.drawString(70, y, f"Root Cause: {d['cause']}")
        y -= 20
        c.setFillColor(colors.darkred)
        c.drawString(70, y, f"Recommended Action: {d['action']}")
        y -= 40 # Space between items

    c.save()
    print(f"Manual created at {path}")

if __name__ == "__main__":
    create_manual()