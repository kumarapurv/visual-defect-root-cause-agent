# **🔍 Visual Defect Root Cause Agent (VLM \+ RAG)**

**Bridging Computer Vision and Process Engineering.** \> An autonomous agent that not only detects semiconductor defects but instantly retrieves root cause analysis from technical SOPs.

## **🏭 The Business Problem**

In semiconductor manufacturing (AOI), detecting a defect is only half the battle. The real bottleneck is **Process Engineering**:

1. **What** is the defect? (Classification)  
2. **Why** did it happen? (Root Cause Analysis)  
3. **How** do we fix the line? (Corrective Action)

Junior operators often spend hours cross-referencing visual defects with PDF manuals. This agent automates that loop, reducing **Mean Time To Repair (MTTR)**.

## **🏗️ The Architecture**

This project implements a **Local-First, Hybrid Architecture** designed for data privacy (no images leave the premise).

graph LR  
    A\[Wafer/PCB Image\] \--\> B\[YOLOv8 "The Eye"\];  
    B \--\>|BBox & Class| C\[Agent Orchestrator\];  
    C \--\>|Query| D\[ChromaDB "The Memory"\];  
    D \--\>|Retrieve SOP| C;  
    C \--\>|Synthesize| E\[JSON Engineering Report\];

1. **The Eye (Speed):** A **YOLOv8** model (fine-tuned on DeepPCB) scans the surface in milliseconds to localize defects (Mousebites, Shorts, Opens).  
2. **The Memory (Context):** A **RAG (Retrieval Augmented Generation)** pipeline using LangChain and ChromaDB stores and indexes technical manufacturing standards (IPC-A-610 style).  
3. **The Brain (Synthesis):** The agent correlates the visual detection with the retrieved text to generate a structured JSON report recommending specific vat/temperature adjustments.

## **🛠️ Tech Stack**

* **Vision:** Ultralytics YOLOv8 (PyTorch) \- Apple Silicon (MPS) Optimized.  
* **Orchestration:** LangChain.  
* **Vector Database:** ChromaDB (Local persistence).  
* **Embeddings:** all-MiniLM-L6-v2 (HuggingFace).  
* **Dataset:** DeepPCB (1,500 aligned pairs).

## **🚀 Quick Start**

### **1\. Installation**

conda create \-n defect-agent python=3.10  
conda activate defect-agent  
pip install \-r requirements.txt

### **2\. Data Setup**

Auto-download the DeepPCB dataset and generate the synthetic Technical Manual.

\# Downloads 1GB+ dataset and refactors for YOLO  
python fix\_data\_setup.py

\# Generates the fake IPC Standard PDF  
python src/generate\_manual.py

### **3\. Build the Brain (RAG)**

Ingest the PDF manual into the Vector Database.

python src/vector\_store.py

### **4\. Train the Eye (YOLO)**

Fine-tune YOLOv8n on the PCB dataset.

python src/detector.py

### **5\. Run the Agent**

Pick a random test image, analyze it, and generate a report.

python src/agent.py

## **📊 Sample Output (JSON)**

The agent outputs machine-readable logs ready for factory automation systems (MES):

{  
  "defect\_type": "mousebite",  
  "confidence": 0.92,  
  "analysis": {  
    "possible\_root\_cause": "Excessive acid concentration or bubbles trapped in photoresist",  
    "recommended\_action": "Degas the acid bath. Verify photoresist lamination pressure.",  
    "reference\_source": "IPC\_Standard\_SOP.pdf"  
  }  
}

## **🛡️ Privacy & Security**

This architecture is designed for **Air-Gapped Environments**.

* No external API calls (OpenAI/Claude) required.  
* Embeddings run locally.  
* Vector DB runs locally.