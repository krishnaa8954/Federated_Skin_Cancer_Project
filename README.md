# Federated Deep Learning for Explainable Skin Cancer Detection and Classification
**GLA University, Mathura — Department of Computer Engineering & Applications**  
**B.Tech (CSE) Final Year Project (Session 2026-27) | Group No. 274**

## Team Members
1. Saksham Gupta (P-51/23150001934)
2. Aryan Bhadauria (Y-15/2315000456)
3. Krishna Kumar (M-38/2315001189)
4. Ayush Shivhare (P-18/2315000564)
5. Jatin Singh (AD-28/23150001020)

**Supervisor:** Dr. Palvi Sharma

---

## Quick Setup & Execution Guide (For 40% Evaluation Demo)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Federated Learning Simulation (CLI)
```bash
python src/train_federated.py
```
*(Automatically uses HAM10000 dataset if placed in `data/HAM10000/`, or falls back to built-in synthetic dermoscopic generator so your demo runs immediately without errors).*

### Step 3: Launch the Interactive Web Application
```bash
streamlit run app.py
```

### Optional: Run Distributed Flower (`flwr`) Server & Clients
Terminal 1 (Central Server):
```bash
python src/flower_server.py
```
Terminal 2 (Hospital Client 1):
```bash
python src/flower_client.py 0
```
Terminal 3 (Hospital Client 2):
```bash
python src/flower_client.py 1
```
