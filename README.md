# 🤝 Fair Client Selection in Federated Learning

### Enhancing Fairness in Collaborative AI Systems

> Research conducted at **Inria Saclay · Comète team · École Polytechnique (X)**  
> Published at **DATA 2025 — International Conference on Data Science, Technology & Applications · Bilbao, Spain 🇪🇸**  
> Supervised by **Dr. Sami Zhioua** (École Polytechnique) & **Prof. Farah Barika Ktata** (ISSAT Sousse)

---

## 🔍 Problem

Traditional federated learning algorithms optimize for global model accuracy — but systematically disadvantage underrepresented demographic groups. Clients from minority groups (by education, income level, or demographics) contribute less to the global model, amplifying bias at scale.

In sensitive domains like **healthcare diagnostics**, this can directly harm the people who need accurate predictions the most.

---

## 💡 Solution

An **epsilon-greedy client selection algorithm** that balances:
- **Exploration** → actively includes underrepresented clients to promote fairness
- **Exploitation** → maintains high global model performance

This ensures equitable participation across demographic groups **without sacrificing accuracy**.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Accuracy** | 81.8% (CI: 0.814 – 0.822) |
| **Statistical Parity Difference (SPD)** | 0.149 (CI: 0.105 – 0.193) |
| **Validation scenarios** | 10+ case studies |
| **Key finding** | Fairness and performance are **not** in conflict |

> The fairness-driven selection process successfully **reduced bias while improving accuracy** — demonstrating that prioritizing fairness can complement, rather than hinder, overall model performance.

---

## 🏗️ Architecture

```
fair-client-selection-federated-learning/
├── server.py                      # Federated learning server (base)
├── server_ABSspd.py               # Server with ABS fairness strategy & SPD tracking
├── clientACS.py                   # Client — ACS dataset
├── incomeACS.py                   # Client — Income ACS dataset
├── Adult_ClientByEducation.py     # Client — Adult dataset by education group
├── run_all_clients.py             # Orchestration — launch all clients
├── run_all_clients_income.py      # Orchestration — income-based clients
├── test_client.py                 # Client testing utilities
├── run.sh                         # Shell script to run full simulation
├── fl/                            # Core federated learning logic
├── datasets/                      # Training & evaluation datasets
├── logs/                          # Simulation results & metrics
└── requirements.txt
```

---

## 🔬 Methodology

### Client Selection Strategy
The epsilon-greedy algorithm operates in two modes per round:

```
With probability ε  → EXPLORE : select underrepresented clients (fairness)
With probability 1-ε → EXPLOIT : select best-performing clients (accuracy)
```

### Fairness Metric — Statistical Parity Difference (SPD)
```
SPD = P(ŷ=1 | group=privileged) - P(ŷ=1 | group=unprivileged)
SPD = 0  →  perfect fairness
SPD > 0  →  privileged group benefits more from the model
```

### Datasets Used
- **Adult Census Income** — demographic & income data
- **ACS (American Community Survey)** — education-stratified demographic groups

---

## 🛠️ Stack

```
Python · Flower (flwr) · PyTorch · Scikit-learn
NumPy · Pandas · Matplotlib · Federated Learning
```

---

## 🚀 How to Run

### Prerequisites
```bash
Python 3.9+
pip install -r requirements.txt
```

### Run the federated simulation
```bash
# Option 1 — Shell script (recommended)
bash run.sh

# Option 2 — Manual
# Terminal 1 : start server
python server_ABSspd.py

# Terminal 2 : launch all clients
python run_all_clients.py
```

### Run tests
```bash
python test_client.py
```

---

## 📄 Publication

**"Fair Client Selection in Federated Learning: Enhancing Fairness in Collaborative AI Systems"**  
Ranim Bouzamoucha, Sami Zhioua, Farah Barika Ktata  
*DATA 2025 — International Conference on Data Science, Technology and Applications*  
Bilbao, Spain · 11 pages · Peer-reviewed

🔗 [Read the full paper →]([https://your-researchgate-link-here](https://www.scitepress.org/publishedPapers/2025/133979/pdf/index.html))

---

## 🌍 Real-World Impact

This approach is particularly relevant in **healthcare**, where federated learning models trained on non-representative client populations can produce biased diagnostic predictions — disproportionately affecting minority groups. By enforcing fair client selection, the global model learns from a broader, more representative distribution of patients.

---

## 👩‍💻 Author

**Ranim Bouzamoucha** — AI Engineer & Researcher  
📍 Paris, France  
🔗 [LinkedIn](https://linkedin.com/in/ranim-bouzamoucha)  
📄 [ResearchGate]((https://www.scitepress.org/publishedPapers/2025/133979/pdf/index.html))

---

## 📄 License

MIT License — feel free to use and adapt with attribution.
