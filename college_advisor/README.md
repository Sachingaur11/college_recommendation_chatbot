# 🎓 CollegeAdvisor AI (KollegeApply)

> An intelligent chatbot that recommends the top 3–5 Indian colleges tailored to a student's academic profile, location, and financial background.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **LLM-Powered** | Groq LLaMA 3.3-70B |
| **Chat History** | Full conversation retained per session |
| **Guardrails** | Strict topic enforcement — stays on-topic always |
| **Smart Matching** | Rule-based filtering + LLM synthesis |
| **50 Colleges** | Engineering, Medical, MBA, Law — all streams |
| **Profile Extraction** | Auto-extracts student profile from conversation |
| **Quick Chips** | One-click stream starters (Engg / Medical / MBA / Law) |
| **Beautiful UI** | Glassmorphism dark theme, fully responsive |

---

## Quick Start

### 1. Get a Free Groq API Key
Sign up (free) → Create API Key → Copy it (https://console.groq.com/keys)

### 2. Install & Run

```bash
cd college_advisor

# Install dependencies
pip install -r requirements.txt

# Set your API key:

# Way 1 — Environment variable
export GROQ_API_KEY=gsk_your_key_here       # Mac/Linux
set GROQ_API_KEY=gsk_your_key_here          # Windows CMD
$env:GROQ_API_KEY="gsk_your_key_here"       # Windows PowerShell

# Way 2 — use the .env file


# Launch!
streamlit run app.py
```

3. Open `http://localhost:8501` in your browser
4. Paste your API key in the sidebar → click **Connect**
5. Start chatting! 

---



## Project Structure

```
college_advisor/
│
├── app.py                    ← Streamlit UI (run this)
├── requirements.txt          ← Python dependencies
├── .env.example              ← API key template
│
├── src/
│   ├── __init__.py - (empty for package and future modules)
│   └── chatbot_engine.py     ← Core logic: LLM + matching + guardrails
│
└── data/
    └── colleges.csv          ← 50 college database (You can use and add your own data)
```

---

## Architecture

```
User Message
     │
     ▼
┌─────────────────────┐
│  Chat History       │  ← Full conversation retained in st.session_state
│  (last 20 messages) │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Profile Extractor  │  ← LLM extracts: stream, %, score, state, income
│  (LLM call #1)      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  College Matcher    │  ← pandas filter + scoring (NIRF + placement)
│  (Rule-based)       │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  LLM Synthesizer    │  ← Injects matched colleges → generates warm reply
│  (LLM call #2)      │    with guardrails enforced via system prompt
└─────────┬───────────┘
          │
          ▼
     Bot Reply
```

---

## Guardrails

The chatbot is hard-restricted to only discuss:
- College recommendations & selection criteria
- Entrance exams (JEE, NEET, CAT, CLAT, BITSAT, etc.)
- Fees, scholarships, hostel, placements
- Student academic profile collection
- Career paths related to colleges

**Any off-topic query** (politics, coding help, jokes, etc.) gets redirected with a friendly message.

---

## College Database

The `data/colleges.csv` includes 50 colleges across:

| Stream | Colleges Included |
|---|---|
| Engineering | IITs, NITs, BITS, VIT, IIIT, Thapar, Manipal + more |
| Medical | AIIMS (Delhi, Bhopal), JIPMER, CMC, KMC + more |
| MBA | IIMs (A/B/C), XLRI, FMS, MDI, NMIMS + more |
| Law | NLUs, GNLU, Symbiosis, O.P. Jindal + more |

### Adding/Editing Colleges
Just edit `data/colleges.csv` with Excel or Google Sheets. The columns are:

```
college_id, college_name, location, state, city, type, streams,
min_10th_percent, min_12th_percent, min_entrance_score, entrance_exams,
annual_fee_min, annual_fee_max, family_income_limit, scholarship_available,
hostel_available, placement_rate, avg_package_lpa, top_recruiters,
nirf_rank, accreditation, seats_available, mode, special_programs, description
```

## Configuration

| Variable | Location | Purpose |
|---|---|---|
| `GROQ_MODEL` | `chatbot_engine.py` | Change LLM model |
| `MAX_HISTORY` | `chatbot_engine.py` | Messages to retain (default: 20) |
| `top_n` | `match_colleges()` | Colleges to recommend (default: 5) |
| `SYSTEM_PROMPT` | `chatbot_engine.py` | Edit guardrails or persona |


