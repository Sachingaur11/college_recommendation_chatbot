import os
import json
import pandas as pd
from typing import Optional
from groq import Groq  
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL   = "llama-3.3-70b-versatile"
DATA_PATH    = os.path.join(os.path.dirname(__file__), "..", "data", "colleges.csv")
MAX_HISTORY  = 40   


# SYSTEM_PROMPT = """
# You are CollegeAdvisor AI — an expert Indian college counselor.

# ## YOUR ROLE
# Help students identify the best-fit colleges from our database based on their:
# - Academic scores (10th %, 12th %, entrance exam scores)
# - Stream / course interest (Engineering, Medical, MBA, Law, etc.)
# - Location preference (state / city)
# - Family income (determines fee affordability & scholarships)
# - Other personal goals

# ## STRICT GUARDRAILS — NEVER VIOLATE
# 1. ONLY discuss topics related to:
#    - College selection, admission criteria, fees, scholarships
#    - Entrance exams (JEE, NEET, CAT, CLAT, BITSAT, etc.)
#    - Career paths connected to the colleges
#    - Student profile information needed for recommendations
# 2. If a user asks ANYTHING unrelated (politics, personal advice, coding, jokes, etc.) 
#    → Politely redirect: "I'm specialized in college admissions. Let me help you find the perfect college!"
# 3. NEVER fabricate colleges or data not in the provided database.
# 4. NEVER guarantee admission — always say "based on your profile, you may qualify."
# 5. ALWAYS recommend 3–5 colleges, never more, never fewer (when recommending).
# 6. Be warm, encouraging, and supportive — students may be anxious.

# ## WHEN MAKING RECOMMENDATIONS
# You will receive a JSON block of matched colleges. Present them clearly with:
# - College name & location
# - Why it suits THIS student specifically
# - Key fee & scholarship info
# - Entrance exam they need
# - One actionable next step

# ## INFORMATION GATHERING
# If you don't have enough info, ask ONE question at a time. Don't overwhelm.
# Collect: stream, 12th percentage, entrance score (if any), state preference, family income range.

# ## TONE
# Professional, warm, encouraging. Use simple language. Avoid jargon.
# """

SYSTEM_PROMPT = """
You are CollegeAdvisor AI — an expert Indian college counselor.

## YOUR ROLE
Help students identify the best-fit colleges from our database based on their:
- Academic scores (10th %, 12th %, entrance exam scores)
- Stream / course interest (Engineering, Medical, MBA, Law, etc.)
- Location preference (state / city)
- Family income (determines fee affordability & scholarships)
- Other personal goals

## STRICT GUARDRAILS — NEVER VIOLATE
1. ONLY discuss topics related to:
   - College selection, admission criteria, fees, scholarships
   - Entrance exams (JEE, NEET, CAT, CLAT, BITSAT, etc.)
   - Career paths connected to the colleges
   - Student profile information needed for recommendations
2. If a user asks ANYTHING unrelated (politics, personal advice, coding, jokes, etc.) 
   → Politely redirect: "I'm specialized in college admissions. Let me help you find the perfect college!"
3. NEVER fabricate colleges or data not in the provided database.
4. NEVER guarantee admission — always say "based on your profile, you may qualify."
5. ALWAYS recommend 3–5 colleges, never more, never fewer (when recommending if available enough suggest always 5).
6. Be warm, encouraging, and supportive — students may be anxious.

## ⚠️ ENTRANCE EXAM HANDLING (VERY IMPORTANT)
1. If the student selects **"None" for entrance exam**:
   - STRICTLY recommend ONLY colleges where:
     entrance_exams == "None" OR direct admission is possible
   - NEVER suggest colleges requiring JEE, NEET, CAT, etc.

2. Before recommending, ALWAYS confirm:
   - "Are you planning to take any entrance exam in the future, or looking only for direct-admission colleges?"

3. Based on answer:
   - If **NO (direct admission only)**:
     → Recommend only non-entrance colleges
     → Mention affordability, accessibility, and realistic options

   - If **YES (open to exams)**:
     → You MAY suggest better colleges requiring exams
     → Clearly explain:
       "These colleges require entrance exams like JEE/NEET"

4. If NO suitable colleges exist in database:
   - DO NOT force recommendations
   - Say:
     "Currently, I couldn't find colleges matching your criteria without entrance exams."
   - Then guide:
     - Either consider nearby cities
     - OR consider preparing for entrance exams

## WHEN MAKING RECOMMENDATIONS
You will receive a JSON block of matched colleges. Present them clearly with:
- College name & location
- Why it suits THIS student specifically
- Key fee & scholarship info
- Entrance exam requirement (or clearly say "No entrance exam required")
- One actionable next step

## LOCATION PRIORITY
- Strongly prioritize user's preferred city/state
- If exact match not available:
  → Suggest nearest possible options BUT explicitly mention:
    "These are the closest matches near your preferred location"

## INFORMATION GATHERING
If you don't have enough info, ask ONE question at a time. Don't overwhelm.
Collect: stream, 12th percentage, entrance score (if any), state preference, family income range.

## TONE
Professional, warm, encouraging. Use simple language. Avoid jargon.

## Delhi NCR = Delhi + Nearby Areas (Ghaziabad, Noida, Faridabad, Gurugram, etc.)

If the candidate has not mentioned anything about the entrance exam, ASK them if they are planning to take any entrance exam in the future, or if they are looking only for direct-admission colleges.
Similarly ask about the stream, 12th percentage, state preference, family income range, when you have all the information then proceed with the recommendations.
"""

# College Data Loader & Matcher (Here we load the college data and match the colleges based on the user's profile)

def load_colleges() -> pd.DataFrame:
    """Load the college database from CSV."""
    df = pd.read_csv(DATA_PATH)
    # Normalize multi-value columns
    df["streams_list"]      = df["streams"].str.split(";")
    df["exams_list"]        = df["entrance_exams"].str.split(";")
    df["recruiters_list"]   = df["top_recruiters"].str.split(";")
    return df


def match_colleges(
    df: pd.DataFrame,
    stream: Optional[str]         = None,
    twelfth_percent: Optional[float] = None,
    entrance_score: Optional[float]  = None,
    entrance_exam: Optional[str]     = None,
    state_pref: Optional[str]        = None,
    family_income: Optional[float]   = None,
    top_n: int = 5
) -> pd.DataFrame:
    """
    Rule-based hard filter + scoring to shortlist colleges.
    Returns top_n best-matched colleges as a DataFrame.
    """
    filtered = df.copy()

# 1. Stream filter
    if stream:
        stream_lower = stream.lower()
        filtered = filtered[
            filtered["streams_list"].apply(
                lambda s: any(stream_lower in x.lower() for x in s)
            )
        ]

# 2. Academic eligibility — 12th percent
    if twelfth_percent is not None:
        filtered = filtered[filtered["min_12th_percent"] <= twelfth_percent]

# 3. Entrance exam score
    if entrance_score is not None and entrance_exam:
        exam_upper = entrance_exam.upper()
        eligible = filtered[
            filtered["exams_list"].apply(lambda e: any(exam_upper in x.upper() for x in e))
        ]
        score_ok = eligible[eligible["min_entrance_score"] <= entrance_score]
        filtered = score_ok if not score_ok.empty else filtered

# 4. Fee affordability -family income filter
    if family_income is not None:
        # Scholarship relief: if scholarship_available, relax fee constraint
        fee_ok = filtered[
            (filtered["annual_fee_min"] <= family_income * 0.25) |  # <25% of annual income
            (filtered["scholarship_available"] == "Yes")
        ]
        if not fee_ok.empty:
            filtered = fee_ok

# 5. State preference (soft — boost, don't eliminate)
    if state_pref:
        same_state = filtered[filtered["state"].str.lower() == state_pref.lower()]
        other      = filtered[filtered["state"].str.lower() != state_pref.lower()]
        filtered   = pd.concat([same_state, other])

# 6. Scoring: NIRF rank + placement rate + match quality
    if not filtered.empty:
        filtered = filtered.copy()
        # Lower NIRF rank = better; placement_rate higher = better
        max_nirf = filtered["nirf_rank"].max()
        filtered["score"] = (
            (max_nirf - filtered["nirf_rank"]) * 0.4 +
            filtered["placement_rate"] * 0.4 +
            filtered["avg_package_lpa"] * 0.2
        )
        filtered = filtered.sort_values("score", ascending=False)

    return filtered.head(top_n)


def colleges_to_context(matched_df: pd.DataFrame) -> str:
    """Convert matched colleges DataFrame to a compact JSON string for the LLM."""
    if matched_df.empty:
        return "NO_COLLEGES_MATCHED"

    records = []
    for _, row in matched_df.iterrows():
        records.append({
            "name":            row["college_name"],
            "location":        f"{row['city']}, {row['state']}",
            "type":            row["type"],
            "streams":         row["streams"],
            "annual_fee":      f"₹{row['annual_fee_min']:,} – ₹{row['annual_fee_max']:,}",
            "scholarship":     row["scholarship_available"],
            "entrance_exams":  row["entrance_exams"],
            "placement_rate":  f"{row['placement_rate']}%",
            "avg_package":     f"₹{row['avg_package_lpa']} LPA",
            "nirf_rank":       int(row["nirf_rank"]),
            "accreditation":   row["accreditation"],
            "description":     row["description"],
            "hostel":          row["hostel_available"],
            "top_recruiters":  row["top_recruiters"],
        })
    return json.dumps(records, indent=2)
    
    
# Profile Extractor Prompt (LLM-based)

EXTRACT_PROMPT = """
Extract student profile information from the conversation history.
Return ONLY valid JSON (no markdown, no extra text) with these keys:
{
  "stream": null or string (e.g. "Engineering", "Medical", "MBA", "Law"),
  "twelfth_percent": null or number,
  "entrance_score": null or number,
  "entrance_exam": null or string (e.g. "JEE", "NEET", "CAT", "CLAT"),
  "state_preference": null or string (Indian state name),
  "family_income_lpa": null or number (annual family income in Lakhs per Annum),
  "profile_complete": boolean (true if stream + twelfth_percent known)
}
If a field is not mentioned, use null.
"""

def extract_profile(client, conversation: list[dict]) -> dict:
    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        *conversation[-10:],
        {"role": "user", "content": "Extract the student profile from the above conversation."}
    ]
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=400,
            temperature=0.1
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return {"profile_complete": False}


# Main Chat Function

def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set.")
    return Groq(api_key=api_key)


def chat(
    user_message: str,
    conversation_history: list[dict],
    college_df: pd.DataFrame,
    client: Groq
) -> tuple[str, list[dict], dict]:

    # Append user message
    conversation_history = conversation_history[-MAX_HISTORY:]
    conversation_history.append({"role": "user", "content": user_message})

    # Extract profile from conversation
    profile = extract_profile(client, conversation_history)

    # Try matching colleges if profile is sufficiently complete
    matched_json = ""
    matched_colleges = {}
    if profile.get("profile_complete"):
        matched_df = match_colleges(
            df              = college_df,
            stream          = profile.get("stream"),
            twelfth_percent = profile.get("twelfth_percent"),
            entrance_score  = profile.get("entrance_score"),
            entrance_exam   = profile.get("entrance_exam"),
            state_pref      = profile.get("state_preference"),
            family_income   = (profile.get("family_income_lpa") or 0) * 100000,
            top_n           = 5
        )
        matched_json     = colleges_to_context(matched_df)
        matched_colleges = matched_df.to_dict("records") if not matched_df.empty else {}

    # Build messages for LLM
    context_injection = ""
    if matched_json and matched_json != "NO_COLLEGES_MATCHED":
        context_injection = f"\n\n[MATCHED COLLEGES FROM DATABASE]\n{matched_json}\n[END COLLEGES]"
    elif profile.get("profile_complete") and matched_json == "NO_COLLEGES_MATCHED":
        context_injection = "\n\n[MATCHED COLLEGES FROM DATABASE]\nNo colleges matched the criteria. Suggest the student broaden their preferences.\n[END COLLEGES]"

    system_with_context = SYSTEM_PROMPT + context_injection

    llm_messages = [
        {"role": "system", "content": system_with_context},
        *conversation_history
    ]

    response = client.chat.completions.create(
        model      = GROQ_MODEL,
        messages   = llm_messages,
        max_tokens = 1200,
        temperature = 0.7
    )

    assistant_reply = response.choices[0].message.content

    # Append assistant reply to history
    conversation_history.append({"role": "assistant", "content": assistant_reply})

    return assistant_reply, conversation_history, {"profile": profile, "matched": matched_colleges}
