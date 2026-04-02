import os
import json
import pandas as pd
from typing import Optional
from groq import Groq
from dotenv import load_dotenv

# ── NEW: Tavily import 
try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print("[WARN] tavily-python not installed. Run: pip install tavily-python")


load_dotenv()

GROQ_MODEL   = "llama-3.3-70b-versatile"
DATA_PATH    = os.path.join(os.path.dirname(__file__), "..", "data", "colleges.csv")
MAX_HISTORY  = 40

# Minimum static matches before Tavily fallback kicks in
TAVILY_FALLBACK_THRESHOLD = 3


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
If the student selects **"None" for entrance exam**: 
- STRICTLY recommend ONLY colleges where: entrance_exams == "None" OR direct admission is possible 
- NEVER suggest colleges requiring JEE, NEET, CAT, etc.
If the candidate has not mentioned anything about the entrance exam (never suggest any IIT, NIT, AIIMS, etc.), 
Do not ask them if they are planning to take any entrance exam in the future, or if they are looking only for direct-admission colleges. 
Most users are not targeting top-tier institutions and have not taken entrance exams.
Only provide fallbacks (like suggesting entrance exams) when absolutely no valid options exist.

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

## Delhi NCR = Nearby Areas of Delhi (Ghaziabad, Noida, Faridabad, Gurugram, etc.), exclude Delhi city.


Similarly ask about the stream, 12th percentage, state preference, family income range, when you have all the information then proceed with the recommendations.
"""

# ── College Data Loader & Matcher ──────────────────────────────────────────

def load_colleges() -> pd.DataFrame:
    """Load the college database from CSV."""
    df = pd.read_csv(DATA_PATH)
    df["streams_list"]    = df["streams"].str.split(";")
    df["exams_list"]      = df["entrance_exams"].str.split(";")
    df["recruiters_list"] = df["top_recruiters"].str.split(";")
    return df


def match_colleges(
    df: pd.DataFrame,
    stream: Optional[str]            = None,
    twelfth_percent: Optional[float] = None,
    entrance_score: Optional[float]  = None,
    entrance_exam: Optional[str]     = None,
    state_pref: Optional[str]        = None,
    family_income: Optional[float]   = None,
    top_n: int = 5
) -> pd.DataFrame:
    """Rule-based hard filter + scoring to shortlist colleges."""
    filtered = df.copy()

    if stream:
        stream_lower = stream.lower()
        filtered = filtered[
            filtered["streams_list"].apply(
                lambda s: any(stream_lower in x.lower() for x in s)
            )
        ]

    if twelfth_percent is not None:
        filtered = filtered[filtered["min_12th_percent"] <= twelfth_percent]

    if entrance_score is not None and entrance_exam:
        exam_upper = entrance_exam.upper()
        eligible   = filtered[
            filtered["exams_list"].apply(lambda e: any(exam_upper in x.upper() for x in e))
        ]
        score_ok   = eligible[eligible["min_entrance_score"] <= entrance_score]
        filtered   = score_ok if not score_ok.empty else filtered

    if family_income is not None:
        fee_ok = filtered[
            (filtered["annual_fee_min"] <= family_income * 0.25) |
            (filtered["scholarship_available"] == "Yes")
        ]
        if not fee_ok.empty:
            filtered = fee_ok

    if state_pref:
        same_state = filtered[filtered["state"].str.lower() == state_pref.lower()]
        other      = filtered[filtered["state"].str.lower() != state_pref.lower()]
        filtered   = pd.concat([same_state, other])

    if not filtered.empty:
        filtered       = filtered.copy()
        max_nirf       = filtered["nirf_rank"].max()
        filtered["score"] = (
            (max_nirf - filtered["nirf_rank"]) * 0.4 +
            filtered["placement_rate"]          * 0.4 +
            filtered["avg_package_lpa"]         * 0.2
        )
        filtered = filtered.sort_values("score", ascending=False)

    return filtered.head(top_n)


def colleges_to_context(matched_df: pd.DataFrame) -> str:
    """Convert matched colleges DataFrame to compact JSON for the LLM."""
    if matched_df.empty:
        return "NO_COLLEGES_MATCHED"

    records = []
    for _, row in matched_df.iterrows():
        records.append({
            "name":           row["college_name"],
            "location":       f"{row['city']}, {row['state']}",
            "type":           row["type"],
            "streams":        row["streams"],
            "annual_fee":     f"₹{row['annual_fee_min']:,} – ₹{row['annual_fee_max']:,}",
            "scholarship":    row["scholarship_available"],
            "entrance_exams": row["entrance_exams"],
            "placement_rate": f"{row['placement_rate']}%",
            "avg_package":    f"₹{row['avg_package_lpa']} LPA",
            "nirf_rank":      int(row["nirf_rank"]),
            "accreditation":  row["accreditation"],
            "description":    row["description"],
            "hostel":         row["hostel_available"],
            "top_recruiters": row["top_recruiters"],
        })
    return json.dumps(records, indent=2)


# ── NEW: Tavily Fallback ────────────────────────────────────────────────────

def _build_tavily_query(profile: dict) -> str:
    """
    Construct a targeted search query from the student profile.
    Keeps it specific enough to surface real, relevant colleges.
    """
    parts = []

    stream    = profile.get("stream")
    state     = profile.get("state_preference")
    exam      = profile.get("entrance_exam")
    income    = profile.get("family_income_lpa")
    twelfth   = profile.get("twelfth_percent")

    if stream:
        parts.append(f"{stream} colleges")
    else:
        parts.append("colleges")

    if state:
        parts.append(f"in {state}")

    parts.append("India")

    # Direct admission flag
    if not exam or str(exam).lower() in ("none", "null", ""):
        parts.append("direct admission no entrance exam")
    else:
        parts.append(f"{exam} admission")

    if income and income < 5:
        parts.append("low fee affordable")
    elif income and income < 10:
        parts.append("moderate fee")

    if twelfth:
        parts.append(f"{int(twelfth)}% 12th")

    parts.append("admission 2024 2025")

    return " ".join(parts)


# Prompt fed to Groq to parse raw Tavily search text into structured college JSON
TAVILY_PARSE_PROMPT = """
You are a data extraction assistant. Given raw search result text about Indian colleges,
extract structured information for each distinct college mentioned.

Return ONLY a valid JSON array (no markdown, no extra text) where each item has:
{
  "name": "Full college name",
  "location": "City, State",
  "streams": "comma-separated streams e.g. Engineering, MBA",
  "entrance_exams": "e.g. JEE Main, None (direct admission)",
  "annual_fee": "fee range if mentioned, else 'Not specified'",
  "scholarship": "Yes / No / Not specified",
  "description": "1-2 sentence summary",
  "source": "web_search"
}

Rules:
- Extract only real, named colleges. Do NOT invent any.
- If a detail is not mentioned, use "Not specified".
- Max 5 colleges.
- If no colleges can be extracted, return an empty array: []
"""


def tavily_fallback(
    profile: dict,
    client: Groq,
    needed: int = 3
) -> str:
    """
    Query Tavily for colleges matching the profile, then use Groq to parse
    the raw search text into structured JSON matching our college format.

    Returns a JSON string (same shape as colleges_to_context) or "".
    """
    if not TAVILY_AVAILABLE:
        return ""

    tavily_api_key = os.environ.get("TAVILY_API_KEY", "")
    if not tavily_api_key:
        print("[WARN] TAVILY_API_KEY not set — skipping web fallback.")
        return ""

    try:
        tavily  = TavilyClient(api_key=tavily_api_key)
        query   = _build_tavily_query(profile)

        print(f"[Tavily] Searching: {query}")

        results = tavily.search(
            query          = query,
            search_depth   = "advanced",   # deeper = better results
            max_results    = 7,
            include_answer = True,          # Tavily's own summary answer
        )

        # Concatenate all result snippets + the answer for the LLM to parse
        raw_text_parts = []
        if results.get("answer"):
            raw_text_parts.append(results["answer"])
        for r in results.get("results", []):
            raw_text_parts.append(f"Source: {r.get('url','')}\n{r.get('content','')}")

        raw_text = "\n\n---\n\n".join(raw_text_parts)

        if not raw_text.strip():
            return ""

        # Ask Groq to extract structured college data from the raw search text
        parse_response = client.chat.completions.create(
            model    = GROQ_MODEL,
            messages = [
                {"role": "system", "content": TAVILY_PARSE_PROMPT},
                {"role": "user",   "content": f"Extract colleges from this text:\n\n{raw_text[:6000]}"}
            ],
            max_tokens  = 1000,
            temperature = 0.1
        )

        raw_json = parse_response.choices[0].message.content.strip()
        raw_json = raw_json.replace("```json", "").replace("```", "").strip()

        parsed = json.loads(raw_json)

        if not parsed:
            return ""

        print(f"[Tavily] Extracted {len(parsed)} colleges from web.")
        return json.dumps(parsed, indent=2)

    except Exception as e:
        print(f"[Tavily] Fallback failed: {e}")
        return ""


# ── Profile Extractor ───────────────────────────────────────────────────────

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

def extract_profile(client: Groq, conversation: list[dict]) -> dict:
    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        *conversation[-10:],
        {"role": "user", "content": "Extract the student profile from the above conversation."}
    ]
    try:
        response = client.chat.completions.create(
            model       = GROQ_MODEL,
            messages    = messages,
            max_tokens  = 400,
            temperature = 0.1
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return {"profile_complete": False}


# ── Groq Client ─────────────────────────────────────────────────────────────

def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set.")
    return Groq(api_key=api_key)


# ── Main Chat Function (modified) ───────────────────────────────────────────

def chat(
    user_message: str,
    conversation_history: list[dict],
    college_df: pd.DataFrame,
    client: Groq
) -> tuple[str, list[dict], dict]:

    conversation_history = conversation_history[-MAX_HISTORY:]
    conversation_history.append({"role": "user", "content": user_message})

    # Step 1 — Extract profile from conversation
    profile = extract_profile(client, conversation_history)

    matched_json     = ""
    matched_colleges = {}
    tavily_used      = False       # ← track for metadata

    if profile.get("profile_complete"):

        # Step 2 — Query static CSV first
        matched_df = match_colleges(
            df              = college_df,
            stream          = profile.get("stream"),
            twelfth_percent = profile.get("twelfth_percent"),
            entrance_score  = profile.get("entrance_score"),
            entrance_exam   = profile.get("entrance_exam"),
            state_pref      = profile.get("state_preference"),
            family_income   = (profile.get("family_income_lpa") or 0) * 100_000,
            top_n           = 5,
        )

        static_count = len(matched_df)
        # print(f"[Static DB] Matched {static_count} colleges.")
        # print(matched_df)

        # Step 3 — Tavily fallback if static results are below threshold
        if static_count < TAVILY_FALLBACK_THRESHOLD:
            print(f"[Fallback] Static results ({static_count}) below threshold "
                  f"({TAVILY_FALLBACK_THRESHOLD}). Querying Tavily...")

            tavily_json = tavily_fallback(profile, client, needed=TAVILY_FALLBACK_THRESHOLD)
            tavily_used = bool(tavily_json)

            if static_count > 0:
                # Merge: static results first, then web results
                static_json  = colleges_to_context(matched_df)
                static_list  = json.loads(static_json)
                tavily_list  = json.loads(tavily_json) if tavily_json else []
                merged       = static_list + tavily_list
                matched_json = json.dumps(merged, indent=2)
            else:
                # Static returned nothing — use Tavily only
                matched_json = tavily_json if tavily_json else "NO_COLLEGES_MATCHED"

            matched_colleges = matched_df.to_dict("records") if not matched_df.empty else {}

        else:
            # Enough static results — no need for Tavily
            matched_json     = colleges_to_context(matched_df)
            matched_colleges = matched_df.to_dict("records")

    # Step 4 — Build context injection for system prompt
    context_injection = ""

    if matched_json and matched_json != "NO_COLLEGES_MATCHED":
        source_note = " (includes results from live web search)" if tavily_used else ""
        context_injection = (
            f"\n\n[MATCHED COLLEGES FROM DATABASE{source_note}]\n"
            f"{matched_json}\n"
            f"[END COLLEGES]"
        )
        if tavily_used:
            context_injection += (
                "\n\n[IMPORTANT] Some results above came from a live web search. "
                "Present them helpfully but remind the student to verify fees and "
                "admission details directly on the college's official website."
            )
    elif profile.get("profile_complete") and matched_json == "NO_COLLEGES_MATCHED":
        context_injection = (
            "\n\n[MATCHED COLLEGES FROM DATABASE]\n"
            "No colleges matched the criteria even after a web search. "
            "Suggest the student broaden their preferences.\n"
            "[END COLLEGES]"
        )

    # Step 5 — Call Groq LLM
    system_with_context = SYSTEM_PROMPT + context_injection

    llm_messages = [
        {"role": "system", "content": system_with_context},
        *conversation_history,
    ]

    response = client.chat.completions.create(
        model       = GROQ_MODEL,
        messages    = llm_messages,
        max_tokens  = 1200,
        temperature = 0.7,
    )

    assistant_reply = response.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": assistant_reply})

    return (
        assistant_reply,
        conversation_history,
        {
            "profile":      profile,
            "matched":      matched_colleges,
            "tavily_used":  tavily_used,   # ← useful for debugging / analytics
        },
    )