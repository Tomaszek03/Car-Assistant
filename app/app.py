import base64
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.llmClient import LLMClient  # noqa: E402
from src.advanced_rag.advancedRAG import AdvancedRAG, METRIC_NAMES  # noqa: E402


BACKGROUND_IMAGE = Path(__file__).resolve().parent / "assets" / "background.jpg"
LOG_FILE = PROJECT_DIR / "artifacts" / "app_queries.csv"
LOG_FIELDS = [
    "timestamp", "question", "answer", "status", "message", "question_type",
    "criteria", "retrieved_record_ids", "comparison",
    "retrieval_time", "generation_time", "total_time", "error"
]


@st.cache_resource(show_spinner=False)
def load_rag():
    return AdvancedRAG(LLMClient())


def set_background():
    image_css = ""
    if BACKGROUND_IMAGE.exists():
        image = base64.b64encode(BACKGROUND_IMAGE.read_bytes()).decode()
        image_css = f'url("data:image/jpeg;base64,{image}")'

    background = (
        f"linear-gradient(rgba(10, 15, 25, 0.60), rgba(10, 15, 25, 0.75)), {image_css}"
        if image_css
        else "linear-gradient(#18232f, #101820)"
    )

    st.markdown(
        f"""
        <style>
        /* Application background */
        .stApp {{
            background: {background};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        /* Main content container */
        .block-container {{
            max-width: 900px;
            padding: 2rem 2.5rem 3rem 2.5rem;
            margin-top: 2rem;
            margin-bottom: 2rem;
            background: rgba(37, 42, 48, 0.90);
            border-radius: 16px;
            box-shadow: 0 8px 35px rgba(0, 0, 0, 0.35);
        }}

        /* Main title */
        h1 {{
            color: #ffffff !important;
            text-align: center;
            font-weight: 700 !important;
            margin-top: 0 !important;
            margin-bottom: 1.25rem;
        }}

        /* Other headings */
        h2, h3 {{
            color: #ffffff !important;
            font-weight: 650 !important;
        }}

        /* General text */
        .stApp,
        .stApp p,
        .stApp label,
        .stApp span,
        .stApp li,
        .stMarkdown,
        .stMarkdown p,
        .stMarkdown li {{
            color: #f1f3f5;
        }}

        /* Text area */
        .stTextArea textarea {{
            background-color: #343a40 !important;
            color: #ffffff !important;
            border: 1px solid #555e68 !important;
            border-radius: 10px !important;
        }}

        .stTextArea textarea::placeholder {{
            color: #b0b7bf !important;
        }}

        .stTextArea label {{
            color: #ffffff !important;
            font-weight: 600 !important;
        }}

        /* Generate answer button */
        .stButton > button {{
            background-color: #41474f !important;
            color: #ffffff !important;
            border: 1px solid #606873 !important;
            border-radius: 9px !important;
            padding: 0.6rem 1.5rem !important;
            font-size: 1.08rem !important;
            font-weight: 600 !important;
            transition: background-color 0.2s ease;
        }}
        
        .stButton > button p {{
            font-size: 1.08rem !important;
            font-weight: 600 !important;
        }}
        
        .stButton > button:hover {{
            background-color: #555e68 !important;
            color: #ffffff !important;
            border-color: #808b97 !important;
        }}

        /* XAI expandable section */
        [data-testid="stExpander"] {{
            background-color: #343a40;
            border: 1px solid #555e68;
            border-radius: 10px;
        }}

        [data-testid="stExpander"] summary {{
            color: #ffffff !important;
            font-weight: 600;
        }}

        /* Generating animation */
        .generating {{
            font-size: 1.1rem;
            font-weight: 600;
            color: #ffffff !important;
            animation: pulse 1.2s ease-in-out infinite;
        }}

        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.35; }}
        }}
        
        /* Loading Car Assistant indicator */
        div[data-testid="stSpinner"] {{
            display: flex;
            justify-content: center;
            align-items: center;
            width: 100%;
            margin: 1.5rem auto;
        }}
        
        div[data-testid="stSpinner"] p {{
            color: #d7e0e8 !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
        }}
        
        div[data-testid="stSpinner"] svg {{
            color: #9db8ce !important;
        }}
        
        /* Streamlit header */
        header[data-testid="stHeader"] {{
            display: none;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


def question_type(criteria):
    if criteria is None:
        return None
    return "comparison" if "vehicles" in criteria else "recommendation"


def user_message(result):
    """Return (status, message) describing the outcome in plain English."""

    error = result.get("error")

    if error is None:
        if result.get("answer") and result["answer"].strip():
            return "success", None
        return "no_answer", "The assistant could not generate an answer. Please try rephrasing your question."

    if error.startswith("No vehicle records matched"):
        return "no_answer", (
            "No vehicles in the database match the criteria in your question. "
            "Try relaxing some requirements (e.g. year, class or consumption limit)."
        )

    if error.startswith("Vehicle not found"):
        return "no_answer", (
            f"{error}. Please check the model year and model name "
            "(each compared vehicle should start with its model year)."
        )

    return "error", (
        "A technical error occurred while generating the answer. "
        "Make sure the Ollama server is running and the vector database "
        f"has been built. Details: {error}"
    )


def log_query(question, result, status, message):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_FILE.exists()

    criteria = result.get("criteria")
    records = result.get("retrieved_records") or []

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": question,
            "answer": result.get("answer"),
            "status": status,
            "message": message,
            "question_type": question_type(criteria),
            "criteria": json.dumps(criteria, ensure_ascii=False) if criteria is not None else None,
            "retrieved_record_ids": json.dumps([record["id"] for record in records]),
            "comparison": json.dumps(result.get("comparison"), ensure_ascii=False)
            if result.get("comparison") is not None else None,
            "retrieval_time": result.get("retrieval_time"),
            "generation_time": result.get("generation_time"),
            "total_time": result.get("total_time"),
            "error": result.get("error")
        })


def show_details(result):
    criteria = result.get("criteria")
    records = result.get("retrieved_records") or []
    comparison = result.get("comparison")
    q_type = question_type(criteria)

    with st.expander("Why this answer?"):
        if q_type:
            st.markdown(f"**Question type:** {q_type.capitalize()}")

        if q_type == "comparison":
            st.markdown("**Vehicles mentioned in the question:**")
            for vehicle in criteria["vehicles"]:
                st.markdown(f"- {vehicle['text']} (year {vehicle['year']})")
            st.markdown(
                "**Compared metrics:** "
                + ", ".join(METRIC_NAMES.get(m, m) for m in criteria["metrics"])
            )
        elif q_type == "recommendation":
            st.markdown("**Extracted criteria:**")
            if criteria:
                st.json(criteria)
            else:
                st.caption("No specific criteria were detected; semantic search only.")

        if comparison:
            st.markdown("**Comparison results (lower is better):**")
            for item in comparison:
                best = ", ".join(f"Vehicle {i + 1}" for i in item["best_vehicles"])
                st.markdown(f"*{METRIC_NAMES.get(item['metric'], item['metric'])}* — lowest: {best}")
                st.table({
                    "Vehicle": [f"Vehicle {i}" for i in range(1, len(item["values"]) + 1)],
                    "Value": item["values"]
                })

        if records:
            st.markdown(f"**Retrieved records ({len(records)}):**")
            for index, record in enumerate(records, 1):
                text = f"{index}. {record['document']}"
                if record.get("distance") is not None:
                    text += f"  \n_Distance: {record['distance']:.4f}_"
                st.markdown(text)

        times = [
            (label, result.get(key)) for label, key in [
                ("Retrieval", "retrieval_time"),
                ("Generation", "generation_time"),
                ("Total", "total_time")
            ] if result.get(key) is not None
        ]
        if times:
            st.caption(" | ".join(f"{label}: {value:.2f}s" for label, value in times))


st.set_page_config(page_title="Car Assistant", page_icon="🚗")
set_background()

st.title("Car Assistant")
st.write(
    "Ask for a vehicle recommendation or compare vehicles by fuel consumption "
    "and CO2 emissions."
)

question = st.text_area(
    "Your question",
    placeholder="e.g. Can you suggest a 2022 standard SUV with a 2.0 L engine?",
    height=110
)

left, center, right = st.columns([1, 1, 1])

with center:
    generate_clicked = st.button(
        "Generate answer",
        type="primary",
        use_container_width=True
    )

if generate_clicked:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    try:
        with st.spinner("Loading Car Assistant..."):
            rag = load_rag()
    except Exception as e:
        st.error(
            "The assistant could not be started. Make sure the vector database "
            f"has been built (python -m src.buildVectorDb). Details: {e}"
        )
        st.stop()

    status_placeholder = st.empty()
    status_placeholder.markdown(
        '<p class="generating">Generating answer...</p>', unsafe_allow_html=True
    )
    result = rag.run(question.strip())
    status_placeholder.empty()

    status, message = user_message(result)

    try:
        log_query(question.strip(), result, status, message)
    except OSError as e:
        st.warning(f"The query could not be saved to the log file: {e}")

    st.subheader("Answer")
    if status == "success":
        st.markdown(result["answer"])
    elif status == "no_answer":
        st.warning(message)
    else:
        st.error(message)

    show_details(result)
