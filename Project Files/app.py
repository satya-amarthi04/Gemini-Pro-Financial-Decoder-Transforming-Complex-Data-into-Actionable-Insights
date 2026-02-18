import streamlit as st
import pandas as pd
import google.generativeai as genai
from langchain_core.prompts import PromptTemplate

# -------------------- ADD GOOGLE API KEY --------------------
# Paste your Gemini API Key below
genai.configure(api_key="AIzaSyATNUTh_lGLmq2336gC5-ihOzEaGptbxYU")

# -------------------- VERIFY AVAILABLE MODELS --------------------
# This confirms API connectivity
# (Optional: prints in terminal)
models = []
try:
    models = genai.list_models()
    print("Available Models:")
    for m in models:
        # some model objects expose `.name`, otherwise print the object
        try:
            print(m.name)
        except Exception:
            print(m)
except Exception as e:
    print("Model listing failed:", e)

# -------------------- INITIALIZE MODEL (dynamic selection) --------------------
# Pick a supported model from the available list, falling back to a sensible default.
preferred_models = [
    "gemini-1.5-flash",
    "gemini-1.5",
    "gemini-1.5-pro",
    "text-bison-001",
    "chat-bison-001",
    "gpt-4o-mini",
]

def _extract_name(m):
    return getattr(m, "name", None) or str(m)

available_names = [_extract_name(m) for m in models]

selected_model = None
for pref in preferred_models:
    for name in available_names:
        if pref in name or name.endswith(pref):
            selected_model = name
            break
    if selected_model:
        break

if not selected_model and available_names:
    selected_model = available_names[0]

if not selected_model:
    # keep the original hard-coded model as a final fallback so the error is explicit
    selected_model = "gemini-1.5-flash"

print(f"Using model: {selected_model}")

try:
    model = genai.GenerativeModel(selected_model, generation_config={"temperature": 0.4})
except Exception as e:
    print("Failed to initialize model:", e)
    raise

# -------------------- PROMPT TEMPLATES --------------------
balance_prompt = PromptTemplate(
    input_variables=["data"],
    template="""
You are a financial analyst.
Analyze the following Balance Sheet data and provide:
- Key financial insights
- Strengths
- Risk factors
- Suggestions

Data:
{data}
"""
)

pnl_prompt = PromptTemplate(
    input_variables=["data"],
    template="""
You are a financial analyst.
Analyze the following Profit & Loss statement and provide:
- Revenue trends
- Expense insights
- Profitability analysis
- Recommendations

Data:
{data}
"""
)

cash_prompt = PromptTemplate(
    input_variables=["data"],
    template="""
You are a financial analyst.
Analyze the following Cash Flow statement and provide:
- Cash inflow vs outflow
- Liquidity insights
- Sustainability analysis
- Financial suggestions

Data:
{data}
"""
)

templates = {
    "balance": balance_prompt,
    "pnl": pnl_prompt,
    "cash": cash_prompt
}

# -------------------- FILE UPLOAD FUNCTION --------------------
def upload_files():
    st.subheader("Upload Balance Sheet")
    balance_file = st.file_uploader("Upload Balance Sheet", type=["csv", "xlsx"])

    st.subheader("Upload Profit and Loss Statement")
    pnl_file = st.file_uploader("Upload Profit and Loss Statement", type=["csv", "xlsx"])

    st.subheader("Upload Cash Flow Statement")
    cash_file = st.file_uploader("Upload Cash Flow Statement", type=["csv", "xlsx"])

    return balance_file, pnl_file, cash_file

# -------------------- LOAD FILE CONTENT --------------------
def load_file(file):
    if file is None:
        return None
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    elif file.name.endswith(".xlsx"):
        return pd.read_excel(file)
    else:
        return None

# -------------------- GENERATE SUMMARY --------------------
def generate_summary(df, template_key):
    if df is None:
        return "No data uploaded."

    template = templates[template_key]
    prompt = template.format(data=df.to_dict())
    # Try multiple generation methods to handle differing model capabilities
    primary_err = None

    # 1) Try model.generate_content if available
    if hasattr(model, "generate_content"):
        try:
            response = model.generate_content(prompt)
            # Try common response attributes in order of likelihood
            if hasattr(response, "text") and response.text:
                return response.text
            if hasattr(response, "content") and response.content:
                return response.content
            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                return getattr(cand, "content", getattr(cand, "text", str(cand)))
            return str(response)
        except Exception as e:
            primary_err = e

    # 2) Fallback: try genai.generate_text which many models support
    try:
        gen_response = genai.generate_text(model=selected_model, prompt=prompt, temperature=0.4)

        # If dict-like (older client), look for candidates/content
        if isinstance(gen_response, dict):
            if "candidates" in gen_response and gen_response["candidates"]:
                cand = gen_response["candidates"][0]
                # cand may be a dict
                if isinstance(cand, dict):
                    return cand.get("content") or cand.get("text") or str(cand)
                return str(cand)
            if "content" in gen_response:
                return gen_response["content"]

        # object-like response
        if hasattr(gen_response, "text") and gen_response.text:
            return gen_response.text
        if hasattr(gen_response, "content") and gen_response.content:
            return gen_response.content

        return str(gen_response)
    except Exception as e2:
        # Return clear, actionable message for the UI
        primary_msg = f"primary attempt error: {primary_err}" if primary_err else "primary attempt not made"
        return (
            f"Model call failed. {primary_msg}; fallback error: {e2}.\n"
            "Please run `genai.list_models()` to see available models and pick one that supports text generation."
        )

# -------------------- CREATE VISUALIZATIONS --------------------
def visualize(title, df):
    if df is not None:
        st.subheader(title)
        st.dataframe(df)

        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            st.line_chart(numeric_df)

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="Gemini Pro Financial Decoder", layout="wide")
st.title("Gemini Pro Financial Decoder")

# Upload section
balance_file, pnl_file, cash_file = upload_files()

# -------------------- GENERATE REPORT BUTTON --------------------
if st.button("Generate Reports"):
    with st.spinner("Generating Financial Analysis using Gemini AI..."):

        # Load files
        balance_df = load_file(balance_file)
        pnl_df = load_file(pnl_file)
        cash_df = load_file(cash_file)

        # Generate summaries
        st.header("AI Financial Insights")

        st.subheader("Balance Sheet Analysis")
        st.write(generate_summary(balance_df, "balance"))

        st.subheader("Profit & Loss Analysis")
        st.write(generate_summary(pnl_df, "pnl"))

        st.subheader("Cash Flow Analysis")
        st.write(generate_summary(cash_df, "cash"))

        # Visualizations
        st.header("Financial Data Visualizations")

        visualize("Balance Sheet Data", balance_df)
        visualize("Profit & Loss Data", pnl_df)
        visualize("Cash Flow Data", cash_df)
