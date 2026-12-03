import json

import streamlit as st

from agents.chat_agent import chat_agent
from agents.plan_agent import plan_agent
from agents.plan_storage import list_saved_plan_metadata, read_plan_data
from config import OPENAI_MODEL


st.set_page_config(
    page_title="FitMate AI",
    page_icon="💪",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 900px; padding-top: 2rem; }
      [data-testid="stSidebar"] { border-right: 1px solid rgba(120, 120, 120, .18); }
      .fitmate-caption { color: #64748b; font-size: 1rem; }
      div[data-testid="stChatMessage"] { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "existing_plan" not in st.session_state:
    st.session_state.existing_plan = None
if "existing_plan_id" not in st.session_state:
    st.session_state.existing_plan_id = None

with st.sidebar:
    st.title("💪 FitMate AI")
    st.caption("Your friendly fitness planning companion")
    st.divider()
    st.markdown("**What I can help with**")
    st.markdown(
        "- Answer general fitness questions\n"
        "- Create workout and nutrition plans\n"
        "- Help adjust your current plan"
    )
    st.caption(f"Model: `{OPENAI_MODEL}`")

    # REVIEW (Arko Sengupta): Privacy issue: this lists ALL plans in plans.json to every user, and
    #   plans contain age/weight/health data. Scope plans per user.
    saved_plans = list_saved_plan_metadata()
    if saved_plans:
        plan_options = {
            f"{item['created_at'][:10] or 'Saved plan'} · {item['id'][:8]}": item["id"]
            for item in saved_plans
            if item["id"]
        }
        selected_plan_label = st.selectbox(
            "Plans saved on this device",
            ["Choose a saved plan", *plan_options.keys()],
        )
        if st.button("Load selected plan", use_container_width=True):
            selected_id = plan_options.get(selected_plan_label)
            if not selected_id:
                st.warning("Select a saved plan first.")
            else:
                try:
                    stored_plan = json.loads(
                        read_plan_data.invoke({"plan_id": selected_id})
                    )
                    st.session_state.existing_plan_id = stored_plan["id"]
                    st.session_state.existing_plan = stored_plan["data"]["plan"]
                    st.success(f"Loaded plan {stored_plan['id'][:8]}.")
                except (KeyError, json.JSONDecodeError, TypeError):
                    st.error("The selected saved plan could not be loaded.")
    else:
        st.caption("No plans have been saved to the local JSON file yet.")

    # REVIEW (Arko Sengupta): Anyone can type any plan ID here and then modify or delete it. Needs an
    #   ownership check.
    saved_plan_id = st.text_input(
        "Saved plan ID",
        value=st.session_state.existing_plan_id or "",
        help="Enter a Plan ID from an earlier conversation to update that saved plan.",
    ).strip()
    if saved_plan_id:
        st.session_state.existing_plan_id = saved_plan_id
    if st.session_state.existing_plan_id:
        st.caption(f"Active Plan ID: `{st.session_state.existing_plan_id}`")
    if st.button("🗑️ Start a new conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.existing_plan = None
        st.session_state.existing_plan_id = None
        st.rerun()
    st.divider()
    st.caption("Fitness guidance is educational and does not replace medical advice.")

st.title("Your fitness journey, made simpler")
st.markdown(
    '<p class="fitmate-caption">Ask a question or tell me what you would like to work toward.</p>',
    unsafe_allow_html=True,
)

if st.session_state.existing_plan:
    with st.expander("📋 View loaded plan", expanded=True):
        st.markdown(st.session_state.existing_plan)

if not st.session_state.messages:
    st.info(
        "Try asking: **What are some healthy habits?** or **Create a workout plan for me.**"
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Message FitMate AI...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    history = [
        f"{'User' if message['role'] == 'user' else 'FitMate AI'}: {message['content']}"
        for message in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                decision = chat_agent(
                    user_input,
                    history,
                    st.session_state.existing_plan_id,
                    st.session_state.existing_plan,
                )

                if decision.intent == "general_question":
                    answer = decision.response
                elif decision.intent == "create_plan":
                    plan_result = plan_agent(
                        user_message=user_input,
                        intent="create_plan",
                        conversation_history=history,
                    )
                    answer = plan_result.response
                    # REVIEW (Arko Sengupta): If plan_agent returned a clarification (missing
                    #   details), this stores that text as the plan and sets existing_plan_id to None.
                    #   Only update when plan_result.plan_id is set.
                    st.session_state.existing_plan = plan_result.response
                    st.session_state.existing_plan_id = plan_result.plan_id
                elif decision.intent == "modify_plan":
                    plan_result = plan_agent(
                        user_message=user_input,
                        intent="modify_plan",
                        existing_plan=st.session_state.existing_plan,
                        conversation_history=history,
                        plan_id=st.session_state.existing_plan_id,
                    )
                    answer = plan_result.response
                    if plan_result.plan_id:
                        st.session_state.existing_plan = plan_result.response
                        st.session_state.existing_plan_id = plan_result.plan_id
                elif decision.intent == "delete_plan":
                    active_plan_id = st.session_state.existing_plan_id
                    expected_confirmation = f"DELETE {active_plan_id}" if active_plan_id else ""
                    if (
                        not active_plan_id
                        or user_input.strip().casefold() != expected_confirmation.casefold()
                    ):
                        answer = (
                            f"To confirm deletion, type exactly: {expected_confirmation}"
                            if active_plan_id
                            else "No active plan ID is selected. Enter a saved Plan ID in the sidebar first."
                        )
                    else:
                        plan_result = plan_agent(
                            user_message=user_input,
                            intent="delete_plan",
                            plan_id=active_plan_id,
                            confirmed=True,
                        )
                        answer = plan_result.response
                        if plan_result.plan_id is None:
                            st.session_state.existing_plan = None
                            st.session_state.existing_plan_id = None
                else:
                    answer = decision.response
            # REVIEW (Arko Sengupta): Swallows every error without logging - impossible to debug. At
            #   least call logger.exception(...).
            except Exception:
                st.error("I couldn't complete that request. Check your API configuration and try again.")
                answer = "Sorry, something went wrong while processing that. Please try again."

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
