# REVIEW (Arko Sengupta): Project-level notes: (1) requirements.txt is UTF-16 + CRLF (PowerShell 'pip
#   freeze >') and lists every transitive dependency - regenerate as UTF-8 with direct dependencies
#   only. (2) data/plans.json holds real user health data next to the code and is not gitignored.
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config import OPENAI_MODEL, OPENAI_SUMMARY_MODEL
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from agents.chat_agent import chat_agent
from agents.plan_agent import plan_agent

# Initialize the LLM

# REVIEW (Arko Sengupta): Dead code: `model`, `llm` and `messages` below are never used, and
#   SystemMessage/HumanMessage/create_agent/SummarizationMiddleware imports are unused. Remove them.
model = ChatOpenAI(
    model=OPENAI_MODEL,
    reasoning_effort="medium",
)

llm = create_agent(
    model=model,
    middleware=[
        SummarizationMiddleware(
            model=OPENAI_SUMMARY_MODEL,
            trigger=("tokens", 4000),
            keep=("messages", 20),
        ),
    ]
)

# Store conversation history
messages = [
    SystemMessage(
        content="You are FitMate AI, a friendly fitness assistant. "
                "Help users with general fitness questions."
    )
]

existing_plan = None
existing_plan_id = None
conversation_history = []

print("Welcome to FitMate AI!")
print("Type 'exit' to end the conversation.")

# Continuous conversation
# REVIEW (Arko Sengupta): This routing logic is duplicated in streamlit_app.py. Move it into one
#   handle_turn() function used by both entry points.
while True:

    # Get user input
    user_input = input("\nYou: ")

    # Exit condition
    if user_input.lower() == "exit":
        print("FitMate AI: Goodbye! Stay healthy!")
        break

    # REVIEW (Arko Sengupta): 'DELETE <uuid>' only works if the LLM first classifies it as
    #   delete_plan. Check exact commands deterministically in code BEFORE calling the LLM.
    decision = chat_agent(
        user_input,
        conversation_history,
        existing_plan_id,
        existing_plan,
    )

    if decision.intent == "general_question":
        print("\nFitMate AI:", decision.response)
        conversation_history.append("User: " + user_input)
        conversation_history.append("FitMate AI: " + decision.response)

    elif decision.intent == "create_plan":
        plan_result = plan_agent(
            user_message=user_input,
            intent="create_plan",
            conversation_history=conversation_history
        )
        # REVIEW (Arko Sengupta): If plan_agent asked for missing details instead of creating a plan,
        #   this saves the clarification text as the plan and sets the plan ID to None. Only update
        #   state when plan_result.plan_id is set.
        existing_plan = plan_result.response
        existing_plan_id = plan_result.plan_id
        print("\nFitMate AI:\n", plan_result.response)
        conversation_history.append("User: " + user_input)
        conversation_history.append("FitMate AI: " + plan_result.response)

    elif decision.intent == "modify_plan":
        plan_result = plan_agent(
            user_message=user_input,
            intent="modify_plan",
            existing_plan=existing_plan,
            conversation_history=conversation_history,
            plan_id=existing_plan_id,
        )
        print("\nFitMate AI:\n", plan_result.response)
        if plan_result.plan_id:
            existing_plan = plan_result.response
            existing_plan_id = plan_result.plan_id
        conversation_history.append("User: " + user_input)
        conversation_history.append("FitMate AI: " + plan_result.response)

    elif decision.intent == "delete_plan":
        expected_confirmation = f"DELETE {existing_plan_id}" if existing_plan_id else ""
        if not existing_plan_id or user_input.strip().casefold() != expected_confirmation.casefold():
            answer = (
                f"To confirm deletion, type exactly: {expected_confirmation}"
                if existing_plan_id
                else "No active plan ID is available. Create or select a saved plan first."
            )
        else:
            plan_result = plan_agent(
                user_message=user_input,
                intent="delete_plan",
                plan_id=existing_plan_id,
                confirmed=True,
            )
            answer = plan_result.response
            if plan_result.plan_id is None:
                existing_plan = None
                existing_plan_id = None
        print("\nFitMate AI:", answer)
        conversation_history.append("User: " + user_input)
        conversation_history.append("FitMate AI: " + answer)

    else:
        print("\nFitMate AI:", decision.response)
        conversation_history.append("User: " + user_input)
        conversation_history.append("FitMate AI: " + decision.response)
