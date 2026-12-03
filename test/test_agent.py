# REVIEW (Arko Sengupta): This is an interactive script, not a test: no asserts, and input() at import
#   makes pytest hang/error during collection. Write pytest tests with a mocked LLM, plus an eval set
#   for intent classification and field extraction. OPENAI_MODEL import is unused.
from config import OPENAI_MODEL

from agents.chat_agent import chat_agent

while True:

    user_message = input("\nYou: ")

    if user_message.lower() == "exit":
        break

    decision = chat_agent(user_message)

    print("\nIntent:", decision.intent)
    print("Response:", decision.response)