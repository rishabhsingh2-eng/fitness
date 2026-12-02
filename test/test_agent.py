from config import OPENAI_MODEL

from agents.chat_agent import chat_agent

while True:

    user_message = input("\nYou: ")

    if user_message.lower() == "exit":
        break

    decision = chat_agent(user_message)

    print("\nIntent:", decision.intent)
    print("Response:", decision.response)