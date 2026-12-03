from typing import Optional

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from config import OPENAI_MODEL
from agents.plan_storage import (
    read_plan_data,
    save_plan_data,
    update_plan_data,
    delete_plan_data,
)


# REVIEW (Arko Sengupta): plan_id is whatever UUID the LLM writes back; models mis-copy UUIDs. Take
#   the ID from the save_plan_data tool result instead of trusting the model output.
class PlanAgentResult(BaseModel):
    response: str = Field(description="Fitness plan or clarification to show the user")
    plan_id: Optional[str] = Field(default=None, description="UUID for the saved plan")


llm = create_agent(
    model=ChatOpenAI(model=OPENAI_MODEL, reasoning_effort="medium"),
    tools=[read_plan_data, save_plan_data, update_plan_data, delete_plan_data],
    response_format=PlanAgentResult,
)


# Step 2: Define the Plan Agent function
def plan_agent(
    user_message,
    intent,
    existing_plan=None,
    conversation_history=None,
    plan_id=None,
    confirmed=False,
):

    history = ""
    if conversation_history:
        # REVIEW (Arko Sengupta): Only the last 8 lines (4 turns) are used, but chat_agent uses 20. If
        #   the user gave details over more than 4 turns, chat_agent says 'complete' while this agent
        #   cannot see them and asks again.
        history = "\nRECENT CONVERSATION:\n" + "\n".join(conversation_history[-8:])

    # REVIEW (Arko Sengupta): Prompt contradiction below: 'Never use assumptions or defaults' vs rule
    #   8 'Use a reasonable default... label it'. Pick one. For long (1-2 year) plans, consider
    #   generating a structured JSON plan rendered by a template instead of one huge free-text answer.
    if intent == "create_plan":

        prompt = f"""
        You are FitMate AI's professional Fitness Plan Agent.

        Your responsibility is to generate high-quality, practical,
        well-organized fitness plans based on the user's request.

        USER REQUEST:
        ```
        {history}
        \n\n
        Current User Message:
        {user_message} 
        ```

        INSTRUCTIONS:

        REQUIRED USER DETAILS CHECK:
        - Before creating any plan, check RECENT CONVERSATION for: age,
          height, weight, fitness goal, fitness level, workout frequency,
          and plan duration.
        - If any required detail is missing, do not create a plan.
          Return a concise numbered list requesting only the missing details.
        - Never use assumptions or defaults for age, height, or weight.
        - Do not guess fitness level, workout frequency, or plan duration.

        1. Understand the user's fitness goal, workout frequency,
           fitness level, and plan duration from their request.

        2. Use the user's explicitly provided information.
           Do not assume that every user wants weight loss.

        3. Fitness goals can include:
           - Weight loss
           - Muscle building
           - Strength improvement
           - Endurance
           - General fitness
           - Flexibility
           - User-defined goals

        4. Fitness levels may include:
           - Beginner
           - Intermediate
           - Advanced

        5. Do not automatically assign beginner fitness level.
           Use the level specified by the user.

        6. Do not automatically assign weight loss as the fitness goal.
           Use the user's actual goal.

        7. Determine the plan duration from the user's request.
           Do not automatically assume a one-week plan.

        8. If a detail is not provided:
           - Do not present an assumption as a user-provided fact.
           - Use a reasonable default only when necessary to generate
             a useful plan.
           - Clearly label any default as an assumption.

        9. Generate exactly the requested number of workout sessions.

        10. Create a complete schedule for the exact requested duration.
            If the user says "1 month", produce a one-month plan.
            If the user says "1 year", produce a 12-month/52-week plan.
            If the user says "2 years", produce a 24-month/104-week plan.
            Accept 24 weeks and other clear week, month, or year durations.
            Never replace a longer duration with a shorter one.

        10A. When a workout day count is stated, treat it as exact.
            For example, 5 days means exactly five workout sessions each
            week and 7 days means a workout session on all seven calendar
            days. Use the number only for workout-frequency planning.

        11. Never invent personal information about the user.

        OUTPUT FORMAT:

        A. PLAN OVERVIEW

        - Fitness Goal: Use the user's stated goal.
        - Workout Frequency: Use the requested frequency.
        - Fitness Level: Use the stated level, or mark as Not specified.
        - Plan Duration: Use the requested duration or clearly state
          the default assumption.

        B. WEEKLY WORKOUT SCHEDULE
        - Present all seven calendar days.
        - Identify workout sessions and rest days.
        - Ensure the number of workout sessions matches the request.

        C. WORKOUT DETAILS
        - Explain each workout session separately.
        - Include exercises, sets, repetitions and rest periods.

        D. NUTRITION RECOMMENDATIONS
        - Provide practical and balanced guidance.

        E. IMPORTANT NOTES
        - Recovery
        - Hydration
        - Exercise form
        - Safety precautions

        SAFETY AND REALISM:

        - Do not promise rapid weight loss or guaranteed visible abs.
        - Do not shame or stigmatize the user's weight.
        - Explain that fat loss is gradual and spot reduction is not possible.
        - Prefer gradual, sustainable activity and nutrition changes.
        - Avoid dangerous calorie restrictions, dehydration, or extreme exercise.
        - If the request is medically extreme or unsafe, provide a safer
          alternative and recommend a qualified clinician or registered dietitian.

        FINAL QUALITY CHECK:

        Before responding, verify that:
        - The requested plan duration is followed exactly.
        - If the final duration is 1 year, verify that the plan covers
          12 months or 52 weeks, not 3 weeks or another shorter period.
        - If the final duration is 2 years, verify that the plan covers
          24 months or 104 weeks. Accept 24 weeks when that is the final
          explicit user duration.
        - The requested workout frequency is followed exactly for every week.
        - All seven calendar days are accounted for.
        - No day is skipped or duplicated.
        - Rest days are not counted as workout sessions.
        - The schedule is practical and consistent.

        STORAGE TOOL RULES FOR NEW PLANS:
        - After generating the complete plan, call save_plan_data exactly once
          with the full plan text.
        - Return the saved UUID in the plan_id field and include it visibly
          in the response as "Plan ID: <uuid>".
        - Never claim a plan is saved unless the save tool succeeded.
        """

    elif intent == "modify_plan":

        if isinstance(existing_plan, PlanAgentResult):
            if plan_id is None and existing_plan.plan_id is not None:
                plan_id = existing_plan.plan_id
            existing_plan = existing_plan.response if existing_plan else None

        if not plan_id:
            return PlanAgentResult(
                response="I need the saved Plan ID to update a stored plan. Create or select a saved plan first."
            )

        prompt = f"""
        You are FitMate AI's Plan Agent.

        Your responsibility is to modify an existing fitness plan.

        Follow the user's requested changes while preserving
        the parts of the existing plan that do not need changing.

        Existing plan:
        {existing_plan}

        User's requested changes:
        {user_message}

        {history}

        MODIFICATION RULES:

        1. Change only the information requested by the user.

        2. Preserve the existing fitness goal, fitness level,
           and plan duration unless the user requests a change.

        3. If workout frequency changes, redistribute workout
           sessions and recovery days appropriately.

        4. Always display all seven days in chronological order,
           starting Monday and ending Sunday.

        5. Do not omit or duplicate any day.

        6. Clearly identify workout days and rest days.

        7. Return the complete updated plan, not just the changes.

        STORAGE TOOL RULES FOR MODIFICATIONS:
        - The target plan UUID is: {plan_id or 'missing'}.
        - If no UUID is available, do not claim the stored plan was updated;
          ask the user to select or provide a saved Plan ID.
        - For a valid UUID, call read_plan_data first and use its stored plan
          as the source of truth.
        - Update only requested fields, then call update_plan_data with that
          UUID and a JSON object containing only changed fields. For a full
          revised plan, pass {{"plan": "<complete revised plan text>"}}.
        - Return the same Plan ID in the plan_id field and response.
        """

    elif intent == "delete_plan":
        if not plan_id:
            return PlanAgentResult(response="No plan ID was provided, so nothing was deleted.")
        if not confirmed:
            return PlanAgentResult(
                response=f"To confirm deletion, type exactly: DELETE {plan_id}",
                plan_id=plan_id,
            )

        tool_result = delete_plan_data.invoke({"plan_id": plan_id})
        deleted = tool_result.startswith("Plan deleted successfully.")
        return PlanAgentResult(
            response=tool_result,
            plan_id=None if deleted else plan_id,
        )

    else:
        return PlanAgentResult(response="Unsupported intent for Plan Agent.")

    result = llm.invoke({"messages": [HumanMessage(content=prompt)]})
    return result["structured_response"]
