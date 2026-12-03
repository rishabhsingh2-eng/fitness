
# REVIEW (Arko Sengupta): No asserts; calls the real API and writes to the real data/plans.json. Use a
#   temporary FITMATE_PLAN_STORE path and mocks.
from agents.plan_agent import plan_agent


# Step 1: Generate an initial plan
existing_plan = plan_agent(
    user_message=(
        "Create a 5-day advanced muscle-building plan "
        "for 4 weeks."
    ),
    intent="create_plan"
)

print("\n===== EXISTING PLAN =====")
print(existing_plan)


# Step 2: Modify only the workout frequency
updated_plan = plan_agent(
    user_message="Change my workout frequency to 3 days per week.",
    intent="modify_plan",
    existing_plan=existing_plan
)

print("\n===== UPDATED PLAN =====")
print(updated_plan)