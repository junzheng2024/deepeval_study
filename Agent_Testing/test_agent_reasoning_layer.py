import json
from deepeval.metrics import AnswerRelevancyMetric, PlanAdherenceMetric, PlanQualityMetric, TaskCompletionMetric
from openai import OpenAI
from deepeval.tracing import observe, update_current_span
from deepeval.dataset import Golden, EvaluationDataset


client = OpenAI()
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search for available flights between two cities",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"}
                },
                "required": ["origin", "destination", "date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "book_flight",
            "description": "Book a specific flight by ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"}
                },
                "required": ["flight_id"]
            }
        }
    }
]

@observe(type="tool")
def search_flights(origin, destination, date):
    # Simulated flight search
    return [{"id": "FL123", "price": 450}, {"id": "FL456", "price": 380}]
@observe(type="tool")
def book_flight(flight_id):
    # Simulated booking
    return {"confirmation": "CONF-789", "flight_id": flight_id}
@observe(type="llm")
def call_openai(messages):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools
    )
    return response

@observe(type="agent")
def travel_agent(user_input):
    messages = [{"role": "user", "content": user_input}]
    response = call_openai(messages)
    message = response.choices[0].message

    # 2. Guard against the LLM replying without calling a tool
    if not message.tool_calls:
        final_output = message.content
    else:
        tool_call = message.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        flights = search_flights(args["origin"], args["destination"], args["date"])
        
        cheapest = min(flights, key=lambda x: x["price"])
        booking = book_flight(cheapest["id"])
        final_output = f"Booked flight {cheapest['id']} for ${cheapest['price']}. Confirmation: {booking['confirmation']}"

    # 3. Record input/output on the trace so trace-level metrics can evaluate it
    update_current_span(input=user_input, output=final_output)
    return final_output

# 4. Run the agent through DeepEval's EvaluationDataset
def test_travel_agent_reasoning_layer():
    dataset = EvaluationDataset(
        goldens=[
            Golden(input="Book me the cheapest flight from Melbourne to Sydney on 2026-12-20.")
        ]
    )
    plan_quality = PlanQualityMetric()
    plan_adherence = PlanAdherenceMetric()
    # DeepEval's Pytest plugin intercepts this loop and fails the test
    # if any metric in @observe scores below its threshold (0.8)

    #For reasoning evaluation of Agent, the metrics should be added in the evals_iterator method instead of @observe decorator
    for golden in dataset.evals_iterator(metrics=[plan_quality, plan_adherence]):
        travel_agent(golden.input)
