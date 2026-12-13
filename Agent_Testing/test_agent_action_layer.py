import json
from deepeval import dataset
from openai import OpenAI
from deepeval.evaluate import assert_test
from deepeval.metrics import ArgumentCorrectnessMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.tracing import observe, update_current_span, update_current_trace
from deepeval.dataset import Golden, EvaluationDataset

client = OpenAI()

#This tells LLM what functions exist, what they do, and what JSON arguments it must generate when calling them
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
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_flight",
            "description": "Book a specific flight by ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"},
                },
                "required": ["flight_id"],
            },
        },
    },
]

@observe(type="tool")
def search_flights(origin, destination, date):
    return [{"id": "FL123", "price": 450}, {"id": "FL456", "price": 380}]

@observe(type="tool")
def book_flight(flight_id):
    return {"confirmation": "CONF-789", "flight_id": flight_id}

@observe(type="llm")
def call_openai(messages):
    return client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
    )

@observe(type="agent")
def travel_agent(user_input, expected_tools=None):
    messages = [{"role": "user", "content": user_input}]
    executed_tools = []

    #send user's request to LLM
    response = call_openai(messages)
    message = response.choices[0].message

    #if LLM decides not to call a tool, it returns the plain text response
    if not message.tool_calls:
        final_output = message.content
    #if LLM decides to call a tool
    else:
        tool_call = message.tool_calls[0]
        args = json.loads(tool_call.function.arguments)

        flights = search_flights(
            args["origin"],
            args["destination"],
            args["date"],
        )

        executed_tools.append(
            ToolCall(
                name="search_flights",
                input_parameters=args,
                output=flights,
            )
        )

        cheapest = min(flights, key=lambda x: x["price"])

        booking = book_flight(cheapest["id"])

        executed_tools.append(
            ToolCall(
                name="book_flight",
                input_parameters={"flight_id": cheapest["id"]},
                output=booking,
            )
        )

        final_output = (
            f"Booked flight {cheapest['id']} for "
            f"${cheapest['price']}. "
            f"Confirmation: {booking['confirmation']}"
        )

    # Attach actual and expected tool calls to the evaluation trace
    update_current_trace(
        input=user_input,
        output=final_output,
        tools_called=executed_tools,
        expected_tools=expected_tools,
    )

    return final_output

def test_travel_agent_action_layer():
    dataset = EvaluationDataset(
        goldens=[
            Golden(
                input="Book me the cheapest flight from Melbourne to Sydney on 2026-12-20.",
                expected_tools=[
                    ToolCall(
                        name="search_flights",
                        input_parameters={
                            "origin": "Melbourne",
                            "destination": "Sydney",
                            "date": "2026-12-20",
                        },
                    ),
                    ToolCall(
                        name="book_flight",
                        input_parameters={
                            "flight_id": "FL456",
                        },
                    ),
                ],
            )
        ]
    )

    metrics = [
        ToolCorrectnessMetric(),
        ArgumentCorrectnessMetric(),
    ]

    for golden in dataset.evals_iterator(metrics=metrics):
        travel_agent(
            user_input=golden.input,
            expected_tools=golden.expected_tools,
        )
