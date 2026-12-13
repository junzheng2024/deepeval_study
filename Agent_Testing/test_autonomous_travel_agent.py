import json
from openai import OpenAI
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    PlanQualityMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import ToolCall
from deepeval.tracing import observe, update_current_trace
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

# Registry mapping tool names to actual Python functions
AVAILABLE_TOOLS = {
    "search_flights": search_flights,
    "book_flight": book_flight,
}

@observe(type="llm")
def call_openai(messages):
    return client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
    )

@observe(type="agent")
def travel_agent(user_input, expected_tools=None):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful travel assistant. Think step-by-step about your plan before calling tools.",
        },
        {"role": "user", "content": user_input},
    ]
    executed_tools = []
    final_output = ""

    # Autonomous loop: LLM decides the next tool until it is ready to give a final answer
    while True:
        #send user's request to LLM
        response = call_openai(messages)
        message = response.choices[0].message

        # Append the assistant's message (including any tool_calls) to conversation history
        messages.append(message)

        # If the LLM didn't call any tools, it has finished the task
        if not message.tool_calls:
            final_output = message.content
            break

        # Execute every tool the LLM requested in this turn
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            # Run the matching Python tool function
            tool_fn = AVAILABLE_TOOLS[func_name]
            result = tool_fn(**args)

            # Record the tool execution for DeepEval's action metrics
            executed_tools.append(
                ToolCall(
                    name=func_name,
                    input_parameters=args,
                    output=result,
                )
            )

            # Feed the tool's output back to the LLM so it can decide the next step
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )

    update_current_trace(
        input=user_input,
        output=final_output,
        tools_called=executed_tools,
        expected_tools=expected_tools,
    )

    return final_output

def test_autonomous_travel_agent():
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

    # Evaluate BOTH Reasoning Layer (PlanQuality, TaskCompletion) and Action Layer (ToolCorrectness, ArgumentCorrectness)
    metrics = [
        ToolCorrectnessMetric(),
        ArgumentCorrectnessMetric(),
        PlanQualityMetric(),
        TaskCompletionMetric(),
    ]

    for golden in dataset.evals_iterator(metrics=metrics):
        travel_agent(
            user_input=golden.input,
            expected_tools=golden.expected_tools,
        )
