from deepeval.contextvars import get_current_golden
from deepeval.test_case import ToolCall
from deepeval.tracing import observe, update_current_span
from deepeval.dataset import Golden, EvaluationDataset
from deepeval.metrics import ArgumentCorrectnessMetric, PlanAdherenceMetric, PlanQualityMetric, StepEfficiencyMetric, TaskCompletionMetric, ToolCorrectnessMetric

@observe(type="tool")
def search_flights(origin, destination, date):
    return [{"id": "FL123", "price": 450}, {"id": "FL456", "price": 380}]

@observe(type="agent")
def travel_agent(user_input):
    # Agent reasons: "I need to search for flights first, then book the cheapest"
    flights = search_flights("NYC", "Paris", "2025-03-15")
    cheapest = min(flights, key=lambda x: x["price"])
    return f"Found cheapest flight: {cheapest['id']} for ${cheapest['price']}"

##Reasoning Layer Metrics
def test_planquality_metric():

    # Initialize metric
    plan_quality = PlanQualityMetric(threshold=0.7, model="gpt-4o")

    # Evaluate agent with plan quality metric
    dataset = EvaluationDataset(goldens=[Golden(input="Find me the cheapest flight to Paris")])
    for golden in dataset.evals_iterator(metrics=[plan_quality]):
        travel_agent(golden.input)

##Reasoning Layer Metrics
def test_planadherence_metric():

    # Initialize metric
    plan_adherence = PlanAdherenceMetric(threshold=0.7, model="gpt-4o")
    # Evaluate whether agent followed its plan
    dataset = EvaluationDataset(goldens=[Golden(input="Book the cheapest flight to Paris")])
    for golden in dataset.evals_iterator(metrics=[plan_adherence]):
        travel_agent(golden.input)


##Action Layer Metrics

@observe(type="tool")
def get_weather(city):
    return {"temp": "22°C", "condition": "sunny"}

# Attach metric to the LLM component where tool decisions are made
# Its componment level metric, so add metrics to @observe decorator
@observe(type="llm", metrics=[ToolCorrectnessMetric(threshold=0.7)])
def call_llm(messages):
    # LLM decides to call get_weather tool
    result = get_weather("Paris")
    # Update span with tool calling information for evaluation
    update_current_span(
        input=messages[-1]["content"],
        output=f"The weather is {result['condition']}, {result['temp']}",
        expected_tools=get_current_golden().expected_tools
    )
    return result

@observe(type="agent")
def weather_agent(user_input):
    return call_llm([{"role": "user", "content": user_input}])

# ToolCorrectnessMetric
def test_tool_correctness_metric():
    dataset = EvaluationDataset(goldens=[Golden(input="What's the weather in Paris?", expected_tools=[ToolCall(name="get_weather")])])
    for golden in dataset.evals_iterator():
        weather_agent(golden.input)

##ArgumentCorrectnessMetric
@observe(type="tool")
def search_flights(origin, destination, date):
    return [{"id": "FL123", "price": 450}, {"id": "FL456", "price": 380}]

# Attach metric to the LLM component where arguments are generated
@observe(type="llm", metrics=[ArgumentCorrectnessMetric(threshold=0.7, model="gpt-4o")])
def call_llm_flight(user_input):
    # LLM generates arguments for tool call
    origin, destination, date = "NYC", "London", "2025-03-15"
    flights = search_flights(origin, destination, date)
    # Update span with tool calling details for evaluation
    update_current_span(
        input=user_input,
        output=f"Found {len(flights)} flights",
    )
    return flights

@observe(type="agent")
def flight_agent(user_input):
    return call_llm_flight(user_input)
# Evaluate - metric checks if arguments match what input requested

def test_argumentcorrectness_metric():
    dataset = EvaluationDataset(goldens=[Golden(input="Search for flights from NYC to London on March 15th")])
    for golden in dataset.evals_iterator():
        flight_agent(golden.input)

##Execution Layer Trajectory Metrics

#TaskCompletionMetric
@observe(type="tool")
def book_flight(flight_id):
    return {"confirmation": "CONF-789", "flight_id": flight_id}

@observe(type="agent")
def travel_agent_task(user_input):
    flights = search_flights("NYC", "LA", "2025-03-15")
    cheapest = min(flights, key=lambda x: x["price"])
    booking = book_flight(cheapest["id"])
    return f"Booked flight {cheapest['id']} for ${cheapest['price']}. Confirmation: {booking['confirmation']}"

def test_taskcompletion_metric():
    # Initialize metric - task can be auto-inferred or explicitly provided
    task_completion = TaskCompletionMetric(threshold=0.7, model="gpt-4o")
    # Evaluate task completion across the complete trajectory
    dataset = EvaluationDataset(goldens=[Golden(input="Book the cheapest flight from NYC to LA for tomorrow")])
    for golden in dataset.evals_iterator(metrics=[task_completion]):
        travel_agent_task(golden.input)

##StepEfficiencyMetric

@observe(type="agent")
def inefficient_agent(user_input):
    # Inefficient: searches twice unnecessarily
    flights1 = search_flights("NYC", "LA", "2025-03-15")
    flights2 = search_flights("NYC", "LA", "2025-03-15")  # Redundant!
    cheapest = min(flights1, key=lambda x: x["price"])
    booking = book_flight(cheapest["id"])
    return f"Booked: {booking['confirmation']}"

def test_stepefficiency_metric():
    # Initialize metric
    step_efficiency = StepEfficiencyMetric(threshold=0.7, model="gpt-4o")
    # Evaluate the trajectory - metric will penalize the redundant search_flights call
    dataset = EvaluationDataset(goldens=[Golden(input="Book the cheapest flight from NYC to LA")])
    for golden in dataset.evals_iterator(metrics=[step_efficiency]):
        inefficient_agent(golden.input)

####Test all metric

# Attach component-level metrics to the LLM component
@observe(type="llm", metrics=[ToolCorrectnessMetric(), ArgumentCorrectnessMetric()])
def call_llm_all(user_input):
    # LLM decides to search flights then book
    origin, destination, date = "NYC", "Paris", "2025-03-18"
    flights = search_flights(origin, destination, date)
    cheapest = min(flights, key=lambda x: x["price"])
    booking = book_flight(cheapest["id"])
    # Update span with tool info for component-level evaluation
    update_current_span(
        input=user_input,
        output=f"Booked {cheapest['id']}",
        expected_tools=get_current_golden().expected_tools
    )
    return booking
@observe(type="agent")
def travel_agent_all(user_input):
    booking = call_llm_all(user_input)
    return f"Flight booked! Confirmation: {booking['confirmation']}"

def test_all_agent_metric():

    # Trajectory metrics (analyze the complete ordered agent trace)
    task_completion = TaskCompletionMetric()
    step_efficiency = StepEfficiencyMetric()
    plan_quality = PlanQualityMetric()
    plan_adherence = PlanAdherenceMetric()

    # Create evaluation dataset
    dataset = EvaluationDataset(goldens=[
        Golden(input="Book a flight from NYC to Paris for next Tuesday", expected_tools=[ToolCall(name="search_flights"), ToolCall(name="book_flight")])
    ])
    # Run evaluation with trajectory metrics
    for golden in dataset.evals_iterator(
        metrics=[task_completion, step_efficiency, plan_quality, plan_adherence]
    ):
        travel_agent_all(golden.input)