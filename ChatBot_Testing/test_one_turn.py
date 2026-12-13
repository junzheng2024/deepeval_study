from deepeval.test_case import ConversationalTestCase, LLMTestCase, SingleTurnParams, Turn
from deepeval.metrics import AnswerRelevancyMetric, GEval, TurnRelevancyMetric, KnowledgeRetentionMetric
from deepeval import evaluate
from typing import List
from deepeval.metrics.g_eval import Rubric
from opentelemetry import metrics
from Utilities.utility import ask_local_llama, ask_open_ai
from deepeval import assert_test



def test_one_turn_chat(openai_llm, llama_chatbot):

    user_input = "What are three benefits of drinking water?"

    actual_output = ask_local_llama(llama_chatbot, user_input)

    # Create the single-turn test case
    test_case = LLMTestCase(input=user_input, actual_output=actual_output)

    # Initialize the metric with your local judge
    relevancy_metric = AnswerRelevancyMetric(threshold=0.5, model=openai_llm)

    # Run the assertion
    assert_test(test_case, [relevancy_metric])


def test_G_Eval_chat(openai_llm, openai_chatbot):

    # Initialize the metric with your local judge
    correctness_metric = GEval(
        name="Correctness",
        # NOTE: you can only provide either criteria or evaluation_steps, and not both
        evaluation_steps=[
        "Check whether the facts in 'actual output' contradicts any facts in 'expected output'",
        "You should also heavily penalize omission of detail",
        "Vague language, or contradicting OPINIONS, are OK"],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model=openai_llm,
        threshold=0.5
    )

    test_case = LLMTestCase(
        input="The dog chased the cat up the tree, who ran up the tree?",
        actual_output=ask_open_ai(openai_chatbot, "The dog chased the cat up the tree, who ran up the tree?"),
        expected_output="The cat."
    )

    # Run the assertion
    assert_test(test_case, metrics=[correctness_metric])


def test_rubric_chat(openai_llm):

    # Initialize the metric with your local judge
    rubric_metric = GEval(
        name="Correctness",
        criteria="Determine whether the actual output is factually correct based on the expected output.",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        rubric=[
            Rubric(score_range=(0,2), expected_outcome="Factually incorrect."),
            Rubric(score_range=(3,6), expected_outcome="Mostly correct."),
            Rubric(score_range=(7,9), expected_outcome="Correct but missing minor details."),
            Rubric(score_range=(10,10), expected_outcome="100% correct."),
        ],
        model=openai_llm,
    )

    test_case = LLMTestCase(
        input = "Can I return an opened pair of headphones after 40 days?",
        expected_output = "No, items can only be returned within 30 days of purchase",
        actual_output = "The product can only be returned within 30 days of purchase."
    )

    # Run the assertion
    assert_test(test_case, metrics=[rubric_metric])