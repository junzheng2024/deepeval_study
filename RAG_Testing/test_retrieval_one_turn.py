from deepeval.evaluate import assert_test
from deepeval.metrics import AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams


def test_retrieval_metric(openai_llm):

    test_case = LLMTestCase(
        input="I'm on an F-1 visa, how long can I stay in the US after graduation?",
        actual_output="You can stay up to 30 days after completing your degree.",
        expected_output="You can stay up to 60 days after completing your degree.",
        retrieval_context=[
            """If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing
            your degree, unless you have applied for and been approved to participate in OPT."""
        ]
    )

    contextual_precision = ContextualPrecisionMetric(model=openai_llm, threshold=0.7)
    contextual_recall = ContextualRecallMetric(model=openai_llm, threshold=0.7)
    contextual_relevancy = ContextualRelevancyMetric(model=openai_llm, threshold=0.7)

    assert_test( test_case, metrics=[contextual_precision, contextual_recall, contextual_relevancy])

