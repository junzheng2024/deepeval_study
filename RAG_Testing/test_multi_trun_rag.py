from deepeval.evaluate import assert_test
from deepeval.metrics import TurnContextualPrecisionMetric, TurnContextualRecallMetric, TurnContextualRelevancyMetric, TurnFaithfulnessMetric
from deepeval.test_case import ConversationalTestCase, Turn


def test_multi_turn_rag(openai_llm):

    convo_test_case = ConversationalTestCase(
        expected_outcome="User understands the visa policy and OPT options",
        turns=[
            Turn(role="user", content="I'm on an F-1 visa, how long can I stay after graduation?"),
            Turn(
                role="assistant",
                content="You can stay up to 60 days after completing your degree.",
                retrieval_context=[
                    "F-1 visa holders are allowed to stay for 60 days after completing their degree, unless approved for OPT."
                ]
            ),
            Turn(role="user", content="What is OPT and how do I apply?"),
            Turn(
                role="assistant",
                content="OPT is Optional Practical Training. You can apply through your school's international office up to 90 days before graduation.",
                retrieval_context=[
                    "Optional Practical Training (OPT) allows F-1 students to work in their field of study for up to 12 months.",
                    "Students must apply for OPT through their designated school official (DSO) up to 90 days before their program end date."
                ]
            ),
        ]
    )

    faith_fulness= TurnFaithfulnessMetric(model = openai_llm)
    contextual_relevancy = TurnContextualRelevancyMetric(model = openai_llm)
    contextual_precision = TurnContextualPrecisionMetric(model = openai_llm)
    contextual_recall = TurnContextualRecallMetric(model = openai_llm)    

    assert_test( convo_test_case, metrics=[faith_fulness, contextual_relevancy, contextual_precision, contextual_recall])