from deepeval import evaluate
from deepeval.classifiers import IssueClassifier, Label
from deepeval.test_case import LLMTestCase

classifier = IssueClassifier(
    name="agent failures",
    labels=[
        Label(name="Wrong Refund Window", description="States a refund window that differs from the policy."),
        Label(name="Ignored Tool Result", description="Contradicts or ignores what a tool returned."),
    ],
)

test_case = LLMTestCase(
    input="What's the refund window?",
    actual_output="Refunds close after 7 days.",
    retrieval_context=["Refunds are accepted within 30 days of purchase."],
    expected_labels = {"agent failures": "Wrong Refund Window"}
)

evaluate(
    test_cases=[test_case],
    classifiers=[classifier]
)