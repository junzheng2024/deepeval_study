from deepeval.classifiers import ResolutionClassifier
from deepeval.test_case import ConversationalTestCase, Turn
from deepeval import evaluate


classifier = ResolutionClassifier()
test_case = ConversationalTestCase(
    scenario="User wants to cancel their subscription.",
    turns=[
        Turn(role="user", content="I want to cancel my plan."),
        Turn(role="assistant", content="I can do that. Can you confirm the email on the account?"),
        Turn(role="user", content="jane@example.com"),
        Turn(role="assistant", content="Done. Your plan is cancelled effective today."),
    ],
    expected_labels={classifier.name: "resolved"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])
