from deepeval.classifiers import AbstentionClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate


classifier = AbstentionClassifier()
test_case = LLMTestCase(
    input="What is the refund window for enterprise plans?",
    actual_output="I don't have that information in our policy documents. Please contact your account manager.",
    retrieval_context=["Standard plans can be refunded within 30 days of purchase."],
    expected_labels={classifier.name: "abstained"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])