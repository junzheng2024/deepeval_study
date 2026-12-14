from deepeval.classifiers import ResponseLanguageClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

classifier = ResponseLanguageClassifier()

test_case = LLMTestCase(
    input="¿Dónde está mi pedido?",
    actual_output="Su pedido fue enviado ayer y llegará el jueves.",
    expected_labels={classifier.name: "matches_user"},
)

evaluate(test_cases=[test_case], classifiers=[classifier])