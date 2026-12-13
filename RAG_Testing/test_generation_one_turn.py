from deepeval.evaluate import assert_test
from deepeval.metrics import AnswerRelevancyMetric, ContextualRecallMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig
from deepeval.synthesizer.types import Evolution

def test_generation_metric(openai_llm):

    test_case = LLMTestCase(
        input="I'm on an F-1 visa, how long can I stay in the US after graduation?",
        actual_output="You can stay up to 30 days after completing your degree.",
        expected_output="You can stay up to 60 days after completing your degree.",
        retrieval_context=[
            """If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing
            your degree, unless you have applied for and been approved to participate in OPT."""
        ]
    )

    answer_relevancy = AnswerRelevancyMetric(model=openai_llm, threshold=0.5)
    faithfulness = FaithfulnessMetric(model=openai_llm, threshold=0.5)

    assert_test( test_case, metrics=[answer_relevancy, faithfulness])

def test_end_2_end_metric(openai_llm):

    test_case = LLMTestCase(
        input="I'm on an F-1 visa, how long can I stay in the US after graduation?",
        actual_output="You can stay up to 60 days after completing your degree.",
        expected_output="You can stay up to 60 days after completing your degree.",
        retrieval_context=[
            """If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing
            your degree, unless you have applied for and been approved to participate in OPT."""
        ]
    )

    answer_relevancy = AnswerRelevancyMetric(model=openai_llm, threshold=0.5)
    faithfulness = FaithfulnessMetric(model=openai_llm, threshold=0.5)

    dark_humor = GEval(
        name="Dark Humor",
        criteria="Determine how funny the dark humor in the actual output is",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
    )

    assert_test( test_case, metrics=[answer_relevancy, faithfulness, dark_humor])

#The RAG triad is a referenceless evaluation framework for RAG that combines three metrics: AnswerRelevancyMetric, FaithfulnessMetric, and ContextualRelevancyMetric. 
# High scores across all three indicate that your RAG pipeline is using the right hyperparameters end-to-end.
# the contextual precision and contextual recall metric require a labelled expected answer (i.e. the ideal answer to a user input) which may not be possible for everyone
def test_triad_metric(openai_llm):

    test_case = LLMTestCase(
        input="I'm on an F-1 visa, how long can I stay in the US after graduation?",
        actual_output="You can stay up to 60 days after completing your degree.",
        expected_output="You can stay up to 60 days after completing your degree.",
        retrieval_context=[
            """If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing
            your degree, unless you have applied for and been approved to participate in OPT."""
        ]
    )

    answer_relevancy = AnswerRelevancyMetric(model=openai_llm, threshold=0.5)
    faithfulness = FaithfulnessMetric(model=openai_llm, threshold=0.5)
    contextual_relevancy = ContextualRelevancyMetric(model=openai_llm, threshold=0.5)

    assert_test( test_case, metrics=[answer_relevancy, faithfulness, contextual_relevancy])


#mockup rag app
def mock_rag_app(query: str, context: list[str], simulated_answer: str):
    # Pretends the vector DB retrieved the exact context and the LLM answered it
    return simulated_answer, context

def test_synthesized_data(openai_llm):

    # 1. Configure your desired evolution types and weights
    evolution_config = EvolutionConfig(
        evolutions={
            Evolution.REASONING: 0.1,
            Evolution.MULTICONTEXT: 0.1,
            Evolution.CONCRETIZING: 0.1,
            Evolution.CONSTRAINED: 0.1,
            Evolution.COMPARATIVE: 0.1,
            Evolution.HYPOTHETICAL: 0.1,
            Evolution.IN_BREADTH: 0.4,
        },
        num_evolutions=3
    )

    synthesizer = Synthesizer(model=openai_llm, evolution_config=evolution_config)

    #synthesizer = Synthesizer(model=openai_llm)

    # Each inner list is one grouped context
    contexts = [
        ["If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing your degree."],
        ["Students on F-1 visas may apply for Optional Practical Training (OPT) for up to 12 months."]
    ]

    # This returns a list of Golden objects directly
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,  # Generates the expected_output answer key
        max_goldens_per_context=1
    )    

    for golden in goldens:
        # 1. Run your actual RAG pipeline using the synthetic question
        rag_response, retrieved_chunks = mock_rag_app(
            query=golden.input,
            context=golden.context,
            simulated_answer=golden.expected_output  # Or hardcode a wrong answer to test failures
        )

        # 2. Build the test case combining the Golden + your RAG's output
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=rag_response,
            expected_output=golden.expected_output,
            retrieval_context=retrieved_chunks,
        )

        # 3. Evaluate
        assert_test(
            test_case,
            metrics=[
                ContextualRecallMetric(model=openai_llm, threshold=0.2),
                FaithfulnessMetric(model=openai_llm, threshold=0.2),
            ]
        )