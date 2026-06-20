def test_deepeval_assessment(llm_client):
    """Test that the model can perform a deep evaluation of an answer."""
    prompt = (
        "You are an expert evaluator. Assess the following student answer and state whether it is correct. "
        "Question: What is the capital of France? "
        "Student answer: 'The capital of France is Paris.' "
        "Respond with 'Correct' or 'Incorrect' and a one-sentence justification."
    )

    response = llm_client.generate_result(prompt, max_tokens=50, temperature=0.0)
    assert response is not None, "Expected a response from the deepeval prompt"

    response_text = response.get("text", "").strip().lower()
    assert response_text, "Response text should not be empty"
    assert "correct" in response_text, f"Expected evaluation to identify the answer as correct, got: '{response_text}'"
