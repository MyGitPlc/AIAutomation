def test_basic_response(llm_client):
    """Test basic response generation using the llm_client fixture"""
    response = llm_client.generate_result("What is the capital of France?", max_tokens=50, temperature=0.5)
    assert response is not None, "Response should not be None"
    assert response.get("text") is not None, "Response text should not be None"
    assert len(response.get("text")) > 0, "Response text should not be empty"
 
 
def test_simpleqa(llm_client):
    """Test simple question answering capability of the model"""
    prompt = "What is capital of France?"
    response = llm_client.generate_result(prompt, max_tokens=10, temperature=0.5)
    response_text = response.get("text", "").strip().lower()
    assert "paris" in response_text, f"Expected 'paris' show in response', got '{response_text}'"
 
def test_multiple_turns(llm_client):
    """Test multiple turns of conversation"""
    prompt1 = """
    user: My name is sam.
    Assistant: Hello Sam! How can I assist you today?
    user: What is my name?"""
    response1 = llm_client.generate_result(prompt1, max_tokens=10, temperature=0.5)
    response_text1 = response1.get("text", "").strip().lower()
    assert "sam" in response_text1, f"Expected 'sam' show in response', got '{response_text1}'"


def test_response_token_metrics(llm_client):
    """Test response includes token metrics and latency"""
    response = llm_client.generate_result("Say hello", max_tokens=10, temperature=0.5)
    assert response is not None, "Response should not be None"
    assert response.get("prompt_token", 0) > 0, "Prompt token count should be positive"
    assert response.get("completion_token", 0) >= 0, "Completion token count should be non-negative"
    assert response.get("latency", -1) >= 0, "Latency should be non-negative"


def test_translation_followup(llm_client):
    """Test the model can handle a simple translation request"""
    prompt = "Translate 'hello' to Spanish."
    response = llm_client.generate_result(prompt, max_tokens=10, temperature=0.5)
    response_text = response.get("text", "").strip().lower()
    assert "hola" in response_text, f"Expected translation result to contain 'hola', got '{response_text}'"