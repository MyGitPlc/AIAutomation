import requests
import time
import pytest
from deepeval.test_case import LLMTestCase
 
class OllamaTestClient:
 
    def __init__(self, model="tinyllama:latest", host="localhost", port=11434):
        self.model = model
        self.host = host
        self.port = port
        self.endpoint = f"http://{host}:{port}/api/generate"
       
    def check_model_available(self):
        """Check if the model is available in Ollama"""
        try:
            response = requests.get(f"http://{self.host}:{self.port}/api/tags", timeout=5)
            if response.status_code == 200:
                models_data = response.json()
                available_models = [m["name"] for m in models_data.get("models", [])]
                return self.model in available_models
            else:
                print(f"Failed to fetch models: {response.status_code}")
                return False
        except Exception as e:
            print(f"Error checking model availability: {e}")
            return False
   
    def generate_result(self, prompt, max_tokens=100, temperature=0.7):
        """Generate text using the Ollama model"""
        start_time=time.time()
        try:
            response = requests.post(self.endpoint, json={
                "model": self.model,    
                "prompt": prompt,
                "stream": False,
                "temperature": temperature
            }, timeout=30)
            end_time=time.time()
            if response.status_code == 200:
                result= response.json()
                return{
                    "text": result["response"],
                    "prompt_token":len(prompt.split()),
                    "completion_token":len(result["response"].split()),
                    "latency": end_time-start_time
                }
            else:
                print(f"Failed to generate text: {response.status_code}")
                return None
        except Exception as e:
            print(f"Error generating text: {e}")
            return None
 
 
class OllamaJudge:
    def __init__(self, model="tinyllama:latest", host="localhost", port=11434):
        self.client = OllamaTestClient(model=model, host=host, port=port)
 
    def evaluate(self, test_case, metric_name="relevancy"):
        prompt = (
            "You are an expert evaluator. Judge the actual answer against the expected answer.\n"
            f"Question: {test_case.input}\n"
            f"Expected Output: {test_case.expected_output}\n"
            f"Actual Output: {test_case.actual_output}\n"
            "Respond with 'Passed' or 'Failed' and a short explanation."
        )
        response = self.client.generate_result(prompt, max_tokens=120, temperature=0.0)
        if response is None:
            return {"passed": False, "score": 0.0, "reasoning": "No response from judge"}
 
        text = response.get("text", "").strip()
        lowered = text.lower()
        passed = any(token in lowered for token in ["passed", "correct", "yes", "true"]) and "fail" not in lowered
        score = 1.0 if passed else 0.0
        return {"passed": passed, "score": score, "reasoning": text}
 
 
@pytest.fixture
def llm_client():
    client=OllamaTestClient(model="tinyllama:latest")
    return client
 