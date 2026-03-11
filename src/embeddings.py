import boto3
import json

bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')

def invoke_bedrock(prompt: str, max_tokens: int = 500, temperature: float = 0.3) -> str:
    response = bedrock.converse(
        modelId="us.amazon.nova-lite-v1:0",
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": temperature}
    )
    return response["output"]["message"]["content"][0]["text"]

def create_embedding(text: str) -> list:
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text})
    )
    result = json.loads(response["body"].read())
    return result["embedding"]
