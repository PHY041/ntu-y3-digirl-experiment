import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

MODEL_PATH = "THUDM/cogvlm2-llama3-chat-19B"
device = torch.device("mps") if torch.backends.mps.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True).to(device)

# Load and preprocess image (optional)
image = Image.open("/Users/studentpang/Desktop/Y3S1/Y3S1.jpg").convert('RGB')

# Generate responses based on text and/or image input
inputs = tokenizer("Your input text", return_tensors="pt").to(device)
outputs = model.generate(**inputs)
print(tokenizer.decode(outputs[0]))
