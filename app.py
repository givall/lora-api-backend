from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("🚀 Model yükleniyor...")

# LoRA modeliniz
model_id = "sirali11/esp32-stm32-asistan"

# Base model (LoRA'yı hangi modele eğittiniz?)
base_model_id = "Qwen/Qwen2.5-7B"  # ← BURAYI DEĞİŞTİRİN

# Tokenizer'ı base modelden yükle
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
print("✅ Tokenizer yüklendi!")

# LoRA modelini yükle
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.float32,
    device_map="cpu"
)
print("✅ Model hazır!")

class ChatRequest(BaseModel):
    messages: list[dict]
    max_tokens: int = 256
    temperature: float = 0.7

@app.post("/chat")
async def generate_text(request: ChatRequest):
    try:
        text = tokenizer.apply_chat_template(
            request.messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = generated_ids[:, model_inputs.input_ids.shape[1]:]
        response_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return {"response": response_text}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"status": "LoRA API is running!"}
