import os
import gc
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import uvicorn

app = FastAPI()

# CORS ayarları (Chrome eklentisi için şart)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model bilgisi
MODEL_ID = "sirali11/esp32-stm32-asistan"
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # ← LoRA'nızı hangi modele eğittiniz?

print("=" * 50)
print("🚀 Sunucu başlatılıyor...")
print("=" * 50)

# Tokenizer'ı base modelden yükle (tokenizer bozuk olabilir)
try:
    print(f"📥 Tokenizer yükleniyor: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    print("✅ Tokenizer yüklendi!")
except Exception as e:
    print(f"❌ Tokenizer hatası: {e}")
    print("⚠️ LoRA modelinden deneniyor...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Model'i yükle
try:
    print(f"📥 Model yükleniyor: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="cpu"
    )
    print("✅ Model yüklendi!")
except Exception as e:
    print(f"❌ Model yükleme hatası: {e}")
    raise

print("=" * 50)
print("✨ API hazır!")
print("=" * 50)

class ChatRequest(BaseModel):
    messages: list
    max_tokens: int = 256
    temperature: float = 0.7

@app.get("/")
async def root():
    return {"status": "LoRA API is running!"}

@app.post("/chat")
async def generate_text(request: ChatRequest):
    try:
        print(f"📨 Yeni istek alındı: {request.messages[-1]['content'][:50]}...")
        
        text = tokenizer.apply_chat_template(
            request.messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt")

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

        gc.collect()
        
        print(f"✅ Yanıt gönderildi: {response_text[:50]}...")
        return {"response": response_text}
    
    except Exception as e:
        print(f"❌ Hata: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Sunucuyu başlat
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    print(f"🌐 Sunucu {port} portunda başlatılıyor...")
    uvicorn.run(app, host="0.0.0.0", port=port)
