"""
Simple REST API server for the Bug Localizer.
Run this to enable the VS Code extension.

Usage:
    python api_server.py
    
Then in VS Code, the extension will connect to http://localhost:8000
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

# ============================================================
# MODEL DEFINITION (same as training)
# ============================================================
class BugLocalizer(nn.Module):
    def __init__(self, num_classes=4, max_lines=50, hidden_dim=256, dropout=0.3, freeze_layers=10):
        super().__init__()
        self.codebert = AutoModel.from_pretrained('microsoft/codebert-base')
        self.codebert_dim = 768
        for param in self.codebert.embeddings.parameters():
            param.requires_grad = False
        for i in range(freeze_layers):
            for param in self.codebert.encoder.layer[i].parameters():
                param.requires_grad = False
        self.cnn1 = nn.Conv1d(self.codebert_dim, hidden_dim, kernel_size=3, padding=1)
        self.cnn2 = nn.Conv1d(self.codebert_dim, hidden_dim, kernel_size=5, padding=2)
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads=4, dropout=dropout, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.localizer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.max_lines = max_lines
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids, attention_mask, line_boundaries, line_mask):
        outputs = self.codebert(input_ids, attention_mask=attention_mask)
        x = outputs.last_hidden_state
        x_t = x.transpose(1, 2)
        c1 = F.relu(self.cnn1(x_t))
        c2 = F.relu(self.cnn2(x_t))
        x = torch.cat([c1, c2], dim=1).transpose(1, 2)
        x, _ = self.lstm(x)
        x, _ = self.attention(x, x, x, key_padding_mask=(attention_mask == 0))
        x = self.dropout(x)
        pooled = x.mean(dim=1)
        class_logits = self.classifier(pooled)
        batch_size = x.size(0)
        line_emb = torch.zeros(batch_size, self.max_lines, x.size(-1), device=x.device)
        for b in range(batch_size):
            for l in range(self.max_lines):
                start, end = line_boundaries[b, l]
                if start < end and start < x.size(1):
                    line_emb[b, l] = x[b, start:min(end, x.size(1))].mean(dim=0)
        local_logits = self.localizer(line_emb).squeeze(-1)
        local_logits = local_logits.masked_fill(line_mask == 0, -1e4)
        return {'classification': class_logits, 'localization': local_logits}


# ============================================================
# API SETUP
# ============================================================
app = FastAPI(
    title="Java Bug Localizer API",
    description="AI-powered bug detection and localization for Java code",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class AnalyzeRequest(BaseModel):
    code: str
    top_k: int = 5

class SuspiciousLine(BaseModel):
    line_number: int
    score: float
    content: str

class AnalyzeResponse(BaseModel):
    bug_type: str
    bug_type_confidence: float
    is_clean: bool
    class_probabilities: dict
    suspicious_lines: List[SuspiciousLine]
    num_lines: int

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


# ============================================================
# GLOBAL MODEL
# ============================================================
BUG_TYPES = ['control_flow', 'wrong_variable', 'missing_case', 'no_bug']

class ModelManager:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = 'cpu'
        self.max_length = 256
        self.max_lines = 50
    
    def load(self, model_path: str):
        print(f"Loading model from: {model_path}")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device: {self.device}")
        
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base')
        
        print("Loading model...")
        self.model = BugLocalizer(num_classes=4, max_lines=50)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")
    
    def predict(self, code: str, top_k: int = 5) -> dict:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        lines = code.strip().split('\n')
        num_lines = len(lines)
        
        # Tokenize
        encoded = self.tokenizer(
            code,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Line boundaries
        effective_lines = min(num_lines, self.max_lines)
        tokens_per_line = max(1, (self.max_length - 2) // max(effective_lines, 1))
        
        line_boundaries = torch.zeros(1, self.max_lines, 2, dtype=torch.long, device=self.device)
        for i in range(effective_lines):
            line_boundaries[0, i, 0] = min(1 + i * tokens_per_line, self.max_length - 1)
            line_boundaries[0, i, 1] = min(1 + (i + 1) * tokens_per_line, self.max_length)
        
        line_mask = torch.zeros(1, self.max_lines, device=self.device)
        line_mask[0, :effective_lines] = 1
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, line_boundaries, line_mask)
        
        # Process results
        class_probs = torch.softmax(outputs['classification'], dim=-1)[0]
        bug_type_idx = class_probs.argmax().item()
        bug_type = BUG_TYPES[bug_type_idx]
        confidence = float(class_probs[bug_type_idx])
        is_clean = bug_type == 'no_bug'
        
        line_probs = torch.sigmoid(outputs['localization'])[0][:num_lines].cpu().numpy()
        
        # Get top-k suspicious lines
        suspicious_lines = []
        if not is_clean:
            sorted_indices = line_probs.argsort()[::-1][:top_k]
            for idx in sorted_indices:
                score = float(line_probs[idx])
                if score > 0.1:
                    suspicious_lines.append({
                        'line_number': int(idx) + 1,
                        'score': score,
                        'content': lines[idx].strip() if idx < len(lines) else '',
                    })
        
        return {
            'bug_type': bug_type,
            'bug_type_confidence': confidence,
            'is_clean': is_clean,
            'class_probabilities': {BUG_TYPES[i]: float(class_probs[i]) for i in range(4)},
            'suspicious_lines': suspicious_lines,
            'num_lines': num_lines,
        }


# Global instance
manager = ModelManager()


# ============================================================
# API ENDPOINTS
# ============================================================
@app.on_event("startup")
async def startup():
    model_path = os.environ.get("MODEL_PATH", "best_model.pt")
    if os.path.exists(model_path):
        manager.load(model_path)
    else:
        print(f"WARNING: Model not found at {model_path}")
        print("Set MODEL_PATH environment variable or place best_model.pt in current directory")


@app.get("/health", response_model=HealthResponse)
async def health():
    return {
        "status": "healthy",
        "model_loaded": manager.model is not None,
        "device": manager.device,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    if manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.code.strip():
        raise HTTPException(status_code=400, detail="Empty code")
    
    try:
        result = manager.predict(request.code, request.top_k)
        return AnalyzeResponse(
            bug_type=result['bug_type'],
            bug_type_confidence=result['bug_type_confidence'],
            is_clean=result['is_clean'],
            class_probabilities=result['class_probabilities'],
            suspicious_lines=[SuspiciousLine(**l) for l in result['suspicious_lines']],
            num_lines=result['num_lines'],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Java Bug Localizer API",
        "version": "1.0.0",
        "description": "AI-powered bug detection and localization for Java code",
        "endpoints": {
            "/": "API information (this endpoint)",
            "/health": "Health check - GET",
            "/analyze": "Analyze Java code - POST",
            "/docs": "Interactive API documentation (Swagger UI)",
            "/redoc": "Alternative API documentation (ReDoc)",
        },
        "model_status": "loaded" if manager.model is not None else "not loaded",
        "device": manager.device if manager.model else None,
    }


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print("="*60)
    print("JAVA BUG LOCALIZER API SERVER")
    print("="*60)
    print(f"\nStarting server at http://0.0.0.0:{port}")
    print(f"API docs at http://0.0.0.0:{port}/docs")
    print("\nPress Ctrl+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
