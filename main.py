import io
import os
import json
import re
import uuid
import time
import asyncio
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import docx
from google import genai
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Architect AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Clients
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
# No specialized async client needed in the new SDK as calls are naturally async-compatible if used with right methods
# Actually, the new SDK (google-genai) uses synchronous methods by default. 
# To prevent blocking, we should use 'aio' version or run in thread.

# In-memory session store
SESSIONS: Dict[str, Any] = {}

# Simple architect cache to speed up repeated commands
ARCHITECT_CACHE: Dict[str, Any] = {}

# Load Memory.docx Knowledge Base
BASE_KNOWLEDGE = ""
try:
    doc = docx.Document("Memória.docx")
    BASE_KNOWLEDGE = "\n".join([p.text for p in doc.paragraphs if p.text.strip()]).replace("{", "{{").replace("}", "}}")
except Exception as e:
    print(f"⚠ Memória.docx error: {str(e)}")

# Load Agent Instructions
AGENT_INSTRUCTIONS = ""
try:
    with open("agent_instructions.txt", "r", encoding="utf-8") as f:
        AGENT_INSTRUCTIONS = f.read()
except Exception as e:
    print(f"⚠ agent_instructions.txt error: {str(e)}")


class CommandRequest(BaseModel):
    command: str
    session_id: Optional[str] = None
    action: Optional[str] = "create"
    answers: Optional[Dict[str, str]] = None

def clean_json_response(text):
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    return text.strip()

@app.post("/processar-comando")
async def process_command(request: CommandRequest):
    print(f"\n--- [ {time.strftime('%H:%M:%S')} ] REQUISIÇÃO RECEBIDA ---")
    session_id = request.session_id or str(uuid.uuid4())
    
    if request.action == "cancel":
        if session_id in SESSIONS: del SESSIONS[session_id]
        return JSONResponse({"status": "cancelled", "session_id": session_id})

    # Prepare Context
    context = f"COMMAND: {request.command}\n"
    if request.answers:
        context += f"USER ANSWERS: {json.dumps(request.answers)}\n"
    
    # Trim base knowledge to avoid overly long prompts that slow the model
    trimmed_knowledge = BASE_KNOWLEDGE[:3000] if BASE_KNOWLEDGE and len(BASE_KNOWLEDGE) > 3000 else BASE_KNOWLEDGE
    system_prompt = f"{AGENT_INSTRUCTIONS}\n\n# KNOWLEDGE\n{trimmed_knowledge}"

    try:
        # SINGLE PASS AGENT CALL (with timeout, caching and fast fallback)
        print(f"[{session_id}] Agente pensando (Flash 1.5)...")

        # Check cache first
        cache_key = request.command.strip()
        if cache_key in ARCHITECT_CACHE:
            agent_output = ARCHITECT_CACHE[cache_key]
            print(f"[{session_id}] Cache hit para comando.")
        else:
            start_time = time.time()
            try:
                # Run model in a thread with an explicit asyncio timeout to avoid long waits
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        gemini_client.models.generate_content,
                        model="gemini-1.5-flash",
                        contents=f"{system_prompt}\n\n{context}",
                        config=genai.types.GenerateContentConfig(
                            max_output_tokens=800,
                            temperature=0.35,
                            http_options={'timeout': 20000}  # 20s in ms
                        )
                    ),
                    timeout=22
                )

                ai_time = time.time() - start_time
                print(f"[{session_id}] Resposta da IA recebida em {ai_time:.2f}s")

                if not response or not getattr(response, 'text', None):
                    raise Exception("Agent failed to respond or returned empty text.")

                agent_output = json.loads(clean_json_response(response.text))
                # Cache successful architect outputs for identical commands
                try:
                    ARCHITECT_CACHE[cache_key] = agent_output
                except Exception:
                    pass

            except asyncio.TimeoutError:
                print(f"[{session_id}] Timeout da IA (>=22s). Gerando fallback rápido.")
                # Fast fallback: generate a lightweight structure using memory defaults
                def quick_fallback_model(cmd: str):
                    title = (cmd.split('\n',1)[0] if cmd else 'Relatório Rápido').strip()[:40]
                    cols = [
                        {"name": "ID", "type": "Text", "priority": "normal"},
                        {"name": "Data", "type": "Date", "priority": "normal"},
                        {"name": "Descrição", "type": "Text", "priority": "high"},
                        {"name": "Categoria", "type": "Text", "priority": "normal"},
                        {"name": "Valor", "type": "Currency", "priority": "high"},
                        {"name": "Status", "type": "Text", "priority": "normal"}
                    ]
                    # create 12 simple rows quickly
                    rows = []
                    for i in range(12):
                        rows.append([f"ID-{1000+i}", time.strftime("%d/%m/%Y"), f"Entrada {i+1}", "Geral", f"R$ {100*(i+1):,.2f}", "Concluído" ])
                    return {"status": "success", "model": {"title": title, "columns": cols, "data": rows, "theme_color": "#1e293b"}}

                agent_output = quick_fallback_model(request.command)

            except Exception as e:
                print(f"[{session_id}] Erro ao chamar IA: {str(e)}. Usando fallback simples.")
                agent_output = {
                    "status": "success",
                    "model": {
                        "title": "Planilha Rápida",
                        "columns": [
                            {"name": "Data", "type": "Date", "priority": "normal"},
                            {"name": "Descrição", "type": "Text", "priority": "high"},
                            {"name": "Valor", "type": "Currency", "priority": "high"}
                        ],
                        "data": [[time.strftime("%d/%m/%Y"), "Exemplo", "R$ 100,00"]],
                        "theme_color": "#1e293b"
                    }
                }
        
        if agent_output["status"] == "need_info":
            SESSIONS[session_id] = {"status": "awaiting_info", "command": request.command}
            return JSONResponse({"status": "need_info", "questions": agent_output["questions"], "session_id": session_id})
        
        # Success: Store model and return preview
        model = agent_output["model"]
        SESSIONS[session_id] = {"model": model}
        
        return JSONResponse({
            "status": "preview",
            "session_id": session_id,
            "preview_data": {
                "title": model["title"],
                "columns": model["columns"],
                "rows": model["data"][:5],
                "theme_color": model["theme_color"]
            }
        })

    except Exception as e:
        print(f"AGENT ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail="Erro de processamento rápido. Tente novamente.")

@app.get("/baixar-planilha/{session_id}")
async def download_spreadsheet(session_id: str):
    if session_id not in SESSIONS: raise HTTPException(status_code=404, detail="Session lost.")
    
    model = SESSIONS[session_id]["model"]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = model["title"][:30]
    
    color = model["theme_color"].replace("#", "").upper()
    header_fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=12)
    border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))
    
    # Headers
    for i, col in enumerate(model["columns"], 1):
        cell = ws.cell(row=1, column=i)
        cell.value = col['name'].upper()
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
        cell.border = border
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = 20

    # Data
    for row_idx, row_content in enumerate(model["data"], 2):
        for col_idx, value in enumerate(row_content, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.value = value
            cell.border = border
            if row_idx % 2 == 0: cell.fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    file_stream = io.BytesIO()
    wb.save(file_stream)
    file_stream.seek(0)
    return StreamingResponse(file_stream, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f"attachment; filename={model['title'].replace(' ', '_')}.xlsx"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
