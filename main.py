from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model import EigenfaceManager
import cv2
import numpy as np
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = EigenfaceManager()

@app.on_event("startup")
def startup():
    base_path = os.path.dirname(os.path.abspath(__file__))
    manager.train(base_path)

@app.post("/predict")
async def predict_face(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        # Baca gambar dalam warna agar Face Cascade bekerja maksimal
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) 
        
        name, score = manager.predict(img)
        
        # NILAI AMBANG BATAS (THRESHOLD)
        # Diubah ke 10000 agar foto miring/ekstrem tetap terdeteksi
        final_name = name if score < 10000 else "Tidak Dikenal"
        
        return {
            "name": final_name,
            "confidence": round(score, 2),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)