from xml.parsers.expat import model
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Response, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from modules.inference import run_inference
from modules.on_load import list_models_from_json


# uruchomienie servera: uvicorn main:app --reload
# domyślny port: http://127.0.0.1:8000 


app=FastAPI()

import logging
logging.basicConfig(level=logging.INFO)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logging.info(f"➡️ Request: {request.method} {request.url}")
    try:
        response = await call_next(request)
    except Exception as e:
        logging.exception(f"❌ Exception podczas obsługi {request.method} {request.url}: {e}")
        raise
    logging.info(f"⬅️ Response status: {response.status_code}")
    return response

# Middleware CORS
# Umożliwia dostęp do API z innego źródła (np. frontend na localhost:3000) -- 
#  -- standardowo gdy api i backend sa na tej samej domenie na serwerze to nie jest potrzebne. 
# Chroni backend przed dostepem z poziomu inych aplikajci (dopuszcza tylko dozwolone zrodla)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ← adres frontendu, lub * tj. wszystkie domeny
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/models")
async def root():
    models = list_models_from_json()
    return {"availableModels": models}

@app.post("/predict")
async def predict(
    model: str = Form(...),
    left_img: UploadFile = File(...),
    right_img: UploadFile = File(...),
    grad_cam_intensity: int = Form(100),
    cut_guided_backprop: bool = Form(False)
):
    left_bytes = await left_img.read()
    right_bytes = await right_img.read()   

    # tu twoje modele / przetwarzanie
    response = run_inference(model, left_bytes, right_bytes, grad_cam_intensity/100, cut_guided_backprop)

    return JSONResponse(content={
        "similarityScore": round(float(response['similarity_score']),3),
        "grayLeft": response['gray_left'],
        "grayRight": response['gray_right'],
        "edgesLeft": response['edges_left'],
        "edgesRight": response['edges_right'],
        "magLeft": response['mag_left'],
        "magRight": response['mag_right'],
        "orientLeft": response['orient_left'],
        "orientRight": response['orient_right'],
        "hogLeft": response['hog_left'],
        "hogRight": response['hog_right'],
        "fftLeft": response['fft_left'],
        "fftRight": response['fft_right'],
        "leftGradCamPos": response['left_gradcam_pos'],
        "rightGradCamNeg": response['right_gradcam_neg'],
        "leftGradCamNeg": response['left_gradcam_neg'],
        "rightGradCamPos": response['right_gradcam_pos'],
        "leftGuidedBackprop": response['left_guided_backprop'],
        "rightGuidedBackprop": response['right_guided_backprop'],
        "leftGuidedGradCamPos": response['left_guided_gradcam_pos'],
        "rightGuidedGradCamNeg": response['right_guided_gradcam_neg'],
        "leftGuidedGradCamNeg": response['left_guided_gradcam_neg'],
        "rightGuidedGradCamPos": response['right_guided_gradcam_pos'],
        'accuracy': round(float(response['accuracy']),2),
        'f1_score': round(float(response['f1_score']),2),
        'precision': round(float(response['precision']),2),
        'recall': round(float(response['recall']),2),
        'best_threshold': round(float(response['best_threshold']),3),
    })
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)    