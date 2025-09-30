from pathlib import Path
import json

def list_models_from_json():
    BASE_DIR = Path(__file__).resolve()
    MODELS_DIR = BASE_DIR.parent.parent / "models"
    
    model_names = []
    for json_file in MODELS_DIR.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "model_name" in data:
                model_names.append(data["model_name"])
        except Exception as e:
            print(f"Błąd przy pliku {json_file}: {e}")
    
    return model_names