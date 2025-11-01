from pathlib import Path
from google.cloud import vision
from google.oauth2 import service_account

KEY_FILENAME="seventh-voltage-476902-k0-d69b983a29c8.json"

def _make_client()->vision.ImageAnnotatorClient:
    key_path=Path(__file__).with_name(KEY_FILENAME)
    creds=service_account.Credentials.from_service_account_file(str(key_path))
    return vision.ImageAnnotatorClient(credentials=creds)

def analyze_image(image_bytes:bytes=None,image_url:str=None):
    client=_make_client()
    if image_bytes:
        image=vision.Image(content=image_bytes)
    elif image_url:
        image=vision.Image(source=vision.ImageSource(image_uri=image_url))
    else:
        raise ValueError("provide image_bytes or image_url")
    features=[
        vision.Feature(type=vision.Feature.Type.LABEL_DETECTION),
        vision.Feature(type=vision.Feature.Type.OBJECT_LOCALIZATION),
        vision.Feature(type=vision.Feature.Type.WEB_DETECTION),
    ]
    req=vision.AnnotateImageRequest(image=image,features=features)
    res=client.annotate_image(request=req)
    if res.error.message:
        raise RuntimeError(res.error.message)
    return {
        "labels":[(l.description,l.score) for l in (res.label_annotations or [])],
        "objects":[{"name":o.name,"score":o.score,"bbox":[(v.x,v.y) for v in o.bounding_poly.normalized_vertices]} for o in (res.localized_object_annotations or [])],
        "web_best_guess":[g.label for g in (res.web_detection.best_guess_labels or [])] if res.web_detection else [],
    }

def print_analysis(r:dict):
    print("== Labels ==")
    if r.get("labels"):
        for i,(d,s) in enumerate(r["labels"],1):
            print(f"{i}. {d}  {s:.3f}")
    else:
        print("(none)")
    print("\n== Objects ==")
    if r.get("objects"):
        for i,o in enumerate(r["objects"],1):
            if len(o["bbox"])>=4:
                (x1,y1)=o["bbox"][0];(x3,y3)=o["bbox"][2]
                bbox=f"({x1:.3f},{y1:.3f})->({x3:.3f},{y3:.3f})"
            else:
                bbox=str(o["bbox"])
            print(f"{i}. {o['name']}  {o['score']:.3f}  {bbox}")
    else:
        print("(none)")
    print("\n== Web Best Guess ==")
    w=r.get("web_best_guess") or []
    print(", ".join(w) if w else "(none)")

if __name__=="__main__":
    with open("inputs/gun.png","rb") as f:
        result=analyze_image(image_bytes=f.read())
    print_analysis(result)
