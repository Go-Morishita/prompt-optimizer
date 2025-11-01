import datetime
import os
import requests
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image
import os


load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

input_original_path = "inputs/sea.png"
input_mask_path = "inputs/sea-mask.png"

with Image.open(input_original_path) as img:
    if img.mode != "RGBA":
        img = img.convert("RGBA")
        img.save(input_original_path)

with Image.open(input_mask_path) as img:
    if img.mode != "RGBA":
        img = img.convert("RGBA")
        img.save(input_mask_path)

response = client.images.edit(
    model="dall-e-2",
    image=open("inputs/gun.png", "rb"),
    mask=open("inputs/gun-mask.png", "rb"),
    prompt=(
        "Please convert the gun into candy."
    ),
    n=1,
    size="1024x1024"
)

image_url = response.data[0].url

os.makedirs("outputs", exist_ok=True)
filename = f"outputs/{datetime.datetime.now().isoformat()}.png"

with open(filename, "wb") as f:
    f.write(requests.get(image_url).content)
print("Saved to", filename)