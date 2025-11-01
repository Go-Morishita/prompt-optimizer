import os,datetime,requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

prompt="loating antique pocket watch, transparent case showing gears, starry sky background"

res=client.images.generate(
    model="dall-e-3",
    prompt=prompt,
    n=1,
    size="1024x1024"
)

url=res.data[0].url
os.makedirs("outputs",exist_ok=True)
filename=f"outputs/{datetime.datetime.now().isoformat()}.png"
with open(filename,"wb") as f:
    f.write(requests.get(url).content)
print("Saved to",filename)
