import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from google import genai
from google.genai import types
import json, re, cv2, os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'))
img_path = 'archive/Testing/meningioma/Te-me_1.jpg'
if not os.path.exists(img_path):
    print("No image")
else:
    with open(img_path, 'rb') as f:
        img_bytes = f.read()

    img_cv = cv2.imread(img_path)
    h_img, w_img = img_cv.shape[:2]

    prompt = f"""You are an expert radiologist AI. Find the brain tumor in this MRI.
Return the bounding box in the format [ymin, xmin, ymax, xmax], where values are scaled between 0 and 1000.
Return ONLY JSON:
{{"box_2d": [ymin, xmin, ymax, xmax], "note": "short description of location in Vietnamese"}}
No markdown formatting or explanations."""

    r = client.models.generate_content(
        model='gemini-2.5-flash-lite',
        contents=[types.Part.from_bytes(data=img_bytes, mime_type='image/jpeg'), prompt],
        config=types.GenerateContentConfig(temperature=0.0)
    )
    
    print("RAW:", r.text)
    try:
        clean = re.sub(r'```[a-zA-Z]*\n?', '', r.text).replace('```','').strip()
        data = json.loads(clean)
        ymin, xmin, ymax, xmax = data["box_2d"]
        x = int(xmin * w_img / 1000)
        y = int(ymin * h_img / 1000)
        w = int((xmax - xmin) * w_img / 1000)
        h = int((ymax - ymin) * h_img / 1000)
        print(f"PIXELS: x={x}, y={y}, w={w}, h={h}")
    except Exception as e:
        print("PARSE ERROR", e)
