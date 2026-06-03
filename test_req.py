import urllib.request
import json
data = json.dumps({"doctor_id": "test", "message": "test"}).encode('utf-8')
req = urllib.request.Request('http://127.0.0.1:8001/chat', data=data, headers={'Content-Type': 'application/json'})
print(urllib.request.urlopen(req).read().decode())
