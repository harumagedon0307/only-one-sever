import requests

url = "http://127.0.0.1:8000/face/classification_face"
image_path = "back2/test_images/test.jpg"

with open(image_path, "rb") as f:
    files = {"face_img": f}
    response = requests.post(url, files=files)

print(response.status_code)
print(response.json())