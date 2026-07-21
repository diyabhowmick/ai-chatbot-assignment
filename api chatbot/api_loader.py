import requests

def fetch_api_data():
    url = "https://<API-ENDPOINT>"

    headers = {
        "user": "your_user",
        "pwd": "your_password",
        "accessID": "your_access_id"
    }

    payload = {
        "componentName": "10.200.2.192",
        "componentType": "OS Manager"
    }

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    return response.json()
