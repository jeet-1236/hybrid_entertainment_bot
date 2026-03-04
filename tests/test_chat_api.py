"""Test the chat API endpoint."""
import requests
import json

BASE_URL = "http://localhost:5000"

tests = [
    "Hi there!",
    "I want to watch a good Bollywood thriller",
    "I am feeling romantic",
    "Best Telugu movies",
    "Suggest happy songs",
]

for msg in tests:
    try:
        r = requests.post(f"{BASE_URL}/api/chat", json={"message": msg}, timeout=30)
        data = r.json()
        intent = data.get("intent", "unknown")
        results = len(data.get("results", []))
        response = data.get("response", "")[:200]
        suggestions = data.get("suggestions", [])
        prefs = data.get("preferences", "")
        
        print(f"\n{'='*60}")
        print(f"USER: {msg}")
        print(f"Intent: {intent}")
        print(f"Results: {results}")
        print(f"Response: {response}...")
        print(f"Suggestions: {suggestions}")
        if prefs:
            print(f"Preferences: {prefs}")
    except Exception as e:
        print(f"\nERROR for '{msg}': {e}")
