#!/usr/bin/env python3
"""
Run this to see exactly what Puter sends back for a streaming request.
Usage: python debug_stream.py <your_puter_token>
"""
import sys
import httpx
import json

token = sys.argv[1] if len(sys.argv) > 1 else input("Paste your Puter token: ").strip()

url = "https://api.puter.com/puterai/openai/v1/chat/completions"
payload = {
    "model": "claude-opus-4-7",
    "messages": [{"role": "user", "content": "Say hello in 5 words."}],
    "stream": True,
}
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}

print(f"\n--- Sending request to {url} ---\n")

with httpx.Client(timeout=30.0) as client:
    with client.stream("POST", url, json=payload, headers=headers) as resp:
        print(f"Status: {resp.status_code}")
        print(f"Headers: {dict(resp.headers)}\n")
        print("--- Raw response body (each chunk on its own line) ---")
        chunk_num = 0
        for chunk in resp.iter_text():
            chunk_num += 1
            # Show non-printable chars as repr so we see \n \r etc
            print(f"[chunk {chunk_num}] {repr(chunk)}")
            if chunk_num >= 30:
                print("... (stopping after 30 chunks)")
                break

print("\n--- Done ---")
