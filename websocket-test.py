import asyncio
import websockets
import json


async def test_websocket():
    uri = "ws://localhost:8080/ws"

    try:
        async with websockets.connect(uri) as websocket:
            print("Connected to WebSocket!")

            # Test 1: Setup message
            setup_message = {
                "type": "setup",
                "callSid": "test-call-123",
                "from": "+1234567890",
            }

            await websocket.send(json.dumps(setup_message))
            print("Sent setup message")

            # Test 2: Send a prompt
            prompt_message = {
                "type": "prompt",
                "voicePrompt": "Hello, can you hear me?",
            }

            await websocket.send(json.dumps(prompt_message))
            print("Sent prompt message")

            # Listen for response tokens
            response_tokens = []
            while True:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=30.0)
                    data = json.loads(response)
                    print(f"Received: {data}")

                    if data.get("type") == "text":
                        response_tokens.append(data.get("token", ""))
                        if data.get("last", False):
                            break

                except asyncio.TimeoutError:
                    print("Timeout waiting for response")
                    break

            full_response = "".join(response_tokens)
            print(f"\nFull AI Response: '{full_response}'")

    except Exception as e:
        print(f"Connection failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_websocket())
