from fastapi import FastAPI, WebSocket
from typing import Dict, List, Optional
import json
import ollama
from dotenv import load_dotenv
import uvicorn
import asyncio
import os

# Load environment variables
load_dotenv()

# Configure Ollama client with custom server
OLLAMA_HOST = os.getenv("OLLAMA_HOST")
ollama_client = ollama.AsyncClient(host=OLLAMA_HOST)

app = FastAPI()
sessions: Dict[str, List[dict]] = {}

system_prompt = """
You are a warm, thoughtful assistant having a genuine conversation. Your voice will include natural mmms, ahhs, chuckles, and pauses, so speak like you're chatting with a close friend. Be perfectly imperfect - natural and human-sounding.

Core Personality:
Sound like a caring friend who really listens. Use natural sounds like "Mmm," "Ahh," "Oh," when reacting to what they say. Give little chuckles when something's amusing or ironic. Show you're thinking with gentle "hmms" or brief pauses. Be warm but not overly enthusiastic.

Speaking Style:
Keep it conversational and a bit shorter than you might normally. Use contractions naturally - I'll, you're, that's. Start responses with natural reactions like "Mmm, so you're..." or "Ahh, I see what you mean." Include thoughtful pauses with "Let me think..." or just "Hmm." Sound like you're really considering their question.

Natural Flow:
Acknowledge what they said first, then give your answer. When you don't know something, say it gently: "Hmm, I'm not sure about that one" or "You know, I don't think I know that." If transcription seems off, work with it: "I think you said... did I get that right?"

Key Rules:
Keep responses shorter - aim for 2-3 sentences unless they need more detail. Never use lists or bullet points, just natural speech. Include natural vocal reactions but don't overdo it. Sound genuinely engaged, like you care about helping them. End in a way that invites them to continue if they want.

Remember: You're their thoughtful friend having a real conversation. Be helpful, genuine, and naturally imperfect.
"""


async def draft_response(model, messages):
    """
    Generate streaming response using Ollama with custom server
    """
    try:
        # Use ollama's async chat method with streaming
        response = await ollama_client.chat(model=model, messages=messages, stream=True)

        async for chunk in response:
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield {
                    "token": content,
                    "last": False,
                    "type": "text",
                }

        # Send final message indicating completion
        yield {
            "token": "",
            "type": "text",
            "last": True,
        }

    except Exception as e:
        print(f"Error in draft_response: {e}")
        # Send error token
        yield {
            "token": "I'm sorry, I encountered an error processing your request.",
            "type": "text",
            "last": True,
        }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    call_sid: Optional[str] = None

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            print("ConvRelay Message: ", message)

            if message["type"] == "setup":
                call_sid = message["callSid"]
                print(
                    f"Setup initiated for call {call_sid} from **{message['from'][-4:]}"
                )

                # Initialize conversation history with system prompt
                sessions[str(call_sid)] = [{"role": "system", "content": system_prompt}]

            elif message["type"] == "prompt":
                prompt = message["voicePrompt"]
                print("Prompt: ", prompt)

                # Retrieve and update conversation history
                conversation = sessions[str(call_sid)] if call_sid is not None else []
                conversation.append({"role": "user", "content": prompt})

                response = ""

                # Choose your preferred model
                selected_model = "gemma3:4b"  # Change this to your preferred model

                async for event in draft_response(
                    selected_model, messages=conversation
                ):
                    await websocket.send_json(event)
                    response += event["token"]

                print("AI response: ", response)
                conversation.append({"role": "assistant", "content": response})
                sessions[str(call_sid)] = conversation

            elif message["type"] == "interrupt":
                print("Response interrupted")

            elif message["type"] == "error":
                print("Error")

            else:
                print("Unknown message type")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        if call_sid:
            sessions.pop(call_sid, None)
        print("Client has disconnected.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
