"""Every test here runs offline: no keys, no network, no microphone."""

import os

import config.env

# Never read a developer's real .env, and give the settings read at import
# time harmless values.
config.env._loaded = True
os.environ.update(
    ANTHROPIC_API_KEY="test",
    LIVEKIT_URL="wss://livekit.test",
    LIVEKIT_API_KEY="test",
    LIVEKIT_API_SECRET="test",
    ELEVENLABS_API_KEY="test",
    ELEVENLABS_VOICE_ID="test",
    AZURE_SPEECH_API_KEY="test",
    AZURE_SPEECH_REGION="test",
    BACKEND_URL="http://backend.test",
    BACKEND_SERVICE_TOKEN="test-token",
)
