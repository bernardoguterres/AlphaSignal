import httpx

# For one attempt; the library's default is 10 minutes, and it makes three.
MODEL_TIMEOUT = httpx.Timeout(60.0, connect=5.0)
