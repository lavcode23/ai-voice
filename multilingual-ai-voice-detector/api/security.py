def validate_api_key(api_key: str) -> bool:
    # In production, use environment variable or secure storage
    SECRET_KEY = os.getenv("SECRET_KEY", "SECRET_KEY")
    return api_key == SECRET_KEY