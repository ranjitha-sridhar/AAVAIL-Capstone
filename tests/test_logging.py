from src.utils import log_prediction

def test_logging():
    try:
        log_prediction([100, 200])
    except Exception as e:
        assert False, f"Logging failed: {e}"