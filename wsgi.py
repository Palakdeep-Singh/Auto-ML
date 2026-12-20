from app import app
from automl import keepalive

keepalive.start()   # no-op unless running on Render (RENDER_EXTERNAL_URL set)

if __name__ == "__main__":
    app.run()
