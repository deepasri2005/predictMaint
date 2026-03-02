"""
PredictMaint AI v4 — Production Entry Point
For Render Deployment
"""

import os

def main():
    # Set working directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Initialize database only (DO NOT train on server)
    from train_model import init_database
    init_database()
    print("✓ Models loaded")
    print("✓ Database initialized")

    # Import Flask app
    from app import app

    # Render requires host 0.0.0.0 and dynamic port
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)

if __name__ == '__main__':
    main()