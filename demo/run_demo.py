"""Demo script for running the Streamlit application."""

import subprocess
import sys
import os
from pathlib import Path


def main():
    """Run the Streamlit demo application."""
    
    # Get the project root directory
    project_root = Path(__file__).parent.parent
    
    # Path to the Streamlit app
    app_path = project_root / "demo" / "streamlit_app.py"
    
    if not app_path.exists():
        print(f"Error: Streamlit app not found at {app_path}")
        print("Please ensure the demo/streamlit_app.py file exists.")
        sys.exit(1)
    
    print("🚗 Starting Connected Vehicle AI Demo...")
    print("=" * 50)
    print("⚠️  IMPORTANT DISCLAIMER:")
    print("This is a research and educational demonstration only.")
    print("NOT intended for safety-critical applications.")
    print("=" * 50)
    print()
    
    # Check if Streamlit is installed
    try:
        import streamlit
        print(f"✓ Streamlit version: {streamlit.__version__}")
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
        print("✓ Streamlit installed successfully")
    
    # Run the Streamlit app
    try:
        print("🌐 Launching web interface...")
        print("The demo will open in your default web browser.")
        print("If it doesn't open automatically, go to: http://localhost:8501")
        print()
        print("Press Ctrl+C to stop the demo.")
        print()
        
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(app_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user. Goodbye!")
    except Exception as e:
        print(f"❌ Error running demo: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
