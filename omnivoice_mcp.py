#!/usr/bin/env python3
"""
OmniVoice MCP (Model Context Protocol) Server CLI Runner.
Launch this file directly with Claude Desktop, Cursor, Antigravity, or any MCP client:

Example claude_desktop_config.json:
{
  "mcpServers": {
    "omnivoice": {
      "command": "python",
      "args": ["D:/TOOL YOUTUBE/TOOL VOICE VN COLAB/omnivoice_mcp.py"]
    }
  }
}
"""

import os
import sys

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from omnivoice.mcp.server import main

if __name__ == "__main__":
    main()
