"""A minimal Streamable HTTP MCP server for tests. It has one tool, "search"."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

queries = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "id" not in message:
            self.send_response(202)
            self.end_headers()
            return
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if message["method"] == "initialize":
            reply["result"] = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
        elif message["params"]["name"] != "search":
            reply["error"] = {"code": -32602, "message": "unknown tool"}
        else:
            queries.append(message["params"]["arguments"]["query"])
            reply["result"] = {"content": [{"type": "text", "text": "a fact"}]}
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d/mcp" % server.server_address[1]
