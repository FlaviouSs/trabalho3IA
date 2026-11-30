"""Model Context Protocol (MCP) Host, Client, and Server contract over Q4 domain tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import sys
from typing import Any, Protocol

from agente.tools import ToolRegistry, create_default_registry


MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "california-housing-mcp", "version": "1.0.0"}

JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602


class MCPTransport(Protocol):
    """Transport boundary connecting an MCPClient to an MCPServer."""

    def send(self, request: dict[str, Any]) -> dict[str, Any]: ...


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error_obj: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error_obj["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": error_obj}


class MCPServer:
    """MCP Server exposing domain tools strictly through JSON-RPC 2.0 endpoints."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or create_default_registry()
        self.server_info = dict(SERVER_INFO)
        self.protocol_version = MCP_PROTOCOL_VERSION

    def handle_request(self, request: Any) -> dict[str, Any]:
        """Process a single JSON-RPC 2.0 MCP request and return a compliant response."""
        if not isinstance(request, Mapping) or request.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")

        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})

        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "Missing or invalid 'method'.")
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "Field 'params' must be an object.")

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": self.server_info,
                },
            )

        if method == "tools/list":
            tools_payload = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                }
                for tool in self.registry.list_definitions()
            ]
            return _jsonrpc_result(req_id, {"tools": tools_payload})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_PARAMS,
                    "Method 'tools/call' requires non-empty string 'params.name'.",
                )
            outcome = self.registry.execute(tool_name, arguments)
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(outcome, indent=2)}],
                    "structuredContent": outcome,
                    "isError": not outcome["ok"],
                },
            )

        return _jsonrpc_error(
            req_id,
            JSONRPC_METHOD_NOT_FOUND,
            f"Unsupported MCP method '{method}'.",
        )


class InProcessMCPTransport:
    """In-memory JSON-RPC transport preserving exact wire payloads without opening sockets."""

    def __init__(self, server: MCPServer) -> None:
        self._server = server

    def send(self, request: dict[str, Any]) -> dict[str, Any]:
        """Serialize/deserialize round-trip via JSON so wire schemas match stdio/HTTP."""
        wire_request = json.loads(json.dumps(request))
        wire_response = self._server.handle_request(wire_request)
        return json.loads(json.dumps(wire_response))


@dataclass(frozen=True)
class MCPExchange:
    """Recorded JSON-RPC request/response pair for observability."""

    request: dict[str, Any]
    response: dict[str, Any]


class MCPClient:
    """MCP Client owned by the agent Host to negotiate and invoke server tools."""

    def __init__(self, transport: MCPTransport) -> None:
        self._transport = transport
        self._next_id = 1
        self.history: list[MCPExchange] = []
        self.initialized = False

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
            "params": params if params is not None else {},
        }
        self._next_id += 1
        response = self._transport.send(request)
        self.history.append(MCPExchange(request=request, response=response))
        if "error" in response:
            err = response["error"]
            raise RuntimeError(f"MCP protocol error ({err.get('code')}): {err.get('message')}")
        return response["result"]

    def initialize(self) -> dict[str, Any]:
        """Perform capability negotiation handshake with the MCP Server."""
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "clientInfo": {"name": "california-agent-client", "version": "1.0.0"},
                "capabilities": {},
            },
        )
        self.initialized = True
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover available tool schemas from the MCP Server via tools/list."""
        result = self._rpc("tools/list")
        return list(result.get("tools", []))

    def call_tool(self, name: str, arguments: Any) -> dict[str, Any]:
        """Invoke a specific tool on the MCP Server via tools/call."""
        return self._rpc("tools/call", {"name": name, "arguments": arguments})


class MCPHostSession:
    """Host runtime orchestrating the LLM/ReAct loop and delegating tool calls via MCPClient."""

    def __init__(
        self,
        name: str = "CaliforniaAgentHost",
        registry: ToolRegistry | None = None,
    ) -> None:
        self.name = name
        self.server = MCPServer(registry=registry)
        self.client = MCPClient(InProcessMCPTransport(self.server))
        self.tools_catalog: list[dict[str, Any]] = []

    def startup(self) -> list[dict[str, Any]]:
        """Initialize the MCP connection and cache the discovered tool contracts."""
        self.client.initialize()
        self.tools_catalog = self.client.list_tools()
        return self.tools_catalog

    def invoke(self, tool_name: str, arguments: Any) -> dict[str, Any]:
        """Execute a tool call through MCPClient and return the structured outcome."""
        if not self.client.initialized:
            self.startup()
        mcp_result = self.client.call_tool(tool_name, arguments)
        return dict(mcp_result["structuredContent"])


def serve_stdio(server: MCPServer | None = None) -> None:
    """Run a newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    active_server = server or MCPServer()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            response = _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, f"Invalid JSON: {exc}")
        else:
            response = active_server.handle_request(request)
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


def main() -> None:
    """Demonstrate Host -> MCP Client -> MCP Server architecture and live protocol payloads."""
    if "--stdio" in sys.argv[1:]:
        serve_stdio()
        return

    host = MCPHostSession()
    catalog = host.startup()

    print("=" * 92)
    print("[1/3] MCP Component Architecture (Host -> Client -> Server)")
    print("=" * 92)
    print(f"Host       : {host.name} (owns ReAct/LLM orchestration loop and security policy)")
    print("MCP Client : MCPClient over InProcessMCPTransport (manages JSON-RPC ids & framing)")
    print(
        f"MCP Server : {SERVER_INFO['name']} v{SERVER_INFO['version']} "
        f"(protocol {MCP_PROTOCOL_VERSION}, wraps ToolRegistry)"
    )

    print("\n" + "=" * 92)
    print("[2/3] JSON-RPC 2.0 Discovery: tools/list Metadata (predict_california_housing_price)")
    print("=" * 92)
    list_exchange = host.client.history[1]
    pred_tool_meta = next(
        t for t in catalog if t["name"] == "predict_california_housing_price"
    )
    print("Request:")
    print(json.dumps(list_exchange.request, indent=2))
    print("\nResponse excerpt (predict_california_housing_price schema):")
    print(json.dumps({"tools": [pred_tool_meta]}, indent=2))

    print("\n" + "=" * 92)
    print("[3/3] JSON-RPC 2.0 Execution: tools/call (Valid & Validation-Rejected Payloads)")
    print("=" * 92)
    valid_args = {
        "MedInc": 5.2,
        "HouseAge": 28.0,
        "AveRooms": 6.1,
        "AveBedrms": 1.1,
        "Population": 1150.0,
        "AveOccup": 2.7,
        "Latitude": 37.77,
        "Longitude": -122.42,
    }
    host.invoke("predict_california_housing_price", valid_args)
    valid_exchange = host.client.history[-1]
    print("\n--- Valid tools/call Request ---")
    print(json.dumps(valid_exchange.request, indent=2))
    print("\n--- Valid tools/call Response (isError=False) ---")
    print(json.dumps(valid_exchange.response, indent=2))

    host.invoke("predict_california_housing_price", {"MedInc": 5.2, "Latitude": 10.0})
    invalid_exchange = host.client.history[-1]
    print("\n--- Invalid tools/call Request (Missing & Out-of-Bounds) ---")
    print(json.dumps(invalid_exchange.request, indent=2))
    print("\n--- Invalid tools/call Response (isError=True) ---")
    print(json.dumps(invalid_exchange.response, indent=2))


if __name__ == "__main__":
    main()
