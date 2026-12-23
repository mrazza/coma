//! Collection of API types sent by clients in the Agent Client Protocol (ACP).
//!
//! Contains primarily requests and request parameters.

const std = @import("std");
const shared_api = @import("shared_api.zig");

const Allocator = std.mem.Allocator;

/// Valid types of request methods that can be invoked by a client.
pub const RequestMethod = enum {
    /// Initialize method used to negotiate protocol version and capabilities.
    ///
    /// Before a Session can be created or any other methods can be called,
    /// Clients MUST initialize the connection by calling this method.
    initialize,
    /// New Session method (mapped to "session/new") used to create a new session.
    session_new,
    /// Session Prompt method (mapped to "session/prompt") used to send a prompt to the agent.
    session_prompt,
    /// The request method is not recognized.
    unknown,

    /// Maps a JSON-RPC method string (e.g. `"session/new"`) to a `RequestMethod`,
    /// returning `.unknown` for unrecognized method names.
    pub fn fromWire(method: []const u8) RequestMethod {
        return shared_api.parseEnumWithMappedFallback(RequestMethod, .unknown, .{ .string = method }) catch .unknown;
    }

    pub fn jsonParse(allocator: Allocator, source: anytype, options: std.json.ParseOptions) !RequestMethod {
        const json_value = try std.json.innerParse(std.json.Value, allocator, source, options);
        return jsonParseFromValue(allocator, json_value, options);
    }

    pub fn jsonParseFromValue(_: Allocator, source: std.json.Value, _: std.json.ParseOptions) !RequestMethod {
        return shared_api.parseEnumWithMappedFallback(RequestMethod, .unknown, source);
    }
};

/// Request parameters for the initialize method.
///
/// Sent by the client to establish a connection and negotiate capabilities.
///
/// See protocol docs: [Initialization](https://agentclientprotocol.com/protocol/initialization)
pub const InitializeRequest = struct {
    /// The latest protocol version supported by the client.
    protocolVersion: shared_api.ProtocolVersion,
    /// Capabilities supported by the client.
    clientCapabilities: ?ClientCapabilities = null,
    /// Information about the Client name and version sent to the Agent.
    /// Note: in future versions of the protocol, this will be required.
    clientInfo: ?shared_api.Implementation = null,
};

/// Describes capabilities supported by the client.
///
/// See protocol docs: [Client Capabilities](https://agentclientprotocol.com/protocol/initialization#client-capabilities)
pub const ClientCapabilities = struct {
    /// File system capabilities supported by the client.
    ///
    /// Determines which file operations the agent can request from
    /// the client.
    fs: ?FileSystemCapabilities = null,

    /// Whether the client supports all `terminal*` methods.
    terminal: bool = false,

    /// Session-related capabilities supported by the client.
    ///
    /// Optional. Omitted or `null` both mean the client does not advertise any
    /// session-related extensions.
    session: ?ClientSessionCapabilities = null,
};

/// File system capabilities that a client may support.
///
/// See protocol docs: [FileSystem](https://agentclientprotocol.com/protocol/initialization#filesystem)
pub const FileSystemCapabilities = struct {
    /// Whether the Client supports `fs/read_text_file` requests.
    readTextFile: bool = false,
    /// Whether the Client supports `fs/write_text_file` requests.
    writeTextFile: bool = false,
};

/// Session-related capabilities supported by the client.
pub const ClientSessionCapabilities = struct {
    /// Config option capabilities supported by the client.
    ///
    /// Omitted or `null` both mean the client does not advertise support for any
    /// config option extensions.
    configOptions: ?SessionConfigOptionsCapabilities = null,
};

/// Session configuration option capabilities supported by the client.
pub const SessionConfigOptionsCapabilities = struct {
    /// Whether the client supports boolean session configuration options.
    ///
    /// Optional. Omitted or `null` both mean the client does not advertise support.
    /// Supplying `{}` means agents may include `type: "boolean"` entries in
    /// `configOptions`, and the client may send `session/set_config_option`
    /// requests with `type: "boolean"` and a boolean `value`.
    boolean: bool = false,
};

/// Request parameters for creating a new session.
///
/// See protocol docs: [Session Setup](https://agentclientprotocol.com/protocol/session-setup#creating-a-session)
pub const NewSessionRequest = struct {
    /// The working directory for this session. Must be an absolute path.
    cwd: []const u8,
    /// Additional workspace roots for this session. Each path must be absolute.
    ///
    /// These expand the session's filesystem scope without changing `cwd`, which
    /// remains the base for relative paths. When omitted or empty, no
    /// additional roots are activated for the new session.
    additionalDirectories: ?[]const []const u8 = null,
    /// List of MCP (Model Context Protocol) servers the agent should connect to.
    mcpServers: []const McpServer,
};

/// MCP server transport types.
pub const McpServerType = enum {
    /// HTTP-based MCP server.
    http,
    /// Server-Sent Events (SSE) based MCP server.
    sse,
    /// ACP-based MCP server.
    acp,
    /// Stdio-based MCP server (default).
    stdio,
};

/// Configuration for connecting to an MCP (Model Context Protocol) server.
///
/// MCP servers provide tools and context that the agent can use when
/// processing prompts.
///
/// The default MCP Server type is `stdio`.
///
/// See protocol docs: [MCP Servers](https://agentclientprotocol.com/protocol/session-setup#mcp-servers)
pub const McpServer = union(McpServerType) {
    /// HTTP-based MCP server.
    http: McpServerHttp,
    /// Server-Sent Events (SSE) based MCP server.
    sse: void,
    /// ACP-based MCP server.
    acp: void,
    /// Stdio-based MCP server (default).
    stdio: McpServerStdio,

    pub fn jsonParse(allocator: Allocator, source: anytype, options: std.json.ParseOptions) !McpServer {
        const json_value = try std.json.innerParse(std.json.Value, allocator, source, options);
        return jsonParseFromValue(allocator, json_value, options);
    }

    pub fn jsonParseFromValue(allocator: Allocator, source: std.json.Value, options: std.json.ParseOptions) !McpServer {
        if (source != .object) return error.UnexpectedToken;
        const server_type = if (source.object.get("type")) |type_val|
            try std.json.innerParseFromValue(McpServerType, allocator, type_val, options)
        else
            McpServerType.stdio;

        // Ignore the discriminator `"type"` and optional ACP `"_meta"` fields inside the variant object.
        var variant_opts = options;
        variant_opts.ignore_unknown_fields = true;

        return switch (server_type) {
            .http => .{ .http = try std.json.innerParseFromValue(McpServerHttp, allocator, source, variant_opts) },
            .sse => .{ .sse = {} },
            .acp => .{ .acp = {} },
            .stdio => .{ .stdio = try std.json.innerParseFromValue(McpServerStdio, allocator, source, variant_opts) },
        };
    }
};

/// HTTP (Streamable HTTP) transport configuration for an MCP server.
pub const McpServerHttp = struct {
    /// Human-readable name identifying this MCP server.
    name: []const u8,
    /// Target URL of the MCP server endpoint.
    url: []const u8,
    /// Optional custom HTTP headers to send with requests.
    headers: []const HttpHeader = &.{},
};

/// An HTTP header to include when connecting to an HTTP MCP server.
pub const HttpHeader = struct {
    /// The name of the HTTP header.
    name: []const u8,
    /// The value of the HTTP header.
    value: []const u8,
};

/// Stdio transport configuration for an MCP server.
pub const McpServerStdio = struct {
    /// Human-readable name identifying this MCP server.
    name: []const u8,
    /// Absolute path to the MCP server executable.
    command: []const u8,
    /// Command-line arguments to pass to the MCP server.
    args: []const []const u8 = &.{},
    /// Environment variables to set when launching the MCP server.
    env: []const EnvVariable = &.{},
};

/// An environment variable to set when launching an MCP server.
pub const EnvVariable = struct {
    /// The name of the environment variable.
    name: []const u8,
    /// The value of the environment variable.
    value: []const u8,
};

/// Request parameters for sending a user prompt to the agent.
///
/// Contains the user's message and any additional context.
///
/// See protocol docs: [User Message](https://agentclientprotocol.com/protocol/prompt-turn#1-user-message)
pub const PromptRequest = struct {
    /// The ID of the session to send this user message to
    sessionId: shared_api.SessionId,

    /// The blocks of content that compose the user's message.
    ///
    /// As a baseline, the Agent MUST support [`ContentBlock::Text`] and [`ContentBlock::ResourceLink`],
    /// while other variants are optionally enabled via [`PromptCapabilities`].
    ///
    /// The Client MUST adapt its interface according to [`PromptCapabilities`].
    ///
    /// The client MAY include referenced pieces of context as either
    /// [`ContentBlock::Resource`] or [`ContentBlock::ResourceLink`].
    ///
    /// When available, [`ContentBlock::Resource`] is preferred
    /// as it avoids extra round-trips and allows the message to include
    /// pieces of context from sources the agent may not have access to.
    prompt: []const shared_api.ContentBlock,
};

test "json parse InitializeRequest" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "protocolVersion": 1,
        \\  "clientCapabilities": {
        \\    "fs": {
        \\      "readTextFile": true,
        \\      "writeTextFile": false
        \\    },
        \\    "terminal": true
        \\  },
        \\  "clientInfo": {
        \\    "name": "test-client",
        \\    "version": "1.0.0"
        \\  }
        \\}
    ;

    const parsed = try std.json.parseFromSlice(InitializeRequest, allocator, json_str, .{});
    defer parsed.deinit();

    const init_params = parsed.value;
    try std.testing.expectEqual(@as(shared_api.ProtocolVersion, 1), init_params.protocolVersion);

    const capabilities = init_params.clientCapabilities.?;
    try std.testing.expect(capabilities.terminal);
    const fs = capabilities.fs.?;
    try std.testing.expect(fs.readTextFile);
    try std.testing.expect(!fs.writeTextFile);

    const client_info = init_params.clientInfo.?;
    try std.testing.expectEqualStrings("test-client", client_info.name);
    try std.testing.expectEqualStrings("1.0.0", client_info.version);
    try std.testing.expect(client_info.title == null);
}

test "json parse RequestMethod mapping" {
    const allocator = std.testing.allocator;

    {
        const parsed = try std.json.parseFromSlice(RequestMethod, allocator, "\"initialize\"", .{});
        defer parsed.deinit();
        try std.testing.expectEqual(RequestMethod.initialize, parsed.value);
    }

    {
        const parsed = try std.json.parseFromSlice(RequestMethod, allocator, "\"session/new\"", .{});
        defer parsed.deinit();
        try std.testing.expectEqual(RequestMethod.session_new, parsed.value);
    }

    {
        const parsed = try std.json.parseFromSlice(RequestMethod, allocator, "\"session/prompt\"", .{});
        defer parsed.deinit();
        try std.testing.expectEqual(RequestMethod.session_prompt, parsed.value);
    }

    {
        const parsed = try std.json.parseFromSlice(RequestMethod, allocator, "\"some/unknown/method\"", .{});
        defer parsed.deinit();
        try std.testing.expectEqual(RequestMethod.unknown, parsed.value);
    }
}

test "json parse McpServer stdio" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "name": "filesystem",
        \\  "command": "/path/to/mcp-server",
        \\  "args": ["--stdio"],
        \\  "env": []
        \\}
    ;

    const parsed = try std.json.parseFromSlice(McpServer, allocator, json_str, .{});
    defer parsed.deinit();

    const server = parsed.value;
    try std.testing.expectEqual(McpServerType.stdio, @as(McpServerType, server));
    try std.testing.expectEqualStrings("filesystem", server.stdio.name);
    try std.testing.expectEqualStrings("/path/to/mcp-server", server.stdio.command);
    try std.testing.expectEqual(1, server.stdio.args.len);
    try std.testing.expectEqualStrings("--stdio", server.stdio.args[0]);
    try std.testing.expectEqual(0, server.stdio.env.len);
}

test "json parse McpServer stdio with omitted optional args and env" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "name": "minimal",
        \\  "command": "/usr/bin/mcp"
        \\}
    ;

    const parsed = try std.json.parseFromSlice(McpServer, allocator, json_str, .{});
    defer parsed.deinit();

    const server = parsed.value;
    try std.testing.expectEqual(McpServerType.stdio, @as(McpServerType, server));
    try std.testing.expectEqualStrings("minimal", server.stdio.name);
    try std.testing.expectEqualStrings("/usr/bin/mcp", server.stdio.command);
    try std.testing.expectEqual(@as(usize, 0), server.stdio.args.len);
    try std.testing.expectEqual(@as(usize, 0), server.stdio.env.len);
}

test "json parse McpServer http" {
    const allocator = std.testing.allocator;

    // 1. Full HTTP config with headers and ACP `_meta`
    {
        const json_str =
            \\{
            \\  "type": "http",
            \\  "name": "mattermost-bridge",
            \\  "url": "http://127.0.0.1:8000/mcp",
            \\  "headers": [
            \\    {"name": "Authorization", "value": "Bearer secret", "_meta": {"source": "env"}}
            \\  ],
            \\  "_meta": {"origin": "bridge"}
            \\}
        ;

        const parsed = try std.json.parseFromSlice(McpServer, allocator, json_str, .{});
        defer parsed.deinit();

        const server = parsed.value;
        try std.testing.expectEqual(McpServerType.http, @as(McpServerType, server));
        try std.testing.expectEqualStrings("mattermost-bridge", server.http.name);
        try std.testing.expectEqualStrings("http://127.0.0.1:8000/mcp", server.http.url);
        try std.testing.expectEqual(@as(usize, 1), server.http.headers.len);
        try std.testing.expectEqualStrings("Authorization", server.http.headers[0].name);
        try std.testing.expectEqualStrings("Bearer secret", server.http.headers[0].value);
    }

    // 2. Omitted optional `headers` defaults to empty slice
    {
        const json_str =
            \\{
            \\  "type": "http",
            \\  "name": "minimal-http",
            \\  "url": "https://mcp.example.com/mcp"
            \\}
        ;

        const parsed = try std.json.parseFromSlice(McpServer, allocator, json_str, .{});
        defer parsed.deinit();

        const server = parsed.value;
        try std.testing.expectEqual(McpServerType.http, @as(McpServerType, server));
        try std.testing.expectEqualStrings("minimal-http", server.http.name);
        try std.testing.expectEqualStrings("https://mcp.example.com/mcp", server.http.url);
        try std.testing.expectEqual(@as(usize, 0), server.http.headers.len);
    }

    // 3. Missing required `url` or `name` fails parsing
    try std.testing.expectError(
        error.MissingField,
        std.json.parseFromSlice(McpServer, allocator, "{\"type\":\"http\",\"name\":\"no-url\"}", .{}),
    );
    try std.testing.expectError(
        error.MissingField,
        std.json.parseFromSlice(McpServer, allocator, "{\"type\":\"http\",\"url\":\"http://127.0.0.1:8000/mcp\"}", .{}),
    );
}

test "json parse NewSessionRequest with McpServer" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "cwd": "/home/user/project",
        \\  "mcpServers": [
        \\    {
        \\      "name": "filesystem",
        \\      "command": "/path/to/mcp-server",
        \\      "args": ["--stdio"],
        \\      "env": []
        \\    }
        \\  ]
        \\}
    ;

    const parsed = try std.json.parseFromSlice(NewSessionRequest, allocator, json_str, .{});
    defer parsed.deinit();

    const session_params = parsed.value;
    try std.testing.expectEqualStrings("/home/user/project", session_params.cwd);
    try std.testing.expectEqual(1, session_params.mcpServers.len);

    const mcp_server = session_params.mcpServers[0];
    try std.testing.expectEqual(McpServerType.stdio, @as(McpServerType, mcp_server));
    try std.testing.expectEqualStrings("filesystem", mcp_server.stdio.name);
    try std.testing.expectEqualStrings("/path/to/mcp-server", mcp_server.stdio.command);
    try std.testing.expectEqual(1, mcp_server.stdio.args.len);
    try std.testing.expectEqualStrings("--stdio", mcp_server.stdio.args[0]);
    try std.testing.expectEqual(0, mcp_server.stdio.env.len);
}

test "json parse PromptRequest" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "sessionId": "session-123",
        \\  "prompt": [
        \\    {
        \\      "type": "text",
        \\      "text": "Hello ACP agent!"
        \\    }
        \\  ]
        \\}
    ;

    const parsed = try std.json.parseFromSlice(PromptRequest, allocator, json_str, .{});
    defer parsed.deinit();

    const prompt_params = parsed.value;
    try std.testing.expectEqualStrings("session-123", prompt_params.sessionId);
    try std.testing.expectEqual(1, prompt_params.prompt.len);
    try std.testing.expectEqual(shared_api.ContentType.text, @as(shared_api.ContentType, prompt_params.prompt[0]));
    try std.testing.expectEqualStrings("Hello ACP agent!", prompt_params.prompt[0].text);
}
