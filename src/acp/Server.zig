//! Agent Communication Protocol (ACP) server implementation.
//!
//! Handles JSON-RPC 2.0 requests from client applications over standard input/output
//! or streaming I/O interfaces, dispatching initialization, session creation, and turn execution.

const std = @import("std");
const builtin = @import("builtin");
const common = @import("common");
const agent = @import("agent");
const llm = @import("llm");
const agent_api = @import("agent_api.zig");
const client_api = @import("client_api.zig");
const shared_api = @import("shared_api.zig");
const converter = @import("converter.zig");
const JsonRpcReader = common.json_rpc.JsonRpcReader;
const JsonRpcWriter = common.json_rpc.JsonRpcWriter;
const SessionStorage = @import("SessionStorage.zig");

/// ACP server configuration.
pub const Config = @import("Config.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const SessionError = agent.Session.SessionError;

/// Internal context payload passed to session streaming callbacks.
const ServerSessionContext = struct {
    session_state: *const SessionStorage.SessionState,
    json_rpc_writer: *JsonRpcWriter,
    allocator: Allocator,
    io: Io,
};

/// ACP JSON-RPC Server instance managing reader/writer loops and session state.
const Server = @This();

allocator: Allocator,
io: Io,
input_reader: *Io.Reader,
output_writer: *Io.Writer,
sessions: SessionStorage,
run_mutex: Io.Mutex,

/// Initializes a new ACP `Server` with the provided allocator, I/O context, reader, and writer.
pub fn init(allocator: Allocator, io: Io, input_reader: *Io.Reader, output_writer: *Io.Writer) Server {
    return .{
        .allocator = allocator,
        .io = io,
        .input_reader = input_reader,
        .output_writer = output_writer,
        .sessions = .init(allocator),
        .run_mutex = .init,
    };
}

/// Deinitializes the server and frees all tracked session resources.
pub fn deinit(self: *Server) void {
    self.sessions.deinit();
}

/// Returns true if the server is running.
pub fn isRunning(self: *const Server) bool {
    return self.run_mutex.state.raw != .unlocked;
}

/// Runs the main server request handling loop.
///
/// Continuously reads JSON-RPC requests from `input_reader`, validates them,
/// and processes supported methods (`initialize`, `session/new`, `session/prompt`).
///
/// This method blocks. As a result, it may make sense to launch this concurrently.
/// It can be terminated by requesting cancelation via `Io.cancel`.
pub fn run(self: *Server, acp_config: Config) !void {
    if (!self.run_mutex.tryLock()) {
        return error.ServerAlreadyRunning;
    }
    defer self.run_mutex.unlock(self.io);

    var json_rpc_reader = JsonRpcReader.init(self.allocator, self.input_reader);
    defer json_rpc_reader.deinit();
    var json_rpc_writer = JsonRpcWriter.init(self.allocator, self.output_writer);
    defer json_rpc_writer.deinit();

    var task_group: Io.Group = .init;
    defer task_group.cancel(self.io);

    while (true) {
        try self.io.checkCancel();

        var msg_arena = std.heap.ArenaAllocator.init(self.allocator);
        var arena_transferred = false;
        defer if (!arena_transferred) msg_arena.deinit();

        const arena = msg_arena.allocator();
        const message = json_rpc_reader.readMessage(arena) catch |err| switch (err) {
            error.EndOfStream => return,
            error.OutOfMemory => return error.OutOfMemory,
            error.ReadFailed => return error.ReadFailed,
            error.MessageTooLarge => {
                try self.sendError(&json_rpc_writer, .null, .invalid_request, "Message too large");
                return error.MessageTooLarge;
            },
            error.InvalidJsonRpcVersion => {
                try self.sendError(&json_rpc_writer, .null, .invalid_request, "Invalid JSON-RPC version (must be 2.0)");
                continue;
            },
            error.InvalidMessage => {
                try self.sendError(&json_rpc_writer, .null, .invalid_request, "Invalid request");
                continue;
            },
            else => {
                try self.sendError(&json_rpc_writer, .null, .parse_error, "Parse error");
                continue;
            },
        };

        const req = switch (message) {
            .request => |r| r,
            // Per JSON-RPC 2.0 §4.1, notifications never receive a reply; unsolicited responses are ignored.
            .notification, .response => continue,
        };

        if (req.id == .null) {
            try self.sendError(&json_rpc_writer, .null, .invalid_request, "Missing request ID");
            continue;
        }

        switch (client_api.RequestMethod.fromWire(req.method)) {
            .initialize => {
                const params = (try parseRequestParams(client_api.InitializeRequest, arena, req.params)) orelse {
                    try self.sendError(&json_rpc_writer, req.id, .invalid_params, "Invalid initialize parameters");
                    continue;
                };
                try self.handleInitialize(&json_rpc_writer, req.id, params, acp_config.agent_info);
            },
            .session_new => {
                const params = (try parseRequestParams(client_api.NewSessionRequest, arena, req.params)) orelse {
                    try self.sendError(&json_rpc_writer, req.id, .invalid_params, "Invalid session/new parameters");
                    continue;
                };
                try self.handleSessionNew(arena, &json_rpc_writer, req.id, params, acp_config);
            },
            .session_prompt => {
                const params = (try parseRequestParams(client_api.PromptRequest, arena, req.params)) orelse {
                    try self.sendError(&json_rpc_writer, req.id, .invalid_params, "Invalid session/prompt parameters");
                    continue;
                };
                task_group.async(self.io, handleSessionPromptFireAndForget, .{ self, &json_rpc_writer, msg_arena, req.id, params });
                arena_transferred = true;
            },
            .unknown => {
                try self.sendError(&json_rpc_writer, req.id, .method_not_found, "Method not found");
            },
        }
    }
}

/// Parses optional JSON-RPC request `params` into `T` using `arena`.
/// Returns `null` on missing/malformed params so callers can reply with `-32602 Invalid params`.
fn parseRequestParams(comptime T: type, arena: Allocator, maybe_params: ?std.json.Value) Allocator.Error!?T {
    const params_val = maybe_params orelse return null;
    return std.json.innerParseFromValue(T, arena, params_val, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
}

/// Callback handler for streaming turn updates, converting agent streaming chunks into JSON-RPC notifications.
fn handleTurnUpdate(ctx: ?*anyopaque, chunk: agent.types.StreamingChunk) void {
    const stream_ctx: *const ServerSessionContext = @ptrCast(@alignCast(ctx));
    var arena = std.heap.ArenaAllocator.init(stream_ctx.allocator);
    defer arena.deinit();
    const notification = converter.streamingChunkToNotification(arena.allocator(), stream_ctx.session_state.id, chunk) catch return orelse return;
    stream_ctx.json_rpc_writer.writeNotification(stream_ctx.io, notification.method, notification.params, .{ .use_headers = false }) catch {};
}

/// Formats and writes a JSON-RPC error response using the provided JSON-RPC writer.
fn sendError(self: *const Server, writer: *JsonRpcWriter, id: shared_api.RequestId, code: agent_api.JsonRpcErrorCode, message: []const u8) !void {
    try writer.writeError(self.io, id, .{
        .code = @backingInt(code),
        .message = message,
    }, .{});
}

/// Handles `initialize` request negotiation and writes JSON-RPC `initialize` response.
fn handleInitialize(
    self: *const Server,
    writer: *JsonRpcWriter,
    id: shared_api.RequestId,
    params: client_api.InitializeRequest,
    agent_info: ?shared_api.Implementation,
) !void {
    _ = params;
    try writer.writeResult(self.io, id, agent_api.AgentResponseResult{
        .initialize = .{
            .protocolVersion = 1,
            .agentCapabilities = .{
                .loadSession = null,
                .promptCapabilities = null,
                .mcpCapabilities = .{
                    .http = true,
                    .sse = false,
                },
                .sessionCapabilities = null,
                .auth = null,
            },
            .agentInfo = agent_info,
            .authMethods = {},
        },
    }, .{});
}

/// Creates a new session storage entry using `acp_config` and responds with the new `sessionId`.
fn handleSessionNew(self: *Server, arena: Allocator, writer: *JsonRpcWriter, id: shared_api.RequestId, params: client_api.NewSessionRequest, acp_config: Config) !void {
    const canonical_cwd = (try common.fs.resolveDirectoryPath(arena, self.io, params.cwd)) orelse {
        const msg = std.fmt.allocPrint(arena, "Invalid or non-existent cwd: {s}", .{params.cwd}) catch null;
        try self.sendError(writer, id, .invalid_params, msg orelse "Invalid or non-existent cwd");
        return;
    };

    var canonical_additional: std.ArrayList([]const u8) = .empty;
    if (params.additionalDirectories) |dirs| {
        try canonical_additional.ensureTotalCapacity(arena, dirs.len);
        for (dirs) |dir| {
            const canonical_dir = (try common.fs.resolveDirectoryPath(arena, self.io, dir)) orelse {
                const msg = std.fmt.allocPrint(arena, "Invalid or non-existent additionalDirectories path: {s}", .{dir}) catch null;
                try self.sendError(writer, id, .invalid_params, msg orelse "Invalid or non-existent additionalDirectories path");
                return;
            };
            canonical_additional.appendAssumeCapacity(canonical_dir);
        }
    }

    const acp_mcp_servers = switch (try converter.mcpServersFromAcp(arena, params.mcpServers)) {
        .ok => |cfgs| cfgs,
        .unsupported_transport => |transport_tag| {
            const msg = std.fmt.allocPrint(
                arena,
                "Unsupported MCP server transport '{s}': only stdio and http are supported",
                .{@tagName(transport_tag)},
            ) catch null;
            try self.sendError(writer, id, .invalid_params, msg orelse "Unsupported MCP server transport: only stdio and http are supported");
            return;
        },
    };

    var session_config = acp_config.default_session_config;
    session_config.system_environment.cwd = canonical_cwd;
    session_config.system_environment.additional_directories = canonical_additional.items;

    if (acp_mcp_servers.len > 0) {
        const default_mcp = acp_config.default_session_config.mcp_servers;
        if (default_mcp.len == 0) {
            session_config.mcp_servers = acp_mcp_servers;
        } else {
            const combined = try arena.alloc(agent.types.McpServerConfig, default_mcp.len + acp_mcp_servers.len);
            @memcpy(combined[0..default_mcp.len], default_mcp);
            @memcpy(combined[default_mcp.len..], acp_mcp_servers);
            session_config.mcp_servers = combined;
        }
    }

    const session_state = self.sessions.createSession(.{
        self.allocator,
        self.io,
        acp_config.provider,
        session_config,
    }) catch |err| switch (err) {
        error.OutOfMemory, error.Canceled => |e| return e,
        else => {
            const msg = std.fmt.allocPrint(arena, "Failed to create session: {s}", .{@errorName(err)}) catch null;
            try self.sendError(writer, id, .internal_error, msg orelse "Failed to create session");
            return;
        },
    };

    try writer.writeResult(self.io, id, agent_api.AgentResponseResult{
        .session_new = .{
            .sessionId = session_state.id,
        },
    }, .{});
}

/// Wrapper for `handleSessionPrompt` that allows it to be called from the main async loop.
///
/// Takes ownership of `msg_arena`, deinit-ing it upon completion.
fn handleSessionPromptFireAndForget(
    self: *const Server,
    writer: *JsonRpcWriter,
    msg_arena: std.heap.ArenaAllocator,
    id: shared_api.RequestId,
    params: client_api.PromptRequest,
) Io.Cancelable!void {
    var owned_arena = msg_arena;
    defer owned_arena.deinit();
    self.handleSessionPrompt(owned_arena.allocator(), writer, id, params) catch |err| {
        if (err == Io.Cancelable.Canceled) return Io.Cancelable.Canceled;
    };
}

/// Validates prompt parameters, joins prompt text blocks, streams turn updates, and sends `session/prompt` response.
///
/// TODO(razza): This method currently assume that only one prompt will ever be active for a given session at a time.
/// This gurantee does not exist. We should either buffer the prompts or block/lock waiting to acquire exclusive access
/// to the session.
fn handleSessionPrompt(self: *const Server, turn_arena: Allocator, writer: *JsonRpcWriter, id: shared_api.RequestId, params: client_api.PromptRequest) !void {
    const prompt_blocks = params.prompt;
    if (prompt_blocks.len == 0) {
        try self.sendError(writer, id, .invalid_params, "Prompt array cannot be empty");
        return;
    }

    const session = self.sessions.getSession(params.sessionId) catch |err| {
        const code: agent_api.JsonRpcErrorCode = if (err == error.SessionNotFound) .session_not_found else .internal_error;
        const msg = if (err == error.SessionNotFound) "Session not found" else "Session retrieval error";
        try self.sendError(writer, id, code, msg);
        return;
    };

    var combined_prompt: std.ArrayList(u8) = .empty;
    defer combined_prompt.deinit(self.allocator);
    for (prompt_blocks) |block| {
        switch (block) {
            .text => |txt| try combined_prompt.appendSlice(self.allocator, txt),
        }
    }

    var ctx: ServerSessionContext = .{
        .session_state = session,
        .json_rpc_writer = writer,
        .allocator = self.allocator,
        .io = self.io,
    };

    _ = session.session.executeTurnStreaming(turn_arena, .{ .prompt = combined_prompt.items }, handleTurnUpdate, &ctx) catch |err| {
        switch (err) {
            SessionError.TurnAlreadyRunning => {
                try self.sendError(writer, id, .invalid_state, "Can't execute prompt, session already has an active turn");
            },
            else => {
                var err_buf: [128]u8 = undefined;
                const msg = std.fmt.bufPrint(&err_buf, "Turn execution failed: {s}", .{@errorName(err)}) catch "Turn execution failed";
                try self.sendError(writer, id, .internal_error, msg);
            },
        }
        return;
    };

    try writer.writeResult(self.io, id, agent_api.AgentResponseResult{
        .session_prompt = .{
            .stopReason = agent_api.StopReason.end_turn,
        },
    }, .{});
}

test "Server error handling - malformed JSON and recovery" {
    const allocator = std.testing.allocator;

    const input =
        \\{ malformed json
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "-32700") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "\"protocolVersion\":1") != null);
}

test "Server error handling - invalid session ID" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"session/prompt","params":{"sessionId":"nonexistent","prompt":[{"type":"text","text":"hello"}]}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "-32001") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "Session not found") != null);
}

test "Server error handling - empty prompt array" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"session/prompt","params":{"sessionId":"s1","prompt":[]}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "Prompt array cannot be empty") != null);
}

test "Server prompt handling - multiple items in prompt array" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(std.testing.io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{ .allocator = allocator };
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Response text" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
        \\{{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{{"sessionId":"session_0","prompt":[{{"type":"text","text":"Hello "}},{{"type":"text","text":"world!"}}]}}}}
    ,
        .{std.json.fmt(tmp_path, .{})},
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        },
    });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "stopReason") != null);
    try std.testing.expectEqual(@as(usize, 1), mock_provider.last_input_steps.?.len);
    try std.testing.expectEqualStrings("Hello world!", mock_provider.last_input_steps.?[0].prompt);
}

test "Server prompt handling - turn execution failure includes error name" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(std.testing.io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        error.HttpRequestFailed,
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
        \\{{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{{"sessionId":"session_0","prompt":[{{"type":"text","text":"Hello"}}]}}}}
    ,
        .{std.json.fmt(tmp_path, .{})},
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        },
    });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "-32603") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "Turn execution failed: HttpRequestFailed") != null);
}

test "Server session/new stores cwd and additionalDirectories in session_state" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const cwd_path = try tmp_cwd.parent_dir.realPathFileAlloc(std.testing.io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(cwd_path);

    var tmp_extra = std.testing.tmpDir(.{});
    defer tmp_extra.cleanup();
    const extra_path = try tmp_extra.parent_dir.realPathFileAlloc(std.testing.io, &tmp_extra.sub_path, allocator);
    defer allocator.free(extra_path);

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"additionalDirectories":[{f}],"mcpServers":[]}}}}
    ,
        .{ std.json.fmt(cwd_path, .{}), std.json.fmt(extra_path, .{}) },
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        },
    });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "\"sessionId\":\"session_0\"") != null);

    // Verify stored session_state
    const session_entry = try server.sessions.getSession("session_0");
    const env = session_entry.session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings(cwd_path, env.cwd.?);
    try std.testing.expectEqual(@as(usize, 1), env.additional_directories.len);
    try std.testing.expectEqualStrings(extra_path, env.additional_directories[0]);
}

test "Server session/new preserves default_session_config system_environment.environ_map" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const cwd_path = try tmp_cwd.parent_dir.realPathFileAlloc(std.testing.io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(cwd_path);

    const tmp_env_var = if (builtin.os.tag == .windows) "TEMP" else "TMPDIR";
    const custom_tmp = if (builtin.os.tag == .windows) "C:\\custom\\acp\\tmp" else "/custom/acp/tmp";

    var map = std.process.Environ.Map.init(allocator);
    defer map.deinit();
    try map.put(tmp_env_var, custom_tmp);

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
    ,
        .{std.json.fmt(cwd_path, .{})},
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .system_environment = .{ .environ_map = &map },
        },
    });

    const session_entry = try server.sessions.getSession("session_0");
    const env = session_entry.session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings(cwd_path, env.cwd.?);
    try std.testing.expectEqualStrings(custom_tmp, env.environ_map.?.get(tmp_env_var).?);
    try std.testing.expectEqualStrings(custom_tmp, env.temp_dir.?);
}

test "Server session/new error handling - relative or non-existent cwd and additionalDirectories" {
    const allocator = std.testing.allocator;

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const valid_cwd = try tmp_cwd.parent_dir.realPathFileAlloc(std.testing.io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(valid_cwd);

    // Case 1: Relative cwd
    {
        const input =
            \\{"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd":"relative/path","mcpServers":[]}}
        ;
        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = buffer.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent cwd: relative/path") != null);
    }

    // Case 2: Non-existent absolute cwd
    {
        const missing_cwd = try std.fs.path.join(allocator, &.{ valid_cwd, "non_existent_cwd_path_98765" });
        defer allocator.free(missing_cwd);

        const input = try std.fmt.allocPrint(
            allocator,
            \\{{"jsonrpc":"2.0","id":2,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
        ,
            .{std.json.fmt(missing_cwd, .{})},
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = buffer.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent cwd:") != null);
    }

    // Case 3: Valid cwd, relative additionalDirectory
    {
        const input = try std.fmt.allocPrint(
            allocator,
            \\{{"jsonrpc":"2.0","id":3,"method":"session/new","params":{{"cwd":{f},"additionalDirectories":["relative/dir"],"mcpServers":[]}}}}
        ,
            .{std.json.fmt(valid_cwd, .{})},
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = buffer.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent additionalDirectories path: relative/dir") != null);
    }

    // Case 4: Valid cwd, non-existent absolute additionalDirectory
    {
        const missing_extra = try std.fs.path.join(allocator, &.{ valid_cwd, "non_existent_extra_dir_98765" });
        defer allocator.free(missing_extra);

        const input = try std.fmt.allocPrint(
            allocator,
            \\{{"jsonrpc":"2.0","id":4,"method":"session/new","params":{{"cwd":{f},"additionalDirectories":[{f}],"mcpServers":[]}}}}
        ,
            .{ std.json.fmt(valid_cwd, .{}), std.json.fmt(missing_extra, .{}) },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = buffer.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent additionalDirectories path:") != null);
    }

    // Case 5: Empty cwd
    {
        const input =
            \\{"jsonrpc":"2.0","id":5,"method":"session/new","params":{"cwd":"","mcpServers":[]}}
        ;
        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = buffer.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent cwd:") != null);
    }

    // Case 6 & 7: Existing regular file passed as cwd or additionalDirectories
    {
        const f = try tmp_cwd.dir.createFile(std.testing.io, "not_a_dir.txt", .{});
        f.close(std.testing.io);
        const file_path = try std.fs.path.join(allocator, &.{ valid_cwd, "not_a_dir.txt" });
        defer allocator.free(file_path);

        // Regular file as cwd
        {
            const input = try std.fmt.allocPrint(
                allocator,
                \\{{"jsonrpc":"2.0","id":6,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
            ,
                .{std.json.fmt(file_path, .{})},
            );
            defer allocator.free(input);

            var reader_buf = std.Io.Reader.fixed(input);
            var buffer = std.Io.Writer.Allocating.init(allocator);
            defer buffer.deinit();

            var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
            defer server.deinit();

            try server.run(.{ .provider = undefined, .default_session_config = undefined });

            const output = buffer.written();
            try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
            try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent cwd:") != null);
        }

        // Regular file in additionalDirectories
        {
            const input = try std.fmt.allocPrint(
                allocator,
                \\{{"jsonrpc":"2.0","id":7,"method":"session/new","params":{{"cwd":{f},"additionalDirectories":[{f}],"mcpServers":[]}}}}
            ,
                .{ std.json.fmt(valid_cwd, .{}), std.json.fmt(file_path, .{}) },
            );
            defer allocator.free(input);

            var reader_buf = std.Io.Reader.fixed(input);
            var buffer = std.Io.Writer.Allocating.init(allocator);
            defer buffer.deinit();

            var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
            defer server.deinit();

            try server.run(.{ .provider = undefined, .default_session_config = undefined });

            const output = buffer.written();
            try std.testing.expect(std.mem.indexOf(u8, output, "-32602") != null);
            try std.testing.expect(std.mem.indexOf(u8, output, "Invalid or non-existent additionalDirectories path:") != null);
        }
    }
}

test "Server session/new canonicalizes cwd and additionalDirectories" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    try tmp_cwd.dir.createDir(io, "sub", .default_dir);
    const cwd_path = try tmp_cwd.parent_dir.realPathFileAlloc(io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(cwd_path);

    const uncanonical_cwd = try std.fs.path.join(allocator, &.{ cwd_path, "sub", ".." });
    defer allocator.free(uncanonical_cwd);

    var tmp_extra = std.testing.tmpDir(.{});
    defer tmp_extra.cleanup();
    const extra_path = try tmp_extra.parent_dir.realPathFileAlloc(io, &tmp_extra.sub_path, allocator);
    defer allocator.free(extra_path);

    const uncanonical_extra = if (builtin.os.tag != .windows) blk: {
        try tmp_cwd.dir.symLink(io, extra_path, "link_to_extra", .{ .is_directory = true });
        break :blk try std.fs.path.join(allocator, &.{ cwd_path, "link_to_extra" });
    } else try std.fs.path.join(allocator, &.{ extra_path, "." });
    defer allocator.free(uncanonical_extra);

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"additionalDirectories":[{f}],"mcpServers":[]}}}}
    ,
        .{ std.json.fmt(uncanonical_cwd, .{}), std.json.fmt(uncanonical_extra, .{}) },
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        },
    });

    const session_entry = try server.sessions.getSession("session_0");
    const env = session_entry.session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings(cwd_path, env.cwd.?);
    try std.testing.expectEqual(@as(usize, 1), env.additional_directories.len);
    try std.testing.expectEqualStrings(extra_path, env.additional_directories[0]);
}

test "Server session/new cwd is used by shell tool during session/prompt" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const shell_args = [_]llm.types.Argument{
        .{ .name = "command", .value = .{ .string = "print-cwd" } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call_pwd",
            .name = "shell",
            .arguments = &shell_args,
        },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Done" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[]}}}}\n" ++
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":\"session_0\",\"prompt\":[{{\"type\":\"text\",\"text\":\"Check cwd\"}}]}}}}\n",
        .{std.json.fmt(tmp_path, .{})},
    );
    defer allocator.free(input);

    var done: Io.Event = .unset;

    const SignalReader = struct {
        reader: Io.Reader,
        remaining: []const u8,
        done: *Io.Event,
        io: Io,

        fn init(data: []const u8, done_event: *Io.Event, reader_io: Io, buf: []u8) @This() {
            return .{
                .reader = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
                .remaining = data,
                .done = done_event,
                .io = reader_io,
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("reader", r);
            if (self.remaining.len > 0) {
                const to_take = limit.minInt(self.remaining.len);
                const written = w.write(self.remaining[0..to_take]) catch return error.WriteFailed;
                self.remaining = self.remaining[written..];
                return written;
            }
            self.done.wait(self.io) catch return error.ReadFailed;
            return error.EndOfStream;
        }
    };

    const SignalWriter = struct {
        writer: Io.Writer,
        inner: Io.Writer.Allocating,
        done: *Io.Event,
        io: Io,

        fn init(alloc: Allocator, done_event: *Io.Event, writer_io: Io) @This() {
            return .{
                .writer = .{
                    .vtable = &.{ .drain = drain },
                    .buffer = &.{},
                    .end = 0,
                },
                .inner = Io.Writer.Allocating.init(alloc),
                .done = done_event,
                .io = writer_io,
            };
        }

        fn deinit(self: *@This()) void {
            self.inner.deinit();
        }

        fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            var total: usize = 0;
            if (w.end > 0) {
                self.inner.writer.writeAll(w.buffer[0..w.end]) catch return error.WriteFailed;
                w.end = 0;
            }
            for (data[0 .. data.len - 1]) |slice| {
                self.inner.writer.writeAll(slice) catch return error.WriteFailed;
                total += slice.len;
            }
            const last = data[data.len - 1];
            for (0..splat) |_| {
                self.inner.writer.writeAll(last) catch return error.WriteFailed;
                total += last.len;
            }
            if (std.mem.indexOf(u8, self.inner.written(), "stopReason") != null or
                std.mem.indexOf(u8, self.inner.written(), "\"error\":{") != null)
            {
                self.done.set(self.io);
            }
            return total;
        }
    };

    var sig_reader_buf: [128]u8 = undefined;
    var sig_reader = SignalReader.init(input, &done, io, &sig_reader_buf);
    var sig_writer = SignalWriter.init(allocator, &done, io);
    defer sig_writer.deinit();

    var server = Server.init(allocator, io, &sig_reader.reader, &sig_writer.writer);
    defer server.deinit();

    const test_shell_tool = agent.Tool.BuiltIn.Shell.makeTool("test_helper", testing.helper_exe.makeArgv);
    const tools = [_]*const agent.Tool{&test_shell_tool};
    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &tools,
        },
    });

    const output = sig_writer.inner.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "stopReason") != null);

    var raw_output: ?[]const u8 = null;
    var notif_parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (notif_parsed) |*p| p.deinit();

    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "\"tool_call_update\"") != null and
            std.mem.indexOf(u8, line, "\"completed\"") != null)
        {
            notif_parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
            raw_output = notif_parsed.?.value.object.get("params").?.object.get("update").?.object.get("rawOutput").?.string;
            break;
        }
    }
    try std.testing.expect(raw_output != null);

    const ShellResultJson = struct {
        stdout: []const u8,
        stderr: []const u8,
        exit_code: ?u32 = null,
        error_message: ?[]const u8 = null,
    };
    const parsed = try std.json.parseFromSlice(ShellResultJson, allocator, raw_output.?, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    const trimmed_stdout = std.mem.trim(u8, parsed.value.stdout, "\r\n ");
    try std.testing.expectEqualStrings(tmp_path, trimmed_stdout);
}

test "Server JSON-RPC two-stage dispatch: invalid params preserves id, unknown method, wrong version, and silent notifications" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":7,"method":"session/new","params":{"cwd":123}}
        \\{"jsonrpc":"2.0","id":8,"method":"unknown/method","params":{}}
        \\{"jsonrpc":"1.0","id":9,"method":"initialize","params":{"protocolVersion":1}}
        \\{"jsonrpc":"2.0","id":null,"method":"initialize","params":{"protocolVersion":1}}
        \\{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}
        \\{"jsonrpc":"2.0","id":10,"method":"initialize","params":{"protocolVersion":1}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    var lines = std.mem.tokenizeScalar(u8, buffer.written(), '\n');

    // 1. Bad params on id=7 -> -32602 with id=7 (NOT -32700 with id=null)
    {
        const line = lines.next().?;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 7), parsed.value.object.get("id").?.integer);
        try std.testing.expectEqual(@as(i64, -32602), parsed.value.object.get("error").?.object.get("code").?.integer);
    }

    // 2. Unknown method on id=8 -> -32601 with id=8
    {
        const line = lines.next().?;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 8), parsed.value.object.get("id").?.integer);
        try std.testing.expectEqual(@as(i64, -32601), parsed.value.object.get("error").?.object.get("code").?.integer);
    }

    // 3. Wrong jsonrpc version -> -32600 with id=null
    {
        const line = lines.next().?;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("id").? == .null);
        try std.testing.expectEqual(@as(i64, -32600), parsed.value.object.get("error").?.object.get("code").?.integer);
    }

    // 4. Null request ID -> -32600 Missing request ID with id=null
    {
        const line = lines.next().?;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("id").? == .null);
        try std.testing.expectEqual(@as(i64, -32600), parsed.value.object.get("error").?.object.get("code").?.integer);
        try std.testing.expectEqualStrings("Missing request ID", parsed.value.object.get("error").?.object.get("message").?.string);
    }

    // 5. Notification produced NO output; next line is id=10 initialize response
    {
        const line = lines.next().?;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 10), parsed.value.object.get("id").?.integer);
        try std.testing.expectEqual(@as(i64, 1), parsed.value.object.get("result").?.object.get("protocolVersion").?.integer);
    }

    try std.testing.expectEqual(null, lines.next());
}

test isRunning {
    const allocator = std.testing.allocator;

    // An immediate end of stream will cause a quick exit, but we still need to
    // check that the lock is acquired and released correctly.
    var reader_buf = std.Io.Reader.fixed("");
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try std.testing.expect(!server.isRunning());

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    try std.testing.expect(!server.isRunning());
}

test "Server concurrency - error.ServerAlreadyRunning" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var blocking_reader_buf: [128]u8 = undefined;
    var blocking_reader = testing.BlockingReader.init(std.testing.io, &blocking_reader_buf);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &blocking_reader.reader, &buffer.writer);
    defer server.deinit();

    const Helper = struct {
        fn runServer(s: *Server) Io.Cancelable!void {
            s.run(.{ .provider = undefined, .default_session_config = undefined }) catch {};
        }
    };

    var group: std.Io.Group = .init;
    defer group.cancel(std.testing.io);

    group.async(std.testing.io, Helper.runServer, .{&server});

    blocking_reader.waitUntilStarted();
    try std.testing.expect(server.isRunning());
    try std.testing.expectError(error.ServerAlreadyRunning, server.run(.{ .provider = undefined, .default_session_config = undefined }));

    blocking_reader.stop();
    group.cancel(std.testing.io);
    try std.testing.expect(!server.isRunning());
}

test "Server streaming tool_call delta does not leak rawInput" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(std.testing.io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const chunk_args = [_]llm.types.Argument{
        .{ .name = "location", .value = .{ .string = "Boston" } },
    };
    const stream_chunks = [_]llm.types.StreamingChunk{
        .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .tool_call = .{
                                .id = "tc-1",
                                .name = "get_weather",
                                .arguments = &chunk_args,
                            },
                        },
                    },
                },
            },
        },
    };
    const chunks_list = [_][]const llm.types.StreamingChunk{&stream_chunks};
    mock_provider.execute_step_streaming_chunks = &chunks_list;

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Sunny" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        \\{{"jsonrpc":"2.0","id":1,"method":"session/new","params":{{"cwd":{f},"mcpServers":[]}}}}
        \\{{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{{"sessionId":"session_0","prompt":[{{"type":"text","text":"weather?"}}]}}}}
    ,
        .{std.json.fmt(tmp_path, .{})},
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        },
    });

    const output = buffer.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "\"sessionUpdate\":\"tool_call_update\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "rawInput") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "stopReason") != null);
}

test "Server invalid session/prompt params with string id preserves id without UAF" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":"prompt-req-1","method":"session/prompt","params":{"bad":123}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, buffer.written(), "\r\n"), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("prompt-req-1", parsed.value.object.get("id").?.string);
    try std.testing.expectEqual(@as(i64, -32602), parsed.value.object.get("error").?.object.get("code").?.integer);
}

test "Server aborts loop on error.MessageTooLarge instead of continuing on desynced stream" {
    const allocator = std.testing.allocator;

    // Content-Length exceeds default 16 MiB cap; followed by a valid message that MUST NOT be processed.
    const input =
        "Content-Length: 20000000\r\n\r\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n";
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try std.testing.expectError(error.MessageTooLarge, server.run(.{ .provider = undefined, .default_session_config = undefined }));

    var lines = std.mem.tokenizeScalar(u8, buffer.written(), '\n');
    const first = lines.next().?;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, first, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("id").? == .null);
    try std.testing.expectEqual(@as(i64, -32600), parsed.value.object.get("error").?.object.get("code").?.integer);
    try std.testing.expectEqualStrings("Message too large", parsed.value.object.get("error").?.object.get("message").?.string);
    try std.testing.expectEqual(@as(?[]const u8, null), lines.next());
}

test "Server initialize advertises mcpCapabilities http=true sse=false" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
    ;
    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{ .provider = undefined, .default_session_config = undefined });

    const output = std.mem.trim(u8, buffer.written(), "\r\n");
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output, .{});
    defer parsed.deinit();

    const result = parsed.value.object.get("result").?.object;
    const caps = result.get("agentCapabilities").?.object;
    const mcp_caps = caps.get("mcpCapabilities").?.object;
    try std.testing.expect(mcp_caps.get("http").?.bool);
    try std.testing.expect(!mcp_caps.get("sse").?.bool);
}

test "Server session/new rejects sse and acp MCP servers with -32602 without spawning" {
    const allocator = std.testing.allocator;

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const valid_cwd = try tmp_cwd.parent_dir.realPathFileAlloc(std.testing.io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(valid_cwd);

    const cases = [_]struct { id: i64, transport_json: []const u8 }{
        .{ .id = 1, .transport_json = "{\"type\":\"sse\"}" },
        .{ .id = 2, .transport_json = "{\"type\":\"acp\"}" },
        // Include a bad stdio entry before an unsupported transport to confirm
        // all entries are validated before any subprocess is spawned.
        .{ .id = 3, .transport_json = "{\"name\":\"bad\",\"command\":\"/nonexistent/mcp/bin\"},{\"type\":\"sse\"}" },
    };

    for (cases) |c| {
        const input = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{s}]}}}}\n",
            .{ c.id, std.json.fmt(valid_cwd, .{}), c.transport_json },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, std.testing.io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const output = std.mem.trim(u8, buffer.written(), "\r\n");
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output, .{});
        defer parsed.deinit();

        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32602), err_obj.get("code").?.integer);
        try std.testing.expect(std.mem.indexOf(u8, err_obj.get("message").?.string, "only stdio and http are supported") != null);
        try std.testing.expectEqual(@as(usize, 0), server.sessions.sessions.count());
    }
}

test "Server session/new fails fast with -32603 and zero leaks on bad stdio command or failing handshake" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const valid_cwd = try tmp_cwd.parent_dir.realPathFileAlloc(io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(valid_cwd);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const helper_cmd = testing.helper_exe.path();

    // 1. Bad stdio command
    {
        const nonexistent_cmd = try std.fs.path.join(allocator, &.{ valid_cwd, "nonexistent_mcp_command" });
        defer allocator.free(nonexistent_cmd);
        const input = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"bad\",\"command\":{f}}}]}}}}\n",
            .{ std.json.fmt(valid_cwd, .{}), std.json.fmt(nonexistent_cmd, .{}) },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = prov,
            .default_session_config = .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            },
        });

        const output = std.mem.trim(u8, buffer.written(), "\r\n");
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output, .{});
        defer parsed.deinit();

        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32603), err_obj.get("code").?.integer);
        try std.testing.expect(std.mem.indexOf(u8, err_obj.get("message").?.string, "FileNotFound") != null);
        try std.testing.expectEqual(@as(usize, 0), server.sessions.sessions.count());
    }

    // 2. First server starts cleanly, second server exits immediately during handshake -> first server cleaned up cleanly.
    {
        const input = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"ok\",\"command\":{f},\"args\":[\"mcp-mock\",\"ping\",\"ok_tool\"]}},{{\"name\":\"broken\",\"command\":{f},\"args\":[\"exit\",\"1\"]}}]}}}}\n",
            .{ std.json.fmt(valid_cwd, .{}), std.json.fmt(helper_cmd, .{}), std.json.fmt(helper_cmd, .{}) },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = prov,
            .default_session_config = .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            },
        });

        const output = std.mem.trim(u8, buffer.written(), "\r\n");
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output, .{});
        defer parsed.deinit();

        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32603), err_obj.get("code").?.integer);
        try std.testing.expectEqual(@as(usize, 0), server.sessions.sessions.count());
    }

    // 3. Invalid environment variable name -> -32603 with zero leaks.
    {
        const input = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"badenv\",\"command\":{f},\"args\":[\"mcp-mock\",\"ping\",\"ok_tool\"],\"env\":[{{\"name\":\"BAD=KEY\",\"value\":\"v\"}}]}}]}}}}\n",
            .{ std.json.fmt(valid_cwd, .{}), std.json.fmt(helper_cmd, .{}) },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = prov,
            .default_session_config = .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            },
        });

        const output = std.mem.trim(u8, buffer.written(), "\r\n");
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, output, .{});
        defer parsed.deinit();

        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32603), err_obj.get("code").?.integer);
        try std.testing.expect(std.mem.indexOf(u8, err_obj.get("message").?.string, "InvalidEnvVarName") != null);
        try std.testing.expectEqual(@as(usize, 0), server.sessions.sessions.count());
    }
}

test "Server end-to-end session/new with MCP server and session/prompt invokes MCP tool" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const greet_args = [_]llm.types.Argument{
        .{ .name = "target", .value = .{ .string = "ACP" } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call_mcp_1",
            .name = "mock_srv_greet",
            .arguments = &greet_args,
        },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "MCP tool completed" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"mock_srv\",\"command\":{f},\"args\":[\"mcp-mock\",\"greet\"],\"env\":[{{\"name\":\"GREET_PREFIX\",\"value\":\"hi\"}}]}}]}}}}\n" ++
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":\"session_0\",\"prompt\":[{{\"type\":\"text\",\"text\":\"Greet ACP\"}}]}}}}\n",
        .{ std.json.fmt(tmp_path, .{}), std.json.fmt(testing.helper_exe.path(), .{}) },
    );
    defer allocator.free(input);

    var done: Io.Event = .unset;

    const SignalReader = struct {
        reader: Io.Reader,
        remaining: []const u8,
        done: *Io.Event,
        io: Io,

        fn init(data: []const u8, done_event: *Io.Event, reader_io: Io, buf: []u8) @This() {
            return .{
                .reader = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
                .remaining = data,
                .done = done_event,
                .io = reader_io,
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("reader", r);
            if (self.remaining.len > 0) {
                const to_take = limit.minInt(self.remaining.len);
                const written = w.write(self.remaining[0..to_take]) catch return error.WriteFailed;
                self.remaining = self.remaining[written..];
                return written;
            }
            self.done.wait(self.io) catch return error.ReadFailed;
            return error.EndOfStream;
        }
    };

    const SignalWriter = struct {
        writer: Io.Writer,
        inner: Io.Writer.Allocating,
        done: *Io.Event,
        io: Io,

        fn init(alloc: Allocator, done_event: *Io.Event, writer_io: Io) @This() {
            return .{
                .writer = .{
                    .vtable = &.{ .drain = drain },
                    .buffer = &.{},
                    .end = 0,
                },
                .inner = Io.Writer.Allocating.init(alloc),
                .done = done_event,
                .io = writer_io,
            };
        }

        fn deinit(self: *@This()) void {
            self.inner.deinit();
        }

        fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            var total: usize = 0;
            if (w.end > 0) {
                self.inner.writer.writeAll(w.buffer[0..w.end]) catch return error.WriteFailed;
                w.end = 0;
            }
            for (data[0 .. data.len - 1]) |slice| {
                self.inner.writer.writeAll(slice) catch return error.WriteFailed;
                total += slice.len;
            }
            const last = data[data.len - 1];
            for (0..splat) |_| {
                self.inner.writer.writeAll(last) catch return error.WriteFailed;
                total += last.len;
            }
            if (std.mem.indexOf(u8, self.inner.written(), "stopReason") != null or
                std.mem.indexOf(u8, self.inner.written(), "\"error\":{") != null)
            {
                self.done.set(self.io);
            }
            return total;
        }
    };

    var sig_reader_buf: [128]u8 = undefined;
    var sig_reader = SignalReader.init(input, &done, io, &sig_reader_buf);
    var sig_writer = SignalWriter.init(allocator, &done, io);
    defer sig_writer.deinit();

    var server = Server.init(allocator, io, &sig_reader.reader, &sig_writer.writer);
    defer server.deinit();

    const default_tools = [_]*const agent.Tool{&agent.Tool.BuiltIn.Shell.default};
    try server.run(.{
        .provider = prov,
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &default_tools,
        },
    });

    const output = sig_writer.inner.written();
    try std.testing.expect(std.mem.indexOf(u8, output, "\"sessionId\":\"session_0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, output, "stopReason") != null);

    // Verify session holds both built-in shell tool and MCP tool.
    const session_entry = try server.sessions.getSession("session_0");
    try std.testing.expectEqual(@as(usize, 2), session_entry.session.tools.len);
    try std.testing.expectEqualStrings("shell", session_entry.session.tools[0].descriptor.name);
    try std.testing.expectEqualStrings("mock_srv_greet", session_entry.session.tools[1].descriptor.name);

    // Verify tool_call_update completed notification carries MCP tool output.
    var raw_output: ?[]const u8 = null;
    var notif_parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (notif_parsed) |*p| p.deinit();

    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "\"tool_call_update\"") != null and
            std.mem.indexOf(u8, line, "\"completed\"") != null)
        {
            notif_parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
            raw_output = notif_parsed.?.value.object.get("params").?.object.get("update").?.object.get("rawOutput").?.string;
            break;
        }
    }
    try std.testing.expect(raw_output != null);
    try std.testing.expectEqualStrings("Hello, ACP! prefix=hi", raw_output.?);
}

test "Server reports -32603 when MCP server exits during initialization" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var host_env = std.process.Environ.Map.init(allocator);
    defer host_env.deinit();
    try host_env.put("PATH", "/usr/bin:/bin");
    try host_env.put("HOME", "/tmp/fake-home");
    try host_env.put("GEMINI_API_KEY", "super-secret-key");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    const input = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"failing_srv\",\"command\":{f},\"args\":[\"exit\",\"1\"],\"env\":[]}}]}}}}\n",
        .{ std.json.fmt(tmp_path, .{}), std.json.fmt(testing.helper_exe.path(), .{}) },
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = mock_provider.provider(),
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .system_environment = .{ .environ_map = &host_env },
        },
    });

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, buffer.written(), .{});
    defer parsed.deinit();
    const err_obj = parsed.value.object.get("error").?.object;
    try std.testing.expectEqual(@as(i64, -32603), err_obj.get("code").?.integer);
    try std.testing.expect(std.mem.indexOf(u8, err_obj.get("message").?.string, "TransportClosed") != null);
}

test "Server OOM cleanup for msg_arena and handleSessionPrompt" {
    const testing = @import("testing");
    const base_alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, base_alloc);
    defer base_alloc.free(tmp_path);

    // 1. Server.run OOM sweep (non-transferred msg_arena + JsonRpcReader scratch).
    {
        const input = try std.fmt.allocPrint(
            base_alloc,
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":1}}}}\n" ++
                "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[]}}}}\n",
            .{std.json.fmt(tmp_path, .{})},
        );
        defer base_alloc.free(input);

        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            const alloc = failing.allocator();

            var mock_provider = testing.MockProvider{};
            defer mock_provider.deinit();

            var reader_buf = std.Io.Reader.fixed(input);
            var out_buf = std.Io.Writer.Allocating.init(base_alloc);
            defer out_buf.deinit();

            var server = Server.init(alloc, io, &reader_buf, &out_buf.writer);
            defer server.deinit();

            server.run(.{
                .provider = mock_provider.provider(),
                .default_session_config = .{
                    .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                },
            }) catch |err| {
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expect(err == error.OutOfMemory or err == error.WriteFailed);
                continue;
            };
            if (!failing.has_induced_failure) {
                try std.testing.expect(std.mem.indexOf(u8, out_buf.written(), "\"sessionId\":\"session_0\"") != null);
                break;
            }
        }
    }

    // 2. handleSessionPrompt turn_arena OOM sweep while Server.allocator is base_alloc.
    {
        const tool = agent.Tool.fromFn(.{
            .name = "noop",
            .description = "Noop tool",
            .parameters = &.{},
        }, struct {
            fn run(alloc: Allocator) ![]const u8 {
                return alloc.dupe(u8, "ok");
            }
        }.run);

        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var mock_provider = testing.MockProvider{};
            defer mock_provider.deinit();

            const tool_calls = [_]llm.types.ToolCall{
                .{ .id = "tc-1", .name = "noop", .arguments = &.{} },
            };
            const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
                .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
                .{ .result = .{ .model_output = &.{.{ .text = "done" }} }, .continuation = testing.MockProvider.stepContinuation() },
            };
            mock_provider.execute_step_results = &outcomes;

            var reader_buf = std.Io.Reader.fixed("");
            var out_buf = std.Io.Writer.Allocating.init(base_alloc);
            defer out_buf.deinit();

            var server = Server.init(base_alloc, io, &reader_buf, &out_buf.writer);
            defer server.deinit();

            const session_state = try server.sessions.createSession(.{
                base_alloc,
                io,
                mock_provider.provider(),
                .{
                    .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                    .tools = &.{&tool},
                },
            });

            var writer = JsonRpcWriter.init(base_alloc, &out_buf.writer);
            defer writer.deinit();

            var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            const prompt_blocks = [_]shared_api.ContentBlock{
                .{ .text = "hello" },
            };
            try server.handleSessionPrompt(
                failing_arena.allocator(),
                &writer,
                .{ .integer = 1 },
                .{
                    .sessionId = session_state.id,
                    .prompt = &prompt_blocks,
                },
            );

            if (!failing_arena.has_induced_failure) {
                try std.testing.expect(std.mem.indexOf(u8, out_buf.written(), "\"stopReason\":\"end_turn\"") != null);
                break;
            }
            try std.testing.expect(std.mem.indexOf(u8, out_buf.written(), "Turn execution failed: OutOfMemory") != null);
        }
    }
}

test "Server concatenates default_session_config.mcp_servers with session/new mcpServers" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    const helper_cmd = testing.helper_exe.path();

    const default_servers = [_]agent.types.McpServerConfig{.{
        .stdio = .{
            .name = "default_srv",
            .command = helper_cmd,
            .args = &.{ "mcp-mock", "ping" },
            .stderr = .ignore,
        },
    }};

    const input = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"name\":\"req_srv\",\"command\":{f},\"args\":[\"mcp-mock\",\"ping\"]}}]}}}}\n",
        .{ std.json.fmt(tmp_path, .{}), std.json.fmt(helper_cmd, .{}) },
    );
    defer allocator.free(input);

    var reader_buf = std.Io.Reader.fixed(input);
    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
    defer server.deinit();

    try server.run(.{
        .provider = mock_provider.provider(),
        .default_session_config = .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .mcp_servers = &default_servers,
        },
    });

    const session_entry = try server.sessions.getSession("session_0");
    try std.testing.expectEqual(@as(usize, 2), session_entry.session.tools.len);
    try std.testing.expectEqualStrings("default_srv_ping", session_entry.session.tools[0].descriptor.name);
    try std.testing.expectEqualStrings("req_srv_ping", session_entry.session.tools[1].descriptor.name);
}

test "Server end-to-end session/new with HTTP MCP server and session/prompt invokes HTTP MCP tool" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const LoopbackHttpMcp = struct {
        allocator: Allocator,
        io: Io,
        net_server: Io.net.Server,
        group: Io.Group = .init,
        mutex: Io.Mutex = .init,
        saw_auth: bool = false,
        saw_session_id: bool = false,
        saw_proto_ver: bool = false,
        saw_delete: bool = false,

        fn start(alloc: Allocator, task_io: Io) !*@This() {
            const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
            const net_server = try addr.listen(task_io, .{ .reuse_address = true });
            const self = try alloc.create(@This());
            self.* = .{ .allocator = alloc, .io = task_io, .net_server = net_server };
            try self.group.concurrent(task_io, acceptLoop, .{self});
            return self;
        }

        fn stop(self: *@This()) void {
            self.group.cancel(self.io);
            self.net_server.deinit(self.io);
            self.allocator.destroy(self);
        }

        fn acceptLoop(self: *@This()) Io.Cancelable!void {
            while (true) {
                const stream = self.net_server.accept(self.io) catch |err| {
                    if (err == error.Canceled) return error.Canceled;
                    return;
                };
                self.group.concurrent(self.io, handleConn, .{ self, stream }) catch {
                    stream.close(self.io);
                };
            }
        }

        fn handleConn(self: *@This(), stream: Io.net.Stream) Io.Cancelable!void {
            defer stream.close(self.io);
            var rb: [4096]u8 = undefined;
            var wb: [4096]u8 = undefined;
            var sr = stream.reader(self.io, &rb);
            var sw = stream.writer(self.io, &wb);
            var srv = std.http.Server.init(&sr.interface, &sw.interface);

            while (true) {
                var req = srv.receiveHead() catch return;
                var hdr_it = req.iterateHeaders();
                var has_sid = false;
                var has_proto = false;
                while (hdr_it.next()) |h| {
                    if (std.ascii.eqlIgnoreCase(h.name, "authorization") and std.mem.eql(u8, h.value, "Bearer mm-token")) {
                        self.mutex.lockUncancelable(self.io);
                        self.saw_auth = true;
                        self.mutex.unlock(self.io);
                    } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-session-id") and std.mem.eql(u8, h.value, "acp-http-sess")) {
                        has_sid = true;
                    } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-protocol-version") and std.mem.eql(u8, h.value, "2025-06-18")) {
                        has_proto = true;
                    }
                }
                if (req.head.method == .DELETE) {
                    self.mutex.lockUncancelable(self.io);
                    self.saw_delete = true;
                    self.mutex.unlock(self.io);
                    req.respond("", .{ .status = .ok }) catch return;
                    continue;
                }

                var tb: [1024]u8 = undefined;
                const br = req.readerExpectNone(&tb);
                var body_out: Io.Writer.Allocating = .init(self.allocator);
                defer body_out.deinit();
                _ = br.streamRemaining(&body_out.writer) catch return;
                const body = body_out.written();

                if (std.mem.indexOf(u8, body, "\"notifications/initialized\"") != null) {
                    if (has_sid and has_proto) {
                        self.mutex.lockUncancelable(self.io);
                        self.saw_session_id = true;
                        self.saw_proto_ver = true;
                        self.mutex.unlock(self.io);
                    }
                    req.respond("", .{ .status = .accepted }) catch return;
                } else if (std.mem.indexOf(u8, body, "\"initialize\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{\"tools\":{}}}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{
                                .{ .name = "content-type", .value = "text/event-stream" },
                                .{ .name = "mcp-session-id", .value = "acp-http-sess" },
                            },
                        },
                    ) catch return;
                } else if (std.mem.indexOf(u8, body, "\"tools/list\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"get_channels\",\"description\":\"List Mattermost channels\",\"inputSchema\":{\"type\":\"object\"}}]}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                        },
                    ) catch return;
                } else if (std.mem.indexOf(u8, body, "\"tools/call\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"town-square,off-topic\"}]}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                        },
                    ) catch return;
                }
            }
        }
    };

    const http_mcp = try LoopbackHttpMcp.start(allocator, io);
    defer http_mcp.stop();

    const mcp_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/mcp", .{http_mcp.net_server.socket.address.getPort()});
    defer allocator.free(mcp_url);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var shared_http: std.http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call_mm_1",
            .name = "mattermost-bridge_get_channels",
            .arguments = &.{},
        },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Channels listed" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const input = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{{\"type\":\"http\",\"name\":\"mattermost-bridge\",\"url\":{f},\"headers\":[{{\"name\":\"Authorization\",\"value\":\"Bearer mm-token\"}}]}}]}}}}\n" ++
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":\"session_0\",\"prompt\":[{{\"type\":\"text\",\"text\":\"List channels\"}}]}}}}\n",
        .{ std.json.fmt(tmp_path, .{}), std.json.fmt(mcp_url, .{}) },
    );
    defer allocator.free(input);

    var done: Io.Event = .unset;

    const SignalReader = struct {
        reader: Io.Reader,
        remaining: []const u8,
        done: *Io.Event,
        io: Io,

        fn init(data: []const u8, done_event: *Io.Event, reader_io: Io, buf: []u8) @This() {
            return .{
                .reader = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
                .remaining = data,
                .done = done_event,
                .io = reader_io,
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("reader", r);
            if (self.remaining.len > 0) {
                const to_take = limit.minInt(self.remaining.len);
                const written = w.write(self.remaining[0..to_take]) catch return error.WriteFailed;
                self.remaining = self.remaining[written..];
                return written;
            }
            self.done.wait(self.io) catch return error.ReadFailed;
            return error.EndOfStream;
        }
    };

    const SignalWriter = struct {
        writer: Io.Writer,
        inner: Io.Writer.Allocating,
        done: *Io.Event,
        io: Io,

        fn init(alloc: Allocator, done_event: *Io.Event, writer_io: Io) @This() {
            return .{
                .writer = .{
                    .vtable = &.{ .drain = drain },
                    .buffer = &.{},
                    .end = 0,
                },
                .inner = Io.Writer.Allocating.init(alloc),
                .done = done_event,
                .io = writer_io,
            };
        }

        fn deinit(self: *@This()) void {
            self.inner.deinit();
        }

        fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            var total: usize = 0;
            if (w.end > 0) {
                self.inner.writer.writeAll(w.buffer[0..w.end]) catch return error.WriteFailed;
                w.end = 0;
            }
            for (data[0 .. data.len - 1]) |slice| {
                self.inner.writer.writeAll(slice) catch return error.WriteFailed;
                total += slice.len;
            }
            const last = data[data.len - 1];
            for (0..splat) |_| {
                self.inner.writer.writeAll(last) catch return error.WriteFailed;
                total += last.len;
            }
            if (std.mem.indexOf(u8, self.inner.written(), "stopReason") != null or
                std.mem.indexOf(u8, self.inner.written(), "\"error\":{") != null)
            {
                self.done.set(self.io);
            }
            return total;
        }
    };

    var sig_reader_buf: [128]u8 = undefined;
    var sig_reader = SignalReader.init(input, &done, io, &sig_reader_buf);
    var sig_writer = SignalWriter.init(allocator, &done, io);
    defer sig_writer.deinit();

    {
        var server = Server.init(allocator, io, &sig_reader.reader, &sig_writer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = mock_provider.provider(),
            .default_session_config = .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                .mcp_options = .{ .http_client = &shared_http },
            },
        });

        const output = sig_writer.inner.written();
        try std.testing.expect(std.mem.indexOf(u8, output, "\"sessionId\":\"session_0\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "stopReason") != null);
        try std.testing.expect(std.mem.indexOf(u8, output, "town-square,off-topic") != null);
    }

    try std.testing.expect(http_mcp.saw_auth);
    try std.testing.expect(http_mcp.saw_session_id);
    try std.testing.expect(http_mcp.saw_proto_ver);
    try std.testing.expect(http_mcp.saw_delete);
}

test "Server session/new reports -32603 on invalid HTTP MCP url or header with zero leaks" {
    const testing = @import("testing");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const valid_cwd = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(valid_cwd);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    const cases = [_]struct { server_json: []const u8, expected_err: []const u8 }{
        .{
            .server_json = "{\"type\":\"http\",\"name\":\"bad_url\",\"url\":\"ftp://example.com/mcp\"}",
            .expected_err = "UnsupportedUrlScheme",
        },
        .{
            .server_json = "{\"type\":\"http\",\"name\":\"bad_hdr\",\"url\":\"http://127.0.0.1:8000/mcp\",\"headers\":[{\"name\":\"Bad:Hdr\",\"value\":\"x\"}]}",
            .expected_err = "InvalidHeader",
        },
    };

    for (cases, 1..) |c, idx| {
        const input = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"session/new\",\"params\":{{\"cwd\":{f},\"mcpServers\":[{s}]}}}}\n",
            .{ idx, std.json.fmt(valid_cwd, .{}), c.server_json },
        );
        defer allocator.free(input);

        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = mock_provider.provider(),
            .default_session_config = .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            },
        });

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, buffer.written(), "\r\n"), .{});
        defer parsed.deinit();
        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqual(@as(i64, -32603), err_obj.get("code").?.integer);
        try std.testing.expect(std.mem.indexOf(u8, err_obj.get("message").?.string, c.expected_err) != null);
        try std.testing.expectEqual(@as(usize, 0), server.sessions.sessions.count());
    }
}

test "Server initialize returns default and custom agentInfo" {
    const build_options = @import("build_options");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
    ;

    // Default agent_info
    {
        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{ .provider = undefined, .default_session_config = undefined });

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, buffer.written(), "\r\n"), .{});
        defer parsed.deinit();

        const info = parsed.value.object.get("result").?.object.get("agentInfo").?.object;
        try std.testing.expectEqualStrings("coma", info.get("name").?.string);
        try std.testing.expectEqualStrings("COMA", info.get("title").?.string);
        try std.testing.expectEqualStrings(build_options.version, info.get("version").?.string);
    }

    // Custom agent_info override
    {
        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = undefined,
            .default_session_config = undefined,
            .agent_info = .{ .name = "custom-agent", .title = "Custom Agent", .version = "2.3.4" },
        });

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, buffer.written(), "\r\n"), .{});
        defer parsed.deinit();

        const info = parsed.value.object.get("result").?.object.get("agentInfo").?.object;
        try std.testing.expectEqualStrings("custom-agent", info.get("name").?.string);
        try std.testing.expectEqualStrings("Custom Agent", info.get("title").?.string);
        try std.testing.expectEqualStrings("2.3.4", info.get("version").?.string);
    }

    // Explicitly omitted (null) agent_info
    {
        var reader_buf = std.Io.Reader.fixed(input);
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var server = Server.init(allocator, io, &reader_buf, &buffer.writer);
        defer server.deinit();

        try server.run(.{
            .provider = undefined,
            .default_session_config = undefined,
            .agent_info = null,
        });

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, buffer.written(), "\r\n"), .{});
        defer parsed.deinit();

        try std.testing.expect(parsed.value.object.get("result").?.object.get("agentInfo").? == .null);
    }
}
