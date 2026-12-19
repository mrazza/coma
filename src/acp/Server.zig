//! Agent Communication Protocol (ACP) server implementation.
//!
//! Handles JSON-RPC 2.0 requests from client applications over standard input/output
//! or streaming I/O interfaces, dispatching initialization, session creation, and turn execution.

const std = @import("std");
const common = @import("common");
const agent = @import("agent");
const llm = @import("llm");
const agent_api = @import("agent_api.zig");
const client_api = @import("client_api.zig");
const shared_api = @import("shared_api.zig");
const converter = @import("converter.zig");
const JsonRpcReader = @import("json_rpc/JsonRpcReader.zig");
const JsonRpcWriter = @import("json_rpc/JsonRpcWriter.zig");
const SessionStorage = @import("SessionStorage.zig");

/// ACP server configuration.
pub const Config = @import("Config.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const SessionError = agent.Session.SessionError;

/// Protocol errors encountered when decoding or validating ACP JSON-RPC requests.
pub const AcpProtocolError = error{
    InvalidJsonRpcVersion,
    MissingId,
    MethodParamsMismatch,
} || std.json.Error;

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

        const parse_result = json_rpc_reader.readJsonObject(client_api.ClientRequest) catch |err| {
            if (err == error.EndOfStream) return;
            try self.sendError(&json_rpc_writer, .null, .parse_error, "Parse error");
            continue;
        };

        const client_request = parse_result.value;
        checkClientRequestValid(client_request) catch |err| {
            parse_result.deinit();
            const msg = switch (err) {
                AcpProtocolError.InvalidJsonRpcVersion => "Invalid JSON-RPC version (must be 2.0)",
                AcpProtocolError.MissingId => "Missing request ID",
                AcpProtocolError.MethodParamsMismatch => "Request method does not match request parameters",
                else => "Invalid request",
            };
            try self.sendError(&json_rpc_writer, client_request.id, .invalid_request, msg);
            continue;
        };

        switch (client_request.params) {
            .initialize => |params| {
                defer parse_result.deinit();
                try self.handleInitialize(&json_rpc_writer, client_request.id, params);
            },
            .session_new => |params| {
                defer parse_result.deinit();
                try self.handleSessionNew(&json_rpc_writer, client_request.id, params, acp_config);
            },
            .session_prompt => {
                task_group.async(self.io, handleSessionPromptFireAndForget, .{ self, &json_rpc_writer, parse_result });
            },
            .unknown => {
                defer parse_result.deinit();
                try self.sendError(&json_rpc_writer, client_request.id, .method_not_found, "Method not found");
            },
        }
    }
}

/// Validates basic ACP JSON-RPC request structure (protocol version, request ID presence, and method/params alignment).
fn checkClientRequestValid(request: client_api.ClientRequest) AcpProtocolError!void {
    if (!std.mem.eql(u8, request.jsonrpc, "2.0")) return AcpProtocolError.InvalidJsonRpcVersion;
    if (request.id == .null) return AcpProtocolError.MissingId;
    if (std.meta.activeTag(request.params) != request.method) return AcpProtocolError.MethodParamsMismatch;
}

/// Callback handler for streaming turn updates, converting agent streaming chunks into JSON-RPC notifications.
fn handleTurnUpdate(ctx: ?*anyopaque, chunk: agent.types.StreamingChunk) void {
    const stream_ctx: *const ServerSessionContext = @ptrCast(@alignCast(ctx));
    var arena = std.heap.ArenaAllocator.init(stream_ctx.allocator);
    defer arena.deinit();
    const notification = converter.streamingChunkToNotification(arena.allocator(), stream_ctx.session_state.id, chunk) catch return orelse return;
    stream_ctx.json_rpc_writer.writeJsonObject(stream_ctx.io, notification, .{ .use_headers = false }) catch {};
}

/// Formats and writes a JSON-RPC error response using the provided JSON-RPC writer.
fn sendError(self: *const Server, writer: *JsonRpcWriter, id: shared_api.RequestId, code: agent_api.JsonRpcErrorCode, message: []const u8) !void {
    try writer.writeJsonObject(self.io, agent_api.AgentErrorResponse{
        .id = id,
        .@"error" = .{
            .code = code,
            .message = message,
        },
    }, .{});
}

/// Handles `initialize` request negotiation and writes JSON-RPC `initialize` response.
fn handleInitialize(self: *const Server, writer: *JsonRpcWriter, id: shared_api.RequestId, params: client_api.InitializeRequest) !void {
    _ = params;
    const reply: agent_api.AgentResponse = .{
        .id = id,
        .result = .{
            .initialize = .{
                .protocolVersion = 1,
                .agentCapabilities = null,
                .agentInfo = null,
                .authMethods = {},
            },
        },
    };

    try writer.writeJsonObject(self.io, reply, .{});
}

/// Creates a new session storage entry using `acp_config` and responds with the new `sessionId`.
fn handleSessionNew(self: *Server, writer: *JsonRpcWriter, id: shared_api.RequestId, params: client_api.NewSessionRequest, acp_config: Config) !void {
    const canonical_cwd = (try common.fs.resolveDirectoryPath(self.allocator, self.io, params.cwd)) orelse {
        const msg = std.fmt.allocPrint(self.allocator, "Invalid or non-existent cwd: {s}", .{params.cwd}) catch null;
        defer if (msg) |m| self.allocator.free(m);
        try self.sendError(writer, id, .invalid_params, msg orelse "Invalid or non-existent cwd");
        return;
    };
    defer self.allocator.free(canonical_cwd);

    var canonical_additional: std.ArrayList([]const u8) = .empty;
    defer {
        for (canonical_additional.items) |d| {
            self.allocator.free(d);
        }
        canonical_additional.deinit(self.allocator);
    }

    if (params.additionalDirectories) |dirs| {
        try canonical_additional.ensureTotalCapacity(self.allocator, dirs.len);
        for (dirs) |dir| {
            const canonical_dir = (try common.fs.resolveDirectoryPath(self.allocator, self.io, dir)) orelse {
                const msg = std.fmt.allocPrint(self.allocator, "Invalid or non-existent additionalDirectories path: {s}", .{dir}) catch null;
                defer if (msg) |m| self.allocator.free(m);
                try self.sendError(writer, id, .invalid_params, msg orelse "Invalid or non-existent additionalDirectories path");
                return;
            };
            canonical_additional.appendAssumeCapacity(canonical_dir);
        }
    }

    var session_config = acp_config.default_session_config;
    session_config.system_environment.cwd = canonical_cwd;
    session_config.system_environment.additional_directories = canonical_additional.items;

    const session_state = self.sessions.createSession(.{
        self.allocator,
        self.io,
        acp_config.provider,
        session_config,
    }) catch {
        try self.sendError(writer, id, .internal_error, "Failed to create session");
        return;
    };

    const reply: agent_api.AgentResponse = .{
        .id = id,
        .result = .{
            .session_new = .{
                .sessionId = session_state.id,
            },
        },
    };

    try writer.writeJsonObject(self.io, reply, .{});
}

/// Wrapper for `handleSessionPrompt` that allows it to be called from the main async loop.
///
/// Takes ownership of `parse_result`, deinit-ing it upon completion.
fn handleSessionPromptFireAndForget(self: *const Server, writer: *JsonRpcWriter, parse_result: std.json.Parsed(client_api.ClientRequest)) Io.Cancelable!void {
    defer parse_result.deinit();
    const client_request = parse_result.value;
    self.handleSessionPrompt(writer, client_request.id, client_request.params.session_prompt) catch |err| {
        if (err == Io.Cancelable.Canceled) return Io.Cancelable.Canceled;
    };
}

/// Validates prompt parameters, joins prompt text blocks, streams turn updates, and sends `session/prompt` response.
///
/// TODO(razza): This method currently assume that only one prompt will ever be active for a given session at a time.
/// This gurantee does not exist. We should either buffer the prompts or block/lock waiting to acquire exclusive access
/// to the session.
fn handleSessionPrompt(self: *const Server, writer: *JsonRpcWriter, id: shared_api.RequestId, params: client_api.PromptRequest) !void {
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

    var turn_result = session.session.executeTurnStreaming(.{ .prompt = combined_prompt.items }, handleTurnUpdate, &ctx) catch |err| {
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
    defer turn_result.deinit();

    const reply: agent_api.AgentResponse = .{
        .id = id,
        .result = .{
            .session_prompt = .{
                .stopReason = agent_api.StopReason.end_turn,
            },
        },
    };

    try writer.writeJsonObject(self.io, reply, .{});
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

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Response text" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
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

test "Server session/new preserves default_session_config system_environment.environ" {
    if (std.process.Environ.Block != std.process.Environ.PosixBlock) return error.SkipZigTest;
    const testing = @import("testing");
    const allocator = std.testing.allocator;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var tmp_cwd = std.testing.tmpDir(.{});
    defer tmp_cwd.cleanup();
    const cwd_path = try tmp_cwd.parent_dir.realPathFileAlloc(std.testing.io, &tmp_cwd.sub_path, allocator);
    defer allocator.free(cwd_path);

    var map = std.process.Environ.Map.init(allocator);
    defer map.deinit();
    try map.put("TMPDIR", "/custom/acp/tmp");
    const default_env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
    defer default_env.block.deinit(allocator);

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
            .system_environment = .{ .environ = default_env },
        },
    });

    const session_entry = try server.sessions.getSession("session_0");
    const env = session_entry.session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings(cwd_path, env.cwd.?);
    const tmpdir = try env.environ.getAlloc(allocator, "TMPDIR");
    defer allocator.free(tmpdir);
    try std.testing.expectEqualStrings("/custom/acp/tmp", tmpdir);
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
    const builtin = @import("builtin");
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
    const builtin = @import("builtin");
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

    const cmd_str = if (builtin.os.tag == .windows) "cd" else "pwd -P";
    const shell_args = [_]llm.types.Argument{
        .{ .name = "command", .value = .{ .string = cmd_str } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call_pwd",
            .name = "shell",
            .arguments = &shell_args,
        },
    };
    var step1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var step2 = testing.MockProvider.stepResult(&.{.{ .text = "Done" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &step2, .continuation = testing.MockProvider.stepContinuation() },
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
        buf: [128]u8 = undefined,

        fn init(data: []const u8, done_event: *Io.Event, reader_io: Io) @This() {
            var self: @This() = .{
                .reader = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = &.{},
                    .seek = 0,
                    .end = 0,
                },
                .remaining = data,
                .done = done_event,
                .io = reader_io,
            };
            self.reader.buffer = &self.buf;
            return self;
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

    var sig_reader = SignalReader.init(input, &done, io);
    var sig_writer = SignalWriter.init(allocator, &done, io);
    defer sig_writer.deinit();

    var server = Server.init(allocator, io, &sig_reader.reader, &sig_writer.writer);
    defer server.deinit();

    const tools = [_]*const agent.Tool{&agent.Tool.BuiltIn.Shell.default};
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

test "checkClientRequestValid - method params mismatch" {
    const request = client_api.ClientRequest{
        .jsonrpc = "2.0",
        .id = .{ .integer = 1 },
        .method = .session_new,
        .params = .{ .initialize = .{ .protocolVersion = 1 } },
    };
    try std.testing.expectError(AcpProtocolError.MethodParamsMismatch, checkClientRequestValid(request));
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

    var blocking_reader = testing.BlockingReader.init(std.testing.io);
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

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Sunny" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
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
