//! Represents a single agentic session with the specified provider.
//!
//! A session is a single context window with an agent model as well as the configuration
//! associated with that context window (tools, system prompt, etc).

const std = @import("std");
const llm = @import("llm");
const mcp = @import("mcp");
const McpToolSet = @import("McpToolSet.zig");
const Tool = @import("Tool.zig");
const types = @import("types.zig");
const SessionState = @import("SessionState.zig");
const ToolCallContext = @import("ToolCallContext.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const Provider = llm.Provider;
const Future = std.Io.Future;

const Session = @This();

allocator: Allocator,
io: Io,
provider: *Provider,
tools: []const *const Tool,
session_config: llm.types.SessionConfig,
prev_continuation: ?*llm.types.StepContinuation,
session_state: SessionState,
mcp_tool_set: ?McpToolSet,
turn_mutex: Io.Mutex,

pub const InitError = Allocator.Error || mcp.StdioTransport.InitError || mcp.HttpTransport.InitError || McpToolSet.InitError;
const ToolError = error{ToolNotFound} || Tool.CallError;
pub const SessionError = error{TurnAlreadyRunning} || ToolError || Provider.ProviderError;

/// Standard runtime environment variables forwarded to stdio MCP server subprocesses
/// when filtering `SessionConfig.system_environment.environ_map`.
///
/// Restricting inherited variables to this allowlist prevents host secrets
/// (such as `GEMINI_API_KEY` or `GOOGLE_API_KEY`) from being implicitly exposed
/// to third-party MCP servers. Per-server `env` entries still override these values.
pub const mcp_base_env_allowlist = [_][]const u8{
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TERM",
    "SYSTEMROOT",
    "COMSPEC",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "PATHEXT",
};

/// Builds a filtered base environment map for stdio MCP server subprocesses from `src_map`,
/// forwarding only variables in `mcp_base_env_allowlist`.
///
/// Returns `null` when `src_map` is `null`. Caller owns the returned map and must
/// call `deinit()`.
fn filterBaseEnvironMap(
    allocator: Allocator,
    src_map: ?*const std.process.Environ.Map,
) Allocator.Error!?std.process.Environ.Map {
    const src = src_map orelse return null;
    var filtered = std.process.Environ.Map.init(allocator);
    errdefer filtered.deinit();

    for (mcp_base_env_allowlist) |key| {
        if (src.get(key)) |val| {
            try filtered.put(key, val);
        }
    }
    return filtered;
}

/// Initializes a new Session instance.
///
/// `allocator` must be thread-safe and is used for all internal dynamic memory allocations
/// (shared across concurrent tool executions and `SessionState`'s internal arena allocator).
/// `io` is the I/O context to use for operations.
/// `provider` is a borrowed Provider interface pointer that must outlive the `Session`.
/// `config` contains the configuration for the Session.
///
/// If `config.mcp_servers` is non-empty, `Session.init` creates the configured MCP transports
/// (filtering `config.system_environment.environ_map` through `mcp_base_env_allowlist`,
/// defaulting each stdio server's `cwd` to `config.system_environment.cwd`, and reserving
/// `config.tools` names against collisions), hands them to `McpToolSet.init`, merges the
/// resulting MCP tools after `config.tools`, and owns the `McpToolSet` for the lifetime of
/// the `Session`.
///
/// **Ownership & Lifetimes:**
/// All value and string configuration data in `config` (`model.id`, `model.display_name`,
/// `system_prompt`, `system_environment`, `mcp_servers`, and the `tools` pointer slice container)
/// is consumed or deep-copied by `init` and need not outlive this call.
/// Only interface references — `provider` and each `*const Tool` pointed to by `config.tools`
/// (along with each tool's descriptor metadata) — are borrowed and must outlive the `Session`.
pub fn init(allocator: Allocator, io: Io, provider: *Provider, config: types.SessionConfig) InitError!Session {
    const model_id = try allocator.dupe(u8, config.model.id);
    errdefer allocator.free(model_id);

    const model_display_name = try allocator.dupe(u8, config.model.display_name);
    errdefer allocator.free(model_display_name);

    const system_prompt: ?[]const u8 = if (config.system_prompt) |sp| try allocator.dupe(u8, sp) else null;
    errdefer if (system_prompt) |sp| allocator.free(sp);

    var session_state: SessionState = try .init(allocator, io, config.system_environment);
    errdefer session_state.deinit();

    var maybe_mcp_tool_set: ?McpToolSet = if (config.mcp_servers.len > 0)
        try initMcpToolSet(allocator, io, config)
    else
        null;
    errdefer if (maybe_mcp_tool_set) |*ts| ts.deinit();

    const mcp_tools: []const *const Tool = if (maybe_mcp_tool_set) |*ts| ts.tools() else &.{};
    const total_tools = config.tools.len + mcp_tools.len;

    const tools_copy = try allocator.alloc(*const Tool, total_tools);
    errdefer allocator.free(tools_copy);
    @memcpy(tools_copy[0..config.tools.len], config.tools);
    @memcpy(tools_copy[config.tools.len..], mcp_tools);

    const descriptors = try allocator.alloc(llm.types.Tool, total_tools);
    errdefer allocator.free(descriptors);
    for (tools_copy, 0..) |tool, i| {
        descriptors[i] = tool.descriptor;
    }

    return Session{
        .allocator = allocator,
        .io = io,
        .provider = provider,
        .tools = tools_copy,
        .session_config = .{
            .model = .{
                .id = model_id,
                .display_name = model_display_name,
            },
            .tools = descriptors,
            .system_prompt = system_prompt,
        },
        .prev_continuation = null,
        .session_state = session_state,
        .mcp_tool_set = maybe_mcp_tool_set,
        .turn_mutex = .init,
    };
}

fn initMcpToolSet(allocator: Allocator, io: Io, config: types.SessionConfig) InitError!McpToolSet {
    var has_stdio = false;
    for (config.mcp_servers) |srv| {
        if (srv == .stdio) {
            has_stdio = true;
            break;
        }
    }

    var filtered_env: ?std.process.Environ.Map = if (has_stdio)
        try filterBaseEnvironMap(allocator, config.system_environment.environ_map)
    else
        null;
    defer if (filtered_env) |*m| m.deinit();
    const mcp_base_env: ?*const std.process.Environ.Map = if (filtered_env) |*m| m else null;

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    const servers = try scratch.alloc(McpToolSet.Server, config.mcp_servers.len);
    var created_count: usize = 0;
    errdefer for (servers[0..created_count]) |s| s.transport.deinit(io);

    for (config.mcp_servers) |srv| {
        switch (srv) {
            .stdio => |stdio_cfg| {
                const env_vars = try scratch.alloc(mcp.StdioTransport.EnvVar, stdio_cfg.env.len);
                for (stdio_cfg.env, 0..) |e, j| {
                    env_vars[j] = .{ .name = e.name, .value = e.value };
                }
                const stdio = mcp.StdioTransport.init(allocator, io, .{
                    .command = stdio_cfg.command,
                    .args = stdio_cfg.args,
                    .env = env_vars,
                    .cwd = stdio_cfg.cwd orelse config.system_environment.cwd,
                    .base_environ_map = mcp_base_env,
                    .stderr = stdio_cfg.stderr,
                }) catch |err| {
                    if (err != error.OutOfMemory and err != error.Canceled) {
                        std.log.warn("Failed to initialize MCP server '{s}': {s}", .{ stdio_cfg.name, @errorName(err) });
                    }
                    return err;
                };
                servers[created_count] = .{
                    .name = stdio_cfg.name,
                    .transport = stdio.asTransport(),
                };
                created_count += 1;
            },
            .http => |http_cfg| {
                const headers = try scratch.alloc(mcp.HttpTransport.Header, http_cfg.headers.len);
                for (http_cfg.headers, 0..) |h, j| {
                    headers[j] = .{ .name = h.name, .value = h.value };
                }
                const http_transport = mcp.HttpTransport.init(allocator, io, .{
                    .url = http_cfg.url,
                    .headers = headers,
                    .http_client = config.mcp_options.http_client,
                }) catch |err| {
                    if (err != error.OutOfMemory and err != error.Canceled) {
                        std.log.warn("Failed to initialize MCP server '{s}': {s}", .{ http_cfg.name, @errorName(err) });
                    }
                    return err;
                };
                servers[created_count] = .{
                    .name = http_cfg.name,
                    .transport = http_transport.asTransport(),
                };
                created_count += 1;
            },
        }
    }

    const reserved_names = try scratch.alloc([]const u8, config.tools.len);
    for (config.tools, 0..) |t, i| {
        reserved_names[i] = t.descriptor.name;
    }

    // Ownership of all transports transfers to `McpToolSet.init`, which cleans them up on error.
    created_count = 0;
    return try McpToolSet.init(allocator, io, servers, .{
        .naming_policy = config.mcp_options.naming_policy,
        .client_options = .{
            .init_timeout_ms = config.mcp_options.init_timeout_ms,
            .list_timeout_ms = config.mcp_options.list_timeout_ms,
            .call_timeout_ms = config.mcp_options.call_timeout_ms,
            .max_list_tools_pages = config.mcp_options.max_list_tools_pages,
        },
        .reserved_names = reserved_names,
    });
}

/// Deinitializes the Session, releasing any accumulated session history and internal resources.
pub fn deinit(self: *Session) void {
    if (self.prev_continuation) |ls| {
        ls.deinit();
        self.prev_continuation = null;
    }
    self.session_state.deinit();
    self.allocator.free(self.tools);
    self.allocator.free(self.session_config.tools);
    self.allocator.free(self.session_config.model.id);
    self.allocator.free(self.session_config.model.display_name);
    if (self.session_config.system_prompt) |sp| {
        self.allocator.free(sp);
    }
    // Deinit `mcp_tool_set` last: `self.tools`, `self.session_config.tools`, and
    // `self.session_state` may reference `*const Tool` pointers/descriptors owned by it.
    if (self.mcp_tool_set) |*ts| {
        ts.deinit();
    }
    self.* = undefined;
}

/// Executes a single non-streaming turn in the agentic session.
///
/// The session sends the turn's prompt to the LLM, handles any tool calls recommended by the model
/// concurrently, and returns a passive `TurnResult` allocated into `arena` when the model is
/// finished thinking and using tools.
///
/// `arena` must be thread-safe (e.g. `std.heap.ArenaAllocator.init(thread_safe_gpa)`), as
/// concurrent tool executions write their retained `ToolResult`s into `arena`.
/// All data in the returned `TurnResult` lives until the caller frees or resets `arena`.
pub fn executeTurn(self: *Session, arena: Allocator, turn: types.Turn) SessionError!types.TurnResult {
    return self.executeTurnInternal(arena, turn, null);
}

/// Executes a single turn in the agentic session while streaming progress back via a callback.
///
/// Model chunks and tool results are streamed back via `callback`.
/// Like `executeTurn`, this handles intermediate tool executions and returns a passive
/// `TurnResult` allocated into `arena`.
///
/// `arena` must be thread-safe (e.g. `std.heap.ArenaAllocator.init(thread_safe_gpa)`).
/// All data in the returned `TurnResult` lives until the caller frees or resets `arena`.
pub fn executeTurnStreaming(
    self: *Session,
    arena: Allocator,
    turn: types.Turn,
    callback: types.StreamingCallback,
    callback_context: ?*anyopaque,
) SessionError!types.TurnResult {
    var agent_streaming_ctx: StreamingContext = .{ .callback = callback, .context = callback_context };
    return self.executeTurnInternal(arena, turn, &agent_streaming_ctx);
}

const StreamingContext = struct {
    callback: types.StreamingCallback,
    context: ?*anyopaque,
};

fn streamingCallbackProxy(ctx: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
    const streaming_ctx: *StreamingContext = @ptrCast(@alignCast(ctx));
    streaming_ctx.callback(streaming_ctx.context, .{ .model_chunk = chunk });
}

fn executeToolCall(self: *Session, arena: Allocator, tool_call: llm.types.ToolCall) ToolError!llm.types.ToolResult {
    const tool = for (self.tools) |t| {
        if (std.mem.eql(u8, t.descriptor.name, tool_call.name)) {
            break t;
        }
    } else {
        return ToolError.ToolNotFound;
    };

    return try tool.execute(self.allocator, arena, self.io, &self.session_state, tool_call.id, tool_call.arguments);
}

fn executeTurnInternal(self: *Session, arena: Allocator, turn: types.Turn, callback_context: ?*StreamingContext) SessionError!types.TurnResult {
    if (!self.turn_mutex.tryLock()) {
        return SessionError.TurnAlreadyRunning;
    }
    defer self.turn_mutex.unlock(self.io);

    const scratch = self.allocator;
    const io = self.io;

    var next_steps: std.ArrayList(llm.types.Step) = .empty;
    defer next_steps.deinit(scratch);

    const maybe_context = try self.session_state.getInjectedContextString(scratch);
    defer if (maybe_context) |context_str| scratch.free(context_str);
    if (maybe_context) |context_str| {
        try next_steps.append(scratch, .{ .prompt = context_str });
    }
    try next_steps.append(scratch, .{ .prompt = turn.prompt });

    var intermediate_results: std.ArrayList(types.IntermediateStepResult) = .empty;
    defer intermediate_results.deinit(scratch);

    while (true) {
        const step_outcome = if (callback_context) |ctx|
            try self.provider.executeStepStreaming(
                arena,
                self.session_config,
                next_steps.items,
                self.prev_continuation,
                streamingCallbackProxy,
                ctx,
            )
        else
            try self.provider.executeStep(
                arena,
                self.session_config,
                next_steps.items,
                self.prev_continuation,
            );
        next_steps.clearRetainingCapacity();

        const step_result = step_outcome.result;
        const step_continuation = step_outcome.continuation;

        if (self.prev_continuation) |old_continuation| old_continuation.deinit();
        self.prev_continuation = step_continuation;

        if (step_result.tool_calls.len > 0) {
            try intermediate_results.append(scratch, .{ .step_result = step_result });

            const SingleToolResult = union(enum) { result: ToolError!llm.types.ToolResult };
            const tool_futures_buf: []SingleToolResult = try scratch.alloc(SingleToolResult, step_result.tool_calls.len);
            defer scratch.free(tool_futures_buf);
            var tool_futures = Io.Select(SingleToolResult).init(io, tool_futures_buf);
            defer while (tool_futures.cancel()) |_| {};

            for (step_result.tool_calls) |tool_call| {
                tool_futures.async(.result, executeToolCall, .{ self, arena, tool_call });
            }
            for (0..step_result.tool_calls.len) |_| {
                const tool_result_wrapper = try tool_futures.await();
                const tool_result = try tool_result_wrapper.result;

                try intermediate_results.append(scratch, .{ .tool_result = tool_result });
                try next_steps.append(scratch, .{ .tool_result = tool_result });

                if (callback_context) |cb| {
                    cb.callback(cb.context, .{ .tool_result = tool_result });
                }
            }
        } else {
            const retained_intermediate = try arena.dupe(types.IntermediateStepResult, intermediate_results.items);
            return .{
                .final_step = step_result,
                .intermediate_steps = retained_intermediate,
            };
        }
    }
}

const testing = @import("testing");
const BlockingTool = @import("testing/BlockingTool.zig");

const MockToolImpl = struct {
    pub fn execute(allocator: std.mem.Allocator, val: i64) ![]const u8 {
        return try std.fmt.allocPrint(allocator, "Tool result for {d}", .{val});
    }
};

test "Session.executeTurn - no tool calls" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const mock_model = llm.types.Model{
        .id = "mock-model",
        .display_name = "Mock Model",
    };

    var session = try Session.init(allocator, io, prov, .{
        .model = mock_model,
        .tools = &.{},
    });
    defer session.deinit();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Hello user!" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Hi session" };

    const result = try session.executeTurn(turn_arena.allocator(), turn);

    try std.testing.expectEqual(@as(usize, 1), mock_provider.execute_step_calls);
    try std.testing.expect(session.prev_continuation != null);
    try std.testing.expectEqualStrings("Hello user!", result.final_step.model_output[0].text);
}

test "Session.executeTurnStreaming - no tool calls" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const mock_model = llm.types.Model{
        .id = "mock-model",
        .display_name = "Mock Model",
    };

    var session: Session = try .init(
        allocator,
        io,
        prov,
        .{
            .model = mock_model,
            .tools = &.{},
        },
    );
    defer session.deinit();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Hello user!" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Hi session" };

    const DummyContext = struct {
        called: bool = false,
    };
    var dummy_ctx = DummyContext{};

    const callback = struct {
        fn cb(ctx: ?*anyopaque, chunk: types.StreamingChunk) void {
            _ = chunk;
            const c: *DummyContext = @ptrCast(@alignCast(ctx));
            c.called = true;
        }
    }.cb;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const result = try session.executeTurnStreaming(turn_arena.allocator(), turn, callback, &dummy_ctx);

    try std.testing.expectEqual(@as(usize, 1), mock_provider.execute_step_streaming_calls);
    try std.testing.expectEqual(@as(usize, 0), mock_provider.execute_step_calls);
    try std.testing.expect(session.prev_continuation != null);
    try std.testing.expectEqualStrings("Hello user!", result.final_step.model_output[0].text);
}

test "Session.executeTurn - executes tool call and runs again" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const tool_desc = llm.types.Tool{
        .name = "mock_tool",
        .description = "A mock tool for testing",
        .parameters = &.{
            .{
                .name = "val",
                .description = "integer value",
                .type = .integer,
                .required = true,
            },
        },
    };

    const tool = Tool.fromFn(tool_desc, MockToolImpl.execute);
    const tools = &[_]*const Tool{&tool};

    const mock_model = llm.types.Model{
        .id = "mock-model",
        .display_name = "Mock Model",
    };

    var session: Session = try .init(
        allocator,
        io,
        prov,
        .{
            .model = mock_model,
            .tools = tools,
        },
    );
    defer session.deinit();

    const args = [_]llm.types.Argument{
        .{ .name = "val", .value = .{ .integer = 42 } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-id-123",
            .name = "mock_tool",
            .arguments = &args,
        },
    };

    const final_outputs = [_]llm.types.ModelOutput{
        .{ .text = "Final output after tool" },
    };

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &final_outputs }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Hi session, run mock_tool" };

    const result = try session.executeTurn(turn_arena.allocator(), turn);

    try std.testing.expectEqual(@as(usize, 2), mock_provider.execute_step_calls);
    try std.testing.expect(session.prev_continuation != null);
    try std.testing.expectEqualStrings("Final output after tool", result.final_step.model_output[0].text);
}

test "Session.executeTurnStreaming - model chunks streaming" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &.{},
        },
    );
    defer session.deinit();

    const chunk1 = llm.types.StreamingChunk{
        .event = .{
            .step_event = .{
                .index = 0,
                .event = .{
                    .delta = .{
                        .model_output = .{ .text = "Hello " },
                    },
                },
            },
        },
    };
    const chunk2 = llm.types.StreamingChunk{
        .event = .{
            .step_event = .{
                .index = 0,
                .event = .{
                    .delta = .{
                        .model_output = .{ .text = "world!" },
                    },
                },
            },
        },
    };

    const chunks = [_]llm.types.StreamingChunk{ chunk1, chunk2 };
    const chunks_list = [_][]const llm.types.StreamingChunk{&chunks};
    mock_provider.execute_step_streaming_chunks = &chunks_list;

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Hello world!" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const CallbackState = struct {
        const Self = @This();
        chunks: std.ArrayList(types.StreamingChunk) = .empty,
        allocator: std.mem.Allocator,

        fn init(alloc: std.mem.Allocator) Self {
            return .{ .allocator = alloc };
        }

        fn deinit(self: *Self) void {
            self.chunks.deinit(self.allocator);
        }

        fn cb(ctx: ?*anyopaque, chunk: types.StreamingChunk) void {
            const self: *Self = @ptrCast(@alignCast(ctx.?));
            self.chunks.append(self.allocator, chunk) catch {};
        }
    };

    var cb_state = CallbackState.init(allocator);
    defer cb_state.deinit();

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Hi session" };
    const result = try session.executeTurnStreaming(turn_arena.allocator(), turn, CallbackState.cb, &cb_state);

    try std.testing.expectEqual(@as(usize, 2), cb_state.chunks.items.len);
    try std.testing.expectEqualStrings("Hello ", cb_state.chunks.items[0].model_chunk.event.step_event.event.delta.model_output.text);
    try std.testing.expectEqualStrings("world!", cb_state.chunks.items[1].model_chunk.event.step_event.event.delta.model_output.text);
    try std.testing.expectEqualStrings("Hello world!", result.final_step.model_output[0].text);
}

test "Session.executeTurnStreaming - with tool calls" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const args_buf = [_]llm.types.Argument{
        .{ .name = "val", .value = .{ .integer = 42 } },
    };
    const tool_calls_buf = [_]llm.types.ToolCall{
        .{
            .id = "call-id-123",
            .name = "mock_tool",
            .arguments = &args_buf,
        },
    };

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls_buf }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Tool executed!" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const tool_desc = llm.types.Tool{
        .name = "mock_tool",
        .description = "A mock tool for testing",
        .parameters = &.{
            .{
                .name = "val",
                .description = "integer value",
                .type = .integer,
                .required = true,
            },
        },
    };
    const tool = Tool.fromFn(tool_desc, MockToolImpl.execute);
    const tools = &[_]*const Tool{&tool};

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = tools,
        },
    );
    defer session.deinit();

    const CallbackState = struct {
        const Self = @This();
        chunks: std.ArrayList(types.StreamingChunk) = .empty,
        allocator: std.mem.Allocator,

        fn init(alloc: std.mem.Allocator) Self {
            return .{ .allocator = alloc };
        }

        fn deinit(self: *Self) void {
            self.chunks.deinit(self.allocator);
        }

        fn cb(ctx: ?*anyopaque, chunk: types.StreamingChunk) void {
            const self: *Self = @ptrCast(@alignCast(ctx.?));
            self.chunks.append(self.allocator, chunk) catch {};
        }
    };

    var cb_state = CallbackState.init(allocator);
    defer cb_state.deinit();

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Hi session" };
    _ = try session.executeTurnStreaming(turn_arena.allocator(), turn, CallbackState.cb, &cb_state);

    try std.testing.expectEqual(@as(usize, 1), cb_state.chunks.items.len);
    try std.testing.expect(cb_state.chunks.items[0] == .tool_result);
    try std.testing.expectEqualStrings("mock_tool", cb_state.chunks.items[0].tool_result.tool_name);
    try std.testing.expectEqualStrings("call-id-123", cb_state.chunks.items[0].tool_result.id);
    try std.testing.expectEqualStrings("Tool result for 42", cb_state.chunks.items[0].tool_result.result);
}

test "Session.executeToolCall - tool not found" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &.{},
        },
    );
    defer session.deinit();

    const tool_call = llm.types.ToolCall{
        .id = "call-id",
        .name = "non_existent_tool",
        .arguments = &.{},
    };

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    try std.testing.expectError(error.ToolNotFound, session.executeToolCall(turn_arena.allocator(), tool_call));
}

test "Session.executeTurn - tool call error cleanup" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const tool_desc = llm.types.Tool{
        .name = "error_tool",
        .description = "A tool that returns error",
        .parameters = &.{},
    };
    const error_tool_impl = struct {
        fn execute(alloc: Allocator) ![]const u8 {
            _ = alloc;
            return error.ArgumentTypeMismatch;
        }
    };
    const tool = Tool.fromFn(tool_desc, error_tool_impl.execute);
    const tools = &[_]*const Tool{&tool};

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = tools,
        },
    );
    defer session.deinit();

    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-id-123",
            .name = "error_tool",
            .arguments = &.{},
        },
    };
    const step_continuation = testing.MockProvider.stepContinuation();
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = step_continuation },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Run error_tool" };
    try std.testing.expectError(error.ArgumentTypeMismatch, session.executeTurn(turn_arena.allocator(), turn));
}

test "Session.executeTurn - tool receives ToolCallContext" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const StateObj = struct {
        value: i64,
        fn initFn(self: *@This(), _: Allocator) !void {
            self.value = 0;
        }
    };

    const tool_desc = llm.types.Tool{
        .name = "state_tool",
        .description = "A tool that interacts with ToolCallContext",
        .parameters = &.{
            .{
                .name = "val",
                .description = "integer value",
                .type = .integer,
                .required = true,
            },
        },
    };

    const state_tool_impl = struct {
        fn execute(alloc: Allocator, call_ctx: ToolCallContext, val: i64) Tool.CallError![]const u8 {
            const obj = call_ctx.getOrInitState(StateObj, StateObj.initFn) catch return error.OutOfMemory;
            obj.value += val;
            return try std.fmt.allocPrint(alloc, "State value is {d}", .{obj.value});
        }
    };
    const tool = Tool.fromFn(tool_desc, state_tool_impl.execute);
    const tools = &[_]*const Tool{&tool};

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = tools,
        },
    );
    defer session.deinit();

    const args = [_]llm.types.Argument{
        .{ .name = "val", .value = .{ .integer = 50 } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-id-123",
            .name = "state_tool",
            .arguments = &args,
        },
    };

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Done" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Run state_tool" };
    _ = try session.executeTurn(turn_arena.allocator(), turn);

    const state_obj = session.session_state.getState(StateObj);
    try std.testing.expect(state_obj != null);
    try std.testing.expectEqual(@as(i64, 50), state_obj.?.value);
}

test "Session.init forwards system_prompt to session_config" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider: testing.MockProvider = .{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .system_prompt = "Custom system prompt",
        },
    );
    defer session.deinit();

    try std.testing.expectEqualStrings("Custom system prompt", session.session_config.system_prompt.?);
}

test "Session.executeTurn prepends injected context from session_state" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{ .allocator = allocator };
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const tool_desc = llm.types.Tool{
        .name = "ctx_tool",
        .description = "Tool with context",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const tool = Tool.fromFn(tool_desc, tool_impl.run);

    var session = try Session.init(allocator, io, prov, .{
        .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        .tools = &.{&tool},
    });
    defer session.deinit();

    try session.session_state.setInjectedContext(session.tools[0], "Injected tool info");

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Response text" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Hello with context" };
    _ = try session.executeTurn(turn_arena.allocator(), turn);

    try std.testing.expectEqual(2, mock_provider.last_input_steps.?.len);
    const expected_ctx = "[TOOL_CONTEXT: ctx_tool]\nInjected tool info\n[/TOOL_CONTEXT]\n\n";
    try std.testing.expectEqualStrings(expected_ctx, mock_provider.last_input_steps.?[0].prompt);
    try std.testing.expectEqualStrings("Hello with context", mock_provider.last_input_steps.?[1].prompt);
}

test "Session.executeTurn prepends injected context added during tool execution" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{ .allocator = allocator };
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const dummy_tool_desc = llm.types.Tool{
        .name = "context_setter_tool",
        .description = "Tool that sets injected context",
        .parameters = &.{},
    };

    const ContextToolImpl = struct {
        pub fn run(allocator_arg: std.mem.Allocator, call_ctx: ToolCallContext) ![]const u8 {
            try call_ctx.setInjectedContext("New context from tool execution");
            return try allocator_arg.dupe(u8, "Tool completed successfully");
        }
    };

    const tool = Tool.fromFn(dummy_tool_desc, ContextToolImpl.run);
    const tools = &[_]*const Tool{&tool};

    var session: Session = try .init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = tools,
        },
    );
    defer session.deinit();

    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-id-999",
            .name = "context_setter_tool",
            .arguments = &.{},
        },
    };

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Final turn output" }} }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Second turn output" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn = types.Turn{ .prompt = "Run tool and get context" };
    _ = try session.executeTurn(turn_arena.allocator(), turn);

    // On step 2 of turn 1 (tool response), tool_result is sent directly without prepending prompt
    try std.testing.expectEqual(@as(usize, 1), mock_provider.last_input_steps.?.len);
    try std.testing.expectEqualStrings("Tool completed successfully", mock_provider.last_input_steps.?[0].tool_result.result);

    _ = turn_arena.reset(.retain_capacity);

    // On turn 2, injected context set by tool execution is prepended ahead of turn prompt
    const turn2 = types.Turn{ .prompt = "Follow up prompt" };
    _ = try session.executeTurn(turn_arena.allocator(), turn2);

    try std.testing.expectEqual(@as(usize, 2), mock_provider.last_input_steps.?.len);
    const expected_ctx = "[TOOL_CONTEXT: context_setter_tool]\nNew context from tool execution\n[/TOOL_CONTEXT]\n\n";
    try std.testing.expectEqualStrings(expected_ctx, mock_provider.last_input_steps.?[0].prompt);
    try std.testing.expectEqualStrings("Follow up prompt", mock_provider.last_input_steps.?[1].prompt);
}

test "Session.executeTurn - error.TurnAlreadyRunning when turn is in progress" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var blocking_state: BlockingTool.State = .{};
    var blocking_tool = BlockingTool.init(&blocking_state, io);

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &.{&blocking_tool.tool},
        },
    );
    defer session.deinit();

    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-blocking-1",
            .name = BlockingTool.descriptor.name,
            .arguments = &.{},
        },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Finished blocking turn" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const Helper = struct {
        finished: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn runTurn(self: *@This(), alloc: Allocator, s: *Session) std.Io.Cancelable!void {
            defer self.finished.store(true, .monotonic);
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            _ = s.executeTurn(arena.allocator(), .{ .prompt = "Turn 1" }) catch return;
        }

        fn waitUntilFinished(self: *@This()) void {
            var attempts: usize = 0;
            while (!self.finished.load(.monotonic) and attempts < 1_000_000) : (attempts += 1) {
                std.atomic.spinLoopHint();
            }
        }
    };

    var helper = Helper{};
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    group.async(io, Helper.runTurn, .{ &helper, allocator, &session });

    blocking_tool.waitUntilStarted();

    var turn2_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn2_arena.deinit();

    const turn2 = types.Turn{ .prompt = "Turn 2 concurrent" };
    try std.testing.expectError(error.TurnAlreadyRunning, session.executeTurn(turn2_arena.allocator(), turn2));

    blocking_tool.stop();
    helper.waitUntilFinished();
    group.cancel(io);
}

test "Session.executeTurnStreaming - error.TurnAlreadyRunning when turn is in progress" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var blocking_state: BlockingTool.State = .{};
    var blocking_tool = BlockingTool.init(&blocking_state, io);

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &.{&blocking_tool.tool},
        },
    );
    defer session.deinit();

    const tool_calls = [_]llm.types.ToolCall{
        .{
            .id = "call-blocking-1",
            .name = BlockingTool.descriptor.name,
            .arguments = &.{},
        },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Finished blocking turn" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const Helper = struct {
        finished: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn runTurn(self: *@This(), alloc: Allocator, s: *Session) std.Io.Cancelable!void {
            defer self.finished.store(true, .monotonic);
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            _ = s.executeTurn(arena.allocator(), .{ .prompt = "Turn 1" }) catch return;
        }

        fn waitUntilFinished(self: *@This()) void {
            var attempts: usize = 0;
            while (!self.finished.load(.monotonic) and attempts < 1_000_000) : (attempts += 1) {
                std.atomic.spinLoopHint();
            }
        }
    };

    var helper = Helper{};
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    group.async(io, Helper.runTurn, .{ &helper, allocator, &session });

    blocking_tool.waitUntilStarted();

    const nop_cb = struct {
        fn cb(_: ?*anyopaque, _: types.StreamingChunk) void {}
    }.cb;

    var turn2_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn2_arena.deinit();

    const turn2 = types.Turn{ .prompt = "Turn 2 streaming concurrent" };
    try std.testing.expectError(error.TurnAlreadyRunning, session.executeTurnStreaming(turn2_arena.allocator(), turn2, nop_cb, null));

    blocking_tool.stop();
    helper.waitUntilFinished();
    group.cancel(io);
}

test "Session.executeTurn - sequential turns execute successfully" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .tools = &.{},
        },
    );
    defer session.deinit();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .model_output = &.{.{ .text = "Turn 1 output" }} }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Turn 2 output" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const res1 = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "Turn 1" });
    try std.testing.expectEqualStrings("Turn 1 output", res1.final_step.model_output[0].text);

    _ = turn_arena.reset(.retain_capacity);

    const res2 = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "Turn 2" });
    try std.testing.expectEqualStrings("Turn 2 output", res2.final_step.model_output[0].text);
}

test "Session.init forwards system_environment to session_state" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider: testing.MockProvider = .{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const expected_dirs = [_][]const u8{ "/dir/a", "/dir/b" };
    var session = try Session.init(
        allocator,
        io,
        prov,
        .{
            .model = .{ .id = "mock-model", .display_name = "Mock Model" },
            .system_environment = .{
                .cwd = "/test/cwd",
                .additional_directories = &expected_dirs,
            },
        },
    );
    defer session.deinit();

    const env = session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings("/test/cwd", env.cwd.?);
    try std.testing.expectEqual(@as(usize, 2), env.additional_directories.len);
    try std.testing.expectEqualStrings("/dir/a", env.additional_directories[0]);
    try std.testing.expectEqualStrings("/dir/b", env.additional_directories[1]);
}

test "Session.init deep-copies SessionConfig value and string fields" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider: testing.MockProvider = .{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const tool_desc = llm.types.Tool{
        .name = "lifetime_tool",
        .description = "Verifies copied tools slice outlives caller buffer",
        .parameters = &.{},
    };
    const tool = Tool.fromFn(tool_desc, struct {
        fn run(alloc: Allocator) ![]const u8 {
            return try alloc.dupe(u8, "ok");
        }
    }.run);

    var session = blk: {
        const model_id = try allocator.dupe(u8, "mock-model-id");
        defer {
            @memset(model_id, 'X');
            allocator.free(model_id);
        }
        const model_name = try allocator.dupe(u8, "Mock Display Name");
        defer {
            @memset(model_name, 'X');
            allocator.free(model_name);
        }
        const sys_prompt = try allocator.dupe(u8, "System prompt text");
        defer {
            @memset(sys_prompt, 'X');
            allocator.free(sys_prompt);
        }
        const cwd = try allocator.dupe(u8, "/workspace/root");
        defer {
            @memset(cwd, 'X');
            allocator.free(cwd);
        }
        const dir1 = try allocator.dupe(u8, "/extra/one");
        defer {
            @memset(dir1, 'X');
            allocator.free(dir1);
        }
        const dirs = try allocator.alloc([]const u8, 1);
        defer {
            dirs[0] = "";
            allocator.free(dirs);
        }
        dirs[0] = dir1;

        const tools_slice = try allocator.alloc(*const Tool, 1);
        defer {
            @memset(std.mem.sliceAsBytes(tools_slice), 0xAA);
            allocator.free(tools_slice);
        }
        tools_slice[0] = &tool;

        break :blk try Session.init(allocator, io, prov, .{
            .model = .{ .id = model_id, .display_name = model_name },
            .tools = tools_slice,
            .system_prompt = sys_prompt,
            .system_environment = .{
                .cwd = cwd,
                .additional_directories = dirs,
            },
        });
    };
    defer session.deinit();

    // All caller buffers have been overwritten and freed.
    try std.testing.expectEqualStrings("mock-model-id", session.session_config.model.id);
    try std.testing.expectEqualStrings("Mock Display Name", session.session_config.model.display_name);
    try std.testing.expectEqualStrings("System prompt text", session.session_config.system_prompt.?);
    try std.testing.expectEqual(@as(usize, 1), session.tools.len);
    try std.testing.expectEqual(&tool, session.tools[0]);
    try std.testing.expectEqual(@as(usize, 1), session.session_config.tools.len);
    try std.testing.expectEqualStrings("lifetime_tool", session.session_config.tools[0].name);

    const env = session.session_state.getSystemEnvironment();
    try std.testing.expectEqualStrings("/workspace/root", env.cwd.?);
    try std.testing.expectEqual(@as(usize, 1), env.additional_directories.len);
    try std.testing.expectEqualStrings("/extra/one", env.additional_directories[0]);

    // Verify tool execution still succeeds with the copied tools slice.
    const tool_calls = [_]llm.types.ToolCall{
        .{ .id = "call_1", .name = "lifetime_tool", .arguments = &.{} },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "done" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const res = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "run" });
    try std.testing.expectEqualStrings("done", res.final_step.model_output[0].text);
}

test "Session.init cleans up cleanly on any allocation failure" {
    const tool = Tool.fromFn(.{
        .name = "oom_tool",
        .description = "Dummy tool for OOM testing",
        .parameters = &.{},
    }, struct {
        fn run() ![]const u8 {
            return "";
        }
    }.run);

    const Helper = struct {
        fn testInit(alloc: Allocator, io: Io, t: *const Tool) !void {
            var mock_provider: testing.MockProvider = .{};
            defer mock_provider.deinit();

            const dirs = [_][]const u8{ "/extra/dir1", "/extra/dir2" };
            var session = try Session.init(alloc, io, mock_provider.provider(), .{
                .model = .{ .id = "mock-model", .display_name = "Mock Model" },
                .tools = &.{t},
                .system_prompt = "System prompt",
                .system_environment = .{
                    .cwd = "/workspace/root",
                    .additional_directories = &dirs,
                },
            });
            session.deinit();
        }
    };

    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        Helper.testInit,
        .{ std.testing.io, &tool },
    );
}

test "Session.executeTurn - tool with nested struct, array, and enum args" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    const prov = mock_provider.provider();

    const Mode = enum { fast, thorough };
    const Query = struct {
        mode: Mode,
        terms: []const []const u8,
    };

    const tool_desc = llm.types.Tool{
        .name = "search",
        .description = "Search with structured query",
        .parameters = &.{
            .{
                .name = "query",
                .description = "Query object",
                .type = .{ .object = &.{
                    .{ .name = "mode", .description = "mode", .type = .{ .enumeration = &.{ "fast", "thorough" } }, .required = true },
                    .{ .name = "terms", .description = "terms", .type = .{ .array = &.string }, .required = true },
                } },
                .required = true,
            },
        },
    };

    const tool = Tool.fromFn(tool_desc, struct {
        fn run(alloc: Allocator, query: Query) ![]const u8 {
            const joined = try std.mem.join(alloc, ",", query.terms);
            defer alloc.free(joined);
            return std.fmt.allocPrint(alloc, "{s}:{s}", .{ @tagName(query.mode), joined });
        }
    }.run);

    var session = try Session.init(allocator, io, prov, .{
        .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        .tools = &.{&tool},
    });
    defer session.deinit();

    const args = [_]llm.types.Argument{
        .{ .name = "query", .value = .{ .object = &.{
            .{ .name = "mode", .value = .{ .string = "thorough" } },
            .{ .name = "terms", .value = .{ .array = &.{ .{ .string = "zig" }, .{ .string = "mcp" } } } },
        } } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{ .id = "call-complex", .name = "search", .arguments = &args },
    };

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "Found it" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn_result = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "search" });

    try std.testing.expectEqual(@as(usize, 2), mock_provider.execute_step_calls);
    try std.testing.expectEqualStrings("thorough:zig,mcp", turn_result.intermediate_steps[1].tool_result.result);
    try std.testing.expectEqualStrings("Found it", turn_result.final_step.model_output[0].text);
}

test "Session.executeTurn cleans up cleanly on OOM across scratch and turn_arena" {
    const base_alloc = std.testing.allocator;
    const io = std.testing.io;

    const tool = Tool.fromFn(.{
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
        var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
        const alloc = failing.allocator();

        const tool_calls = [_]llm.types.ToolCall{
            .{ .id = "tc-1", .name = "noop", .arguments = &.{} },
        };

        var mock_provider = testing.MockProvider{};
        defer mock_provider.deinit();
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
            .{ .result = .{ .model_output = &.{.{ .text = "done" }} }, .continuation = testing.MockProvider.stepContinuation() },
        };
        mock_provider.execute_step_results = &outcomes;

        var session = Session.init(alloc, io, mock_provider.provider(), .{
            .model = .{ .id = "m", .display_name = "M" },
            .tools = &.{&tool},
        }) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer session.deinit();

        var turn_arena = std.heap.ArenaAllocator.init(alloc);
        defer turn_arena.deinit();

        _ = session.executeTurn(turn_arena.allocator(), .{ .prompt = "hi" }) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        break;
    }
}

test "Session.executeTurn arena-only OOM cleanup leaks nothing on Session.allocator" {
    const base_alloc = std.testing.allocator;
    const io = std.testing.io;

    const tool = Tool.fromFn(.{
        .name = "echo",
        .description = "Echo tool",
        .parameters = &.{},
    }, struct {
        fn run(alloc: Allocator) ![]const u8 {
            return alloc.dupe(u8, "tool-output");
        }
    }.run);

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        const tool_calls = [_]llm.types.ToolCall{
            .{ .id = "tc-1", .name = "echo", .arguments = &.{} },
        };

        var mock_provider = testing.MockProvider{};
        defer mock_provider.deinit();
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
            .{ .result = .{ .model_output = &.{.{ .text = "done" }} }, .continuation = testing.MockProvider.stepContinuation() },
        };
        mock_provider.execute_step_results = &outcomes;

        var session = try Session.init(base_alloc, io, mock_provider.provider(), .{
            .model = .{ .id = "m", .display_name = "M" },
            .tools = &.{&tool},
        });
        defer session.deinit();

        var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
        defer backing_arena.deinit();
        var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

        const res = session.executeTurn(failing_arena.allocator(), .{ .prompt = "hi" }) catch |err| {
            try std.testing.expect(failing_arena.has_induced_failure);
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        try std.testing.expectEqual(@as(usize, 2), res.intermediate_steps.len);
        try std.testing.expectEqualStrings("tool-output", res.intermediate_steps[1].tool_result.result);
        try std.testing.expectEqualStrings("done", res.final_step.model_output[0].text);
        break;
    }
}

test "Session.executeTurn scratch-isolation bounds turn_arena capacity for large tool scratch allocations" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    // Allocate a 512 KiB transient scratch buffer on Session.allocator and return a compact summary.
    const large_scratch_tool = Tool.fromFn(.{
        .name = "large_scratch",
        .description = "Allocates a large transient scratch buffer",
        .parameters = &.{},
    }, struct {
        fn run(alloc: Allocator) Allocator.Error![]const u8 {
            const buf = try alloc.alloc(u8, 512 * 1024);
            defer alloc.free(buf);
            @memset(buf, 'a');
            return try std.fmt.allocPrint(alloc, "processed {d} bytes", .{buf.len});
        }
    }.run);

    const tool_calls = [_]llm.types.ToolCall{
        .{ .id = "tc-large", .name = "large_scratch", .arguments = &.{} },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &tool_calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "ok" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var session = try Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .tools = &.{&large_scratch_tool},
    });
    defer session.deinit();

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn_result = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "run big tool" });
    try std.testing.expectEqual(@as(usize, 2), turn_result.intermediate_steps.len);
    const tool_output = turn_result.intermediate_steps[1].tool_result.result;
    try std.testing.expectEqualStrings("processed 524288 bytes", tool_output);

    // Transient 512 KiB buffer must have been allocated and freed on Session.allocator (scratch),
    // leaving turn_arena holding only the compact ToolResult.
    try std.testing.expect(turn_arena.queryCapacity() < 64 * 1024);
}

test "Session.executeTurn arena reset between turns preserves prev_continuation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const HeapContinuation = struct {
        interface: llm.types.StepContinuation,
        allocator: Allocator,
        token: []u8,

        const vtable: llm.types.StepContinuation.VTable = .{
            .deinit = deinitFn,
        };

        fn create(alloc: Allocator, token_text: []const u8) !*llm.types.StepContinuation {
            const self = try alloc.create(@This());
            errdefer alloc.destroy(self);
            const dup = try alloc.dupe(u8, token_text);
            self.* = .{
                .interface = .{ .vtable = &vtable },
                .allocator = alloc,
                .token = dup,
            };
            return &self.interface;
        }

        fn deinitFn(iface: *llm.types.StepContinuation) void {
            const self: *@This() = @fieldParentPtr("interface", iface);
            const alloc = self.allocator;
            alloc.free(self.token);
            alloc.destroy(self);
        }
    };

    const ContinuationProvider = struct {
        interface: Provider = .{ .vtable = &vtable },
        allocator: Allocator,
        turn_idx: usize = 0,

        const vtable: Provider.VTable = .{
            .list_models = listModelsFn,
            .execute_step = executeStepFn,
            .execute_step_streaming = executeStepStreamingFn,
            .deinit = deinitFn,
        };

        fn provider(self: *@This()) *Provider {
            return &self.interface;
        }

        fn listModelsFn(_: *Provider, _: Allocator) Provider.ProviderError!llm.types.ListModelsResult {
            return .{ .models = &.{} };
        }

        fn executeStepFn(
            iface: *Provider,
            arena: Allocator,
            _: llm.types.SessionConfig,
            _: []const llm.types.Step,
            prev_continuation: ?*const llm.types.StepContinuation,
        ) Provider.ProviderError!llm.types.StepOutcome {
            const self: *@This() = @fieldParentPtr("interface", iface);
            self.turn_idx += 1;

            const prev_token: []const u8 = if (prev_continuation) |pc| blk: {
                const hc: *const HeapContinuation = @fieldParentPtr("interface", pc);
                break :blk hc.token;
            } else "none";

            const reply = try std.fmt.allocPrint(arena, "turn={d};prev={s}", .{ self.turn_idx, prev_token });
            const outputs = try arena.dupe(llm.types.ModelOutput, &.{.{ .text = reply }});

            var next_buf: [32]u8 = undefined;
            const next_token = std.fmt.bufPrint(&next_buf, "cont-{d}", .{self.turn_idx}) catch unreachable;
            const cont = try HeapContinuation.create(self.allocator, next_token);

            return .{
                .result = .{ .model_output = outputs },
                .continuation = cont,
            };
        }

        fn executeStepStreamingFn(
            iface: *Provider,
            arena: Allocator,
            config: llm.types.SessionConfig,
            input: []const llm.types.Step,
            prev_continuation: ?*const llm.types.StepContinuation,
            _: llm.types.StreamingCallback,
            _: ?*anyopaque,
        ) Provider.ProviderError!llm.types.StepOutcome {
            return executeStepFn(iface, arena, config, input, prev_continuation);
        }

        fn deinitFn(_: *Provider) void {}
    };

    var cont_provider = ContinuationProvider{ .allocator = allocator };

    var session = try Session.init(allocator, io, cont_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
    });
    defer session.deinit();

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    // Turn 1
    {
        defer _ = turn_arena.reset(.retain_capacity);
        const r1 = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "first" });
        try std.testing.expectEqualStrings("turn=1;prev=none", r1.final_step.model_output[0].text);
    }

    // Turn 2 after reset(.retain_capacity)
    {
        defer _ = turn_arena.reset(.free_all);
        const r2 = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "second" });
        try std.testing.expectEqualStrings("turn=2;prev=cont-1", r2.final_step.model_output[0].text);
    }

    // Turn 3 after reset(.free_all)
    {
        defer _ = turn_arena.reset(.retain_capacity);
        const r3 = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "third" });
        try std.testing.expectEqualStrings("turn=3;prev=cont-2", r3.final_step.model_output[0].text);
    }
}

test "Session.init manages MCP server lifecycle, filters host secrets, inherits cwd, and merges tools" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var host_env = std.process.Environ.Map.init(allocator);
    defer host_env.deinit();
    try host_env.put("PATH", "/usr/bin:/bin");
    try host_env.put("GEMINI_API_KEY", "secret-should-not-leak");
    try host_env.put("GOOGLE_API_KEY", "secret-2-should-not-leak");

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    const builtin_tool = Tool.fromFn(.{
        .name = "inspect",
        .description = "Built-in inspect",
        .parameters = &.{},
    }, struct {
        fn run() ![]const u8 {
            return "";
        }
    }.run);

    var session = try Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        .tools = &.{&builtin_tool},
        .mcp_servers = &.{.{
            .stdio = .{
                .name = "srv",
                .command = testing.helper_exe.path(),
                .args = &.{ "mcp-mock", "inspect" },
                .env = &.{.{ .name = "EXPLICIT_VAR", .value = "visible" }},
                .stderr = .ignore,
            },
        }},
        .system_environment = .{
            .cwd = tmp_path,
            .environ_map = &host_env,
        },
    });
    defer session.deinit();

    try std.testing.expect(session.mcp_tool_set != null);
    try std.testing.expectEqual(@as(usize, 2), session.tools.len);
    try std.testing.expectEqualStrings("inspect", session.tools[0].descriptor.name);
    try std.testing.expectEqualStrings("srv_inspect", session.tools[1].descriptor.name);

    const calls = [_]llm.types.ToolCall{
        .{ .id = "c1", .name = "srv_inspect", .arguments = &.{} },
    };
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = .{ .tool_calls = &calls }, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = .{ .model_output = &.{.{ .text = "ok" }} }, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    const turn_res = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "check env" });
    const expected = try std.fmt.allocPrint(allocator, "cwd={s} explicit=visible secret=unset", .{tmp_path});
    defer allocator.free(expected);
    try std.testing.expectEqualStrings(expected, turn_res.intermediate_steps[1].tool_result.result);
}

test "Session.init enforces reserved tool names and cleans up MCP servers on failure" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const builtin_shell = Tool.fromFn(.{
        .name = "shell",
        .description = "Reserved built-in",
        .parameters = &.{},
    }, struct {
        fn run() ![]const u8 {
            return "";
        }
    }.run);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    // 1. `.raw` naming policy rejects collision against SessionConfig.tools with zero leaks
    try std.testing.expectError(error.DuplicateToolName, Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .tools = &.{&builtin_shell},
        .mcp_servers = &.{.{
            .stdio = .{
                .name = "srv",
                .command = testing.helper_exe.path(),
                .args = &.{ "mcp-mock", "colliding-shell" },
                .stderr = .ignore,
            },
        }},
        .mcp_options = .{ .naming_policy = .raw },
    }));

    // 2. `.prefix_on_collision` prefixes the colliding MCP tool while keeping built-in unprefixed
    var session = try Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .tools = &.{&builtin_shell},
        .mcp_servers = &.{.{
            .stdio = .{
                .name = "srv",
                .command = testing.helper_exe.path(),
                .args = &.{ "mcp-mock", "colliding-shell" },
                .stderr = .ignore,
            },
        }},
        .mcp_options = .{ .naming_policy = .prefix_on_collision },
    });
    defer session.deinit();
    try std.testing.expectEqual(@as(usize, 2), session.tools.len);
    try std.testing.expectEqualStrings("shell", session.tools[0].descriptor.name);
    try std.testing.expectEqualStrings("srv_shell", session.tools[1].descriptor.name);

    // 3. Partial spawn failure cleans up already-spawned MCP transports with zero leaks
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);
    const nonexistent_binary = try std.fs.path.join(allocator, &.{ tmp_path, "nonexistent_mcp_binary" });
    defer allocator.free(nonexistent_binary);

    try std.testing.expectError(error.FileNotFound, Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .mcp_servers = &.{
            .{ .stdio = .{
                .name = "ok",
                .command = testing.helper_exe.path(),
                .args = &.{ "mcp-mock", "colliding-shell" },
                .stderr = .ignore,
            } },
            .{ .stdio = .{
                .name = "bad",
                .command = nonexistent_binary,
                .stderr = .ignore,
            } },
        },
    }));
}

test "filterBaseEnvironMap preserves allowlisted vars and strips host secrets" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(@as(?std.process.Environ.Map, null), try filterBaseEnvironMap(allocator, null));

    var src = std.process.Environ.Map.init(allocator);
    defer src.deinit();
    try src.put("PATH", "/usr/bin:/bin");
    try src.put("HOME", "/home/test");
    try src.put("GEMINI_API_KEY", "super-secret-key");
    try src.put("GOOGLE_API_KEY", "another-secret");
    try src.put("CUSTOM_SECRET", "do-not-leak");

    var filtered = (try filterBaseEnvironMap(allocator, &src)).?;
    defer filtered.deinit();

    try std.testing.expectEqualStrings("/usr/bin:/bin", filtered.get("PATH").?);
    try std.testing.expectEqualStrings("/home/test", filtered.get("HOME").?);
    try std.testing.expectEqual(@as(?[]const u8, null), filtered.get("GEMINI_API_KEY"));
    try std.testing.expectEqual(@as(?[]const u8, null), filtered.get("GOOGLE_API_KEY"));
    try std.testing.expectEqual(@as(?[]const u8, null), filtered.get("CUSTOM_SECRET"));
}

test "Session.init supports HTTP MCP servers with shared http_client, mixed stdio+http, and partial failure cleanup" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const LoopbackMcp = struct {
        allocator: Allocator,
        io: Io,
        net_server: Io.net.Server,
        group: Io.Group = .init,

        fn start(alloc: Allocator, task_io: Io) !*@This() {
            const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
            const net_server = try addr.listen(task_io, .{ .reuse_address = true });
            const self = try alloc.create(@This());
            self.* = .{ .allocator = alloc, .io = task_io, .net_server = net_server };
            try self.group.concurrent(task_io, acceptLoop, .{self});
            return self;
        }

        fn stop(self: *@This()) void {
            self.net_server.deinit(self.io);
            self.group.cancel(self.io);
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
                if (req.head.method == .DELETE) {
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
                    req.respond("", .{ .status = .accepted }) catch return;
                } else if (std.mem.indexOf(u8, body, "\"initialize\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{\"tools\":{}}}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{
                                .{ .name = "content-type", .value = "text/event-stream" },
                                .{ .name = "mcp-session-id", .value = "sess-http-1" },
                            },
                        },
                    ) catch return;
                } else if (std.mem.indexOf(u8, body, "\"tools/list\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"ping\",\"description\":\"HTTP ping\",\"inputSchema\":{\"type\":\"object\"}}]}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                        },
                    ) catch return;
                } else if (std.mem.indexOf(u8, body, "\"tools/call\"") != null) {
                    req.respond(
                        "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"pong-from-http\"}]}}\n\n",
                        .{
                            .status = .ok,
                            .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                        },
                    ) catch return;
                }
            }
        }
    };

    const http_srv = try LoopbackMcp.start(allocator, io);
    defer http_srv.stop();

    const url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/mcp", .{http_srv.net_server.socket.address.getPort()});
    defer allocator.free(url);

    var shared_http: std.http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    // 1. Mixed stdio (via testing.helper_exe) + http with shared std.http.Client.
    {
        var session = try Session.init(allocator, io, mock_provider.provider(), .{
            .model = .{ .id = "m", .display_name = "M" },
            .mcp_servers = &.{
                .{ .stdio = .{
                    .name = "stdio_srv",
                    .command = testing.helper_exe.path(),
                    .args = &.{ "mcp-mock", "colliding-shell" },
                    .stderr = .ignore,
                } },
                .{ .http = .{
                    .name = "http_srv",
                    .url = url,
                    .headers = &.{.{ .name = "X-Client", .value = "coma-test" }},
                } },
            },
            .mcp_options = .{ .http_client = &shared_http },
        });
        defer session.deinit();

        try std.testing.expectEqual(@as(usize, 2), session.tools.len);
        try std.testing.expectEqualStrings("stdio_srv_shell", session.tools[0].descriptor.name);
        try std.testing.expectEqualStrings("http_srv_ping", session.tools[1].descriptor.name);

        const calls = [_]llm.types.ToolCall{
            .{ .id = "call_http", .name = "http_srv_ping", .arguments = &.{} },
        };
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = .{ .tool_calls = &calls }, .continuation = testing.MockProvider.stepContinuation() },
            .{ .result = .{ .model_output = &.{.{ .text = "done" }} }, .continuation = testing.MockProvider.stepContinuation() },
        };
        mock_provider.execute_step_results = &outcomes;

        var turn_arena = std.heap.ArenaAllocator.init(allocator);
        defer turn_arena.deinit();
        const turn_res = try session.executeTurn(turn_arena.allocator(), .{ .prompt = "ping http" });
        try std.testing.expectEqualStrings("pong-from-http", turn_res.intermediate_steps[1].tool_result.result);
    }

    // 2. Partial init failure (valid stdio followed by invalid HTTP URL) cleans up stdio with zero leaks.
    try std.testing.expectError(error.UnsupportedUrlScheme, Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .mcp_servers = &.{
            .{ .stdio = .{
                .name = "stdio_ok",
                .command = testing.helper_exe.path(),
                .args = &.{ "mcp-mock", "colliding-shell" },
                .stderr = .ignore,
            } },
            .{ .http = .{
                .name = "bad_http",
                .url = "ftp://invalid.example/mcp",
            } },
        },
    }));
}
