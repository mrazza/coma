//! Represents a single agentic session with the specified provider.
//!
//! A session is a single context window with an agent model as well as the configuration
//! associated with that context window (tools, system prompt, etc).

const std = @import("std");
const llm = @import("llm");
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
turn_mutex: Io.Mutex,

const ToolError = error{ToolNotFound} || Tool.CallError;
pub const SessionError = error{TurnAlreadyRunning} || ToolError || Provider.ProviderError;

/// Initializes a new Session instance.
///
/// `allocator` must be thread-safe and is used for all internal dynamic memory allocations
/// (shared across concurrent tool executions and `SessionState`'s internal arena allocator).
/// `io` is the I/O context to use for operations.
/// `provider` is a borrowed Provider interface pointer that must outlive the `Session`.
/// `config` contains the configuration for the Session.
///
/// **Ownership & Lifetimes:**
/// All value and string configuration data in `config` (`model.id`, `model.display_name`,
/// `system_prompt`, `system_environment`, and the `tools` pointer slice container) is
/// deep-copied by `init` and need not outlive this call.
/// Only interface references — `provider` and each `*const Tool` pointed to by `config.tools`
/// (along with each tool's descriptor metadata) — are borrowed and must outlive the `Session`.
pub fn init(allocator: Allocator, io: Io, provider: *Provider, config: types.SessionConfig) !Session {
    const tools_copy = try allocator.dupe(*const Tool, config.tools);
    errdefer allocator.free(tools_copy);

    const descriptors = try allocator.alloc(llm.types.Tool, config.tools.len);
    errdefer allocator.free(descriptors);
    for (config.tools, 0..) |tool, i| {
        descriptors[i] = tool.descriptor;
    }

    const model_id = try allocator.dupe(u8, config.model.id);
    errdefer allocator.free(model_id);

    const model_display_name = try allocator.dupe(u8, config.model.display_name);
    errdefer allocator.free(model_display_name);

    const system_prompt: ?[]const u8 = if (config.system_prompt) |sp| try allocator.dupe(u8, sp) else null;
    errdefer if (system_prompt) |sp| allocator.free(sp);

    const session_state: SessionState = try .init(allocator, io, config.system_environment);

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
        .turn_mutex = .init,
    };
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
    self.* = undefined;
}

/// Executes a single non-streaming turn in the agentic session.
///
/// The session sends the turn's prompt to the LLM, handles any tool calls recommended by the model
/// sequentially/concurrently, and returns a `TurnResult` containing the final output and history
/// when the model is finished thinking and using tools.
///
/// `turn` contains the prompt to send to the LLM.
///
/// The caller is responsible for deinitializing the returned `TurnResult` by calling deinit() on it.
pub fn executeTurn(self: *Session, turn: types.Turn) SessionError!types.TurnResult {
    return self.executeTurnInternal(turn, null);
}

/// Executes a single turn in the agentic session while streaming progress back via a callback.
///
/// Model chunks and tool results are streamed back via `callback`.
/// Like `executeTurn`, this handles intermediate tool executions, and returns a final `TurnResult`.
///
/// `turn` contains the prompt to send to the LLM.
/// `callback` is called with the `callback_context` whenever a new streaming chunk or tool execution result is available.
/// `callback_context` is arbitrary data to be passed to the callback as a opaque pointer.
///
/// The caller is responsible for deinitializing the returned `TurnResult` by calling deinit() on it.
pub fn executeTurnStreaming(
    self: *Session,
    turn: types.Turn,
    callback: types.StreamingCallback,
    callback_context: ?*anyopaque,
) SessionError!types.TurnResult {
    var agent_streaming_ctx: StreamingContext = .{ .callback = callback, .context = callback_context };
    return self.executeTurnInternal(turn, &agent_streaming_ctx);
}

const StreamingContext = struct {
    callback: types.StreamingCallback,
    context: ?*anyopaque,
};

fn streamingCallbackProxy(ctx: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
    const streaming_ctx: *StreamingContext = @ptrCast(@alignCast(ctx));
    streaming_ctx.callback(streaming_ctx.context, .{ .model_chunk = chunk });
}

fn executeToolCall(self: *Session, tool_call: llm.types.ToolCall) ToolError!llm.types.OwnedToolResult {
    const tool = for (self.tools) |t| {
        if (std.mem.eql(u8, t.descriptor.name, tool_call.name)) {
            break t;
        }
    } else {
        return ToolError.ToolNotFound;
    };

    return try tool.execute(self.allocator, self.io, &self.session_state, tool_call.id, tool_call.arguments);
}

fn executeTurnInternal(self: *Session, turn: types.Turn, callback_context: ?*StreamingContext) SessionError!types.TurnResult {
    if (!self.turn_mutex.tryLock()) {
        return SessionError.TurnAlreadyRunning;
    }
    defer self.turn_mutex.unlock(self.io);

    var next_steps: std.ArrayList(llm.types.Step) = .empty;
    const allocator = self.allocator;
    const io = self.io;
    defer next_steps.deinit(allocator);

    const maybe_context = try self.session_state.getInjectedContextString(allocator);
    defer if (maybe_context) |context_str| allocator.free(context_str);
    if (maybe_context) |context_str| {
        try next_steps.append(allocator, .{ .prompt = context_str });
    }
    try next_steps.append(allocator, .{ .prompt = turn.prompt });

    var intermediate_results: std.ArrayList(types.IntermediateStepResult) = .empty;
    defer {
        // `intermediate_results` will own the memory for all non-final steps; that is, all steps
        // that are model or tool outputs but not the initial user input or final result.
        // These values will, in the event of a non-error, have their ownership transfered to
        // the returned `TurnResult`.
        for (intermediate_results.items) |*ir| {
            ir.deinit();
        }
        intermediate_results.deinit(allocator);
    }

    while (true) {
        const step_outcome = if (callback_context) |ctx|
            try self.provider.executeStepStreaming(
                allocator,
                self.session_config,
                next_steps.items,
                self.prev_continuation,
                streamingCallbackProxy,
                ctx,
            )
        else
            try self.provider.executeStep(
                allocator,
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
            intermediate_results.append(allocator, .{ .step_result = step_result }) catch |err| {
                step_result.deinit();
                return err;
            };

            const SingleToolResult = union(enum) { result: ToolError!llm.types.OwnedToolResult };
            const tool_futures_buf: []SingleToolResult = try allocator.alloc(SingleToolResult, step_result.tool_calls.len);
            defer allocator.free(tool_futures_buf);
            var tool_futures = Io.Select(SingleToolResult).init(io, tool_futures_buf);
            defer while (tool_futures.cancel()) |tool_result| {
                var curr_result = tool_result;
                if (curr_result.result) |*tr| {
                    tr.deinit();
                } else |_| {}
            };
            for (step_result.tool_calls) |tool_call| {
                tool_futures.async(.result, executeToolCall, .{ self, tool_call });
            }
            for (0..step_result.tool_calls.len) |_| {
                const tool_result_wrapper = try tool_futures.await();
                var owned_result = try tool_result_wrapper.result;
                const tool_result = owned_result.value;

                intermediate_results.append(allocator, .{ .tool_result = owned_result }) catch |err| {
                    owned_result.deinit();
                    return err;
                };
                try next_steps.append(allocator, .{ .tool_result = tool_result });

                if (callback_context) |cb| {
                    cb.callback(cb.context, .{ .tool_result = tool_result });
                }
            }
        } else {
            errdefer step_result.deinit();
            const owned_intermediate = try intermediate_results.toOwnedSlice(allocator);
            return .{
                .allocator = allocator,
                .final_step = step_result,
                .intermediate_steps = owned_intermediate,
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

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Hello user!" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Hi session" };

    var result = try session.executeTurn(turn);
    defer result.deinit();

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

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Hello user!" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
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

    var result = try session.executeTurnStreaming(turn, callback, &dummy_ctx);
    defer result.deinit();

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

    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    const continuation1 = testing.MockProvider.stepContinuation();

    const final_outputs = [_]llm.types.ModelOutput{
        .{ .text = "Final output after tool" },
    };
    var result2 = testing.MockProvider.stepResult(&final_outputs, &.{}, &.{});
    const continuation2 = testing.MockProvider.stepContinuation();

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        llm.types.StepOutcome{ .result = &result1, .continuation = continuation1 },
        llm.types.StepOutcome{ .result = &result2, .continuation = continuation2 },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Hi session, run mock_tool" };

    var result = try session.executeTurn(turn);
    defer result.deinit();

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

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Hello world!" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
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

    const turn = types.Turn{ .prompt = "Hi session" };
    var result = try session.executeTurnStreaming(turn, CallbackState.cb, &cb_state);
    defer result.deinit();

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

    var step_result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls_buf);
    var step_result2 = testing.MockProvider.stepResult(&.{.{ .text = "Tool executed!" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &step_result2, .continuation = testing.MockProvider.stepContinuation() },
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

    const turn = types.Turn{ .prompt = "Hi session" };
    var result = try session.executeTurnStreaming(turn, CallbackState.cb, &cb_state);
    defer result.deinit();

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

    try std.testing.expectError(error.ToolNotFound, session.executeToolCall(tool_call));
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
    var step_result = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    const step_continuation = testing.MockProvider.stepContinuation();
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = step_continuation },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Run error_tool" };
    try std.testing.expectError(error.ArgumentTypeMismatch, session.executeTurn(turn));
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

    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var result2 = testing.MockProvider.stepResult(&.{.{ .text = "Done" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Run state_tool" };
    var turn_res = try session.executeTurn(turn);
    defer turn_res.deinit();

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
    var mock_provider = testing.MockProvider{};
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

    var step_result = testing.MockProvider.stepResult(&.{.{ .text = "Response text" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Hello with context" };
    var result = try session.executeTurn(turn);
    defer result.deinit();

    try std.testing.expectEqual(2, mock_provider.last_input_steps.?.len);
    const expected_ctx = "[TOOL_CONTEXT: ctx_tool]\nInjected tool info\n[/TOOL_CONTEXT]\n\n";
    try std.testing.expectEqualStrings(expected_ctx, mock_provider.last_input_steps.?[0].prompt);
    try std.testing.expectEqualStrings("Hello with context", mock_provider.last_input_steps.?[1].prompt);
}

test "Session.executeTurn prepends injected context added during tool execution" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var mock_provider = testing.MockProvider{};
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

    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var result2 = testing.MockProvider.stepResult(&.{.{ .text = "Final turn output" }}, &.{}, &.{});
    var result3 = testing.MockProvider.stepResult(&.{.{ .text = "Second turn output" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result2, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result3, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const turn = types.Turn{ .prompt = "Run tool and get context" };
    var turn_res = try session.executeTurn(turn);
    defer turn_res.deinit();

    // On step 2 of turn 1 (tool response), tool_result is sent directly without prepending prompt
    try std.testing.expectEqual(@as(usize, 1), mock_provider.last_input_steps.?.len);
    try std.testing.expectEqualStrings("Tool completed successfully", mock_provider.last_input_steps.?[0].tool_result.result);

    // On turn 2, injected context set by tool execution is prepended ahead of turn prompt
    const turn2 = types.Turn{ .prompt = "Follow up prompt" };
    var turn2_res = try session.executeTurn(turn2);
    defer turn2_res.deinit();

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
    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var result2 = testing.MockProvider.stepResult(&.{.{ .text = "Finished blocking turn" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const Helper = struct {
        finished: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn runTurn(self: *@This(), s: *Session) std.Io.Cancelable!void {
            defer self.finished.store(true, .monotonic);
            var res = s.executeTurn(.{ .prompt = "Turn 1" }) catch return;
            res.deinit();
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

    group.async(io, Helper.runTurn, .{ &helper, &session });

    blocking_tool.waitUntilStarted();

    const turn2 = types.Turn{ .prompt = "Turn 2 concurrent" };
    try std.testing.expectError(error.TurnAlreadyRunning, session.executeTurn(turn2));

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
    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var result2 = testing.MockProvider.stepResult(&.{.{ .text = "Finished blocking turn" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    const Helper = struct {
        finished: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn runTurn(self: *@This(), s: *Session) std.Io.Cancelable!void {
            defer self.finished.store(true, .monotonic);
            var res = s.executeTurn(.{ .prompt = "Turn 1" }) catch return;
            res.deinit();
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

    group.async(io, Helper.runTurn, .{ &helper, &session });

    blocking_tool.waitUntilStarted();

    const nop_cb = struct {
        fn cb(_: ?*anyopaque, _: types.StreamingChunk) void {}
    }.cb;

    const turn2 = types.Turn{ .prompt = "Turn 2 streaming concurrent" };
    try std.testing.expectError(error.TurnAlreadyRunning, session.executeTurnStreaming(turn2, nop_cb, null));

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

    var step_result1 = testing.MockProvider.stepResult(&.{.{ .text = "Turn 1 output" }}, &.{}, &.{});
    var step_result2 = testing.MockProvider.stepResult(&.{.{ .text = "Turn 2 output" }}, &.{}, &.{});

    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step_result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &step_result2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var res1 = try session.executeTurn(.{ .prompt = "Turn 1" });
    defer res1.deinit();
    try std.testing.expectEqualStrings("Turn 1 output", res1.final_step.model_output[0].text);

    var res2 = try session.executeTurn(.{ .prompt = "Turn 2" });
    defer res2.deinit();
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
    var step1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var step2 = testing.MockProvider.stepResult(&.{.{ .text = "done" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &step2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var res = try session.executeTurn(.{ .prompt = "run" });
    defer res.deinit();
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

    var result1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var result2 = testing.MockProvider.stepResult(&.{.{ .text = "Found it" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &result1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &result2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_result = try session.executeTurn(.{ .prompt = "search" });
    defer turn_result.deinit();

    try std.testing.expectEqual(@as(usize, 2), mock_provider.execute_step_calls);
    try std.testing.expectEqualStrings("thorough:zig,mcp", turn_result.intermediate_steps[1].tool_result.value.result);
    try std.testing.expectEqualStrings("Found it", turn_result.final_step.model_output[0].text);
}

test "Session.executeTurn cleans up final_step when intermediate_results.toOwnedSlice OOMs" {
    const base_alloc = std.testing.allocator;
    const io = std.testing.io;

    const OwnedStep = struct {
        interface: llm.types.StepResult,
        allocator: Allocator,

        const vtable: llm.types.StepResult.VTable = .{
            .deinit = deinitImpl,
        };

        fn init(alloc: Allocator, output: []const llm.types.ModelOutput, calls: []const llm.types.ToolCall) !*llm.types.StepResult {
            const self = try alloc.create(@This());
            self.* = .{
                .interface = .{
                    .model_output = output,
                    .thoughts = &.{},
                    .tool_calls = calls,
                    .vtable = &vtable,
                },
                .allocator = alloc,
            };
            return &self.interface;
        }

        fn deinitImpl(res: *llm.types.StepResult) void {
            const self: *@This() = @fieldParentPtr("interface", res);
            self.allocator.destroy(self);
        }
    };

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
        const step1 = OwnedStep.init(alloc, &.{}, &tool_calls) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        const step2 = OwnedStep.init(alloc, &.{.{ .text = "done" }}, &.{}) catch |err| {
            step1.deinit();
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };

        var mock_provider = testing.MockProvider{};
        defer mock_provider.deinit();
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = step1, .continuation = testing.MockProvider.stepContinuation() },
            .{ .result = step2, .continuation = testing.MockProvider.stepContinuation() },
        };
        mock_provider.execute_step_results = &outcomes;

        var session = Session.init(alloc, io, mock_provider.provider(), .{
            .model = .{ .id = "m", .display_name = "M" },
            .tools = &.{&tool},
        }) catch |err| {
            step1.deinit();
            step2.deinit();
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer session.deinit();

        var turn_res = session.executeTurn(.{ .prompt = "hi" }) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            if (mock_provider.execute_step_calls == 0) {
                step1.deinit();
                step2.deinit();
            } else if (mock_provider.execute_step_calls == 1) {
                step2.deinit();
            }
            continue;
        };
        turn_res.deinit();
        break;
    }
}
