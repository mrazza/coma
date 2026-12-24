const std = @import("std");

const Allocator = std.mem.Allocator;

/// Configuration for an LLM interaction session.
pub const SessionConfig = struct {
    /// The model to be used for the session.
    model: Model,
    /// A list of tools available for the model to use during the session.
    tools: []const Tool = &.{},
    /// The system prompt to be used for the session.
    system_prompt: ?[]const u8 = null,
};

/// Represents an LLM model provided by the backend.
pub const Model = struct {
    /// The unique identifier of the model.
    id: []const u8,
    /// A human-readable display name for the model.
    display_name: []const u8,
};

/// Defines a tool (function) that the LLM can call.
pub const Tool = struct {
    /// Defines a parameter for a tool.
    pub const Param = struct {
        /// Supported data types for a parameter.
        pub const Type = union(enum) {
            string,
            integer,
            float,
            boolean,
            enumeration: []const []const u8,
            array: *const Type,
            object: []const Param,
            /// Union of accepted parameter types (JSON Schema `anyOf` / `oneOf`).
            any_of: []const Type,
        };

        /// The name of the parameter.
        name: []const u8,
        /// A description of what the parameter represents.
        description: []const u8,
        /// The data type of the parameter.
        type: Type,
        /// Indicates if the parameter is required for the tool call.
        required: bool = false,
    };

    /// The name of the tool.
    name: []const u8,
    /// A description of what the tool does.
    description: []const u8,
    /// A list of parameters accepted by the tool.
    parameters: []const Param,
};

/// The result of a request to list available models.
///
/// Passive data type: all slices are owned by the caller-provided arena.
pub const ListModelsResult = struct {
    /// The list of available models.
    models: []const Model = &.{},
};

/// Represents a segment of the model's output.
pub const ModelOutput = union(enum) {
    text: []const u8,
};

/// Represents a thought segment from the model's reasoning process.
pub const Thought = struct {
    text: []const u8,
};

/// An argument provided to a tool call.
///
/// Pure passive data type: does not own memory. Callers holding heap-allocated
/// arguments own them through an explicit owning handle (such as an arena-backed
/// `StepResult` or `TransientDelta`).
pub const Argument = struct {
    pub const Value = union(enum) {
        null,
        string: []const u8,
        integer: i64,
        float: f64,
        boolean: bool,
        array: []const Value,
        object: []const Argument,

        /// Deep-clones this `Value` (including nested strings, arrays, and objects) into `arena`.
        ///
        /// Leaky: performs no partial-OOM cleanup and has no matching `deinit`; intended for use
        /// with an `ArenaAllocator`.
        pub fn cloneLeaky(self: Value, arena: Allocator) Allocator.Error!Value {
            return switch (self) {
                .null => .null,
                .string => |s| .{ .string = try arena.dupe(u8, s) },
                .integer => |i| .{ .integer = i },
                .float => |f| .{ .float = f },
                .boolean => |b| .{ .boolean = b },
                .array => |items| blk: {
                    if (items.len == 0) break :blk .{ .array = &.{} };
                    const out = try arena.alloc(Value, items.len);
                    for (items, 0..) |item, i| {
                        out[i] = try item.cloneLeaky(arena);
                    }
                    break :blk .{ .array = out };
                },
                .object => |fields| .{ .object = try Argument.cloneSliceLeaky(arena, fields) },
            };
        }
    };

    name: []const u8,
    value: Value,

    /// Deep-clones this `Argument` (including its name and nested values) into `arena`.
    ///
    /// Leaky: performs no partial-OOM cleanup and has no matching `deinit`; intended for use
    /// with an `ArenaAllocator`.
    pub fn cloneLeaky(self: Argument, arena: Allocator) Allocator.Error!Argument {
        return .{
            .name = try arena.dupe(u8, self.name),
            .value = try self.value.cloneLeaky(arena),
        };
    }

    /// Deep-clones a slice of `Argument`s (including nested arrays, objects, and strings)
    /// into `arena`.
    ///
    /// Leaky: performs no partial-OOM cleanup and has no matching `deinit`; intended for use
    /// with an `ArenaAllocator`.
    pub fn cloneSliceLeaky(arena: Allocator, arguments: []const Argument) Allocator.Error![]const Argument {
        if (arguments.len == 0) return &.{};
        const out = try arena.alloc(Argument, arguments.len);
        for (arguments, 0..) |arg, i| {
            out[i] = try arg.cloneLeaky(arena);
        }
        return out;
    }
};

/// Represents a request by the model to call a specific tool.
pub const ToolCall = struct {
    /// The unique identifier of this specific tool call request.
    id: []const u8,
    /// The name of the tool to be called.
    name: []const u8,
    /// The arguments provided for the tool call.
    arguments: []const Argument,
};

/// The result of executing a step (interaction) with the LLM.
///
/// Passive data type: all slices and nested argument trees live in the
/// caller-provided arena passed to `Provider.executeStep` / `executeStepStreaming`.
pub const StepResult = struct {
    /// The final output text generated by the model.
    model_output: []const ModelOutput = &.{},
    /// Any thoughts or reasoning generated by the model before producing the output.
    thoughts: []const Thought = &.{},
    /// A list of tool calls requested by the model.
    tool_calls: []const ToolCall = &.{},
};

/// Represents information required to continue an interaction with an LLM.
pub const StepContinuation = struct {
    vtable: *const VTable,

    pub const VTable = struct {
        deinit: *const fn (self: *StepContinuation) void,
    };

    /// Frees the resources associated with the StepContinuation.
    pub fn deinit(self: *StepContinuation) void {
        self.vtable.deinit(self);
    }
};

/// Represents the outcome of executing a single interaction step with the LLM.
pub const StepOutcome = struct {
    /// The passive result of the step execution, backed by the caller-provided arena.
    result: StepResult,
    /// The continuation required to maintain conversation state for subsequent steps.
    /// Owned independently of the step arena; caller MUST call `continuation.deinit()`.
    continuation: *StepContinuation,
};

/// Represents a single input step to the LLM.
pub const Step = union(enum) {
    /// A user-provided text prompt.
    prompt: []const u8,
    /// The result of a previously requested tool call.
    tool_result: ToolResult,
};

/// Passive view of the result of a tool call execution.
///
/// Memory for `tool_name`, `id`, and `result` is owned by the caller-provided arena
/// (or caller storage) and managed independently of this struct.
pub const ToolResult = struct {
    /// The name of the tool that was executed.
    tool_name: []const u8,
    /// The unique identifier of the tool call from a previous request by the model.
    id: []const u8,
    /// The output or result of the tool execution as a string.
    result: []const u8,
};

/// The type of a step in a streaming interaction.
pub const StepType = enum {
    thought,
    model_output,
    tool_call,
};

/// The info for starting a tool call step in a stream.
pub const ToolCallStart = struct {
    /// The unique ID of the tool call.
    id: []const u8,
    /// The name of the tool.
    name: []const u8,
};

/// The specific information for the start of a step, categorized by type.
pub const StepStartPayload = union(enum) {
    thought,
    model_output,
    tool_call: ToolCallStart,
};

/// The incremental argument update payload for a tool call.
pub const ToolCallDelta = struct {
    /// The unique ID of the tool call.
    ///
    /// This is provided for convience and is not part of the delta. It is included to make it
    /// easier to track which arguments belong to which tool call.
    id: []const u8,
    /// The name of the tool.
    ///
    /// This is provided for convience and is not part of the delta. It is included to make it
    /// easier to track which arguments belong to which tool call.
    name: []const u8,
    /// The arguments delta for tool call parameters, represented as well-typed parsed arguments.
    arguments: []const Argument,
};

/// The incremental update payload.
pub const Delta = union(enum) {
    /// Text content delta from the model output.
    model_output: ModelOutput,
    /// Thought content delta from the model's reasoning.
    thought: Thought,
    /// Arguments delta for tool call parameters, represented as well-typed parsed arguments.
    tool_call: ToolCallDelta,
};

/// Payload for a step event in a streaming response.
pub const StepEvent = struct {
    /// The sequential index of the step receiving this event.
    index: u32,
    /// The incremental event representing a change to a step.
    event: Event,

    pub const Event = union(enum) {
        start: StepStartPayload,
        delta: Delta,
        end,
    };
};

/// The data chunk representing incremental updates in a streaming response.
pub const StreamingChunk = struct {
    /// The generic event that occurred.
    event: Event,

    /// The generic stream event.
    pub const Event = union(enum) {
        /// Fired when a new streaming interaction session is successfully initialized.
        interaction_created,
        /// Fired when a new step in the interaction begins or is updated.
        step_event: StepEvent,
        /// Fired when the entire streaming interaction has completed.
        interaction_completed,
    };
};

/// Callback function signature for processing streaming response chunks.
pub const StreamingCallback = *const fn (context: ?*anyopaque, chunk: StreamingChunk) void;

test "Argument.cloneSliceLeaky deep-clones all value types and handles arena OOM" {
    const allocator = std.testing.allocator;

    // Empty slice returns empty without allocating.
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const empty = try Argument.cloneSliceLeaky(arena.allocator(), &.{});
        try std.testing.expectEqual(@as(usize, 0), empty.len);
    }

    const nested_arr = [_]Argument.Value{
        .null,
        .{ .string = "item" },
        .{ .integer = 7 },
        .{ .array = &.{} },
    };
    const nested_obj = [_]Argument{
        .{ .name = "flag", .value = .{ .boolean = true } },
        .{ .name = "arr", .value = .{ .array = &nested_arr } },
    };
    const source = [_]Argument{
        .{ .name = "str", .value = .{ .string = "hello" } },
        .{ .name = "int", .value = .{ .integer = 42 } },
        .{ .name = "flt", .value = .{ .float = 2.5 } },
        .{ .name = "bl", .value = .{ .boolean = false } },
        .{ .name = "nl", .value = .null },
        .{ .name = "obj", .value = .{ .object = &nested_obj } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const cloned = try Argument.cloneSliceLeaky(arena.allocator(), &source);

    try std.testing.expectEqual(source.len, cloned.len);
    try std.testing.expect(cloned.ptr != source.ptr);
    try std.testing.expectEqualStrings("str", cloned[0].name);
    try std.testing.expect(cloned[0].name.ptr != source[0].name.ptr);
    try std.testing.expectEqualStrings("hello", cloned[0].value.string);
    try std.testing.expect(cloned[0].value.string.ptr != source[0].value.string.ptr);
    try std.testing.expectEqual(@as(i64, 42), cloned[1].value.integer);
    try std.testing.expectEqual(@as(f64, 2.5), cloned[2].value.float);
    try std.testing.expectEqual(false, cloned[3].value.boolean);
    try std.testing.expect(cloned[4].value == .null);

    const sub = cloned[5].value.object;
    try std.testing.expect(sub.ptr != nested_obj.ptr);
    try std.testing.expectEqualStrings("flag", sub[0].name);
    try std.testing.expectEqual(true, sub[0].value.boolean);
    try std.testing.expectEqualStrings("arr", sub[1].name);
    const arr = sub[1].value.array;
    try std.testing.expect(arr.ptr != nested_arr.ptr);
    try std.testing.expectEqual(@as(usize, 4), arr.len);
    try std.testing.expect(arr[0] == .null);
    try std.testing.expectEqualStrings("item", arr[1].string);
    try std.testing.expect(arr[1].string.ptr != nested_arr[1].string.ptr);
    try std.testing.expectEqual(@as(i64, 7), arr[2].integer);
    try std.testing.expectEqual(@as(usize, 0), arr[3].array.len);

    const TestFn = struct {
        fn run(backing: Allocator, input: []const Argument) !void {
            var test_arena = std.heap.ArenaAllocator.init(backing);
            defer test_arena.deinit();
            _ = try Argument.cloneSliceLeaky(test_arena.allocator(), input);
        }
    };
    try std.testing.checkAllAllocationFailures(allocator, TestFn.run, .{&source});
}
