const std = @import("std");
const llm = @import("llm");
const api = @import("api.zig");
const converter = @import("converter.zig");

const Allocator = std.mem.Allocator;
const ProviderError = llm.Provider.ProviderError;

/// Accumulator union used to buffer and aggregate streaming responses for each step.
/// Handles text/thought aggregation and tool call parsing during streaming.
pub const StepAccumulator = union(enum) {
    /// Holds the aggregated thinking/thought process content.
    thought: std.Io.Writer.Allocating,
    /// Holds the aggregated model response output text.
    model_output: std.Io.Writer.Allocating,
    /// Holds tool call details and accumulated arguments.
    tool_call: struct {
        /// The unique ID of the tool call.
        id: []const u8,
        /// The name of the function to invoke.
        name: []const u8,
        /// Tool call arguments (either streamed JSON fragments or pre-parsed inline arguments).
        arguments: Arguments,
        /// Tracks the count of arguments that have already been streamed out to the callback.
        processed_argument_count: usize,
    },
    /// Represents an uninitialized or empty accumulator slot.
    empty,

    /// Accumulated arguments for a streaming `.tool_call` step.
    pub const Arguments = union(enum) {
        /// Raw JSON fragments streamed via `arguments_delta` events.
        streaming: std.Io.Writer.Allocating,
        /// Complete parsed arguments received inline on `step.start`.
        parsed: struct {
            arena: std.heap.ArenaAllocator,
            items: []const llm.types.Argument,
        },

        /// Initializes `Arguments` from any initial arguments received on `step.start`.
        ///
        /// If `arguments` is non-empty, deep-clones them into an internal arena backed by `allocator`
        /// (returning the `.parsed` variant). Otherwise, initializes an empty streaming buffer backed
        /// by `allocator` (returning the `.streaming` variant).
        ///
        /// Caller must release resources by calling `deinit()`.
        pub fn init(allocator: Allocator, arguments: []const llm.types.Argument) !Arguments {
            if (arguments.len > 0) {
                var arena = std.heap.ArenaAllocator.init(allocator);
                errdefer arena.deinit();
                const args = try llm.types.Argument.cloneSliceLeaky(arena.allocator(), arguments);
                return .{ .parsed = .{ .arena = arena, .items = args } };
            } else {
                return .{ .streaming = std.Io.Writer.Allocating.init(allocator) };
            }
        }

        /// Releases all resources owned by these arguments.
        pub fn deinit(self: *Arguments) void {
            switch (self.*) {
                .streaming => |*buf| buf.deinit(),
                .parsed => |*p| p.arena.deinit(),
            }
            self.* = undefined;
        }
    };

    /// Initializes the `StepAccumulator` with an initial step context.
    ///
    /// `scratch` is used to allocate internal dynamic buffers and copied `id`/`name` slices;
    /// release them via `deinit(scratch)` when streaming completes.
    /// `initial_step` provides the starting type and content (e.g. initial thought, model output, or function call).
    ///
    /// Returns the initialized `StepAccumulator`, or an allocation error.
    pub fn init(scratch: Allocator, initial_step: api.Step) !@This() {
        switch (initial_step) {
            .thought => |contents| {
                var list = std.Io.Writer.Allocating.init(scratch);
                errdefer list.deinit();
                for (contents) |c| {
                    if (c.text) |t| {
                        try list.writer.writeAll(t);
                    }
                }
                return .{ .thought = list };
            },
            .model_output => |contents| {
                var list = std.Io.Writer.Allocating.init(scratch);
                errdefer list.deinit();
                for (contents) |c| {
                    if (c.text) |t| {
                        try list.writer.writeAll(t);
                    }
                }
                return .{ .model_output = list };
            },
            .function_call => |call| {
                const id = try scratch.dupe(u8, call.id);
                errdefer scratch.free(id);
                const name = try scratch.dupe(u8, call.name);
                errdefer scratch.free(name);
                return .{
                    .tool_call = .{
                        .id = id,
                        .name = name,
                        .arguments = try .init(scratch, call.arguments),
                        .processed_argument_count = 0,
                    },
                };
            },
        }
    }

    /// Releases all scratch allocations held by this accumulator.
    pub fn deinit(self: *@This(), scratch: Allocator) void {
        switch (self.*) {
            .thought => |*list| list.deinit(),
            .model_output => |*list| list.deinit(),
            .tool_call => |*tc| {
                scratch.free(tc.id);
                scratch.free(tc.name);
                tc.arguments.deinit();
            },
            .empty => {},
        }
        self.* = .empty;
    }

    /// Appends stream delta data to the accumulator.
    ///
    /// `step_self` points to the accumulator instance.
    /// `delta` is the stream delta payload containing new text or argument fragments.
    ///
    /// Returns a `ProviderError.BadResponse` if the delta type does not match the active accumulator variant.
    pub fn appendStep(step_self: *@This(), delta: api.InteractionStepDelta) !void {
        switch (step_self.*) {
            .thought => |*list| {
                if (delta != .thought_summary) return ProviderError.BadResponse;
                if (delta.thought_summary.content.text) |t| {
                    try list.writer.writeAll(t);
                }
            },
            .model_output => |*list| {
                if (delta != .text_delta) return ProviderError.BadResponse;
                if (delta.text_delta.text) |t| {
                    try list.writer.writeAll(t);
                }
            },
            .tool_call => |*tc| {
                if (delta != .arguments_delta) return ProviderError.BadResponse;
                switch (tc.arguments) {
                    .streaming => |*buf| try buf.writer.writeAll(delta.arguments_delta.arguments),
                    .parsed => return ProviderError.BadResponse,
                }
            },
            .empty => {
                return ProviderError.BadResponse;
            },
        }
    }

    /// Processes newly accumulated tool call arguments JSON and parses new complete arguments.
    ///
    /// `acc` is the active `StepAccumulator` (must be the `.tool_call` variant).
    /// `arena` owns all parsed JSON nodes, strings, and argument container slices.
    ///
    /// Returns a slice of newly completed `llm.types.Argument` parameters allocated in `arena`,
    /// or `null` if no new arguments were completed or parsing failed.
    pub fn handleToolCallDelta(
        acc: *StepAccumulator,
        arena: Allocator,
    ) !?[]const llm.types.Argument {
        const raw_json = switch (acc.tool_call.arguments) {
            .streaming => |*buf| buf.written(),
            .parsed => return null,
        };
        const json_parsed_args = std.json.parseFromSliceLeaky(
            std.json.Value,
            arena,
            raw_json,
            .{},
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null;
        };

        if (json_parsed_args != .object) {
            return null;
        }

        const function_arguments = api.parseArgumentsFromJsonObject(
            arena,
            json_parsed_args,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null;
        };

        if (function_arguments.len <= acc.tool_call.processed_argument_count) {
            return null;
        }

        const prev_count = acc.tool_call.processed_argument_count;
        acc.tool_call.processed_argument_count = function_arguments.len;
        return function_arguments[prev_count..];
    }

    /// Builds a transient delta payload if new contents or completed arguments are available.
    ///
    /// `self` is the accumulator instance.
    /// `allocator` backs the optional `TransientDelta.arena` for `.tool_call` deltas
    /// (`.thought` and `.model_output` deltas perform zero heap allocations).
    /// `delta` is the incoming interaction step delta.
    ///
    /// Returns a `TransientDelta` containing the mapped LLM delta if new data was produced,
    /// or `null` if no new delta is ready to be sent (e.g. no new complete tool call arguments).
    pub fn buildDelta(
        self: *@This(),
        allocator: Allocator,
        delta: api.InteractionStepDelta,
    ) !?TransientDelta {
        return switch (self.*) {
            .thought => .{
                .delta = converter.toThoughtDelta(delta.thought_summary),
            },
            .model_output => .{
                .delta = converter.toModelOutputDelta(delta.text_delta),
            },
            .tool_call => |*tc| {
                var delta_arena = std.heap.ArenaAllocator.init(allocator);
                errdefer delta_arena.deinit();
                if (try self.handleToolCallDelta(delta_arena.allocator())) |args| {
                    return .{
                        .delta = converter.toToolCallDelta(tc.id, tc.name, args),
                        .arena = delta_arena,
                    };
                }
                delta_arena.deinit();
                return null;
            },
            .empty => null,
        };
    }
};

/// Owning wrapper around `llm.types.Delta` backed by an optional `ArenaAllocator`.
/// `.thought` and `.model_output` deltas borrow accumulator buffers (`arena == null`);
/// `.tool_call` deltas store parsed arguments inside `arena`.
pub const TransientDelta = struct {
    /// The wrapped LLM delta payload.
    delta: llm.types.Delta,
    /// Optional arena owning parsed tool call arguments.
    arena: ?std.heap.ArenaAllocator = null,

    /// Releases the arena backing any allocated delta payload fields.
    pub fn deinit(self: *TransientDelta) void {
        if (self.arena) |*a| a.deinit();
        self.* = undefined;
    }
};

test "StepAccumulator mismatch delta and init thought" {
    const allocator = std.testing.allocator;

    var thoughts = [_]api.Content{.{ .type = .text, .text = "thought_1" }};
    const init_step = api.Step{ .thought = &thoughts };
    var acc = try StepAccumulator.init(allocator, init_step);
    defer acc.thought.deinit();
    try std.testing.expect(acc == .thought);
    try std.testing.expectEqualStrings("thought_1", acc.thought.written());

    // Append mismatched delta (should fail)
    const mismatch_delta = api.InteractionStepDelta{
        .text_delta = .{ .type = .text, .text = "text" },
    };
    try std.testing.expectError(error.BadResponse, acc.appendStep(mismatch_delta));
}

test "StepAccumulator mismatch delta and init model_output" {
    const allocator = std.testing.allocator;

    var outputs = [_]api.Content{.{ .type = .text, .text = "output_1" }};
    const init_step = api.Step{ .model_output = &outputs };
    var acc = try StepAccumulator.init(allocator, init_step);
    defer acc.model_output.deinit();
    try std.testing.expect(acc == .model_output);
    try std.testing.expectEqualStrings("output_1", acc.model_output.written());

    // Append mismatched delta (should fail)
    const mismatch_delta = api.InteractionStepDelta{
        .arguments_delta = .{ .arguments = "args" },
    };
    try std.testing.expectError(error.BadResponse, acc.appendStep(mismatch_delta));
}

test "StepAccumulator mismatch delta and init tool_call" {
    const allocator = std.testing.allocator;

    const init_step = api.Step{
        .function_call = .{
            .id = "fc_id",
            .name = "fc_name",
            .arguments = &.{},
        },
    };
    var acc = try StepAccumulator.init(allocator, init_step);
    defer acc.deinit(allocator);
    try std.testing.expect(acc == .tool_call);
    try std.testing.expectEqualStrings("fc_id", acc.tool_call.id);

    // Append mismatched delta (should fail)
    const mismatch_delta = api.InteractionStepDelta{
        .thought_summary = .{ .content = .{ .type = .text, .text = "think" } },
    };
    try std.testing.expectError(error.BadResponse, acc.appendStep(mismatch_delta));

    // Test handleToolCallDelta when json is not valid (returns null)
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expect(try acc.handleToolCallDelta(arena.allocator()) == null);

    // Test append valid delta and handleToolCallDelta returning null when new_count == 0
    const args_delta = api.InteractionStepDelta{
        .arguments_delta = .{ .arguments = "{\"arg1\": \"val1\"}" },
    };
    try acc.appendStep(args_delta);
    const args = try acc.handleToolCallDelta(arena.allocator());
    try std.testing.expect(args != null);

    // Calling handleToolCallDelta again without new changes should return null
    try std.testing.expect(try acc.handleToolCallDelta(arena.allocator()) == null);
}

test "StepAccumulator mismatch delta and init empty" {
    var acc: StepAccumulator = .empty;
    const delta = api.InteractionStepDelta{
        .text_delta = .{ .type = .text, .text = "text" },
    };
    try std.testing.expectError(error.BadResponse, acc.appendStep(delta));
}

test "StepAccumulator buildDelta thought" {
    const allocator = std.testing.allocator;

    var thoughts = [_]api.Content{.{ .type = .text, .text = "thought_init" }};
    var acc = try StepAccumulator.init(allocator, .{ .thought = &thoughts });
    defer acc.thought.deinit();

    const delta = api.InteractionStepDelta{
        .thought_summary = .{
            .content = .{ .type = .text, .text = "thought_more" },
        },
    };
    try acc.appendStep(delta);
    var t_delta = (try acc.buildDelta(allocator, delta)).?;
    defer t_delta.deinit();

    try std.testing.expect(t_delta.delta == .thought);
    try std.testing.expectEqualStrings("thought_more", t_delta.delta.thought.text);
}

test "StepAccumulator buildDelta model_output" {
    const allocator = std.testing.allocator;

    var outputs = [_]api.Content{.{ .type = .text, .text = "output_init" }};
    var acc = try StepAccumulator.init(allocator, .{ .model_output = &outputs });
    defer acc.model_output.deinit();

    const delta = api.InteractionStepDelta{
        .text_delta = .{ .type = .text, .text = "output_more" },
    };
    try acc.appendStep(delta);
    var t_delta = (try acc.buildDelta(allocator, delta)).?;
    defer t_delta.deinit();

    try std.testing.expect(t_delta.delta == .model_output);
    try std.testing.expectEqualStrings("output_more", t_delta.delta.model_output.text);
}

test "StepAccumulator buildDelta tool_call" {
    const allocator = std.testing.allocator;

    var acc = try StepAccumulator.init(allocator, .{
        .function_call = .{
            .id = "tc_boston",
            .name = "get_weather",
            .arguments = &.{},
        },
    });
    defer acc.deinit(allocator);

    const delta = api.InteractionStepDelta{
        .arguments_delta = .{ .arguments = "{\"location\": \"Boston\"}" },
    };
    try acc.appendStep(delta);

    const t_delta_opt = try acc.buildDelta(allocator, delta);
    try std.testing.expect(t_delta_opt != null);
    var t_delta = t_delta_opt.?;
    defer t_delta.deinit();

    try std.testing.expect(t_delta.delta == .tool_call);
    try std.testing.expectEqualStrings("tc_boston", t_delta.delta.tool_call.id);
    try std.testing.expectEqualStrings("get_weather", t_delta.delta.tool_call.name);
    try std.testing.expectEqual(1, t_delta.delta.tool_call.arguments.len);
    try std.testing.expectEqualStrings("location", t_delta.delta.tool_call.arguments[0].name);
    try std.testing.expectEqualStrings("Boston", t_delta.delta.tool_call.arguments[0].value.string);
}

test "StepAccumulator handleToolCallDelta invalid JSON structures" {
    const allocator = std.testing.allocator;

    var acc = try StepAccumulator.init(allocator, .{
        .function_call = .{
            .id = "tc_invalid",
            .name = "some_func",
            .arguments = &.{},
        },
    });
    defer acc.deinit(allocator);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // 1. JSON is not an object (e.g. an array, which is invalid for tool call arguments)
    const array_delta = api.InteractionStepDelta{
        .arguments_delta = .{ .arguments = "[1, 2, 3]" },
    };
    try acc.appendStep(array_delta);
    try std.testing.expect(try acc.handleToolCallDelta(arena.allocator()) == null);

    // Clear and reset state to test another scenario
    acc.tool_call.arguments.streaming.clearRetainingCapacity();
    acc.tool_call.processed_argument_count = 0;

    // 2. Incomplete JSON returns null without leaking intermediate arena allocations
    const incomplete_delta = api.InteractionStepDelta{
        .arguments_delta = .{ .arguments = "{\"nested\": {\"a\": [1, 2" },
    };
    try acc.appendStep(incomplete_delta);
    try std.testing.expect(try acc.handleToolCallDelta(arena.allocator()) == null);
}

test "StepAccumulator handleToolCallDelta nested object, array, and null" {
    const allocator = std.testing.allocator;

    var acc = try StepAccumulator.init(allocator, .{
        .function_call = .{
            .id = "tc_nested",
            .name = "complex_func",
            .arguments = &.{},
        },
    });
    defer acc.deinit(allocator);

    // Partial delta: incomplete JSON -> null
    try acc.appendStep(.{ .arguments_delta = .{ .arguments = "{\"first\": {\"a\": 1" } });
    try std.testing.expect((try acc.buildDelta(allocator, .{ .arguments_delta = .{ .arguments = "" } })) == null);

    // Complete first argument (nested object)
    try acc.appendStep(.{ .arguments_delta = .{ .arguments = "}}" } });
    var td1 = (try acc.buildDelta(allocator, .{ .arguments_delta = .{ .arguments = "" } })).?;
    defer td1.deinit();
    try std.testing.expectEqual(@as(usize, 1), td1.delta.tool_call.arguments.len);
    try std.testing.expectEqualStrings("first", td1.delta.tool_call.arguments[0].name);
    try std.testing.expectEqual(@as(i64, 1), td1.delta.tool_call.arguments[0].value.object[0].value.integer);

    // Append second and third arguments (array and null) incrementally by rebuilding JSON
    acc.tool_call.arguments.streaming.clearRetainingCapacity();
    try acc.appendStep(.{ .arguments_delta = .{ .arguments = "{\"first\": {\"a\": 1}, \"tags\": [\"x\", null], \"opt\": null}" } });
    var td2 = (try acc.buildDelta(allocator, .{ .arguments_delta = .{ .arguments = "" } })).?;
    defer td2.deinit();
    try std.testing.expectEqual(@as(usize, 2), td2.delta.tool_call.arguments.len);
    try std.testing.expectEqualStrings("tags", td2.delta.tool_call.arguments[0].name);
    try std.testing.expectEqualStrings("x", td2.delta.tool_call.arguments[0].value.array[0].string);
    try std.testing.expect(td2.delta.tool_call.arguments[0].value.array[1] == .null);
    try std.testing.expectEqualStrings("opt", td2.delta.tool_call.arguments[1].name);
    try std.testing.expect(td2.delta.tool_call.arguments[1].value == .null);
}

test "StepAccumulator buildDelta tool_call OOM cleanup" {
    const TestFn = struct {
        fn run(allocator: Allocator) !void {
            var acc_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer acc_arena.deinit();
            var acc = try StepAccumulator.init(acc_arena.allocator(), .{
                .function_call = .{
                    .id = "tc_oom",
                    .name = "complex_func",
                    .arguments = &.{},
                },
            });
            try acc.appendStep(.{ .arguments_delta = .{
                .arguments = "{\"arr\":[1,\"two\",null],\"obj\":{\"k\":3.14,\"b\":true}}",
            } });
            var t_delta = (try acc.buildDelta(allocator, .{ .arguments_delta = .{ .arguments = "" } })).?;
            t_delta.deinit();
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, TestFn.run, .{});
}

test "TransientDelta deinit all argument value types" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    const arena_alloc = arena.allocator();

    const inner_arr = try arena_alloc.alloc(llm.types.Argument.Value, 2);
    inner_arr[0] = .{ .string = try arena_alloc.dupe(u8, "arr_item") };
    inner_arr[1] = .null;

    const inner_obj = try arena_alloc.alloc(llm.types.Argument, 1);
    inner_obj[0] = .{ .name = try arena_alloc.dupe(u8, "nested_key"), .value = .{ .integer = 99 } };

    const args = try arena_alloc.alloc(llm.types.Argument, 7);
    args[0] = .{ .name = try arena_alloc.dupe(u8, "arg_str"), .value = .{ .string = try arena_alloc.dupe(u8, "val_str") } };
    args[1] = .{ .name = try arena_alloc.dupe(u8, "arg_int"), .value = .{ .integer = 42 } };
    args[2] = .{ .name = try arena_alloc.dupe(u8, "arg_flt"), .value = .{ .float = 3.14 } };
    args[3] = .{ .name = try arena_alloc.dupe(u8, "arg_bool"), .value = .{ .boolean = true } };
    args[4] = .{ .name = try arena_alloc.dupe(u8, "arg_null"), .value = .null };
    args[5] = .{ .name = try arena_alloc.dupe(u8, "arg_arr"), .value = .{ .array = inner_arr } };
    args[6] = .{ .name = try arena_alloc.dupe(u8, "arg_obj"), .value = .{ .object = inner_obj } };

    var t_delta = TransientDelta{
        .delta = .{
            .tool_call = .{
                .id = "tc_all_types",
                .name = "func_all_types",
                .arguments = args,
            },
        },
        .arena = arena,
    };

    t_delta.deinit();
}

test "StepAccumulator init stores inline function_call arguments as parsed, rejects deltas, and cleans up on OOM" {
    const inner_arr = [_]llm.types.Argument.Value{ .{ .integer = 1 }, .null, .{ .string = "x" } };
    const inner_obj = [_]llm.types.Argument{.{ .name = "flag", .value = .{ .boolean = true } }};
    const inline_args = [_]llm.types.Argument{
        .{ .name = "name", .value = .{ .string = "general" } },
        .{ .name = "items", .value = .{ .array = &inner_arr } },
        .{ .name = "cfg", .value = .{ .object = &inner_obj } },
    };

    const TestFn = struct {
        fn run(allocator: Allocator, args: []const llm.types.Argument) !void {
            var acc = try StepAccumulator.init(allocator, .{
                .function_call = .{
                    .id = "call_inline",
                    .name = "inline_fn",
                    .arguments = args,
                },
            });
            defer acc.deinit(allocator);
            try std.testing.expect(acc.tool_call.arguments == .parsed);
            const items = acc.tool_call.arguments.parsed.items;
            try std.testing.expectEqual(@as(usize, 3), items.len);
            try std.testing.expectEqualStrings("name", items[0].name);
            try std.testing.expectEqualStrings("general", items[0].value.string);
            try std.testing.expectEqual(@as(usize, 3), items[1].value.array.len);
            try std.testing.expectEqual(@as(i64, 1), items[1].value.array[0].integer);
            try std.testing.expect(items[1].value.array[1] == .null);
            try std.testing.expectEqualStrings("x", items[1].value.array[2].string);
            try std.testing.expectEqualStrings("flag", items[2].value.object[0].name);
            try std.testing.expectEqual(true, items[2].value.object[0].value.boolean);

            // Appending arguments_delta to pre-parsed inline arguments is a protocol error.
            try std.testing.expectError(
                error.BadResponse,
                acc.appendStep(.{ .arguments_delta = .{ .arguments = "{}" } }),
            );
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, TestFn.run, .{&inline_args});
}
