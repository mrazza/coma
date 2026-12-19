const std = @import("std");
const llm = @import("llm");
const api = @import("api.zig");
const converter = @import("converter.zig");

const Allocator = std.mem.Allocator;

/// A Gemini-specific implementation of the `llm.types.ListModelsResult` interface.
/// Represents the result of a request to list Gemini models.
pub const ListModelsResult = struct {
    interface: llm.types.ListModelsResult,
    allocator: Allocator,
    parsed_response: std.json.Parsed(api.ListModelsResponse),

    const vtable = llm.types.ListModelsResult.VTable{
        .deinit = deinit,
    };

    /// Initializes a new ListModelsResult backed by `parsed_response.arena`.
    pub fn init(allocator: Allocator, parsed_response: std.json.Parsed(api.ListModelsResponse)) !*llm.types.ListModelsResult {
        var parsed = parsed_response;
        const models = try converter.toModels(parsed.arena.allocator(), parsed.value.models);
        const self = try allocator.create(ListModelsResult);
        self.* = .{
            .interface = .{
                .models = models,
                .vtable = &vtable,
            },
            .allocator = allocator,
            .parsed_response = parsed,
        };

        return &self.interface;
    }

    /// Frees resources associated with the result.
    pub fn deinit(res: *llm.types.ListModelsResult) void {
        const self: *ListModelsResult = @fieldParentPtr("interface", res);
        const allocator = self.allocator;
        self.parsed_response.deinit();
        self.* = undefined;
        allocator.destroy(self);
    }
};

/// A Gemini-specific implementation of the `llm.types.StepResult` interface.
/// All derived slices and parsed strings live inside `parsed_response.arena`.
pub const StepResult = struct {
    interface: llm.types.StepResult,
    allocator: std.mem.Allocator,
    parsed_response: std.json.Parsed(api.Interaction),

    const vtable = llm.types.StepResult.VTable{
        .deinit = deinit,
    };

    /// Initializes a new StepResult backed by `parsed_response.arena`.
    pub fn init(allocator: std.mem.Allocator, parsed_response: std.json.Parsed(api.Interaction)) !*llm.types.StepResult {
        var parsed = parsed_response;
        const arena = parsed.arena.allocator();

        var model_output_list: std.ArrayList(llm.types.ModelOutput) = .empty;
        var thoughts_list: std.ArrayList(llm.types.Thought) = .empty;
        var tool_calls_list: std.ArrayList(llm.types.ToolCall) = .empty;

        for (parsed.value.steps) |step| {
            switch (step) {
                .model_output => |contents| {
                    for (contents) |content| {
                        if (content.text) |text| {
                            try model_output_list.append(arena, .{
                                .text = text,
                            });
                        }
                    }
                },
                .thought => |thoughts| {
                    for (thoughts) |thought| {
                        if (thought.text) |text| {
                            try thoughts_list.append(arena, .{
                                .text = text,
                            });
                        }
                    }
                },
                .function_call => |call| {
                    try tool_calls_list.append(arena, .{
                        .id = call.id,
                        .name = call.name,
                        .arguments = call.arguments,
                    });
                },
            }
        }

        const model_output = try model_output_list.toOwnedSlice(arena);
        const thoughts = try thoughts_list.toOwnedSlice(arena);
        const tool_calls = try tool_calls_list.toOwnedSlice(arena);

        const self = try allocator.create(StepResult);
        self.* = .{
            .interface = .{
                .model_output = model_output,
                .thoughts = thoughts,
                .tool_calls = tool_calls,
                .vtable = &vtable,
            },
            .allocator = allocator,
            .parsed_response = parsed,
        };

        return &self.interface;
    }

    /// Frees resources associated with the result.
    pub fn deinit(res: *llm.types.StepResult) void {
        const self: *StepResult = @fieldParentPtr("interface", res);
        const allocator = self.allocator;
        self.parsed_response.deinit();
        self.* = undefined;
        allocator.destroy(self);
    }
};

/// A Gemini-specific implementation of the `llm.types.StepResult` interface for streaming requests.
pub const StreamingStepResult = struct {
    interface: llm.types.StepResult,
    arena: std.heap.ArenaAllocator,
    allocator: std.mem.Allocator,

    const vtable = llm.types.StepResult.VTable{
        .deinit = deinit,
    };

    /// Initializes a new StreamingStepResult and returns a pointer to the `llm.types.StepResult` interface.
    pub fn init(
        allocator: std.mem.Allocator,
        arena: std.heap.ArenaAllocator,
        model_output: []const llm.types.ModelOutput,
        thoughts: []const llm.types.Thought,
        tool_calls: []const llm.types.ToolCall,
    ) !*llm.types.StepResult {
        const self = try allocator.create(StreamingStepResult);
        errdefer allocator.destroy(self);
        self.* = .{
            .interface = .{
                .model_output = model_output,
                .thoughts = thoughts,
                .tool_calls = tool_calls,
                .vtable = &vtable,
            },
            .arena = arena,
            .allocator = allocator,
        };

        return &self.interface;
    }

    /// Frees the resources associated with the StreamingStepResult.
    pub fn deinit(res: *llm.types.StepResult) void {
        const self: *StreamingStepResult = @fieldParentPtr("interface", res);
        const allocator = self.allocator;
        self.arena.deinit();
        self.* = undefined;
        allocator.destroy(self);
    }
};

pub const StepContinuation = struct {
    interface: llm.types.StepContinuation,
    interaction_id: []const u8,
    allocator: std.mem.Allocator,

    const vtable = llm.types.StepContinuation.VTable{
        .deinit = deinit,
    };

    /// Initializes a new StepContinuation and returns a pointer to the `llm.types.StepContinuation` interface.
    ///
    /// This function creates a copy of the interaction_id and stores it in the new StepContinuation.
    /// The StepContinuation will deallocate the interaction_id when it is deinitialized.
    pub fn init(allocator: std.mem.Allocator, interaction_id: []const u8) !*llm.types.StepContinuation {
        const self = try allocator.create(StepContinuation);
        errdefer allocator.destroy(self);
        const dupe_interaction_id = try allocator.dupe(u8, interaction_id);
        errdefer allocator.free(dupe_interaction_id);
        self.* = .{
            .interface = .{
                .vtable = &vtable,
            },
            .interaction_id = dupe_interaction_id,
            .allocator = allocator,
        };

        return &self.interface;
    }

    /// Frees the resources associated with the StepContinuation.
    pub fn deinit(cont: *llm.types.StepContinuation) void {
        const self: *StepContinuation = @fieldParentPtr("interface", cont);
        const allocator = self.allocator;
        allocator.free(self.interaction_id);
        self.* = undefined;
        allocator.destroy(self);
    }
};
