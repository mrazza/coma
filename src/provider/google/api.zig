const std = @import("std");
const common = @import("common");
const llm = @import("llm");

const max_json_depth: usize = 64;

fn parseObjectMapToArguments(
    arena: std.mem.Allocator,
    obj: std.json.ObjectMap,
    depth: usize,
) (std.mem.Allocator.Error || error{UnexpectedToken})![]const llm.types.Argument {
    if (depth > max_json_depth) return error.UnexpectedToken;

    const result = try arena.alloc(llm.types.Argument, obj.count());
    var it = obj.iterator();
    var i: usize = 0;
    while (it.next()) |entry| {
        result[i] = .{
            .name = entry.key_ptr.*,
            .value = try jsonValueToArgumentValue(arena, entry.value_ptr.*, depth + 1),
        };
        i += 1;
    }
    return result;
}

/// Converts a `std.json.Value` to a corresponding `llm.types.Argument.Value`.
///
/// Arena contract: allocates `.array` and `.object` container slices from `arena`,
/// while borrowing `.string` slices and `ObjectMap` keys from `val`.
fn jsonValueToArgumentValue(
    arena: std.mem.Allocator,
    val: std.json.Value,
    depth: usize,
) (std.mem.Allocator.Error || error{UnexpectedToken})!llm.types.Argument.Value {
    if (depth > max_json_depth) return error.UnexpectedToken;
    return switch (val) {
        .null => .null,
        .bool => |b| .{ .boolean = b },
        .integer => |i| .{ .integer = i },
        .float => |f| .{ .float = f },
        .string, .number_string => |s| .{ .string = s },
        .array => |arr| {
            const items = try arena.alloc(llm.types.Argument.Value, arr.items.len);
            for (arr.items, 0..) |item, i| {
                items[i] = try jsonValueToArgumentValue(arena, item, depth + 1);
            }
            return .{ .array = items };
        },
        .object => |obj| .{ .object = try parseObjectMapToArguments(arena, obj, depth + 1) },
    };
}

/// The response format for listing available Gemini models.
pub const ListModelsResponse = struct { models: []GeminiModel, nextPageToken: ?[]const u8 = null };

/// Represents a single Gemini model returned by the API.
pub const GeminiModel = struct {
    name: []const u8,
    version: []const u8,
    displayName: []const u8,
    description: []const u8,
    inputTokenLimit: i32,
    outputTokenLimit: i32,
    supportedGenerationMethods: ?[]const []const u8 = null,
    temperature: ?f32 = null,
    topP: ?f32 = null,
    topK: ?i32 = null,
    maxTemperature: ?f32 = null,
    thinking: ?bool = null,
};

/// Represents the Google Search tool configuration in the Gemini API.
pub const GoogleSearch = struct {
    pub fn jsonStringify(_: @This(), jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("type");
        try jw.write("google_search");
        try jw.endObject();
    }
};

/// Represents a function tool that the LLM can call.
pub const Function = struct {
    pub const Parameters = struct {
        pub const ObjectSchema = struct {
            properties: ?[]const Property = null,
            required: ?[]const []const u8 = null,
        };

        pub const Schema = struct {
            description: ?[]const u8 = null,
            kind: Kind,

            pub const Kind = union(enum) {
                string: ?[]const []const u8,
                integer,
                number,
                boolean,
                array: *const Schema,
                object: ObjectSchema,
                /// Union of accepted schemas serialized as JSON Schema `"anyOf"` (without a sibling `"type"`).
                any_of: []const Schema,
            };

            pub fn jsonStringify(self: Schema, jw: anytype) !void {
                try jw.beginObject();
                const is_non_empty_any_of = switch (self.kind) {
                    .any_of => |variants| variants.len > 0,
                    else => false,
                };
                if (!is_non_empty_any_of) {
                    try jw.objectField("type");
                    // Defensive fallback: Gemini rejects empty `"anyOf": []`.
                    try jw.write(switch (self.kind) {
                        .any_of => "string",
                        else => @tagName(self.kind),
                    });
                }

                if (self.description) |desc| {
                    try jw.objectField("description");
                    try jw.write(desc);
                }

                switch (self.kind) {
                    .string => |maybe_enum| {
                        if (maybe_enum) |values| {
                            if (values.len > 0) {
                                try jw.objectField("enum");
                                try jw.write(values);
                            }
                        }
                    },
                    .integer, .number, .boolean => {},
                    .array => |items| {
                        try jw.objectField("items");
                        try jw.write(items.*);
                    },
                    .object => |obj| {
                        if (obj.properties) |properties| {
                            try jw.objectField("properties");
                            try jw.beginObject();
                            for (properties) |prop| {
                                try jw.write(prop);
                            }
                            try jw.endObject();
                        }
                        if (obj.required) |required| {
                            try jw.objectField("required");
                            try jw.write(required);
                        }
                    },
                    .any_of => |variants| {
                        if (variants.len > 0) {
                            try jw.objectField("anyOf");
                            try jw.write(variants);
                        }
                    },
                }

                try jw.endObject();
            }
        };

        pub const Property = struct {
            name: []const u8,
            schema: Schema,

            pub fn jsonStringify(self: Property, jw: anytype) !void {
                try jw.objectField(self.name);
                try jw.write(self.schema);
            }
        };

        properties: ?[]const Property = null,
        required: ?[]const []const u8 = null,

        pub fn jsonStringify(self: Parameters, jw: anytype) !void {
            const schema: Schema = .{
                .kind = .{
                    .object = .{
                        .properties = self.properties,
                        .required = self.required,
                    },
                },
            };
            try jw.write(schema);
        }
    };

    name: []const u8,
    description: []const u8,
    parameters: Parameters,

    pub fn jsonStringify(self: Function, jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("type");
        try jw.write("function");

        try common.json.stringifyFields(self, jw);

        try jw.endObject();
    }
};

/// A tool that can be provided to the Gemini API.
pub const Tool = union(enum) {
    function: Function,
    google_search: GoogleSearch,

    pub fn jsonStringify(self: Tool, jw: anytype) !void {
        switch (self) {
            inline else => |payload| {
                try jw.write(payload);
            },
        }
    }
};

/// Controls how thoughts (reasoning) are summarized by the model.
pub const ThinkingSummaries = enum {
    auto,
    none,
};

/// Configuration options for model generation.
pub const GenerationConfig = struct {
    thinking_summaries: ThinkingSummaries = .auto,
};

/// The request payload for creating an interaction with the Gemini API.
pub const CreateInteractionRequest = struct {
    pub const Step = union(enum) {
        pub const UserInput = struct {
            content: []const Content,
        };

        pub const FunctionResult = struct {
            name: []const u8,
            call_id: []const u8,
            result: []const u8,
        };

        user_input: UserInput,
        function_result: FunctionResult,

        pub fn jsonStringify(self: CreateInteractionRequest.Step, jw: anytype) !void {
            switch (self) {
                inline else => |payload| {
                    try jw.beginObject();
                    try jw.objectField("type");
                    try jw.write(@tagName(self));
                    try common.json.stringifyFields(payload, jw);
                    try jw.endObject();
                },
            }
        }
    };

    model: []const u8,
    input: []const CreateInteractionRequest.Step,
    system_instruction: ?[]const u8,
    previous_interaction_id: ?[]const u8 = null,
    generation_config: GenerationConfig = .{},
    tools: []const Tool,
    stream: ?bool = null,
};

/// Represents a piece of content (like text) in an interaction step.
pub const Content = struct {
    pub const Type = enum {
        text,
    };

    type: Type,
    text: ?[]const u8 = null,
};

/// Alias for `llm.types.Argument` (Gemini function call arguments share the exact layout).
pub const FunctionArgument = llm.types.Argument;

/// Parses a JSON object into a slice of `FunctionArgument`s.
///
/// Arena contract: allocates container slices from `arena`, while borrowing
/// `.string` slices and `ObjectMap` keys from `source`.
pub fn parseArgumentsFromJsonObject(arena: std.mem.Allocator, source: std.json.Value) ![]const FunctionArgument {
    if (source != .object) return error.UnexpectedToken;
    return parseObjectMapToArguments(arena, source.object, 0);
}

/// Represents a request from the model to execute a function.
pub const FunctionCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const FunctionArgument,

    /// Parses a `FunctionCall` from `source` using `arena` (provided by `std.json.parseFromSlice`).
    pub fn jsonParseFromValue(arena: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) !FunctionCall {
        if (source != .object) return error.UnexpectedToken;
        const id = try std.json.innerParseFromValue([]const u8, arena, source.object.get("id") orelse return error.MissingField, options);
        const name = try std.json.innerParseFromValue([]const u8, arena, source.object.get("name") orelse return error.MissingField, options);
        const arguments: []const FunctionArgument = if (source.object.get("arguments")) |arguments_value| blk: {
            if (arguments_value != .object) return error.UnexpectedToken;
            break :blk try parseObjectMapToArguments(arena, arguments_value.object, 0);
        } else &.{};
        return .{
            .id = id,
            .name = name,
            .arguments = arguments,
        };
    }
};

/// The type of step in a Gemini interaction.
pub const StepType = enum {
    thought,
    model_output,
    function_call,
};

/// Represents a single step in a Gemini interaction, such as a thought, output, or function call.
pub const Step = union(StepType) {
    thought: []const Content,
    model_output: []const Content,
    function_call: FunctionCall,

    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Step {
        const json_value = try std.json.innerParse(std.json.Value, allocator, source, options);
        return jsonParseFromValue(allocator, json_value, options);
    }

    pub fn jsonParseFromValue(allocator: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) !Step {
        if (source != .object) return error.UnexpectedToken;
        const step_type = try std.json.innerParseFromValue(StepType, allocator, source.object.get("type") orelse return error.MissingField, options);
        return switch (step_type) {
            .thought => {
                if (source.object.get("summary")) |summary| {
                    return Step{
                        .thought = try std.json.innerParseFromValue([]const Content, allocator, summary, options),
                    };
                } else {
                    return Step{ .thought = &.{} };
                }
            },
            .model_output => {
                if (source.object.get("content")) |content| {
                    return Step{
                        .model_output = try std.json.innerParseFromValue([]const Content, allocator, content, options),
                    };
                } else {
                    return Step{ .model_output = &.{} };
                }
            },
            .function_call => Step{
                .function_call = try std.json.innerParseFromValue(FunctionCall, allocator, source, options),
            },
        };
    }
};

/// The full response from the Gemini API representing an interaction.
pub const Interaction = struct {
    id: []const u8,
    steps: []const Step,
};

pub const StreamingInteraction = struct {
    id: []const u8,
};

pub const InteractionCreatedEvent = struct {
    interaction: StreamingInteraction,
};

pub const InteractionStatusUpdate = struct {
    interaction_id: []const u8,
};

pub const InteractionStepStartEvent = struct {
    index: u32,
    step: Step,
};

pub const TextDelta = Content;

pub const ThoughtSummaryDelta = struct {
    content: Content,
};

pub const ArgumentsDelta = struct {
    arguments: []const u8,
};

pub const InteractionStepDelta = union(enum) {
    text_delta: TextDelta,
    thought_summary: ThoughtSummaryDelta,
    arguments_delta: ArgumentsDelta,

    pub fn jsonParseFromValue(allocator: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) !InteractionStepDelta {
        if (source != .object) return error.UnexpectedToken;
        const delta_type = source.object.get("type") orelse return error.MissingField;
        if (delta_type != .string) return error.UnexpectedToken;
        const type_str = delta_type.string;
        if (std.mem.eql(u8, type_str, "text")) {
            return InteractionStepDelta{
                .text_delta = try std.json.innerParseFromValue(TextDelta, allocator, source, options),
            };
        } else if (std.mem.eql(u8, type_str, "thought_summary")) {
            return InteractionStepDelta{
                .thought_summary = try std.json.innerParseFromValue(ThoughtSummaryDelta, allocator, source, options),
            };
        } else if (std.mem.eql(u8, type_str, "arguments_delta")) {
            return InteractionStepDelta{
                .arguments_delta = try std.json.innerParseFromValue(ArgumentsDelta, allocator, source, options),
            };
        } else {
            return error.InvalidEnumTag;
        }
    }
};

pub const InteractionStepDeltaEvent = struct {
    index: u32,
    delta: InteractionStepDelta,
};

pub const InteractionStepStopEvent = struct {
    index: u32,
};

pub const InteractionCompletedEvent = struct {
    interaction: StreamingInteraction,
};

pub const InteractionStreamEvent = union(enum) {
    interaction_created: InteractionCreatedEvent,
    interaction_status_update: InteractionStatusUpdate,
    step_start: InteractionStepStartEvent,
    step_delta: InteractionStepDeltaEvent,
    step_stop: InteractionStepStopEvent,
    interaction_completed: InteractionCompletedEvent,

    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !InteractionStreamEvent {
        const json_value: std.json.Value = try std.json.innerParse(std.json.Value, allocator, source, options);
        if (json_value != .object) return error.UnexpectedToken;
        const event_type_value = json_value.object.get("event_type") orelse return error.MissingField;
        if (event_type_value != .string) return error.UnexpectedToken;
        const event_type = event_type_value.string;
        if (std.mem.eql(u8, event_type, "interaction.created")) {
            return InteractionStreamEvent{
                .interaction_created = try std.json.innerParseFromValue(InteractionCreatedEvent, allocator, json_value, options),
            };
        } else if (std.mem.eql(u8, event_type, "interaction.status_update")) {
            return InteractionStreamEvent{
                .interaction_status_update = try std.json.innerParseFromValue(InteractionStatusUpdate, allocator, json_value, options),
            };
        } else if (std.mem.eql(u8, event_type, "step.start")) {
            return InteractionStreamEvent{
                .step_start = try std.json.innerParseFromValue(InteractionStepStartEvent, allocator, json_value, options),
            };
        } else if (std.mem.eql(u8, event_type, "step.delta")) {
            return InteractionStreamEvent{
                .step_delta = try std.json.innerParseFromValue(InteractionStepDeltaEvent, allocator, json_value, options),
            };
        } else if (std.mem.eql(u8, event_type, "step.stop")) {
            return InteractionStreamEvent{
                .step_stop = try std.json.innerParseFromValue(InteractionStepStopEvent, allocator, json_value, options),
            };
        } else if (std.mem.eql(u8, event_type, "interaction.completed")) {
            return InteractionStreamEvent{
                .interaction_completed = try std.json.innerParseFromValue(InteractionCompletedEvent, allocator, json_value, options),
            };
        } else {
            return error.UnexpectedToken;
        }
    }
};

test "InteractionStreamEvent jsonParse interaction.created" {
    const allocator = std.testing.allocator;
    const payload = "{ \"event_type\": \"interaction.created\", \"interaction\": { \"id\": \"test-interaction-id\" } }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .interaction_created);
    try std.testing.expectEqualStrings("test-interaction-id", interaction_event.interaction_created.interaction.id);
}

test "InteractionStreamEvent jsonParse interaction.status_update" {
    const allocator = std.testing.allocator;
    const payload = "{ \"event_type\": \"interaction.status_update\", \"interaction_id\": \"test-interaction-id\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .interaction_status_update);
    try std.testing.expectEqualStrings("test-interaction-id", interaction_event.interaction_status_update.interaction_id);
}

test "InteractionStreamEvent jsonParse step.start model_output" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"model_output\"}, \"event_type\": \"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_start);
    try std.testing.expectEqual(0, interaction_event.step_start.index);
    try std.testing.expect(interaction_event.step_start.step == .model_output);
}

test "InteractionStreamEvent jsonParse step.start function_call" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"function_call\", \"id\":\"un6k8t18\", \"name\": \"get_weather\", \"arguments\":{}}, \"event_type\": \"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_start);
    try std.testing.expectEqual(0, interaction_event.step_start.index);
    try std.testing.expect(interaction_event.step_start.step == .function_call);
    const function_call_step = interaction_event.step_start.step.function_call;
    try std.testing.expectEqualStrings("un6k8t18", function_call_step.id);
    try std.testing.expectEqualStrings("get_weather", function_call_step.name);
    try std.testing.expectEqual(0, function_call_step.arguments.len);
}

test "InteractionStreamEvent jsonParse step.start thought" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\":0, \"step\":{\"type\":\"thought\"}, \"event_type\":\"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_start);
    try std.testing.expectEqual(0, interaction_event.step_start.index);
    try std.testing.expect(interaction_event.step_start.step == .thought);
}

test "InteractionStreamEvent jsonParse step.delta model_output" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"delta\": {\"type\": \"text\", \"text\": \"Hello, my name is Phil\"}, \"event_type\": \"step.delta\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_delta);
    const step_delta = interaction_event.step_delta;
    try std.testing.expectEqual(0, step_delta.index);
    try std.testing.expect(step_delta.delta == .text_delta);
    try std.testing.expectEqualStrings("Hello, my name is Phil", step_delta.delta.text_delta.text.?);
}

test "InteractionStreamEvent jsonParse step.delta function_call" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"delta\": {\"type\": \"arguments_delta\", \"arguments\": \"{\\\"location\\\": \\\"San Francisco, CA\\\"}\"}, \"event_type\": \"step.delta\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_delta);
    const step_delta = interaction_event.step_delta;
    try std.testing.expectEqual(0, step_delta.index);
    try std.testing.expect(step_delta.delta == .arguments_delta);
    try std.testing.expectEqualStrings("{\"location\": \"San Francisco, CA\"}", step_delta.delta.arguments_delta.arguments);
}

test "InteractionStreamEvent jsonParse step.delta thought" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"delta\": {\"type\": \"thought_summary\", \"content\": {\"type\": \"text\", \"text\": \"I need to find the GCD...\"}}, \"event_type\": \"step.delta\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_delta);
    const step_delta = interaction_event.step_delta;
    try std.testing.expectEqual(0, step_delta.index);
    try std.testing.expect(step_delta.delta == .thought_summary);
    try std.testing.expectEqualStrings("I need to find the GCD...", step_delta.delta.thought_summary.content.text.?);
}

test "InteractionStreamEvent jsonParse step.stop" {
    const allocator = std.testing.allocator;
    const payload = "{\"index\": 0, \"event_type\": \"step.stop\"}";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_stop);
    try std.testing.expectEqual(0, interaction_event.step_stop.index);
}

test "InteractionStreamEvent jsonParse interaction.completed" {
    const allocator = std.testing.allocator;
    const payload = "{\"interaction\": {\"id\": \"v1_abc123\", \"status\": \"completed\", \"usage\": {\"total_input_tokens\": 7, \"total_output_tokens\": 12, \"total_tokens\": 19}}, \"event_type\": \"interaction.completed\"}";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .interaction_completed);
    try std.testing.expectEqualStrings("v1_abc123", interaction_event.interaction_completed.interaction.id);
}

test "parseArgumentsFromJsonObject" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const arena_alloc = arena.allocator();
    const payload = "{\"location\": \"San Francisco, CA\", \"date\": \"2026-06-28\"}";
    const json_value = try std.json.parseFromSliceLeaky(std.json.Value, arena_alloc, payload, .{ .ignore_unknown_fields = true });
    const function_arguments = try parseArgumentsFromJsonObject(arena_alloc, json_value);
    try std.testing.expectEqualStrings("location", function_arguments[0].name);
    try std.testing.expectEqualStrings("San Francisco, CA", function_arguments[0].value.string);
    try std.testing.expectEqualStrings("date", function_arguments[1].name);
    try std.testing.expectEqualStrings("2026-06-28", function_arguments[1].value.string);
}

test "parseArgumentsFromJsonObject with non-string values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const arena_alloc = arena.allocator();
    const payload = "{\"zip_code\": 7302, \"active\": true, \"null_val\": null}";
    const json_value = try std.json.parseFromSliceLeaky(std.json.Value, arena_alloc, payload, .{ .ignore_unknown_fields = true });
    const function_arguments = try parseArgumentsFromJsonObject(arena_alloc, json_value);

    var found_zip = false;
    var found_active = false;
    var found_null = false;
    for (function_arguments) |arg| {
        if (std.mem.eql(u8, arg.name, "zip_code")) {
            try std.testing.expectEqual(@as(i64, 7302), arg.value.integer);
            found_zip = true;
        } else if (std.mem.eql(u8, arg.name, "active")) {
            try std.testing.expectEqual(true, arg.value.boolean);
            found_active = true;
        } else if (std.mem.eql(u8, arg.name, "null_val")) {
            try std.testing.expect(arg.value == .null);
            found_null = true;
        }
    }
    try std.testing.expectEqual(3, function_arguments.len);
    try std.testing.expect(found_zip);
    try std.testing.expect(found_active);
    try std.testing.expect(found_null);
}

test "GoogleSearch jsonStringify" {
    const allocator = std.testing.allocator;
    const gs = GoogleSearch{};
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var stringifier = std.json.Stringify{
        .writer = &list.writer,
        .options = .{},
    };
    try stringifier.write(gs);
    try std.testing.expectEqualStrings("{\"type\":\"google_search\"}", list.written());
}

test "Schema string jsonStringify" {
    const allocator = std.testing.allocator;
    const enum_vals = &[_][]const u8{ "VAL1", "VAL2" };
    const schema = Function.Parameters.Schema{
        .description = "Some enum",
        .kind = .{ .string = enum_vals },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.write(schema);
    try std.testing.expectEqualStrings("{\"type\":\"string\",\"description\":\"Some enum\",\"enum\":[\"VAL1\",\"VAL2\"]}", list.written());
}

test "Schema array jsonStringify" {
    const allocator = std.testing.allocator;
    const item_schema = Function.Parameters.Schema{ .kind = .{ .string = null } };
    const schema = Function.Parameters.Schema{
        .description = "Some array",
        .kind = .{ .array = &item_schema },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.write(schema);
    try std.testing.expectEqualStrings("{\"type\":\"array\",\"description\":\"Some array\",\"items\":{\"type\":\"string\"}}", list.written());
}

test "Property string jsonStringify" {
    const allocator = std.testing.allocator;
    const prop = Function.Parameters.Property{
        .name = "str_prop",
        .schema = .{
            .description = "String property",
            .kind = .{ .string = null },
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"str_prop\":{\"type\":\"string\",\"description\":\"String property\"}}", list.written());
}

test "Property string with enum values jsonStringify" {
    const allocator = std.testing.allocator;
    const enum_vals = &[_][]const u8{ "VAL1", "VAL2" };
    const prop = Function.Parameters.Property{
        .name = "enum_prop",
        .schema = .{
            .description = "Enum property",
            .kind = .{ .string = enum_vals },
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"enum_prop\":{\"type\":\"string\",\"description\":\"Enum property\",\"enum\":[\"VAL1\",\"VAL2\"]}}", list.written());
}

test "Property integer jsonStringify" {
    const allocator = std.testing.allocator;
    const prop = Function.Parameters.Property{
        .name = "int_prop",
        .schema = .{
            .description = "Integer property",
            .kind = .integer,
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"int_prop\":{\"type\":\"integer\",\"description\":\"Integer property\"}}", list.written());
}

test "Property number jsonStringify" {
    const allocator = std.testing.allocator;
    const prop = Function.Parameters.Property{
        .name = "num_prop",
        .schema = .{
            .description = "Number property",
            .kind = .number,
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"num_prop\":{\"type\":\"number\",\"description\":\"Number property\"}}", list.written());
}

test "Property boolean jsonStringify" {
    const allocator = std.testing.allocator;
    const prop = Function.Parameters.Property{
        .name = "bool_prop",
        .schema = .{
            .description = "Boolean property",
            .kind = .boolean,
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"bool_prop\":{\"type\":\"boolean\",\"description\":\"Boolean property\"}}", list.written());
}

test "Property array jsonStringify" {
    const allocator = std.testing.allocator;
    const item_schema = Function.Parameters.Schema{ .kind = .{ .string = null } };
    const prop = Function.Parameters.Property{
        .name = "arr_prop",
        .schema = .{
            .description = "Array property",
            .kind = .{ .array = &item_schema },
        },
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.beginObject();
    try prop.jsonStringify(&jw);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"arr_prop\":{\"type\":\"array\",\"description\":\"Array property\",\"items\":{\"type\":\"string\"}}}", list.written());
}

test "Property recursive object and array jsonStringify" {
    const allocator = std.testing.allocator;
    const nested_props = &[_]Function.Parameters.Property{
        .{
            .name = "host",
            .schema = .{
                .description = "Server host",
                .kind = .{ .string = null },
            },
        },
        .{
            .name = "port",
            .schema = .{
                .description = "Server port",
                .kind = .integer,
            },
        },
    };
    const item_obj = Function.Parameters.Schema{
        .kind = .{
            .object = .{
                .properties = nested_props,
                .required = &.{"host"},
            },
        },
    };
    const params = Function.Parameters{
        .properties = &[_]Function.Parameters.Property{
            .{
                .name = "endpoints",
                .schema = .{
                    .description = "Endpoints",
                    .kind = .{ .array = &item_obj },
                },
            },
            .{
                .name = "metadata",
                .schema = .{
                    .description = "Freeform object",
                    .kind = .{ .object = .{} },
                },
            },
        },
        .required = &.{"endpoints"},
    };
    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.write(params);
    try std.testing.expectEqualStrings(
        "{\"type\":\"object\",\"properties\":{\"endpoints\":{\"type\":\"array\",\"description\":\"Endpoints\",\"items\":{\"type\":\"object\",\"properties\":{\"host\":{\"type\":\"string\",\"description\":\"Server host\"},\"port\":{\"type\":\"integer\",\"description\":\"Server port\"}},\"required\":[\"host\"]}},\"metadata\":{\"type\":\"object\",\"description\":\"Freeform object\"}},\"required\":[\"endpoints\"]}",
        list.written(),
    );
}

test "InteractionStreamEvent jsonParse step.start function_call preserves name and id arguments" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"function_call\", \"id\":\"un6k8t18\", \"name\": \"get_weather\", \"arguments\":{\"location\":\"Chicago\",\"name\":\"alice\",\"id\":\"user_42\"}}, \"event_type\": \"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const interaction_event = event.value;
    try std.testing.expect(interaction_event == .step_start);
    try std.testing.expectEqual(0, interaction_event.step_start.index);
    try std.testing.expect(interaction_event.step_start.step == .function_call);
    const function_call_step = interaction_event.step_start.step.function_call;
    try std.testing.expectEqualStrings("un6k8t18", function_call_step.id);
    try std.testing.expectEqualStrings("get_weather", function_call_step.name);
    try std.testing.expectEqual(@as(usize, 3), function_call_step.arguments.len);

    var found_location = false;
    var found_name = false;
    var found_id = false;
    for (function_call_step.arguments) |arg| {
        if (std.mem.eql(u8, arg.name, "location")) {
            try std.testing.expectEqualStrings("Chicago", arg.value.string);
            found_location = true;
        } else if (std.mem.eql(u8, arg.name, "name")) {
            try std.testing.expectEqualStrings("alice", arg.value.string);
            found_name = true;
        } else if (std.mem.eql(u8, arg.name, "id")) {
            try std.testing.expectEqualStrings("user_42", arg.value.string);
            found_id = true;
        }
    }
    try std.testing.expect(found_location and found_name and found_id);
}

test "InteractionStreamEvent jsonParse step.start function_call defaults missing arguments to empty" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"function_call\", \"id\":\"call_zero\", \"name\": \"list_channels\"}, \"event_type\": \"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const fc = event.value.step_start.step.function_call;
    try std.testing.expectEqualStrings("call_zero", fc.id);
    try std.testing.expectEqualStrings("list_channels", fc.name);
    try std.testing.expectEqual(@as(usize, 0), fc.arguments.len);
}

test "InteractionStreamEvent jsonParse step.start function_call with nested object, array, and null" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"function_call\", \"id\":\"call_nested\", \"name\": \"complex_tool\", \"arguments\":{\"tags\":[\"a\",null,{\"k\":1}],\"config\":{\"nested\":true,\"empty\":null}}}, \"event_type\": \"step.start\" }";
    const event = try std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true });
    defer event.deinit();
    const fc = event.value.step_start.step.function_call;
    try std.testing.expectEqual(@as(usize, 2), fc.arguments.len);

    var found_tags = false;
    var found_config = false;
    for (fc.arguments) |arg| {
        if (std.mem.eql(u8, arg.name, "tags")) {
            found_tags = true;
            try std.testing.expect(arg.value == .array);
            try std.testing.expectEqual(@as(usize, 3), arg.value.array.len);
            try std.testing.expectEqualStrings("a", arg.value.array[0].string);
            try std.testing.expect(arg.value.array[1] == .null);
            try std.testing.expect(arg.value.array[2] == .object);
            try std.testing.expectEqualStrings("k", arg.value.array[2].object[0].name);
            try std.testing.expectEqual(@as(i64, 1), arg.value.array[2].object[0].value.integer);
        } else if (std.mem.eql(u8, arg.name, "config")) {
            found_config = true;
            try std.testing.expect(arg.value == .object);
            try std.testing.expectEqual(@as(usize, 2), arg.value.object.len);
        }
    }
    try std.testing.expect(found_tags);
    try std.testing.expect(found_config);
}

test "InteractionStreamEvent jsonParse missing event_type" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0 }";
    try std.testing.expectError(error.MissingField, std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true }));
}

test "InteractionStreamEvent jsonParse unexpected event_type" {
    const allocator = std.testing.allocator;
    const payload = "{ \"event_type\": \"invalid.event\" }";
    try std.testing.expectError(error.UnexpectedToken, std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true }));
}

test "parseArgumentsFromJsonObject all value types" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const arena_alloc = arena.allocator();

    const payload = "{\"str\":\"hello\",\"num_str\":99999999999999999999999999,\"int\":42,\"flt\":3.14,\"bl\":true,\"nl\":null,\"arr\":[1,\"two\",null],\"obj\":{\"inner\":\"val\"}}";
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena_alloc, payload, .{});

    const function_arguments = try parseArgumentsFromJsonObject(arena_alloc, parsed);

    try std.testing.expectEqual(8, function_arguments.len);

    for (function_arguments) |arg| {
        if (std.mem.eql(u8, arg.name, "str")) {
            try std.testing.expectEqualStrings("hello", arg.value.string);
        } else if (std.mem.eql(u8, arg.name, "num_str")) {
            try std.testing.expectEqualStrings("99999999999999999999999999", arg.value.string);
        } else if (std.mem.eql(u8, arg.name, "int")) {
            try std.testing.expectEqual(@as(i64, 42), arg.value.integer);
        } else if (std.mem.eql(u8, arg.name, "flt")) {
            try std.testing.expectEqual(@as(f64, 3.14), arg.value.float);
        } else if (std.mem.eql(u8, arg.name, "bl")) {
            try std.testing.expectEqual(true, arg.value.boolean);
        } else if (std.mem.eql(u8, arg.name, "nl")) {
            try std.testing.expect(arg.value == .null);
        } else if (std.mem.eql(u8, arg.name, "arr")) {
            try std.testing.expectEqual(@as(usize, 3), arg.value.array.len);
            try std.testing.expectEqual(@as(i64, 1), arg.value.array[0].integer);
            try std.testing.expectEqualStrings("two", arg.value.array[1].string);
            try std.testing.expect(arg.value.array[2] == .null);
        } else if (std.mem.eql(u8, arg.name, "obj")) {
            try std.testing.expectEqual(@as(usize, 1), arg.value.object.len);
            try std.testing.expectEqualStrings("inner", arg.value.object[0].name);
            try std.testing.expectEqualStrings("val", arg.value.object[0].value.string);
        } else {
            try std.testing.expect(false);
        }
    }
}

test "parseArgumentsFromJsonObject OOM cleanup" {
    const allocator = std.testing.allocator;
    const payload = "{\"arr\":[1,{\"nested\":[2,3]},4],\"obj\":{\"a\":[5,6],\"b\":{\"c\":7}}}";
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, payload, .{});
    defer parsed.deinit();

    const TestFn = struct {
        fn run(test_alloc: std.mem.Allocator, val: std.json.Value) !void {
            var arena = std.heap.ArenaAllocator.init(test_alloc);
            defer arena.deinit();
            _ = try parseArgumentsFromJsonObject(arena.allocator(), val);
        }
    };

    try std.testing.checkAllAllocationFailures(allocator, TestFn.run, .{parsed.value});
}

test "InteractionStreamEvent jsonParse step.start function_call with invalid argument type" {
    const allocator = std.testing.allocator;
    const payload = "{ \"index\": 0, \"step\": {\"type\": \"function_call\", \"id\":\"un6k8t18\", \"name\": \"get_weather\", \"arguments\":[]}, \"event_type\": \"step.start\" }";
    try std.testing.expectError(error.UnexpectedToken, std.json.parseFromSlice(InteractionStreamEvent, allocator, payload, .{ .ignore_unknown_fields = true }));
}

test "parseArgumentsFromJsonObject rejects nesting exceeding max_json_depth" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    try buf.appendSlice(allocator, "{\"deep\":");
    for (0..max_json_depth + 5) |_| {
        try buf.append(allocator, '[');
    }
    try buf.append(allocator, '1');
    for (0..max_json_depth + 5) |_| {
        try buf.append(allocator, ']');
    }
    try buf.append(allocator, '}');

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, buf.items, .{});
    defer parsed.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.UnexpectedToken, parseArgumentsFromJsonObject(arena.allocator(), parsed.value));
}

test "Schema jsonStringify omits empty enum slice" {
    const allocator = std.testing.allocator;
    const schema: Function.Parameters.Schema = .{
        .kind = .{ .string = &.{} },
    };
    const json_str = try std.json.Stringify.valueAlloc(allocator, schema, .{});
    defer allocator.free(json_str);
    try std.testing.expectEqualStrings("{\"type\":\"string\"}", json_str);
}

test "Schema jsonStringify emits anyOf without type and falls back on empty any_of" {
    const allocator = std.testing.allocator;

    // 1. Multi-variant anyOf omits "type" and preserves "description"
    {
        const variants = [_]Function.Parameters.Schema{
            .{ .kind = .{ .string = null } },
            .{ .kind = .integer },
        };
        const schema: Function.Parameters.Schema = .{
            .description = "String or integer",
            .kind = .{ .any_of = &variants },
        };
        const json_str = try std.json.Stringify.valueAlloc(allocator, schema, .{});
        defer allocator.free(json_str);
        try std.testing.expectEqualStrings(
            "{\"description\":\"String or integer\",\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}",
            json_str,
        );
    }

    // 2. Empty any_of falls back defensively to "type":"string"
    {
        const schema: Function.Parameters.Schema = .{
            .description = "Fallback",
            .kind = .{ .any_of = &.{} },
        };
        const json_str = try std.json.Stringify.valueAlloc(allocator, schema, .{});
        defer allocator.free(json_str);
        try std.testing.expectEqualStrings("{\"type\":\"string\",\"description\":\"Fallback\"}", json_str);
    }
}
