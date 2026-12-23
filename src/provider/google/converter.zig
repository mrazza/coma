const std = @import("std");
const llm = @import("llm");
const api = @import("api.zig");

const Allocator = std.mem.Allocator;

fn toGoogleObjectSchema(
    arena: Allocator,
    params: []const llm.types.Tool.Param,
) Allocator.Error!api.Function.Parameters.ObjectSchema {
    const properties = if (params.len > 0)
        try arena.alloc(api.Function.Parameters.Property, params.len)
    else
        null;

    var required_count: usize = 0;
    for (params) |param| {
        if (param.required) {
            required_count += 1;
        }
    }

    var required: ?[]const []const u8 = null;
    if (required_count > 0) {
        const req_list = try arena.alloc([]const u8, required_count);
        var req_idx: usize = 0;
        for (params) |param| {
            if (param.required) {
                req_list[req_idx] = param.name;
                req_idx += 1;
            }
        }
        required = req_list;
    }

    if (properties) |p| {
        for (params, 0..) |param, i| {
            var schema = try toGoogleSchema(arena, param.type);
            schema.description = param.description;
            p[i] = .{
                .name = param.name,
                .schema = schema,
            };
        }
    }

    return .{
        .properties = properties,
        .required = required,
    };
}

/// Converts a generic `llm.types.Tool.Param.Type` into a Gemini API-specific `api.Function.Parameters.Schema`.
///
/// Arena contract: all schema slices and child pointers are allocated into `arena` and
/// are released together when the caller deinits `arena`.
pub fn toGoogleSchema(
    arena: Allocator,
    param_type: llm.types.Tool.Param.Type,
) Allocator.Error!api.Function.Parameters.Schema {
    return switch (param_type) {
        .string => .{ .kind = .{ .string = null } },
        .integer => .{ .kind = .integer },
        .float => .{ .kind = .number },
        .boolean => .{ .kind = .boolean },
        .enumeration => |values| .{ .kind = .{ .string = values } },
        .array => |inner| blk: {
            const items = try arena.create(api.Function.Parameters.Schema);
            items.* = try toGoogleSchema(arena, inner.*);
            break :blk .{ .kind = .{ .array = items } };
        },
        .object => |props| .{
            .kind = .{ .object = try toGoogleObjectSchema(arena, props) },
        },
        .any_of => |variants| switch (variants.len) {
            0 => .{ .kind = .{ .string = null } },
            1 => try toGoogleSchema(arena, variants[0]),
            else => blk: {
                const schemas = try arena.alloc(api.Function.Parameters.Schema, variants.len);
                for (variants, 0..) |variant, i| {
                    schemas[i] = try toGoogleSchema(arena, variant);
                }
                break :blk .{ .kind = .{ .any_of = schemas } };
            },
        },
    };
}

/// Converts a generic `llm.types.Tool` into a Gemini API-specific `api.Tool`.
///
/// Arena contract: all allocated parameter schemas live in `arena` and are released when `arena` is deinited.
pub fn toGoogleTool(arena: Allocator, tool: llm.types.Tool) !api.Tool {
    const obj = try toGoogleObjectSchema(arena, tool.parameters);

    return .{
        .function = .{
            .name = tool.name,
            .description = tool.description,
            .parameters = .{
                .properties = obj.properties,
                .required = obj.required,
            },
        },
    };
}

/// Converts a generic `llm.types.Step` into a Gemini API-specific `api.CreateInteractionRequest.Step`.
pub fn toGoogleStep(arena: Allocator, step: llm.types.Step) !api.CreateInteractionRequest.Step {
    switch (step) {
        .prompt => |prompt| {
            const content = try arena.alloc(api.Content, 1);
            content[0] = .{
                .type = .text,
                .text = prompt,
            };
            return .{
                .user_input = .{
                    .content = content,
                },
            };
        },
        .tool_result => |tool_result| {
            return .{
                .function_result = .{
                    .name = tool_result.tool_name,
                    .call_id = tool_result.id,
                    .result = tool_result.result,
                },
            };
        },
    }
}

/// Converts a Gemini API step type into a generic step start payload.
pub fn toStepStartPayload(step: api.Step) llm.types.StepStartPayload {
    return switch (step) {
        .thought => .thought,
        .model_output => .model_output,
        .function_call => |fc| .{
            .tool_call = .{
                .id = fc.id,
                .name = fc.name,
            },
        },
    };
}

/// Converts a Gemini API text delta into a generic model output delta.
pub fn toModelOutputDelta(td: api.TextDelta) llm.types.Delta {
    return .{
        .model_output = .{
            .text = td.text orelse "",
        },
    };
}

/// Converts a Gemini API thought summary into a generic thought delta.
pub fn toThoughtDelta(ts: api.ThoughtSummaryDelta) llm.types.Delta {
    return .{
        .thought = .{
            .text = ts.content.text orelse "",
        },
    };
}

/// Converts generic tool arguments into a generic tool call delta.
pub fn toToolCallDelta(tool_id: []const u8, tool_name: []const u8, arguments: []const llm.types.Argument) llm.types.Delta {
    return .{
        .tool_call = .{
            .id = tool_id,
            .name = tool_name,
            .arguments = arguments,
        },
    };
}

/// Converts a Gemini API model to a generic model structure.
pub fn toModel(model: api.GeminiModel) llm.types.Model {
    return .{
        .id = model.name,
        .display_name = model.displayName,
    };
}

/// Converts a slice of Gemini API models to a generic model slice allocated in `arena`.
pub fn toModels(arena: Allocator, models: []const api.GeminiModel) ![]const llm.types.Model {
    const result = try arena.alloc(llm.types.Model, models.len);
    for (models, 0..) |model, i| {
        result[i] = toModel(model);
    }
    return result;
}

test toGoogleTool {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "get_weather",
        .description = "Get the current weather",
        .parameters = &.{
            .{
                .name = "location",
                .description = "The city and state, e.g. San Francisco, CA",
                .type = .string,
                .required = true,
            },
            .{
                .name = "unit",
                .description = "Temperature unit",
                .type = .string,
                .required = false,
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);

    try std.testing.expectEqualStrings("get_weather", google_tool.function.name);
    try std.testing.expectEqualStrings("Get the current weather", google_tool.function.description);

    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(2, properties.len);
    try std.testing.expectEqualStrings("location", properties[0].name);
    try std.testing.expectEqualStrings("The city and state, e.g. San Francisco, CA", properties[0].schema.description.?);
    try std.testing.expect(properties[0].schema.kind == .string);
    try std.testing.expectEqualStrings("unit", properties[1].name);
    try std.testing.expectEqualStrings("Temperature unit", properties[1].schema.description.?);
    try std.testing.expect(properties[1].schema.kind == .string);

    const required = google_tool.function.parameters.required.?;
    try std.testing.expectEqual(1, required.len);
    try std.testing.expectEqualStrings("location", required[0]);
}

test "toGoogleTool with no parameters" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "simple_tool",
        .description = "A tool with no parameters",
        .parameters = &.{},
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);

    try std.testing.expectEqualStrings("simple_tool", google_tool.function.name);
    try std.testing.expectEqualStrings("A tool with no parameters", google_tool.function.description);
    try std.testing.expect(google_tool.function.parameters.properties == null);
    try std.testing.expect(google_tool.function.parameters.required == null);
}

test "toGoogleTool with integer parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "my_tool",
        .description = "Test integer tool",
        .parameters = &.{
            .{
                .name = "max_results",
                .description = "Maximum results limit",
                .type = .integer,
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(1, properties.len);
    try std.testing.expectEqualStrings("max_results", properties[0].name);
    try std.testing.expectEqualStrings("Maximum results limit", properties[0].schema.description.?);
    try std.testing.expect(properties[0].schema.kind == .integer);
}

test "toGoogleTool with float parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "my_tool",
        .description = "Test float tool",
        .parameters = &.{
            .{
                .name = "price_limit",
                .description = "Max price per night",
                .type = .float,
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(1, properties.len);
    try std.testing.expectEqualStrings("price_limit", properties[0].name);
    try std.testing.expectEqualStrings("Max price per night", properties[0].schema.description.?);
    try std.testing.expect(properties[0].schema.kind == .number);
}

test "toGoogleTool with boolean parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "my_tool",
        .description = "Test boolean tool",
        .parameters = &.{
            .{
                .name = "has_pool",
                .description = "Must have a pool",
                .type = .boolean,
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(1, properties.len);
    try std.testing.expectEqualStrings("has_pool", properties[0].name);
    try std.testing.expectEqualStrings("Must have a pool", properties[0].schema.description.?);
    try std.testing.expect(properties[0].schema.kind == .boolean);
}

test "toGoogleTool with enumeration parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "my_tool",
        .description = "Test enumeration tool",
        .parameters = &.{
            .{
                .name = "sort_by",
                .description = "Sort criteria",
                .type = .{ .enumeration = &.{ "price", "rating", "distance" } },
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(1, properties.len);
    try std.testing.expectEqualStrings("sort_by", properties[0].name);
    try std.testing.expectEqualStrings("Sort criteria", properties[0].schema.description.?);
    const enum_vals = properties[0].schema.kind.string.?;
    try std.testing.expectEqual(3, enum_vals.len);
    try std.testing.expectEqualStrings("price", enum_vals[0]);
    try std.testing.expectEqualStrings("rating", enum_vals[1]);
    try std.testing.expectEqualStrings("distance", enum_vals[2]);
}

test "toGoogleTool with array parameter" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const tool = llm.types.Tool{
        .name = "my_tool",
        .description = "Test array tool",
        .parameters = &.{
            .{
                .name = "amenities",
                .description = "Required amenities list",
                .type = .{ .array = &.string },
            },
            .{
                .name = "nested_matrix",
                .description = "A 2D string matrix",
                .type = .{ .array = &.{ .array = &.string } },
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const properties = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(2, properties.len);
    try std.testing.expectEqualStrings("amenities", properties[0].name);
    try std.testing.expect(properties[0].schema.kind == .array);
    try std.testing.expect(properties[0].schema.kind.array.kind == .string);
    try std.testing.expectEqualStrings("nested_matrix", properties[1].name);
    try std.testing.expect(properties[1].schema.kind == .array);
    try std.testing.expect(properties[1].schema.kind.array.kind == .array);
    try std.testing.expect(properties[1].schema.kind.array.kind.array.kind == .string);
}

test "toGoogleTool with nested object and array of objects" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const item_type: llm.types.Tool.Param.Type = .{
        .object = &.{
            .{
                .name = "id",
                .description = "Item ID",
                .type = .integer,
                .required = true,
            },
            .{
                .name = "label",
                .description = "Item label",
                .type = .string,
                .required = false,
            },
        },
    };
    const tool = llm.types.Tool{
        .name = "complex_tool",
        .description = "Nested schema tool",
        .parameters = &.{
            .{
                .name = "filter",
                .description = "Filter object",
                .type = .{
                    .object = &.{
                        .{
                            .name = "tags",
                            .description = "Tag list",
                            .type = .{ .array = &.string },
                            .required = true,
                        },
                    },
                },
                .required = true,
            },
            .{
                .name = "items",
                .description = "Item list",
                .type = .{ .array = &item_type },
                .required = false,
            },
        },
    };

    const google_tool = try toGoogleTool(arena_allocator, tool);
    const props = google_tool.function.parameters.properties.?;
    try std.testing.expectEqual(2, props.len);
    try std.testing.expectEqualStrings("filter", props[0].name);
    try std.testing.expect(props[0].schema.kind == .object);
    try std.testing.expectEqualStrings("tags", props[0].schema.kind.object.properties.?[0].name);
    try std.testing.expectEqualStrings("tags", props[0].schema.kind.object.required.?[0]);

    try std.testing.expectEqualStrings("items", props[1].name);
    try std.testing.expect(props[1].schema.kind == .array);
    const elem_obj = props[1].schema.kind.array.kind.object;
    try std.testing.expectEqual(2, elem_obj.properties.?.len);
    try std.testing.expectEqual(1, elem_obj.required.?.len);
    try std.testing.expectEqualStrings("id", elem_obj.required.?[0]);

    var list: std.Io.Writer.Allocating = .init(allocator);
    defer list.deinit();
    var jw = std.json.Stringify{ .writer = &list.writer, .options = .{} };
    try jw.write(google_tool);
    try std.testing.expect(std.mem.indexOf(u8, list.written(), "\"required\":[\"id\"]") != null);
}

test toGoogleStep {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_allocator = arena.allocator();

    const prompt_step = llm.types.Step{
        .prompt = "Hello, world!",
    };
    const google_prompt = try toGoogleStep(arena_allocator, prompt_step);
    try std.testing.expectEqualStrings("Hello, world!", google_prompt.user_input.content[0].text.?);
    try std.testing.expect(google_prompt.user_input.content[0].type == api.Content.Type.text);

    const tool_step = llm.types.Step{
        .tool_result = .{
            .tool_name = "test_tool",
            .id = "call_123",
            .result = "success",
        },
    };
    const google_tool = try toGoogleStep(arena_allocator, tool_step);
    try std.testing.expectEqualStrings("test_tool", google_tool.function_result.name);
    try std.testing.expectEqualStrings("call_123", google_tool.function_result.call_id);
    try std.testing.expectEqualStrings("success", google_tool.function_result.result);
}

test toStepStartPayload {
    const thought_step = api.Step{ .thought = &.{} };
    const thought_payload = toStepStartPayload(thought_step);
    try std.testing.expect(thought_payload == .thought);

    const model_output_step = api.Step{ .model_output = &.{} };
    const model_payload = toStepStartPayload(model_output_step);
    try std.testing.expect(model_payload == .model_output);

    const function_call_step = api.Step{
        .function_call = .{
            .id = "call_id",
            .name = "func_name",
            .arguments = &.{},
        },
    };
    const fc_payload = toStepStartPayload(function_call_step);
    try std.testing.expectEqualStrings("call_id", fc_payload.tool_call.id);
    try std.testing.expectEqualStrings("func_name", fc_payload.tool_call.name);
}

test toModelOutputDelta {
    const text_delta = api.TextDelta{ .type = .text, .text = "hello" };
    const delta = toModelOutputDelta(text_delta);
    try std.testing.expect(delta == .model_output);
    try std.testing.expectEqualStrings("hello", delta.model_output.text);
}

test toThoughtDelta {
    const thought_delta = api.ThoughtSummaryDelta{
        .content = .{ .type = .text, .text = "thinking" },
    };
    const delta = toThoughtDelta(thought_delta);
    try std.testing.expect(delta == .thought);
    try std.testing.expectEqualStrings("thinking", delta.thought.text);
}

test toToolCallDelta {
    const arguments = &[_]llm.types.Argument{
        .{ .name = "arg1", .value = .{ .string = "val1" } },
    };
    const delta = toToolCallDelta("call_id", "func_name", arguments);
    try std.testing.expect(delta == .tool_call);
    try std.testing.expectEqualStrings("call_id", delta.tool_call.id);
    try std.testing.expectEqualStrings("func_name", delta.tool_call.name);
    try std.testing.expectEqualStrings("arg1", delta.tool_call.arguments[0].name);
}

test toModels {
    const allocator = std.testing.allocator;
    const models = &[_]api.GeminiModel{
        .{
            .name = "gemini-model",
            .version = "1.0",
            .displayName = "Gemini Model",
            .description = "Test",
            .inputTokenLimit = 100,
            .outputTokenLimit = 50,
        },
    };

    const generic_models = try toModels(allocator, models);
    defer allocator.free(generic_models);
    try std.testing.expectEqual(1, generic_models.len);
    try std.testing.expectEqualStrings("gemini-model", generic_models[0].id);
    try std.testing.expectEqualStrings("Gemini Model", generic_models[0].display_name);
}

test "toGoogleTool OOM" {
    const allocator = std.testing.allocator;
    const tool = llm.types.Tool{
        .name = "search",
        .description = "Nested search",
        .parameters = &.{
            .{
                .name = "filter",
                .description = "Filter object",
                .type = .{ .object = &.{
                    .{ .name = "tags", .description = "Tags", .type = .{ .array = &.string }, .required = true },
                    .{ .name = "limit", .description = "Limit", .type = .integer, .required = false },
                } },
                .required = true,
            },
        },
    };

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        var backing_arena = std.heap.ArenaAllocator.init(allocator);
        defer backing_arena.deinit();
        var failing = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

        _ = toGoogleTool(failing.allocator(), tool) catch |err| {
            try std.testing.expect(failing.has_induced_failure);
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        break;
    }
}

test "toGoogleStep OOM" {
    const prompt_step = llm.types.Step{ .prompt = "Hello" };
    try std.testing.expectError(error.OutOfMemory, toGoogleStep(std.testing.failing_allocator, prompt_step));
}

test "toModels OOM" {
    const models = &[_]api.GeminiModel{
        .{
            .name = "gemini-model",
            .version = "1.0",
            .displayName = "Gemini Model",
            .description = "Test",
            .inputTokenLimit = 100,
            .outputTokenLimit = 50,
        },
    };
    try std.testing.expectError(error.OutOfMemory, toModels(std.testing.failing_allocator, models));
}

test "toGoogleTool serializes any_of primitive and discriminated object unions without sibling type" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const ping_props = [_]llm.types.Tool.Param{
        .{ .name = "kind", .description = "", .type = .{ .enumeration = &.{"ping"} }, .required = true },
        .{ .name = "message", .description = "Optional ping message.", .type = .string, .required = false },
    };
    const math_props = [_]llm.types.Tool.Param{
        .{ .name = "kind", .description = "", .type = .{ .enumeration = &.{"math"} }, .required = true },
        .{ .name = "op", .description = "Arithmetic op", .type = .{ .enumeration = &.{ "add", "multiply" } }, .required = true },
        .{ .name = "operands", .description = "Numbers", .type = .{ .array = &.float }, .required = true },
    };

    const id_variants = [_]llm.types.Tool.Param.Type{ .string, .integer };
    const action_variants = [_]llm.types.Tool.Param.Type{
        .{ .object = &ping_props },
        .{ .object = &math_props },
    };
    const single_variant = [_]llm.types.Tool.Param.Type{.boolean};

    const tool = llm.types.Tool{
        .name = "test_unions",
        .description = "Union tool",
        .parameters = &.{
            .{
                .name = "identifier",
                .description = "String or integer",
                .type = .{ .any_of = &id_variants },
                .required = true,
            },
            .{
                .name = "action",
                .description = "Discriminated action",
                .type = .{ .any_of = &action_variants },
                .required = true,
            },
            .{
                .name = "single",
                .description = "Unwraps 1-variant any_of",
                .type = .{ .any_of = &single_variant },
                .required = false,
            },
            .{
                .name = "empty",
                .description = "Falls back on 0-variant any_of",
                .type = .{ .any_of = &.{} },
                .required = false,
            },
        },
    };

    const google_tool = try toGoogleTool(arena.allocator(), tool);
    const json_str = try std.json.Stringify.valueAlloc(allocator, google_tool, .{});
    defer allocator.free(json_str);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_str, .{});
    defer parsed.deinit();

    const props = parsed.value.object.get("parameters").?.object.get("properties").?.object;

    // 1. Primitive union: no "type", has "description" and 2-branch "anyOf"
    const id_obj = props.get("identifier").?.object;
    try std.testing.expect(id_obj.get("type") == null);
    try std.testing.expectEqualStrings("String or integer", id_obj.get("description").?.string);
    const id_any_of = id_obj.get("anyOf").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), id_any_of.len);
    try std.testing.expectEqualStrings("string", id_any_of[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("integer", id_any_of[1].object.get("type").?.string);

    // 2. Discriminated object union: no "type", preserves nested object schemas & single-value enums
    const act_obj = props.get("action").?.object;
    try std.testing.expect(act_obj.get("type") == null);
    try std.testing.expectEqualStrings("Discriminated action", act_obj.get("description").?.string);
    const act_any_of = act_obj.get("anyOf").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), act_any_of.len);
    const ping_schema = act_any_of[0].object;
    try std.testing.expectEqualStrings("object", ping_schema.get("type").?.string);
    const ping_kind = ping_schema.get("properties").?.object.get("kind").?.object;
    try std.testing.expectEqualStrings("string", ping_kind.get("type").?.string);
    try std.testing.expectEqualStrings("ping", ping_kind.get("enum").?.array.items[0].string);

    // 3. Single-variant unwraps directly to boolean
    const single_obj = props.get("single").?.object;
    try std.testing.expect(single_obj.get("anyOf") == null);
    try std.testing.expectEqualStrings("boolean", single_obj.get("type").?.string);

    // 4. Empty any_of falls back to string
    const empty_obj = props.get("empty").?.object;
    try std.testing.expect(empty_obj.get("anyOf") == null);
    try std.testing.expectEqualStrings("string", empty_obj.get("type").?.string);
}
