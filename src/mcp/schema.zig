//! JSON Schema conversion (`McpToolDef.inputSchema` -> `llm.types.Tool`)
//! and `tools/call` argument serialization (`llm.types.Argument` -> `std.json.Value`).

const std = @import("std");
const llm = @import("llm");
const SchemaResolver = @import("SchemaResolver.zig");

const Allocator = std.mem.Allocator;

/// Converts an MCP tool definition (`tool_name`, `tool_description`, `input_schema`)
/// into an `llm.types.Tool` allocated inside `arena`.
///
/// Transient resolution buffers (`active_refs`, `non_null_branches`, unescaped JSON Pointer segments)
/// are allocated and freed on `scratch`, keeping `arena` lean for long-lived tool descriptors.
pub fn convertInputSchema(
    scratch: Allocator,
    arena: Allocator,
    tool_name: []const u8,
    tool_description: []const u8,
    input_schema: std.json.Value,
) Allocator.Error!llm.types.Tool {
    const owned_name = try arena.dupe(u8, tool_name);
    const owned_desc = try arena.dupe(u8, tool_description);

    var resolver = SchemaResolver.init(scratch, arena, input_schema);
    defer resolver.deinit();

    const resolved = try resolver.resolve(input_schema, 0);
    const parameters: []const llm.types.Tool.Param = switch (resolved.param_type) {
        .object => |props| props,
        else => &.{},
    };

    return .{
        .name = owned_name,
        .description = owned_desc,
        .parameters = parameters,
    };
}

/// Converts `llm.types.Argument` slices into a `std.json.Value` `.object`
/// allocated inside `arena`, preserving `.null`, `.array`, `.object`, and primitives.
pub fn argumentsToJsonValue(
    arena: Allocator,
    args: []const llm.types.Argument,
) Allocator.Error!std.json.Value {
    var map: std.json.ObjectMap = .empty;
    try map.ensureTotalCapacity(arena, args.len);

    for (args) |arg| {
        const key = try arena.dupe(u8, arg.name);
        const val = try argumentValueToJsonValue(arena, arg.value);
        try map.put(arena, key, val);
    }

    return .{ .object = map };
}

fn argumentValueToJsonValue(
    arena: Allocator,
    value: llm.types.Argument.Value,
) Allocator.Error!std.json.Value {
    return switch (value) {
        .null => .null,
        .string => |s| .{ .string = try arena.dupe(u8, s) },
        .integer => |i| .{ .integer = i },
        .float => |f| .{ .float = f },
        .boolean => |b| .{ .bool = b },
        .array => |items| {
            var arr = std.json.Array.init(arena);
            try arr.ensureTotalCapacity(items.len);
            for (items) |item| {
                arr.appendAssumeCapacity(try argumentValueToJsonValue(arena, item));
            }
            return .{ .array = arr };
        },
        .object => |fields| try argumentsToJsonValue(arena, fields),
    };
}

test "convertInputSchema handles FastMCP anyOf nullable, $defs/$ref, nested objects, arrays, and missing descriptions" {
    const schema_json =
        \\{
        \\  "$defs": {
        \\    "Status": {
        \\      "type": "string",
        \\      "enum": ["open", "closed"]
        \\    },
        \\    "Filter": {
        \\      "type": "object",
        \\      "properties": {
        \\        "status": { "$ref": "#/$defs/Status" },
        \\        "limit": { "type": "integer", "description": "Max items" }
        \\      },
        \\      "required": ["status"]
        \\    }
        \\  },
        \\  "type": "object",
        \\  "properties": {
        \\    "query": { "type": "string", "description": "Search query" },
        \\    "ratio": { "type": "number" },
        \\    "exact": { "type": "boolean" },
        \\    "opt_note": {
        \\      "anyOf": [
        \\        { "type": "string" },
        \\        { "type": "null" }
        \\      ],
        \\      "description": "Optional note"
        \\    },
        \\    "arr_type": {
        \\      "type": ["string", "null"]
        \\    },
        \\    "tags": {
        \\      "type": "array",
        \\      "items": { "type": "string" }
        \\    },
        \\    "bare_list": {
        \\      "type": "array"
        \\    },
        \\    "filter": { "$ref": "#/$defs/Filter" },
        \\    "metadata": { "type": "object" }
        \\  },
        \\  "required": ["query", "opt_note", "tags", "filter"]
        \\}
    ;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema_json, .{});
    const tool = try convertInputSchema(std.testing.allocator, alloc, "search_items", "Search items", parsed.value);

    try std.testing.expectEqualStrings("search_items", tool.name);
    try std.testing.expectEqualStrings("Search items", tool.description);
    try std.testing.expectEqual(@as(usize, 9), tool.parameters.len);

    // Find parameters by name
    const findParam = struct {
        fn get(params: []const llm.types.Tool.Param, name: []const u8) ?llm.types.Tool.Param {
            for (params) |p| {
                if (std.mem.eql(u8, p.name, name)) return p;
            }
            return null;
        }
    }.get;

    const p_query = findParam(tool.parameters, "query").?;
    try std.testing.expect(p_query.type == .string);
    try std.testing.expectEqualStrings("Search query", p_query.description);
    try std.testing.expect(p_query.required);

    const p_ratio = findParam(tool.parameters, "ratio").?;
    try std.testing.expect(p_ratio.type == .float);
    try std.testing.expectEqualStrings("", p_ratio.description);
    try std.testing.expect(!p_ratio.required);

    const p_exact = findParam(tool.parameters, "exact").?;
    try std.testing.expect(p_exact.type == .boolean);

    // anyOf nullable forces required = false even though listed in `required`
    const p_opt_note = findParam(tool.parameters, "opt_note").?;
    try std.testing.expect(p_opt_note.type == .string);
    try std.testing.expectEqualStrings("Optional note", p_opt_note.description);
    try std.testing.expect(!p_opt_note.required);

    const p_arr_type = findParam(tool.parameters, "arr_type").?;
    try std.testing.expect(p_arr_type.type == .string);
    try std.testing.expect(!p_arr_type.required);

    const p_tags = findParam(tool.parameters, "tags").?;
    try std.testing.expect(p_tags.type == .array);
    try std.testing.expect(p_tags.type.array.* == .string);
    try std.testing.expect(p_tags.required);

    const p_bare_list = findParam(tool.parameters, "bare_list").?;
    try std.testing.expect(p_bare_list.type == .array);
    try std.testing.expect(p_bare_list.type.array.* == .string);

    const p_filter = findParam(tool.parameters, "filter").?;
    try std.testing.expect(p_filter.type == .object);
    try std.testing.expect(p_filter.required);
    const p_status = findParam(p_filter.type.object, "status").?;
    try std.testing.expect(p_status.type == .enumeration);
    try std.testing.expectEqual(@as(usize, 2), p_status.type.enumeration.len);
    try std.testing.expectEqualStrings("open", p_status.type.enumeration[0]);
    try std.testing.expectEqualStrings("closed", p_status.type.enumeration[1]);
    try std.testing.expect(p_status.required);
    const p_limit = findParam(p_filter.type.object, "limit").?;
    try std.testing.expect(p_limit.type == .integer);
    try std.testing.expectEqualStrings("Max items", p_limit.description);
    try std.testing.expect(!p_limit.required);

    const p_metadata = findParam(tool.parameters, "metadata").?;
    try std.testing.expect(p_metadata.type == .object);
    try std.testing.expectEqual(@as(usize, 0), p_metadata.type.object.len);
}

test "convertInputSchema handles $ref cycles and JSON pointer escaping without infinite recursion" {
    const schema_json =
        \\{
        \\  "$defs": {
        \\    "a/b~c": {
        \\      "type": "string",
        \\      "description": "Escaped ref"
        \\    },
        \\    "Node": {
        \\      "type": "object",
        \\      "properties": {
        \\        "label": { "$ref": "#/$defs/a~1b~0c" },
        \\        "next": { "$ref": "#/$defs/Node" }
        \\      },
        \\      "required": ["label"]
        \\    }
        \\  },
        \\  "type": "object",
        \\  "properties": {
        \\    "root": { "$ref": "#/$defs/Node" }
        \\  }
        \\}
    ;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema_json, .{});
    const tool = try convertInputSchema(std.testing.allocator, alloc, "walk", "", parsed.value);

    try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
    const root_param = tool.parameters[0];
    try std.testing.expect(root_param.type == .object);
    try std.testing.expectEqual(@as(usize, 2), root_param.type.object.len);

    var found_label = false;
    var found_next = false;
    for (root_param.type.object) |p| {
        if (std.mem.eql(u8, p.name, "label")) {
            found_label = true;
            try std.testing.expect(p.type == .string);
            try std.testing.expectEqualStrings("Escaped ref", p.description);
            try std.testing.expect(p.required);
        } else if (std.mem.eql(u8, p.name, "next")) {
            found_next = true;
            try std.testing.expect(p.type == .object);
            try std.testing.expectEqual(@as(usize, 0), p.type.object.len);
        }
    }
    try std.testing.expect(found_label);
    try std.testing.expect(found_next);
}

test "convertInputSchema handles empty root inputSchema and nullable multi-branch oneOf" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Empty root object
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, "{}", .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "ping", "Ping", parsed.value);
        try std.testing.expectEqual(@as(usize, 0), tool.parameters.len);
    }

    // oneOf with multiple non-null branches + null preserves .any_of and marks required = false
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"type":"object","properties":{"val":{"oneOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}},"required":["val"]}
        , .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "multi", "", parsed.value);
        try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
        try std.testing.expect(tool.parameters[0].type == .any_of);
        try std.testing.expectEqual(@as(usize, 2), tool.parameters[0].type.any_of.len);
        try std.testing.expect(tool.parameters[0].type.any_of[0] == .string);
        try std.testing.expect(tool.parameters[0].type.any_of[1] == .integer);
        try std.testing.expect(!tool.parameters[0].required);
    }
}

test "argumentsToJsonValue preserves null, array, object, and primitives" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const nested_arr = &[_]llm.types.Argument.Value{
        .null,
        .{ .string = "x" },
        .{ .integer = 9 },
    };
    const nested_obj = &[_]llm.types.Argument{
        .{ .name = "enabled", .value = .{ .boolean = true } },
        .{ .name = "score", .value = .{ .float = 3.5 } },
        .{ .name = "items", .value = .{ .array = nested_arr } },
    };
    const args = &[_]llm.types.Argument{
        .{ .name = "opt", .value = .null },
        .{ .name = "text", .value = .{ .string = "hello" } },
        .{ .name = "nested", .value = .{ .object = nested_obj } },
    };

    const json_val = try argumentsToJsonValue(alloc, args);
    try std.testing.expect(json_val == .object);
    try std.testing.expect(json_val.object.get("opt").? == .null);
    try std.testing.expectEqualStrings("hello", json_val.object.get("text").?.string);

    const sub = json_val.object.get("nested").?.object;
    try std.testing.expectEqual(true, sub.get("enabled").?.bool);
    try std.testing.expectEqual(@as(f64, 3.5), sub.get("score").?.float);
    const arr = sub.get("items").?.array;
    try std.testing.expectEqual(@as(usize, 3), arr.items.len);
    try std.testing.expect(arr.items[0] == .null);
    try std.testing.expectEqualStrings("x", arr.items[1].string);
    try std.testing.expectEqual(@as(i64, 9), arr.items[2].integer);
}

test "convertInputSchema bounds recursion depth, $ref DAG expansion, and preserves nullable deduplicated enums" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. Nullable array type enum + duplicate values
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"type":"object","properties":{"color":{"type":["string","null"],"enum":["red","blue","red",null]}},"required":["color"]}
        , .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "enum_test", "", parsed.value);
        try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
        try std.testing.expect(!tool.parameters[0].required);
        try std.testing.expect(tool.parameters[0].type == .enumeration);
        try std.testing.expectEqual(@as(usize, 2), tool.parameters[0].type.enumeration.len);
        try std.testing.expectEqualStrings("red", tool.parameters[0].type.enumeration[0]);
        try std.testing.expectEqualStrings("blue", tool.parameters[0].type.enumeration[1]);
    }

    // 2. Deeply nested inline schema (> max_resolve_depth) degrades cleanly without stack overflow
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(std.testing.allocator);
        for (0..80) |_| {
            try buf.appendSlice(std.testing.allocator, "{\"type\":\"object\",\"properties\":{\"x\":");
        }
        try buf.appendSlice(std.testing.allocator, "{\"type\":\"string\"}");
        for (0..80) |_| {
            try buf.appendSlice(std.testing.allocator, "}}");
        }
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "deep", "", parsed.value);
        try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
    }

    // 3. Exponential diamond $ref DAG (2^24 leaves) terminates rapidly within node budget
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(std.testing.allocator);
        try buf.appendSlice(std.testing.allocator, "{\"$defs\":{");
        for (0..24) |i| {
            var line_buf: [160]u8 = undefined;
            const entry = if (i == 23)
                std.fmt.bufPrint(&line_buf, "\"L{d}\":{{\"type\":\"string\"}}", .{i}) catch unreachable
            else
                std.fmt.bufPrint(&line_buf, "\"L{d}\":{{\"type\":\"object\",\"properties\":{{\"a\":{{\"$ref\":\"#/$defs/L{d}\"}},\"b\":{{\"$ref\":\"#/$defs/L{d}\"}}}}}},", .{ i, i + 1, i + 1 }) catch unreachable;
            try buf.appendSlice(std.testing.allocator, entry);
        }
        try buf.appendSlice(std.testing.allocator, "},\"type\":\"object\",\"properties\":{\"root\":{\"$ref\":\"#/$defs/L0\"}}}");

        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "dag", "", parsed.value);
        try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
    }
}

test "convertInputSchema preserves discriminated unions, const literals, multi-type arrays, and nested flattening" {
    const findParam = struct {
        fn get(params: []const llm.types.Tool.Param, name: []const u8) ?llm.types.Tool.Param {
            for (params) |p| {
                if (std.mem.eql(u8, p.name, name)) return p;
            }
            return null;
        }
    }.get;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. Full discriminated union + primitive anyOf + freeform extra (trivial-mcp test_unions shape)
    {
        const schema_json =
            \\{
            \\  "type": "object",
            \\  "properties": {
            \\    "identifier": {
            \\      "anyOf": [
            \\        { "type": "string" },
            \\        { "type": "integer", "minimum": -9007199254740991, "maximum": 9007199254740991 }
            \\      ],
            \\      "description": "Identifier accepted as either a string or an integer."
            \\    },
            \\    "action": {
            \\      "oneOf": [
            \\        {
            \\          "type": "object",
            \\          "properties": {
            \\            "kind": { "type": "string", "const": "ping" },
            \\            "message": { "type": "string", "description": "Optional ping message." }
            \\          },
            \\          "required": ["kind"]
            \\        },
            \\        {
            \\          "type": "object",
            \\          "properties": {
            \\            "kind": { "type": "string", "const": "math" },
            \\            "op": { "type": "string", "enum": ["add", "multiply"], "description": "Arithmetic operation." },
            \\            "operands": { "type": "array", "items": { "type": "number" }, "minItems": 1 }
            \\          },
            \\          "required": ["kind", "op", "operands"]
            \\        },
            \\        {
            \\          "type": "object",
            \\          "properties": {
            \\            "kind": { "type": "string", "const": "range" },
            \\            "start": { "type": "integer" },
            \\            "end": { "type": "integer" },
            \\            "inclusive": { "type": "boolean", "default": true }
            \\          },
            \\          "required": ["kind", "start", "end"]
            \\        }
            \\      ],
            \\      "description": "Discriminated union selecting an operation."
            \\    },
            \\    "extra": {
            \\      "type": "object",
            \\      "propertyNames": { "type": "string" },
            \\      "additionalProperties": {},
            \\      "description": "Optional freeform JSON object."
            \\    }
            \\  },
            \\  "required": ["identifier", "action"]
            \\}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema_json, .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "test_unions", "Union test", parsed.value);

        const p_id = findParam(tool.parameters, "identifier").?;
        try std.testing.expect(p_id.required);
        try std.testing.expectEqualStrings("Identifier accepted as either a string or an integer.", p_id.description);
        try std.testing.expect(p_id.type == .any_of);
        try std.testing.expectEqual(@as(usize, 2), p_id.type.any_of.len);
        try std.testing.expect(p_id.type.any_of[0] == .string);
        try std.testing.expect(p_id.type.any_of[1] == .integer);

        const p_action = findParam(tool.parameters, "action").?;
        try std.testing.expect(p_action.required);
        try std.testing.expect(p_action.type == .any_of);
        try std.testing.expectEqual(@as(usize, 3), p_action.type.any_of.len);

        const ping_obj = p_action.type.any_of[0].object;
        const ping_kind = findParam(ping_obj, "kind").?;
        try std.testing.expect(ping_kind.required);
        try std.testing.expect(ping_kind.type == .enumeration);
        try std.testing.expectEqual(@as(usize, 1), ping_kind.type.enumeration.len);
        try std.testing.expectEqualStrings("ping", ping_kind.type.enumeration[0]);
        const ping_msg = findParam(ping_obj, "message").?;
        try std.testing.expect(!ping_msg.required);
        try std.testing.expect(ping_msg.type == .string);

        const math_obj = p_action.type.any_of[1].object;
        const math_kind = findParam(math_obj, "kind").?;
        try std.testing.expectEqualStrings("math", math_kind.type.enumeration[0]);
        const math_operands = findParam(math_obj, "operands").?;
        try std.testing.expect(math_operands.type == .array);
        try std.testing.expect(math_operands.type.array.* == .float);

        const range_obj = p_action.type.any_of[2].object;
        const range_kind = findParam(range_obj, "kind").?;
        try std.testing.expectEqualStrings("range", range_kind.type.enumeration[0]);
        try std.testing.expect(!findParam(range_obj, "inclusive").?.required);

        const p_extra = findParam(tool.parameters, "extra").?;
        try std.testing.expect(!p_extra.required);
        try std.testing.expect(p_extra.type == .object);
        try std.testing.expectEqual(@as(usize, 0), p_extra.type.object.len);
    }

    // 2. Multi-type `type` array, nested `anyOf` flattening, sub-branch `nullable` propagation, and `const` edge cases
    {
        const schema_json =
            \\{
            \\  "$defs": {
            \\    "OptStr": { "anyOf": [{ "type": "string" }, { "const": null }] },
            \\    "IntOrBool": { "anyOf": [{ "type": "integer" }, { "type": "boolean" }] }
            \\  },
            \\  "type": "object",
            \\  "properties": {
            \\    "multi_type": { "type": ["string", "integer", "null"], "description": "Multi" },
            \\    "nested_union": { "anyOf": [{ "$ref": "#/$defs/OptStr" }, { "$ref": "#/$defs/IntOrBool" }] },
            \\    "const_null_opt": { "anyOf": [{ "type": "integer" }, { "const": null }] },
            \\    "const_int": { "const": 42 },
            \\    "const_str_no_type": { "const": "fixed" }
            \\  },
            \\  "required": ["multi_type", "nested_union", "const_null_opt", "const_int", "const_str_no_type"]
            \\}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema_json, .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "edge_unions", "", parsed.value);

        const p_mt = findParam(tool.parameters, "multi_type").?;
        try std.testing.expect(!p_mt.required);
        try std.testing.expectEqualStrings("Multi", p_mt.description);
        try std.testing.expect(p_mt.type == .any_of);
        try std.testing.expectEqual(@as(usize, 2), p_mt.type.any_of.len);
        try std.testing.expect(p_mt.type.any_of[0] == .string);
        try std.testing.expect(p_mt.type.any_of[1] == .integer);

        // Nested anyOf flattened to 3 variants [string, integer, boolean] and nullable propagated from OptStr
        const p_nested = findParam(tool.parameters, "nested_union").?;
        try std.testing.expect(!p_nested.required);
        try std.testing.expect(p_nested.type == .any_of);
        try std.testing.expectEqual(@as(usize, 3), p_nested.type.any_of.len);
        try std.testing.expect(p_nested.type.any_of[0] == .string);
        try std.testing.expect(p_nested.type.any_of[1] == .integer);
        try std.testing.expect(p_nested.type.any_of[2] == .boolean);

        // Single-branch Optional with `{ "const": null }` unwraps cleanly to .integer with required = false
        const p_opt = findParam(tool.parameters, "const_null_opt").?;
        try std.testing.expect(!p_opt.required);
        try std.testing.expect(p_opt.type == .integer);

        // Non-string `const` infers integer when `type` is omitted
        const p_ci = findParam(tool.parameters, "const_int").?;
        try std.testing.expect(p_ci.required);
        try std.testing.expect(p_ci.type == .integer);

        // String `const` without explicit `type` resolves to 1-element enumeration
        const p_cs = findParam(tool.parameters, "const_str_no_type").?;
        try std.testing.expect(p_cs.required);
        try std.testing.expect(p_cs.type == .enumeration);
        try std.testing.expectEqual(@as(usize, 1), p_cs.type.enumeration.len);
        try std.testing.expectEqualStrings("fixed", p_cs.type.enumeration[0]);
    }

    // 3. Null-only nested anyOf/oneOf, multi-type array with const/enum, and all-const union collapsing
    {
        const schema_json =
            \\{
            \\  "$defs": {
            \\    "NullOnly": { "oneOf": [{ "type": "null" }, { "const": null }] }
            \\  },
            \\  "type": "object",
            \\  "properties": {
            \\    "nested_null_union": { "anyOf": [{ "type": "integer" }, { "anyOf": [{ "type": "null" }] }] },
            \\    "ref_null_union": { "anyOf": [{ "type": "boolean" }, { "$ref": "#/$defs/NullOnly" }] },
            \\    "multi_const": { "type": ["string", "integer"], "const": "ping" },
            \\    "multi_str_enum": { "type": ["string", "integer", "null"], "enum": ["a", "b", "a"] },
            \\    "multi_mixed_enum": { "type": ["string", "integer"], "enum": ["a", 1] },
            \\    "literal_union": { "oneOf": [{ "const": "alpha" }, { "type": "string", "const": "beta" }, { "const": "alpha" }] }
            \\  },
            \\  "required": ["nested_null_union", "ref_null_union", "multi_const", "multi_str_enum", "multi_mixed_enum", "literal_union"]
            \\}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema_json, .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "union_refinements", "", parsed.value);

        // Nested null-only anyOf unwraps cleanly to nullable integer (not any_of [.integer, .string])
        const p_nnu = findParam(tool.parameters, "nested_null_union").?;
        try std.testing.expect(!p_nnu.required);
        try std.testing.expect(p_nnu.type == .integer);

        // $ref to null-only oneOf unwraps cleanly to nullable boolean
        const p_rnu = findParam(tool.parameters, "ref_null_union").?;
        try std.testing.expect(!p_rnu.required);
        try std.testing.expect(p_rnu.type == .boolean);

        // Multi-type array with string `const` preserves 1-element enumeration
        const p_mc = findParam(tool.parameters, "multi_const").?;
        try std.testing.expect(p_mc.required);
        try std.testing.expect(p_mc.type == .enumeration);
        try std.testing.expectEqual(@as(usize, 1), p_mc.type.enumeration.len);
        try std.testing.expectEqualStrings("ping", p_mc.type.enumeration[0]);

        // Multi-type array with all-string `enum` + null narrows to deduplicated nullable enumeration
        const p_mse = findParam(tool.parameters, "multi_str_enum").?;
        try std.testing.expect(!p_mse.required);
        try std.testing.expect(p_mse.type == .enumeration);
        try std.testing.expectEqual(@as(usize, 2), p_mse.type.enumeration.len);
        try std.testing.expectEqualStrings("a", p_mse.type.enumeration[0]);
        try std.testing.expectEqualStrings("b", p_mse.type.enumeration[1]);

        // Multi-type array with mixed string+int `enum` preserves `.any_of` rather than dropping integers
        const p_mme = findParam(tool.parameters, "multi_mixed_enum").?;
        try std.testing.expect(p_mme.required);
        try std.testing.expect(p_mme.type == .any_of);
        try std.testing.expectEqual(@as(usize, 2), p_mme.type.any_of.len);

        // All-enumeration `oneOf` collapses into a single deduplicated `.enumeration`
        const p_lu = findParam(tool.parameters, "literal_union").?;
        try std.testing.expect(p_lu.required);
        try std.testing.expect(p_lu.type == .enumeration);
        try std.testing.expectEqual(@as(usize, 2), p_lu.type.enumeration.len);
        try std.testing.expectEqualStrings("alpha", p_lu.type.enumeration[0]);
        try std.testing.expectEqualStrings("beta", p_lu.type.enumeration[1]);
    }
}
