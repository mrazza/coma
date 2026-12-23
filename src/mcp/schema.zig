//! JSON Schema conversion (`McpToolDef.inputSchema` -> `llm.types.Tool`)
//! and `tools/call` argument serialization (`llm.types.Argument` -> `std.json.Value`).

const std = @import("std");
const llm = @import("llm");

const Allocator = std.mem.Allocator;

const max_resolve_depth: usize = 32;
const max_schema_nodes: usize = 1024;

const ResolvedType = struct {
    param_type: llm.types.Tool.Param.Type,
    nullable: bool = false,
    description: ?[]const u8 = null,
};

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

    var active_refs: std.ArrayList([]const u8) = .empty;
    defer active_refs.deinit(scratch);

    var remaining_nodes: usize = max_schema_nodes;
    const resolved = try resolveSchema(scratch, arena, input_schema, input_schema, &active_refs, 0, &remaining_nodes);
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

fn containsRef(stack: []const []const u8, ref: []const u8) bool {
    for (stack) |item| {
        if (std.mem.eql(u8, item, ref)) return true;
    }
    return false;
}

fn unescapeJsonPointerSegment(scratch: Allocator, segment: []const u8) Allocator.Error![]const u8 {
    if (std.mem.indexOfScalar(u8, segment, '~') == null) return segment;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(scratch);
    try out.ensureTotalCapacity(scratch, segment.len);

    var i: usize = 0;
    while (i < segment.len) : (i += 1) {
        if (segment[i] == '~' and i + 1 < segment.len) {
            if (segment[i + 1] == '1') {
                out.appendAssumeCapacity('/');
                i += 1;
                continue;
            } else if (segment[i + 1] == '0') {
                out.appendAssumeCapacity('~');
                i += 1;
                continue;
            }
        }
        out.appendAssumeCapacity(segment[i]);
    }
    return try out.toOwnedSlice(scratch);
}

fn resolveJsonPointer(scratch: Allocator, root: std.json.Value, ref: []const u8) Allocator.Error!?std.json.Value {
    if (std.mem.eql(u8, ref, "#")) return root;
    if (!std.mem.startsWith(u8, ref, "#/")) return null;

    var curr = root;
    var it = std.mem.splitScalar(u8, ref[2..], '/');
    while (it.next()) |raw_seg| {
        const seg = try unescapeJsonPointerSegment(scratch, raw_seg);
        defer if (seg.ptr != raw_seg.ptr) scratch.free(seg);
        switch (curr) {
            .object => |obj| {
                curr = obj.get(seg) orelse return null;
            },
            .array => |arr| {
                const idx = std.fmt.parseInt(usize, seg, 10) catch return null;
                if (idx >= arr.items.len) return null;
                curr = arr.items[idx];
            },
            else => return null,
        }
    }
    return curr;
}

fn getOptionalDescription(obj: std.json.ObjectMap) ?[]const u8 {
    if (obj.get("description")) |desc_val| {
        if (desc_val == .string) return desc_val.string;
    }
    return null;
}

fn isNullTypeSchema(scratch: Allocator, root: std.json.Value, schema: std.json.Value, depth: usize) Allocator.Error!bool {
    if (depth > 8 or schema != .object) return false;
    const obj = schema.object;

    if (obj.get("$ref")) |ref_val| {
        if (ref_val == .string) {
            if (try resolveJsonPointer(scratch, root, ref_val.string)) |target| {
                return try isNullTypeSchema(scratch, root, target, depth + 1);
            }
        }
        return false;
    }

    if (obj.get("type")) |type_val| {
        switch (type_val) {
            .string => |s| return std.mem.eql(u8, s, "null"),
            .array => |arr| {
                if (arr.items.len == 0) return false;
                for (arr.items) |item| {
                    if (item != .string or !std.mem.eql(u8, item.string, "null")) return false;
                }
                return true;
            },
            else => {},
        }
    }
    return false;
}

fn cycleFallbackType(scratch: Allocator, root: std.json.Value, ref_str: []const u8) Allocator.Error!llm.types.Tool.Param.Type {
    if (try resolveJsonPointer(scratch, root, ref_str)) |target| {
        if (target == .object) {
            if (target.object.get("properties") != null) {
                return .{ .object = &.{} };
            }
            if (target.object.get("type")) |t| {
                if (t == .string and std.mem.eql(u8, t.string, "object")) {
                    return .{ .object = &.{} };
                }
            }
        }
    }
    return .string;
}

fn containsString(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn resolveSchema(
    scratch: Allocator,
    arena: Allocator,
    root: std.json.Value,
    node: std.json.Value,
    active_refs: *std.ArrayList([]const u8),
    depth: usize,
    remaining_nodes: *usize,
) Allocator.Error!ResolvedType {
    if (node != .object) {
        return .{ .param_type = .string };
    }

    const obj = node.object;
    const outer_desc = getOptionalDescription(obj);

    // Guard against stack overflow (deeply nested schemas) and exponential $ref DAG expansion.
    if (depth > max_resolve_depth or remaining_nodes.* == 0) {
        const fallback: llm.types.Tool.Param.Type = if (obj.get("properties") != null)
            .{ .object = &.{} }
        else if (obj.get("type")) |t|
            if (t == .string and std.mem.eql(u8, t.string, "object")) .{ .object = &.{} } else .string
        else
            .string;
        return .{
            .param_type = fallback,
            .description = outer_desc,
        };
    }
    remaining_nodes.* -= 1;

    // 1. Handle local JSON Pointer $ref with cycle guard.
    if (obj.get("$ref")) |ref_val| {
        if (ref_val == .string) {
            const ref_str = ref_val.string;
            if (containsRef(active_refs.items, ref_str)) {
                return .{
                    .param_type = try cycleFallbackType(scratch, root, ref_str),
                    .description = outer_desc,
                };
            }
            if (try resolveJsonPointer(scratch, root, ref_str)) |target| {
                try active_refs.append(scratch, ref_str);
                defer _ = active_refs.pop();

                var resolved = try resolveSchema(scratch, arena, root, target, active_refs, depth + 1, remaining_nodes);
                if (outer_desc) |d| {
                    resolved.description = d;
                }
                return resolved;
            }
            // Unresolvable $ref: degrade cleanly without looping.
            return .{
                .param_type = .{ .object = &.{} },
                .description = outer_desc,
            };
        }
    }

    // 2. Handle anyOf / oneOf unions (e.g. FastMCP/Pydantic Optional[T]).
    const union_val = obj.get("anyOf") orelse obj.get("oneOf");
    if (union_val) |uv| {
        if (uv == .array) {
            var nullable = false;
            var non_null_branches: std.ArrayList(std.json.Value) = .empty;
            defer non_null_branches.deinit(scratch);

            for (uv.array.items) |branch| {
                if (try isNullTypeSchema(scratch, root, branch, 0)) {
                    nullable = true;
                } else {
                    try non_null_branches.append(scratch, branch);
                }
            }

            if (non_null_branches.items.len == 1) {
                var resolved = try resolveSchema(scratch, arena, root, non_null_branches.items[0], active_refs, depth + 1, remaining_nodes);
                resolved.nullable = resolved.nullable or nullable;
                if (outer_desc) |d| {
                    resolved.description = d;
                }
                return resolved;
            }

            return .{
                .param_type = .string,
                .nullable = nullable,
                .description = outer_desc,
            };
        }
    }

    // 3. Determine effective JSON Schema type string (supporting array `type` like `["string", "null"]`).
    var nullable = false;
    var type_name: ?[]const u8 = null;

    if (obj.get("type")) |type_val| {
        switch (type_val) {
            .string => |s| {
                if (std.mem.eql(u8, s, "null")) {
                    nullable = true;
                } else {
                    type_name = s;
                }
            },
            .array => |arr| {
                var non_null_count: usize = 0;
                var candidate: ?[]const u8 = null;
                for (arr.items) |item| {
                    if (item != .string) continue;
                    if (std.mem.eql(u8, item.string, "null")) {
                        nullable = true;
                    } else {
                        non_null_count += 1;
                        if (candidate == null) candidate = item.string;
                    }
                }
                if (non_null_count == 1) {
                    type_name = candidate;
                } else {
                    return .{
                        .param_type = .string,
                        .nullable = nullable,
                        .description = outer_desc,
                    };
                }
            },
            else => {},
        }
    }

    // 4. Handle string `enum` values (when effective type is "string" or omitted, including `["string", "null"]`).
    if (obj.get("enum")) |enum_val| {
        if (enum_val == .array) {
            const type_is_string_or_omitted = if (type_name) |t|
                std.mem.eql(u8, t, "string")
            else
                true;

            if (type_is_string_or_omitted) {
                var values: std.ArrayList([]const u8) = .empty;
                defer values.deinit(scratch);
                for (enum_val.array.items) |item| {
                    switch (item) {
                        .string => |s| {
                            if (!containsString(values.items, s)) {
                                try values.append(scratch, try arena.dupe(u8, s));
                            }
                        },
                        .null => nullable = true,
                        else => {},
                    }
                }
                if (values.items.len > 0) {
                    return .{
                        .param_type = .{ .enumeration = try arena.dupe([]const u8, values.items) },
                        .nullable = nullable,
                        .description = outer_desc,
                    };
                }
            }
        }
    }

    // 5. Infer object when "properties" is present even if "type" is omitted.
    if (type_name == null and obj.get("properties") != null) {
        type_name = "object";
    }

    const effective_type = type_name orelse {
        if (obj.get("additionalProperties") != null) {
            return .{
                .param_type = .{ .object = &.{} },
                .nullable = nullable,
                .description = outer_desc,
            };
        }
        return .{
            .param_type = .string,
            .nullable = nullable,
            .description = outer_desc,
        };
    };

    if (std.mem.eql(u8, effective_type, "string")) {
        return .{ .param_type = .string, .nullable = nullable, .description = outer_desc };
    } else if (std.mem.eql(u8, effective_type, "integer")) {
        return .{ .param_type = .integer, .nullable = nullable, .description = outer_desc };
    } else if (std.mem.eql(u8, effective_type, "number")) {
        return .{ .param_type = .float, .nullable = nullable, .description = outer_desc };
    } else if (std.mem.eql(u8, effective_type, "boolean")) {
        return .{ .param_type = .boolean, .nullable = nullable, .description = outer_desc };
    } else if (std.mem.eql(u8, effective_type, "array")) {
        const item_ptr = try arena.create(llm.types.Tool.Param.Type);
        if (obj.get("items")) |items_val| {
            if (items_val == .object) {
                const resolved_item = try resolveSchema(scratch, arena, root, items_val, active_refs, depth + 1, remaining_nodes);
                item_ptr.* = resolved_item.param_type;
            } else {
                item_ptr.* = .string;
            }
        } else {
            item_ptr.* = .string;
        }
        return .{
            .param_type = .{ .array = item_ptr },
            .nullable = nullable,
            .description = outer_desc,
        };
    } else if (std.mem.eql(u8, effective_type, "object")) {
        const props_val = obj.get("properties");
        if (props_val != null and props_val.? == .object) {
            const props_map = props_val.?.object;
            const req_val = obj.get("required");

            const params = try arena.alloc(llm.types.Tool.Param, props_map.count());
            var it = props_map.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) {
                const prop_name = try arena.dupe(u8, entry.key_ptr.*);
                const resolved_prop = try resolveSchema(scratch, arena, root, entry.value_ptr.*, active_refs, depth + 1, remaining_nodes);
                const prop_desc = if (resolved_prop.description) |d| try arena.dupe(u8, d) else "";
                const in_required = isNameInRequired(req_val, entry.key_ptr.*);

                params[idx] = .{
                    .name = prop_name,
                    .description = prop_desc,
                    .type = resolved_prop.param_type,
                    .required = in_required and !resolved_prop.nullable,
                };
            }

            return .{
                .param_type = .{ .object = params },
                .nullable = nullable,
                .description = outer_desc,
            };
        }

        // Freeform object (missing or non-object `properties`).
        return .{
            .param_type = .{ .object = &.{} },
            .nullable = nullable,
            .description = outer_desc,
        };
    }

    return .{
        .param_type = .string,
        .nullable = nullable,
        .description = outer_desc,
    };
}

fn isNameInRequired(req_val: ?std.json.Value, name: []const u8) bool {
    const rv = req_val orelse return false;
    if (rv != .array) return false;
    for (rv.array.items) |item| {
        if (item == .string and std.mem.eql(u8, item.string, name)) return true;
    }
    return false;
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

test "convertInputSchema handles empty root inputSchema and oneOf multi-branch fallback" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Empty root object
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, "{}", .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "ping", "Ping", parsed.value);
        try std.testing.expectEqual(@as(usize, 0), tool.parameters.len);
    }

    // oneOf with multiple non-null branches falls back to .string
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"type":"object","properties":{"val":{"oneOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}}}
        , .{});
        const tool = try convertInputSchema(std.testing.allocator, alloc, "multi", "", parsed.value);
        try std.testing.expectEqual(@as(usize, 1), tool.parameters.len);
        try std.testing.expect(tool.parameters[0].type == .string);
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
