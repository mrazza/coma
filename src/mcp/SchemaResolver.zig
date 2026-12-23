//! Internal JSON Schema resolver converting MCP tool `inputSchema` JSON values
//! into `llm.types.Tool.Param.Type` trees.

const std = @import("std");
const llm = @import("llm");

const Allocator = std.mem.Allocator;

const max_resolve_depth: usize = 32;
const max_schema_nodes: usize = 1024;
const max_null_ref_depth: usize = 8;

const SchemaResolver = @This();

pub const ResolvedType = struct {
    param_type: llm.types.Tool.Param.Type,
    nullable: bool = false,
    description: ?[]const u8 = null,
};

scratch: Allocator,
arena: Allocator,
root: std.json.Value,
active_refs: std.ArrayList([]const u8) = .empty,
remaining_nodes: usize = max_schema_nodes,

pub fn init(scratch: Allocator, arena: Allocator, root: std.json.Value) SchemaResolver {
    return .{
        .scratch = scratch,
        .arena = arena,
        .root = root,
    };
}

pub fn deinit(self: *SchemaResolver) void {
    self.active_refs.deinit(self.scratch);
}

/// Resolves a JSON Schema node into an `llm.types.Tool.Param.Type` allocated inside `self.arena`.
///
/// Transient traversal state (`active_refs`, branch/variant lists, unescaped JSON Pointer segments)
/// is allocated and freed on `self.scratch`.
pub fn resolve(self: *SchemaResolver, node: std.json.Value, depth: usize) Allocator.Error!ResolvedType {
    if (node != .object) return .{ .param_type = .string };

    const obj = node.object;
    const outer_desc = getOptionalDescription(obj);

    // Guard against stack overflow (deeply nested schemas) and exponential $ref DAG expansion.
    if (depth > max_resolve_depth or self.remaining_nodes == 0) {
        return .{
            .param_type = fallbackTypeForObject(obj),
            .description = outer_desc,
        };
    }
    self.remaining_nodes -= 1;

    if (try self.resolveRef(obj, depth, outer_desc)) |resolved| return resolved;
    if (try self.resolveUnion(obj, depth, outer_desc)) |resolved| return resolved;
    return self.resolveTyped(obj, depth, outer_desc);
}

fn resolveRef(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    depth: usize,
    outer_desc: ?[]const u8,
) Allocator.Error!?ResolvedType {
    const ref_val = obj.get("$ref") orelse return null;
    if (ref_val != .string) return null;

    const ref_str = ref_val.string;
    if (containsString(self.active_refs.items, ref_str)) {
        return .{
            .param_type = try self.cycleFallbackType(ref_str),
            .description = outer_desc,
        };
    }

    if (try self.resolveJsonPointer(ref_str)) |target| {
        try self.active_refs.append(self.scratch, ref_str);
        defer _ = self.active_refs.pop();

        var resolved = try self.resolve(target, depth + 1);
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

fn resolveUnion(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    depth: usize,
    outer_desc: ?[]const u8,
) Allocator.Error!?ResolvedType {
    const union_val = obj.get("anyOf") orelse obj.get("oneOf") orelse return null;
    if (union_val != .array) return null;

    var nullable = false;
    var non_null_branches: std.ArrayList(std.json.Value) = .empty;
    defer non_null_branches.deinit(self.scratch);

    for (union_val.array.items) |branch| {
        if (try self.isNullTypeSchema(branch, 0)) {
            nullable = true;
        } else {
            try non_null_branches.append(self.scratch, branch);
        }
    }

    if (non_null_branches.items.len == 1) {
        var resolved = try self.resolve(non_null_branches.items[0], depth + 1);
        resolved.nullable = resolved.nullable or nullable;
        if (outer_desc) |d| {
            resolved.description = d;
        }
        return resolved;
    }

    if (non_null_branches.items.len > 1) {
        var variants: std.ArrayList(llm.types.Tool.Param.Type) = .empty;
        defer variants.deinit(self.scratch);

        for (non_null_branches.items) |branch| {
            const resolved_branch = try self.resolve(branch, depth + 1);
            nullable = nullable or resolved_branch.nullable;
            try appendVariantFlattened(self.scratch, &variants, resolved_branch.param_type);
        }
        return try self.finalizeVariants(variants.items, nullable, outer_desc);
    }

    return .{
        .param_type = .string,
        .nullable = nullable,
        .description = outer_desc,
    };
}

fn resolveTyped(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    depth: usize,
    outer_desc: ?[]const u8,
) Allocator.Error!ResolvedType {
    var nullable = false;
    var type_name: ?[]const u8 = null;
    var has_empty_type_array = false;
    var multi_types: std.ArrayList([]const u8) = .empty;
    defer multi_types.deinit(self.scratch);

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
                for (arr.items) |item| {
                    if (item != .string) continue;
                    if (std.mem.eql(u8, item.string, "null")) {
                        nullable = true;
                    } else if (!containsString(multi_types.items, item.string)) {
                        try multi_types.append(self.scratch, item.string);
                    }
                }
                if (multi_types.items.len == 1) {
                    type_name = multi_types.items[0];
                    multi_types.clearRetainingCapacity();
                } else if (multi_types.items.len == 0) {
                    has_empty_type_array = true;
                }
            },
            else => {},
        }
    }

    const is_multi_type = multi_types.items.len > 0;
    const allows_string = if (is_multi_type)
        containsString(multi_types.items, "string")
    else if (has_empty_type_array)
        false
    else
        isStringOrOmitted(type_name);

    if (try self.resolveConst(obj, &type_name, &nullable, allows_string, is_multi_type, outer_desc)) |resolved| return resolved;
    if (try self.resolveEnum(obj, allows_string, is_multi_type, &nullable, outer_desc)) |resolved| return resolved;

    if (is_multi_type) {
        var variants: std.ArrayList(llm.types.Tool.Param.Type) = .empty;
        defer variants.deinit(self.scratch);

        for (multi_types.items) |t_str| {
            const resolved_t = try self.resolveNamedType(obj, t_str, depth);
            try appendVariantFlattened(self.scratch, &variants, resolved_t);
        }
        return try self.finalizeVariants(variants.items, nullable, outer_desc);
    }

    if (has_empty_type_array) {
        return .{
            .param_type = .string,
            .nullable = nullable,
            .description = outer_desc,
        };
    }

    // Infer object when "properties" is present even if "type" is omitted.
    if (type_name == null and obj.get("properties") != null) {
        type_name = "object";
    }

    const effective_type = type_name orelse {
        return .{
            .param_type = if (obj.get("additionalProperties") != null) .{ .object = &.{} } else .string,
            .nullable = nullable,
            .description = outer_desc,
        };
    };

    return .{
        .param_type = try self.resolveNamedType(obj, effective_type, depth),
        .nullable = nullable,
        .description = outer_desc,
    };
}

fn resolveConst(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    type_name: *?[]const u8,
    nullable: *bool,
    allows_string: bool,
    is_multi_type: bool,
    outer_desc: ?[]const u8,
) Allocator.Error!?ResolvedType {
    const const_val = obj.get("const") orelse return null;
    switch (const_val) {
        .string => |s| {
            if (allows_string) {
                const enum_slice = try self.arena.alloc([]const u8, 1);
                enum_slice[0] = try self.arena.dupe(u8, s);
                return .{
                    .param_type = .{ .enumeration = enum_slice },
                    .nullable = nullable.*,
                    .description = outer_desc,
                };
            }
        },
        .null => nullable.* = true,
        .integer => if (!is_multi_type and type_name.* == null) {
            type_name.* = "integer";
        },
        .float => if (!is_multi_type and type_name.* == null) {
            type_name.* = "number";
        },
        .bool => if (!is_multi_type and type_name.* == null) {
            type_name.* = "boolean";
        },
        else => {},
    }
    return null;
}

fn resolveEnum(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    allows_string: bool,
    is_multi_type: bool,
    nullable: *bool,
    outer_desc: ?[]const u8,
) Allocator.Error!?ResolvedType {
    const enum_val = obj.get("enum") orelse return null;
    if (enum_val != .array or !allows_string) return null;

    var raw_values: std.ArrayList([]const u8) = .empty;
    defer raw_values.deinit(self.scratch);
    var has_non_string_value = false;

    for (enum_val.array.items) |item| {
        switch (item) {
            .string => |s| {
                if (!containsString(raw_values.items, s)) {
                    try raw_values.append(self.scratch, s);
                }
            },
            .null => nullable.* = true,
            else => has_non_string_value = true,
        }
    }

    // On a multi-type `type: [...]` array (e.g. `["string", "integer"]`), only narrow to
    // string `.enumeration` when all non-null enum values are strings; otherwise preserve `.any_of`.
    if (raw_values.items.len == 0 or (is_multi_type and has_non_string_value)) return null;

    const owned_values = try self.arena.alloc([]const u8, raw_values.items.len);
    for (raw_values.items, 0..) |s, i| {
        owned_values[i] = try self.arena.dupe(u8, s);
    }
    return .{
        .param_type = .{ .enumeration = owned_values },
        .nullable = nullable.*,
        .description = outer_desc,
    };
}

fn resolveNamedType(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    effective_type: []const u8,
    depth: usize,
) Allocator.Error!llm.types.Tool.Param.Type {
    if (std.mem.eql(u8, effective_type, "string")) return .string;
    if (std.mem.eql(u8, effective_type, "integer")) return .integer;
    if (std.mem.eql(u8, effective_type, "number")) return .float;
    if (std.mem.eql(u8, effective_type, "boolean")) return .boolean;
    if (std.mem.eql(u8, effective_type, "array")) return self.resolveArrayType(obj, depth);
    if (std.mem.eql(u8, effective_type, "object")) return self.resolveObjectType(obj, depth);
    return .string;
}

fn resolveArrayType(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    depth: usize,
) Allocator.Error!llm.types.Tool.Param.Type {
    const item_ptr = try self.arena.create(llm.types.Tool.Param.Type);
    if (obj.get("items")) |items_val| {
        if (items_val == .object) {
            const resolved_item = try self.resolve(items_val, depth + 1);
            item_ptr.* = resolved_item.param_type;
        } else {
            item_ptr.* = .string;
        }
    } else {
        item_ptr.* = .string;
    }
    return .{ .array = item_ptr };
}

fn resolveObjectType(
    self: *SchemaResolver,
    obj: std.json.ObjectMap,
    depth: usize,
) Allocator.Error!llm.types.Tool.Param.Type {
    const props_val = obj.get("properties") orelse return .{ .object = &.{} };
    if (props_val != .object) return .{ .object = &.{} };

    const props_map = props_val.object;
    const req_val = obj.get("required");

    const params = try self.arena.alloc(llm.types.Tool.Param, props_map.count());
    var it = props_map.iterator();
    var idx: usize = 0;
    while (it.next()) |entry| : (idx += 1) {
        const prop_name = try self.arena.dupe(u8, entry.key_ptr.*);
        const resolved_prop = try self.resolve(entry.value_ptr.*, depth + 1);
        const prop_desc = if (resolved_prop.description) |d| try self.arena.dupe(u8, d) else "";
        const in_required = isNameInRequired(req_val, entry.key_ptr.*);

        params[idx] = .{
            .name = prop_name,
            .description = prop_desc,
            .type = resolved_prop.param_type,
            .required = in_required and !resolved_prop.nullable,
        };
    }

    return .{ .object = params };
}

fn finalizeVariants(
    self: *SchemaResolver,
    variants: []const llm.types.Tool.Param.Type,
    nullable: bool,
    outer_desc: ?[]const u8,
) Allocator.Error!ResolvedType {
    if (variants.len > 1) {
        var all_enum = true;
        for (variants) |v| {
            if (v != .enumeration) {
                all_enum = false;
                break;
            }
        }
        if (all_enum) {
            var merged: std.ArrayList([]const u8) = .empty;
            defer merged.deinit(self.scratch);
            for (variants) |v| {
                for (v.enumeration) |s| {
                    if (!containsString(merged.items, s)) {
                        try merged.append(self.scratch, s);
                    }
                }
            }
            if (merged.items.len > 0) {
                return .{
                    .param_type = .{ .enumeration = try self.arena.dupe([]const u8, merged.items) },
                    .nullable = nullable,
                    .description = outer_desc,
                };
            }
        }
    }

    const param_type: llm.types.Tool.Param.Type = switch (variants.len) {
        0 => .string,
        1 => variants[0],
        else => .{ .any_of = try self.arena.dupe(llm.types.Tool.Param.Type, variants) },
    };
    return .{
        .param_type = param_type,
        .nullable = nullable,
        .description = outer_desc,
    };
}

fn resolveJsonPointer(self: *SchemaResolver, ref: []const u8) Allocator.Error!?std.json.Value {
    if (std.mem.eql(u8, ref, "#")) return self.root;
    if (!std.mem.startsWith(u8, ref, "#/")) return null;

    var curr = self.root;
    var it = std.mem.splitScalar(u8, ref[2..], '/');
    while (it.next()) |raw_seg| {
        const seg = try unescapeJsonPointerSegment(self.scratch, raw_seg);
        defer if (seg.ptr != raw_seg.ptr) self.scratch.free(seg);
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

fn isNullTypeSchema(self: *SchemaResolver, schema_node: std.json.Value, depth: usize) Allocator.Error!bool {
    if (depth > max_null_ref_depth or schema_node != .object) return false;
    const obj = schema_node.object;

    if (obj.get("$ref")) |ref_val| {
        if (ref_val == .string) {
            if (try self.resolveJsonPointer(ref_val.string)) |target| {
                return try self.isNullTypeSchema(target, depth + 1);
            }
        }
        return false;
    }

    if (obj.get("anyOf") orelse obj.get("oneOf")) |union_val| {
        if (union_val == .array and union_val.array.items.len > 0) {
            for (union_val.array.items) |branch| {
                if (!try self.isNullTypeSchema(branch, depth + 1)) return false;
            }
            return true;
        }
    }

    if (obj.get("const")) |const_val| {
        return const_val == .null;
    }

    if (obj.get("enum")) |enum_val| {
        if (enum_val == .array and enum_val.array.items.len > 0) {
            var all_null = true;
            for (enum_val.array.items) |item| {
                if (item != .null) {
                    all_null = false;
                    break;
                }
            }
            if (all_null) return true;
        }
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

fn cycleFallbackType(self: *SchemaResolver, ref_str: []const u8) Allocator.Error!llm.types.Tool.Param.Type {
    if (try self.resolveJsonPointer(ref_str)) |target| {
        if (target == .object) return fallbackTypeForObject(target.object);
    }
    return .string;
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

fn getOptionalDescription(obj: std.json.ObjectMap) ?[]const u8 {
    if (obj.get("description")) |desc_val| {
        if (desc_val == .string) return desc_val.string;
    }
    return null;
}

fn fallbackTypeForObject(obj: std.json.ObjectMap) llm.types.Tool.Param.Type {
    if (obj.get("properties") != null) return .{ .object = &.{} };
    if (obj.get("type")) |t| {
        if (t == .string and std.mem.eql(u8, t.string, "object")) return .{ .object = &.{} };
    }
    return .string;
}

fn isStringOrOmitted(type_name: ?[]const u8) bool {
    return if (type_name) |t| std.mem.eql(u8, t, "string") else true;
}

fn containsString(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn isSamePrimitiveType(a: llm.types.Tool.Param.Type, b: llm.types.Tool.Param.Type) bool {
    return switch (a) {
        .string => b == .string,
        .integer => b == .integer,
        .float => b == .float,
        .boolean => b == .boolean,
        .enumeration, .array, .object, .any_of => false,
    };
}

fn appendVariantFlattened(
    scratch: Allocator,
    variants: *std.ArrayList(llm.types.Tool.Param.Type),
    param_type: llm.types.Tool.Param.Type,
) Allocator.Error!void {
    switch (param_type) {
        .any_of => |nested| {
            for (nested) |sub| {
                try appendVariantFlattened(scratch, variants, sub);
            }
        },
        else => {
            for (variants.items) |existing| {
                if (isSamePrimitiveType(existing, param_type)) return;
            }
            try variants.append(scratch, param_type);
        },
    }
}

fn isNameInRequired(req_val: ?std.json.Value, name: []const u8) bool {
    const rv = req_val orelse return false;
    if (rv != .array) return false;
    for (rv.array.items) |item| {
        if (item == .string and std.mem.eql(u8, item.string, name)) return true;
    }
    return false;
}
